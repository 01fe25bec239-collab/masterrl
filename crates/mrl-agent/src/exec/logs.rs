//! Size-rotated log files: `name.log`, then `name.log.1` (newest old file) up to `name.log.N`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};

/// A credential to mask before writing command output.
pub struct LogMask {
    key: Vec<u8>,
    fallback: Vec<usize>,
    seen: AtomicBool,
}

impl std::fmt::Debug for LogMask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LogMask(<redacted>)")
    }
}

impl LogMask {
    /// Build the streaming match table for a nonempty credential.
    pub fn new(key: &str) -> Option<Self> {
        if key.is_empty() {
            return None;
        }
        let key = key.as_bytes().to_vec();
        let mut fallback = vec![0; key.len()];
        for i in 1..key.len() {
            let mut prefix = fallback[i - 1];
            while prefix != 0 && key[prefix] != key[i] {
                prefix = fallback[prefix - 1];
            }
            fallback[i] = prefix + usize::from(key[prefix] == key[i]);
        }
        Some(Self {
            key,
            fallback,
            seen: AtomicBool::new(false),
        })
    }

    /// Whether either output stream printed the credential.
    pub fn was_seen(&self) -> bool {
        self.seen.load(Ordering::Relaxed)
    }

    // Withhold a possible prefix until the next read resolves it.
    fn push(&self, prefix: &mut usize, input: &[u8], output: &mut Vec<u8>) {
        for &byte in input {
            while *prefix != 0 && self.key[*prefix] != byte {
                let keep = self.fallback[*prefix - 1];
                output.extend_from_slice(&self.key[..*prefix - keep]);
                *prefix = keep;
            }
            if self.key[*prefix] != byte {
                output.push(byte);
                continue;
            }
            *prefix += 1;
            if *prefix == self.key.len() {
                self.seen.store(true, Ordering::Relaxed);
                // 0xff never occurs in a UTF-8 credential. Keep the original byte count.
                output.resize(output.len() + *prefix, 0xff);
                *prefix = 0;
            }
        }
    }
}

/// A log file that rotates when it reaches `max_bytes`, keeping `keep` old files.
#[derive(Debug)]
pub struct RotatingLog {
    path: PathBuf,
    max_bytes: u64,
    keep: u32,
    file: tokio::fs::File,
    written: u64,
}

impl RotatingLog {
    /// Opens (appends to) `path`.
    pub async fn open(path: PathBuf, max_bytes: u64, keep: u32) -> std::io::Result<Self> {
        let file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .await?;
        let written = file.metadata().await?.len();
        Ok(Self {
            path,
            max_bytes: max_bytes.max(1),
            keep,
            file,
            written,
        })
    }

    fn numbered(path: &Path, n: u32) -> PathBuf {
        let mut s = path.as_os_str().to_owned();
        s.push(format!(".{n}"));
        PathBuf::from(s)
    }

    async fn rotate(&mut self) -> std::io::Result<()> {
        self.file.flush().await?;
        if self.keep == 0 {
            // Reopen truncated: Windows refuses set_len on an append-only handle.
            self.file = tokio::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&self.path)
                .await?;
        } else {
            let _ = tokio::fs::remove_file(Self::numbered(&self.path, self.keep)).await;
            for n in (1..self.keep).rev() {
                let from = Self::numbered(&self.path, n);
                if tokio::fs::try_exists(&from).await? {
                    tokio::fs::rename(&from, Self::numbered(&self.path, n + 1)).await?;
                }
            }
            tokio::fs::rename(&self.path, Self::numbered(&self.path, 1)).await?;
            self.file = tokio::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)
                .await?;
        }
        self.written = 0;
        Ok(())
    }

    /// Writes `buf`, rotating first if it would pass the size limit. A single write larger
    /// than the limit is split across files.
    pub async fn write(&mut self, mut buf: &[u8]) -> std::io::Result<()> {
        while !buf.is_empty() {
            if self.written >= self.max_bytes {
                self.rotate().await?;
            }
            let room = (self.max_bytes - self.written) as usize;
            let (now, rest) = buf.split_at(room.min(buf.len()));
            self.file.write_all(now).await?;
            self.written += now.len() as u64;
            buf = rest;
        }
        Ok(())
    }

    /// Copies `reader` into the log until it ends.
    pub async fn pump(self, reader: impl AsyncRead + Unpin) -> std::io::Result<()> {
        self.pump_masked(reader, None).await
    }

    pub(super) async fn pump_masked(
        mut self,
        mut reader: impl AsyncRead + Unpin,
        mask: Option<&LogMask>,
    ) -> std::io::Result<()> {
        let mut buf = vec![0u8; 16 * 1024];
        let mut output = Vec::new();
        let mut prefix = 0;
        loop {
            let n = reader.read(&mut buf).await?;
            if n == 0 {
                break;
            }
            if let Some(mask) = mask {
                mask.push(&mut prefix, &buf[..n], &mut output);
                self.write(&output).await?;
                output.clear();
            } else {
                self.write(&buf[..n]).await?;
            }
        }
        if let Some(mask) = mask {
            self.write(&mask.key[..prefix]).await?;
        }
        self.file.flush().await?;
        self.file.sync_all().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn masks_a_credential_across_reads_without_changing_the_byte_count() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stdout.log");
        let mask = LogMask::new("canary-canary").unwrap();
        let first = &b"prefix canary-"[..];
        let second = &b"canary and canary-not-canary can"[..];
        RotatingLog::open(path.clone(), 1024, 0)
            .await
            .unwrap()
            .pump_masked(tokio::io::AsyncReadExt::chain(first, second), Some(&mask))
            .await
            .unwrap();
        let bytes = tokio::fs::read(&path).await.unwrap();
        let mut expected = b"prefix ".to_vec();
        expected.extend_from_slice(&[0xff; 13]);
        expected.extend_from_slice(b" and canary-not-canary can");
        assert_eq!(bytes, expected);
        assert_eq!(bytes.len(), first.len() + second.len());
        assert!(mask.was_seen());
    }

    #[tokio::test]
    async fn rotates_and_keeps_the_newest_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("out.log");
        let log = RotatingLog::open(path.clone(), 10, 2).await.unwrap();
        log.pump(&b"aaaaaaaaaabbbbbbbbbbccccccccccdd"[..])
            .await
            .unwrap();
        let read = |p: &Path| std::fs::read_to_string(p).unwrap();
        assert_eq!(read(&path), "dd");
        assert_eq!(read(&RotatingLog::numbered(&path, 1)), "cccccccccc");
        assert_eq!(read(&RotatingLog::numbered(&path, 2)), "bbbbbbbbbb");
        assert!(!RotatingLog::numbered(&path, 3).exists());

        // Reopening counts the 2 bytes already there; keep = 0 truncates in place.
        let mut log = RotatingLog::open(path.clone(), 10, 0).await.unwrap();
        log.write(b"eeeeeeeeeeff").await.unwrap();
        log.file.flush().await.unwrap();
        assert_eq!(read(&path), "eeff", "8 e's filled the first file");
    }
}
