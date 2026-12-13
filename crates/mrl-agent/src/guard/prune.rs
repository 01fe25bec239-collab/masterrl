//! Only local staging copies of acknowledged uploads are disposable. Resume inputs
//! and pinned cache entries live outside staging. Never follow worker-created links.
use crate::attempts::{record::StagedCheckpoint, spec::safe_relative};
use mrl_proto::worker::v1::CommitState;
use std::{collections::BTreeMap, path::Path};

pub(super) fn committed_copies(staging: &Path, saves: &BTreeMap<String, StagedCheckpoint>) {
    let committed = Some(CommitState::Committed as i32);
    let latest = saves
        .values()
        .filter(|s| s.state == committed)
        .map(|s| s.step)
        .max();
    for (id, save) in saves {
        if !save.uploaded
            || save.is_final
            || save.state != committed
            || Some(save.step) == latest
            || !id
                .strip_prefix("ckpt_")
                .is_some_and(|s| s.len() == 26 && s.bytes().all(|c| c.is_ascii_alphanumeric()))
        {
            continue;
        }
        let prefix = Path::new("checkpoints").join(id);
        for file in &save.files {
            let Ok(rel) = safe_relative(&file.path) else {
                continue;
            };
            if rel.starts_with(&prefix)
                && !saves.values().any(|other| {
                    other.state.is_none() && other.files.iter().any(|f| Path::new(&f.path) == rel)
                })
            {
                let _ = unlink(staging, &rel);
            }
        }
    }
}

fn unlink(root: &Path, rel: &Path) -> std::io::Result<()> {
    use rustix::fs::{openat, unlinkat, AtFlags, Mode, OFlags, CWD};
    let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let mut dir = openat(CWD, root, flags, Mode::empty())?;
    let mut parts = rel.components();
    let name = parts
        .next_back()
        .ok_or_else(|| std::io::Error::other("empty staging path"))?;
    for component in parts {
        dir = openat(&dir, component.as_os_str(), flags, Mode::empty())?;
    }
    unlinkat(&dir, name.as_os_str(), AtFlags::empty())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attempts::record::StagedFile;
    use std::fs;
    #[test]
    fn only_old_uploaded_copies_are_pruned_and_links_are_never_followed() {
        let dir = tempfile::tempdir().unwrap();
        let mut saves = BTreeMap::new();
        let mut paths = vec![];
        for step in 1..=5 {
            let id = mrl_domain::ids::CheckpointId::new().to_string();
            let path = format!("checkpoints/{id}/weights");
            let full = dir.path().join(&path);
            fs::create_dir_all(full.parent().unwrap()).unwrap();
            fs::write(&full, b"model").unwrap();
            paths.push(full);
            saves.insert(
                id,
                StagedCheckpoint {
                    step,
                    is_final: step == 2,
                    uploaded: step != 3,
                    state: (step != 4).then_some(CommitState::Committed as i32),
                    manifest_sha256: String::new(),
                    commit_requested: true,
                    files: vec![StagedFile {
                        path,
                        size: 5,
                        sha256: String::new(),
                        role: "weights".into(),
                    }],
                },
            );
        }
        committed_copies(dir.path(), &saves);
        assert!(!paths[0].exists());
        assert!(paths[1..].iter().all(|p| p.exists()));
        std::os::unix::fs::symlink(paths[1].parent().unwrap(), dir.path().join("link")).unwrap();
        assert!(unlink(dir.path(), Path::new("link/weights")).is_err());
        assert!(paths[1].exists());
    }
}
