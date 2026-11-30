import { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { Button } from '@mrl/ui';
import { ProblemError, toProblemError } from '@mrl/api-client';
import { getSession, mrl } from '../../app/session';
import { API_URL, MOCK_TOKEN, mocksEnabled } from '../../lib/api';
import { submitOnce } from './submission';
import { Failure } from './registry-ui';

async function sendPart(id: string, n: number, bytes: Blob) {
  const desktop = getSession().desktop;
  const connection = desktop
    ? await desktop.core.connection()
    : {
        proxyOrigin: API_URL,
        token: import.meta.env.VITE_MRL_API_TOKEN ?? (mocksEnabled ? MOCK_TOKEN : ''),
      };
  const response = await fetch(
    connection.proxyOrigin + '/api/v1/uploads/' + encodeURIComponent(id) + '/parts/' + String(n),
    {
      method: 'PUT',
      headers: {
        Authorization: 'Bearer ' + connection.token,
        'Content-Type': 'application/octet-stream',
      },
      body: bytes,
      redirect: 'error',
    },
  );
  if (!response.ok) throw await toProblemError(response);
}
/** Server part receipts are authoritative after a lost response or a restart. */
export async function uploadFile(
  project: string,
  file: File,
  progress: (done: number, total: number) => void,
) {
  const hash = Array.from(
    new Uint8Array(await crypto.subtle.digest('SHA-256', await file.arrayBuffer())),
    (b) => b.toString(16).padStart(2, '0'),
  ).join('');
  const key = JSON.stringify(['mrl.upload.v1', project, file.name, hash]);
  const saved = localStorage.getItem(key);
  let upload;
  if (saved) {
    const { id } = JSON.parse(saved) as { id: string };
    try {
      upload = await mrl().GET('/api/v1/uploads/{up}', { path: { up: id } });
    } catch (error) {
      if (!(error instanceof ProblemError && error.status === 404)) throw error;
    }
  }
  if (!upload || ['ABORTED', 'EXPIRED'].includes(upload.state)) {
    const body = { project_id: project, filename: file.name, size: file.size, sha256: hash };
    upload = await submitOnce('upload', body, async (headers) => {
      const opened = await mrl().POST('/api/v1/uploads', { body, headers });
      localStorage.setItem(key, JSON.stringify({ id: opened.id, parts: opened.parts_received }));
      return opened;
    });
  }
  if (upload.project_id !== project || upload.sha256 !== hash || upload.filename !== file.name)
    throw new Error('The saved upload belongs to another file or project.');
  if (upload.state === 'COMPLETED') return upload.id;
  const { id, part_count: count, part_size: size } = upload;
  const done = new Set(upload.parts_received);
  function save() {
    localStorage.setItem(key, JSON.stringify({ id, parts: [...done] }));
    progress(done.size, count);
  }
  save();
  const pending = Array.from({ length: count }, (_, n) => n).filter((n) => !done.has(n));
  for (let start = 0; start < pending.length; start += 3) {
    const results = await Promise.allSettled(
      pending.slice(start, start + 3).map(async (n) => {
        await sendPart(id, n, file.slice(n * size, (n + 1) * size));
        done.add(n);
        save();
      }),
    );
    for (const result of results) if (result.status === 'rejected') throw result.reason;
  }
  await mrl().POST('/api/v1/uploads/{up}:complete', { path: { up: id } });
  return id;
}
export function UploadPanel({
  project,
  onFile,
}: {
  project: string;
  onFile: (name: string, id: string) => void;
}) {
  const [files, setFiles] = useState<File[]>([]);
  const [message, setMessage] = useState('');
  const upload = useMutation({
    mutationFn: async () => {
      for (const file of files) {
        const id = await uploadFile(project, file, (done, total) => {
          setMessage(file.name + ' · ' + String(done) + ' of ' + String(total) + ' parts saved');
        });
        onFile(file.name, id);
      }
      setMessage('Files uploaded.');
    },
  });
  return (
    <fieldset className="grid gap-2" disabled={upload.isPending}>
      <legend>Upload files</legend>
      <label>
        Choose files{' '}
        <input
          type="file"
          multiple
          onChange={(e) => {
            setFiles(Array.from(e.target.files ?? []));
          }}
        />
      </label>
      <small>After an interruption, choose the same files to resume.</small>
      <Button
        disabled={!files.length}
        onClick={() => {
          upload.mutate();
        }}
      >
        Upload or resume
      </Button>
      <p role="status">{message}</p>
      <Failure error={upload.error} />
    </fieldset>
  );
}
