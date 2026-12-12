import { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { Button } from '@mrl/ui';
import { ProblemError, toProblemError } from '@mrl/api-client';
import type { Schemas } from '../../app/session';
import { uploadTarget } from '../team/active';
import { submitOnce } from './submission';
import { Failure, retryableRequest } from './registry-ui';

function hashFile(file: File): Promise<string> {
  const worker = new Worker(new URL('./file-hash.worker.ts', import.meta.url), { type: 'module' });
  return new Promise<string>((resolve, reject) => {
    worker.onmessage = ({ data }: MessageEvent<{ hash: string } | { error: string }>) => {
      if ('hash' in data) resolve(data.hash);
      else reject(new Error(data.error));
    };
    worker.onerror = () => {
      reject(new Error('Could not check the selected file.'));
    };
    worker.postMessage(file);
  }).finally(() => {
    worker.terminate();
  });
}

function open(upload: Schemas['Upload']) {
  return upload.state === 'OPEN' && Date.parse(upload.expires_at) > Date.now();
}

/** Server part receipts are authoritative after a lost response or a restart. */
export async function uploadFile(
  project: string,
  file: File,
  progress: (done: number, total: number) => void,
  { client, address, sendPart } = uploadTarget(),
) {
  const readUpload = (id: string) => client.GET('/api/v1/uploads/{up}', { path: { up: id } });
  const hash = await hashFile(file);
  const key = JSON.stringify([
    'mrl.upload.v1',
    project,
    file.name,
    hash,
    ...(address ? [address] : []),
  ]);
  const saved = localStorage.getItem(key);
  let upload;
  if (saved) {
    const { id } = JSON.parse(saved) as { id: string };
    try {
      upload = await readUpload(id);
    } catch (error) {
      if (!(error instanceof ProblemError && error.status === 404)) throw error;
    }
  }
  const body = { project_id: project, filename: file.name, size: file.size, sha256: hash };
  // An unanswered create can replay an upload whose deadline has since elapsed.
  async function createUpload() {
    const receipt = await submitOnce(address ? 'upload:' + address : 'upload', body, (headers) =>
      client.POST('/api/v1/uploads', { body, headers }),
    );
    const created = receipt.value;
    localStorage.setItem(key, JSON.stringify({ id: created.id, parts: created.parts_received }));
    await receipt.acknowledge?.();
    return created;
  }
  for (let attempt = 0; attempt < 2; attempt++) {
    if (!upload || (!open(upload) && upload.state !== 'COMPLETED')) upload = await createUpload();
    if (upload.project_id !== project || upload.sha256 !== hash || upload.filename !== file.name)
      throw new Error('The saved upload belongs to another file or project.');
    if (upload.state === 'COMPLETED') return upload.id;
    if (!open(upload)) continue;
    try {
      return await transfer(upload);
    } catch (error) {
      if (!(error instanceof ProblemError && error.code === 'MRL-CONFLICT-191')) throw error;
      upload = await readUpload(upload.id);
      if (upload.state === 'COMPLETED') return upload.id;
      if (open(upload)) throw error;
    }
  }
  throw new Error('This upload expired. Choose Upload or resume to start a new session.');

  async function transfer(current: Schemas['Upload']) {
    const { id, part_count: count, part_size: size } = current;
    const done = new Set(current.parts_received);
    function save() {
      localStorage.setItem(key, JSON.stringify({ id, parts: [...done] }));
      progress(done.size, count);
    }

    async function part(n: number) {
      const bytes = file.slice(n * size, (n + 1) * size);
      for (let attempt = 0; ; attempt++) {
        try {
          const response = await sendPart(id, n, bytes);
          if (!response.ok) throw await toProblemError(response);
          return;
        } catch (error) {
          if (!retryableRequest(error) || attempt === 2) throw error;
          await new Promise((resolve) => window.setTimeout(resolve, 250 * 2 ** attempt));
          try {
            const latest = await readUpload(id);
            if (latest.state === 'COMPLETED' || latest.parts_received.includes(n)) return;
          } catch (recheck) {
            if (!retryableRequest(recheck)) throw recheck;
          }
        }
      }
    }

    save();
    const pending = Array.from({ length: count }, (_, n) => n).filter((n) => !done.has(n));
    for (let start = 0; start < pending.length; start += 3) {
      const results = await Promise.allSettled(
        pending.slice(start, start + 3).map(async (n) => {
          await part(n);
          done.add(n);
          save();
        }),
      );
      for (const result of results) if (result.status === 'rejected') throw result.reason;
    }
    await client.POST('/api/v1/uploads/{up}:complete', { path: { up: id } });
    return id;
  }
}
export function UploadPanel({
  project,
  onFiles,
}: {
  project: string;
  onFiles: (files: Record<string, string> | null) => void;
}) {
  const [files, setFiles] = useState<File[]>([]);
  const [message, setMessage] = useState('');
  const upload = useMutation({
    mutationFn: async ({
      selection,
      target,
    }: {
      selection: File[];
      target: ReturnType<typeof uploadTarget>;
    }) => {
      if (new Set(selection.map((file) => file.name.toLowerCase())).size !== selection.length)
        throw new Error('Choose files with different names.');
      const uploaded: [string, string][] = [];
      for (const file of selection) {
        const id = await uploadFile(
          project,
          file,
          (done, total) => {
            setMessage(file.name + ' · ' + String(done) + ' of ' + String(total) + ' parts saved');
          },
          target,
        );
        uploaded.push([file.name, id]);
      }
      return Object.fromEntries(uploaded);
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
            setMessage('');
            upload.reset();
            onFiles(null);
          }}
        />
      </label>
      <small>After an interruption, choose the same files to resume.</small>
      <Button
        disabled={!files.length}
        onClick={() => {
          setMessage('Checking selected files…');
          onFiles(null);
          upload.mutate(
            { selection: files, target: uploadTarget() },
            {
              onSuccess: (result) => {
                setMessage('Files uploaded.');
                onFiles(result);
              },
            },
          );
        }}
      >
        Upload or resume
      </Button>
      <p role="status">{message}</p>
      <Failure error={upload.error} />
    </fieldset>
  );
}
