import { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { Button } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { uploadFile } from '../models/UploadPanel';
import { submitReward } from './submission';
import { Failure } from '../models/registry-ui';
import { control } from '../providers/shared';

/** Upload files through the resumable registry protocol, or use an existing project artifact. */
export function ArtifactField({
  project,
  code = false,
  value,
  onChange,
}: {
  project: string;
  code?: boolean;
  value: string;
  onChange: (id: string) => void;
}) {
  const [files, choose] = useState<File[]>([]);
  const register = useMutation({
    mutationFn: async () => {
      if (
        code &&
        (!files.some((f) => f.name === 'components.yaml') ||
          !files.some((f) => f.name.endsWith('.py')) ||
          files.some((f) => f.name !== 'components.yaml' && !/^[a-zA-Z_]\w*\.py$/.test(f.name)) ||
          files.length > 512 ||
          files.reduce((sum, f) => sum + f.size, 0) > 16 * 1024 * 1024)
      )
        throw new Error('Choose components.yaml and Python files up to 16 MiB in total.');
      if (!code && files.some((f) => !/\.(jsonl|parquet)$/i.test(f.name)))
        throw new Error('Choose JSON Lines or Parquet samples.');
      if (new Set(files.map((f) => f.name.toLowerCase())).size !== files.length)
        throw new Error('Choose files with different names.');
      const uploads: Record<string, string> = {};
      const entries: { path: string; size: number; sha256: string; role: string }[] = [];
      let created_at = '';
      for (const file of files) {
        const up = await uploadFile(project, file, () => undefined);
        const saved = await mrl().GET('/api/v1/uploads/{up}', { path: { up } });
        if (
          saved.project_id !== project ||
          saved.state !== 'COMPLETED' ||
          saved.filename !== file.name
        )
          throw new Error('Check the uploaded file and project.');
        created_at ||= saved.created_at;
        uploads[file.name] = up;
        entries.push({
          path: file.name,
          size: saved.size,
          sha256: saved.sha256,
          role: code ? 'code' : 'data',
        });
      }
      const result = await submitReward('reward files:' + project, uploads, (headers, client) => {
        const manifest = {
          schema_version: 'artifact-manifest/v1',
          kind: code ? 'other' : 'dataset',
          created_at,
          files: entries,
        };
        return client.POST('/api/v1/artifacts', {
          headers,
          body: {
            project_id: project,
            name: 'reward-' + String(headers['Idempotency-Key']),
            uploads,
            manifest,
          } as unknown as Schemas['NewArtifact'],
        });
      });
      await result.acknowledge?.();
      return result.value.id;
    },
  });
  return (
    <fieldset className="grid gap-2" disabled={register.isPending}>
      <legend className="font-medium">{code ? 'Python bundle' : 'Sample set'}</legend>
      <label>
        {code ? 'Code artifact ID' : 'Sample artifact ID'}
        <input
          className={control}
          value={value}
          onChange={(e) => {
            onChange(e.target.value);
          }}
        />
      </label>
      <details>
        <summary>
          Upload {code ? 'components.yaml and Python files' : 'JSON Lines or Parquet samples'}
        </summary>
        <div className="mt-2 flex flex-wrap gap-3">
          <label>
            Files{' '}
            <input
              type="file"
              multiple
              accept={code ? '.yaml,.py' : '.jsonl,.parquet'}
              onChange={(e) => {
                choose(Array.from(e.target.files ?? []));
                register.reset();
                onChange('');
              }}
            />
          </label>
          <Button
            variant="secondary"
            disabled={!files.length}
            onClick={() => {
              register.mutate(undefined, { onSuccess: onChange });
            }}
          >
            {register.isPending ? 'Uploading…' : 'Upload files'}
          </Button>
        </div>
        <Failure error={register.error} />
      </details>
    </fieldset>
  );
}
