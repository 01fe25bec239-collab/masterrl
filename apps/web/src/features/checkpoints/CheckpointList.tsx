import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Button, ConfirmDialog } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { Failure, linkClass, recordHref, usePages } from '../models/registry-ui';
import { useRegistrySubmission } from '../models/submission';
import { submitTrainingAction } from '../training/actions';
import { object } from '../training/draft';

function Checkpoint({ row, queryKey }: { row: Schemas['CheckpointInfo']; queryKey: string[] }) {
  const path = { ckpt: row.id };
  const query = useQueryClient();
  const [confirm, setConfirm] = useState(false);
  const promote = useRegistrySubmission(() =>
    submitTrainingAction('promote checkpoint:' + row.id, (headers) =>
      mrl().POST('/api/v1/checkpoints/{ckpt}:promote', { path, headers }),
    ),
  );
  const action = useMutation({
    mutationFn: async (verb: 'verify' | 'delete') => {
      if (verb === 'verify') {
        const checked = await mrl().POST('/api/v1/checkpoints/{ckpt}:verify', { path });
        return {
          message:
            checked.state === 'COMMITTED'
              ? 'Checkpoint verified.'
              : (checked.corrupt_reason ?? 'Verification found a problem.'),
        };
      }
      await mrl().DELETE('/api/v1/checkpoints/{ckpt}', { path });
      return { message: 'Checkpoint removed.' };
    },
    onSettled: () => void query.invalidateQueries({ queryKey }),
  });
  const words: Record<string, string> = {
    COMMITTED: 'Saved',
    CORRUPT: 'Files could not be verified',
    WRITING: 'Saving',
    UPLOADED: 'Files uploaded',
    VERIFYING: 'Checking files',
  };
  return (
    <li className="grid gap-2 rounded border border-border p-3">
      <p>
        <strong>Step {row.step}</strong> · {words[row.state] ?? row.state}
        {row.is_final ? ' · Final checkpoint' : ''}
      </p>
      {row.committed_at && <p>{new Date(row.committed_at).toLocaleString()}</p>}
      <details>
        <summary>Checkpoint details</summary>
        <p className="break-all">{row.id}</p>
        {row.total_bytes != null && <p>{(row.total_bytes / 1024 ** 2).toFixed(1)} MiB</p>}
      </details>
      <div className="flex flex-wrap gap-2">
        {row.state === 'COMMITTED' && (
          <>
            <Button
              variant="secondary"
              disabled={action.isPending || promote.isPending}
              onClick={() => {
                action.mutate('verify');
              }}
            >
              Verify
            </Button>
            <Button
              variant="secondary"
              disabled={action.isPending || promote.isPending}
              onClick={() => {
                promote.mutate(undefined);
              }}
            >
              Promote to Model Registry
            </Button>
          </>
        )}
        {!row.is_final && (
          <Button
            variant="secondary"
            disabled={action.isPending || promote.isPending}
            onClick={() => {
              setConfirm(true);
            }}
          >
            Remove
          </Button>
        )}
      </div>
      <ConfirmDialog
        open={confirm}
        title="Remove this checkpoint?"
        description="The files will be removed if no run is using them."
        actionLabel="Remove checkpoint"
        danger
        onCancel={() => {
          setConfirm(false);
        }}
        onConfirm={() => {
          setConfirm(false);
          action.mutate('delete');
        }}
      />
      <Failure error={action.error ?? promote.error} />
      {action.data && <p role="status">{action.data.message}</p>}
      {promote.data && (
        <p role="status">
          Preparing a model version from this checkpoint.{' '}
          <a className={linkClass} href={recordHref('model-versions', promote.data.id)}>
            Open model version
          </a>
        </p>
      )}
    </li>
  );
}

export function CheckpointList({
  runId,
  retention = false,
}: {
  runId: string;
  retention?: boolean;
}) {
  const key = ['training run', runId, 'checkpoints'];
  const list = usePages(key, (cursor) =>
    mrl().GET('/api/v1/runs/{run}/checkpoints', { path: { run: runId }, query: { cursor } }),
  );
  const config = useQuery({
    queryKey: ['training run', runId, 'config'],
    enabled: retention,
    queryFn: () => mrl().GET('/api/v1/runs/{run}/config', { path: { run: runId } }),
  });
  const settings = object(object(config.data?.resolved.checkpoint).retention);
  const wording: Record<string, string> = {
    keep_last_n: 'Keep newest checkpoints',
    keep_best_n: 'Keep best checkpoints',
    best_metric: 'Measure best by',
    best_mode: 'Direction',
    keep_every_k: 'Keep every Nth step',
  };
  const rows = list.data?.pages.flatMap((p) => p.items) ?? [];
  return (
    <div className="grid gap-3">
      {retention && (
        <section className="grid gap-2">
          <h2 className="font-semibold">Retention</h2>
          <p>The core always keeps the final checkpoint and checkpoints that runs still need.</p>
          {config.isSuccess &&
            (Object.keys(settings).length ? (
              <dl>
                {Object.entries(settings).map(([key, value]) => (
                  <div key={key}>
                    <dt>{wording[key] ?? key}</dt>
                    <dd>{typeof value === 'string' ? value : JSON.stringify(value)}</dd>
                  </div>
                ))}
              </dl>
            ) : (
              <p>This run uses the core’s default retention settings.</p>
            ))}
        </section>
      )}
      <Failure error={list.error ?? config.error} />
      {list.isPending && <p role="status">Loading checkpoints…</p>}
      {list.isSuccess && rows.length === 0 && <p>No saved checkpoints yet.</p>}
      <ul className="grid gap-2">
        {rows.map((row) => (
          <Checkpoint key={row.id} row={row} queryKey={key} />
        ))}
      </ul>
      <div className="flex gap-2">
        <Button variant="secondary" onClick={() => void list.refetch()}>
          Refresh checkpoints
        </Button>
        {list.hasNextPage && (
          <Button onClick={() => void list.fetchNextPage()}>More checkpoints</Button>
        )}
      </div>
    </div>
  );
}
