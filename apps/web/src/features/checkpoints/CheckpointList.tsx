import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Button, ConfirmDialog } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { Failure, linkClass, recordHref, usePages } from '../models/registry-ui';
import { useRegistrySubmission } from '../models/submission';
import { submitTrainingAction } from '../training/actions';

function Checkpoint({
  row,
  queryKey,
  runName,
}: {
  row: Schemas['CheckpointInfo'];
  queryKey: string[];
  runName?: string;
}) {
  const path = { ckpt: row.id };
  const query = useQueryClient();
  const [confirm, setConfirm] = useState(false);
  const promote = useRegistrySubmission(() =>
    submitTrainingAction('promote checkpoint:' + row.id, (headers, client) =>
      client.POST('/api/v1/checkpoints/{ckpt}:promote', { path, headers }),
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
      {runName && (
        <a className={linkClass} href={recordHref('runs', row.run_id)}>
          {runName}
        </a>
      )}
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

function Retention({ runId }: { runId: string }) {
  const policy = useQuery({
    queryKey: ['training run', runId, 'checkpoint retention'],
    queryFn: () => mrl().GET('/api/v1/runs/{run}/checkpoint-retention', { path: { run: runId } }),
  });
  const settings = policy.data;
  return (
    <section aria-label="Retention" className="grid gap-2">
      <h2 className="font-semibold">Retention</h2>
      <p>The core always keeps the final checkpoint and checkpoints that runs still need.</p>
      {policy.isPending && <p role="status">Loading retention settings…</p>}
      <Failure error={policy.error} />
      {settings && (
        <dl>
          {[
            ['Keep newest checkpoints', settings.keep_last_n],
            ['Keep best checkpoints', settings.keep_best_n],
            ['Measure best by', settings.best_metric],
            ['Direction', settings.best_mode === 'max' ? 'Higher is better' : 'Lower is better'],
            ['Keep every Nth step', settings.keep_every_k || 'Off'],
          ].map(([label, value]) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>{value}</dd>
            </div>
          ))}
        </dl>
      )}
    </section>
  );
}

export function CheckpointList(
  scope:
    | { runId: string; retention?: boolean }
    | { project: string; runNames: ReadonlyMap<string, string> },
) {
  const key =
    'project' in scope
      ? ['training project', scope.project, 'checkpoints']
      : ['training run', scope.runId, 'checkpoints'];
  const list = usePages(key, (cursor) =>
    'project' in scope
      ? mrl().GET('/api/v1/projects/{prj}/checkpoints', {
          path: { prj: scope.project },
          query: { cursor },
        })
      : mrl().GET('/api/v1/runs/{run}/checkpoints', {
          path: { run: scope.runId },
          query: { cursor },
        }),
  );
  const rows = list.data?.pages.flatMap((p) => p.items) ?? [];
  return (
    <div className="grid gap-3">
      {'runId' in scope && scope.retention && <Retention runId={scope.runId} />}
      <Failure error={list.error} />
      {list.isPending && <p role="status">Loading checkpoints…</p>}
      {list.isSuccess && rows.length === 0 && <p>No saved checkpoints yet.</p>}
      <ul className="grid gap-2">
        {rows.map((row) => (
          <Checkpoint
            key={row.id}
            row={row}
            queryKey={key}
            runName={
              'project' in scope ? (scope.runNames.get(row.run_id) ?? row.run_id) : undefined
            }
          />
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
