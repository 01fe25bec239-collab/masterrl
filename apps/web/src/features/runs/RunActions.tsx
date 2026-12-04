import { useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Button, Dialog } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { Failure, recordHref, retryableRequest } from '../models/registry-ui';
import { submitOnce } from '../models/submission';
import { runKey } from './live';

async function once<T>(scope: string, send: (headers: Record<string, string>) => Promise<T>) {
  const receipt = await submitOnce(scope, {}, async (headers) => {
    try {
      return { value: await send(headers) };
    } catch (error) {
      if (retryableRequest(error)) throw error;
      return { error };
    }
  });
  await receipt.acknowledge?.();
  if ('error' in receipt.value) throw receipt.value.error;
  return receipt.value.value;
}

type Action = 'pause' | 'checkpoint' | 'stop' | 'save and stop' | 'branch' | 'resume';

export function RunActions({ run }: { run: Schemas['Run'] }) {
  const path = { run: run.id };
  const query = useQueryClient();
  const [dialog, setDialog] = useState(false);
  const action = useMutation({
    mutationFn: async (kind: Action) => {
      const scope = 'training control:' + run.id + ':' + kind;
      if (kind === 'pause') {
        await once(scope, (headers) => mrl().POST('/api/v1/runs/{run}:pause', { path, headers }));
        return 'Pause requested.';
      }
      if (kind === 'checkpoint' || kind === 'stop' || kind === 'save and stop') {
        await once(scope, async (headers) => {
          if (kind !== 'checkpoint') {
            const latest = await mrl().GET('/api/v1/runs/{run}', { path });
            if (['CANCELLING', 'CANCELLED'].includes(latest.state)) return;
          }
          if (kind !== 'stop') {
            const answer = await mrl().POST('/api/v1/runs/{run}:checkpoint', { path, headers });
            if (answer.outcome !== 'committed')
              throw new Error('The run did not save a checkpoint.');
          }
          if (kind !== 'checkpoint') await mrl().POST('/api/v1/runs/{run}:cancel', { path });
        });
        return kind === 'checkpoint' ? 'Checkpoint saved.' : 'Stop requested.';
      }
      const next =
        kind === 'branch'
          ? await once(scope, (headers) =>
              mrl().POST('/api/v1/runs/{run}:branch', { path, headers, body: {} }),
            )
          : await once(scope, (headers) =>
              mrl().POST('/api/v1/runs/{run}:resume', { path, headers, body: {} }),
            );
      if (next.id !== run.id) window.location.hash = recordHref('runs', next.id) + '/dashboard';
      return kind === 'branch' ? 'New run started.' : 'Resume requested.';
    },
    onSettled: () => void query.invalidateQueries({ queryKey: runKey(run.id) }),
    onSuccess: () => {
      setDialog(false);
    },
  });
  const running = run.state === 'RUNNING';
  const canStop = [
    'QUEUED',
    'ALLOCATING',
    'PREPARING',
    'RUNNING',
    'PAUSING',
    'PAUSED',
    'RESUMING',
    'RETRY_WAIT',
    'FINALIZING',
  ].includes(run.state);
  const canResume =
    run.state === 'PAUSED' ||
    (!!run.latest_committed_checkpoint_id && ['FAILED', 'CANCELLED'].includes(run.state));
  return (
    <div className="grid gap-2">
      <div className="flex flex-wrap gap-2">
        {running && (
          <Button
            variant="secondary"
            disabled={action.isPending}
            onClick={() => {
              action.mutate('pause');
            }}
          >
            Pause
          </Button>
        )}
        {running && (
          <Button
            variant="secondary"
            disabled={action.isPending}
            onClick={() => {
              action.mutate('checkpoint');
            }}
          >
            Checkpoint now
          </Button>
        )}
        {canStop && (
          <Button
            variant="secondary"
            disabled={action.isPending}
            onClick={() => {
              action.reset();
              setDialog(true);
            }}
          >
            Stop run
          </Button>
        )}
        {run.latest_committed_checkpoint_id && (
          <Button
            variant="secondary"
            disabled={action.isPending}
            onClick={() => {
              action.mutate('branch');
            }}
          >
            Branch from checkpoint
          </Button>
        )}
        {canResume && (
          <Button
            disabled={action.isPending}
            onClick={() => {
              action.mutate('resume');
            }}
          >
            Resume
          </Button>
        )}
      </div>
      <Dialog
        open={dialog}
        onClose={() => {
          setDialog(false);
        }}
        title="Stop this run?"
      >
        <div className="grid gap-3">
          {running && <p>Save a checkpoint first to keep the progress made so far.</p>}
          {running && (
            <Button
              disabled={action.isPending}
              onClick={() => {
                action.mutate('save and stop');
              }}
            >
              Save first and stop
            </Button>
          )}
          <Button
            variant="secondary"
            disabled={action.isPending}
            onClick={() => {
              action.mutate('stop');
            }}
          >
            {running ? 'Stop without saving' : 'Stop run'}
          </Button>
          <Failure error={action.error} />
        </div>
      </Dialog>
      {!dialog && <Failure error={action.error} />}
      {(action.data || action.isPending) && (
        <p role="status">{action.isPending ? 'Waiting for the run…' : action.data}</p>
      )}
    </div>
  );
}
