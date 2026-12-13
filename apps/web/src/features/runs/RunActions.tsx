import { useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { Button, Dialog } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { Failure, recordHref } from '../models/registry-ui';
import { useRegistrySubmission } from '../models/submission';
import { canRetryTrainingAction, submitTrainingAction } from '../training/actions';
import { runKey } from './live';

type Action = 'pause' | 'checkpoint' | 'stop' | 'save and stop' | 'branch' | 'resume';

export function RunActions({ run }: { run: Schemas['Run'] }) {
  const path = { run: run.id };
  const query = useQueryClient();
  const [dialog, setDialog] = useState(false);
  const [savingFirst, setSavingFirst] = useState(false);
  const action = useRegistrySubmission(
    async (kind: Action) => {
      try {
        return await submitTrainingAction(
          'training control:' + run.id + ':' + kind,
          async (headers): Promise<{ message: string; destination?: string }> => {
            if (kind === 'branch' || kind === 'resume') {
              const next =
                kind === 'branch'
                  ? await mrl().POST('/api/v1/runs/{run}:branch', { path, headers, body: {} })
                  : await mrl().POST('/api/v1/runs/{run}:resume', { path, headers, body: {} });
              return {
                message:
                  next.state === 'REJECTED'
                    ? 'The new run could not start.'
                    : 'Run request accepted.',
                destination: next.id === run.id ? undefined : recordHref('runs', next.id),
              };
            }
            if (kind === 'pause') {
              await mrl().POST('/api/v1/runs/{run}:pause', { path, headers });
              return { message: 'Pause requested.' };
            }
            if (kind === 'stop') {
              const latest = await mrl().GET('/api/v1/runs/{run}', { path });
              if (!['CANCELLING', 'CANCELLED'].includes(latest.state))
                await mrl().POST('/api/v1/runs/{run}:cancel', { path });
              return { message: 'Stop requested.' };
            }
            const saved = await mrl().POST('/api/v1/runs/{run}:checkpoint', { path, headers });
            if (kind === 'checkpoint') return { message: 'Checkpoint saved.' };
            await mrl().POST('/api/v1/runs/{run}:cancel', {
              path,
              body: { checkpoint_id: saved.checkpoint_id },
            });
            return { message: 'Stop requested.' };
          },
          kind === 'branch' || kind === 'resume' ? 'unstored' : 'stored',
        );
      } finally {
        void query.invalidateQueries({ queryKey: runKey(run.id) });
      }
    },
    ({ message, destination }) => {
      if (message === 'Stop requested.') {
        setDialog(false);
        setSavingFirst(false);
      }
      return destination;
    },
  );
  const startAction = (kind: Action) => {
    setSavingFirst(kind === 'save and stop');
    action.mutate(kind);
  };
  const running = run.state === 'RUNNING';
  const retrySaveAndStop = savingFirst && !!action.error && canRetryTrainingAction(action.error);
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
              startAction('pause');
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
              startAction('checkpoint');
            }}
          >
            Checkpoint now
          </Button>
        )}
        {(canStop || retrySaveAndStop) && (
          <Button
            variant="secondary"
            disabled={action.isPending}
            onClick={() => {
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
              startAction('branch');
            }}
          >
            Branch from checkpoint
          </Button>
        )}
        {canResume && (
          <Button
            disabled={action.isPending}
            onClick={() => {
              startAction('resume');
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
          {(running || retrySaveAndStop || (savingFirst && action.isPending)) && (
            <Button
              disabled={action.isPending}
              onClick={() => {
                startAction('save and stop');
              }}
            >
              {retrySaveAndStop ? 'Retry save and stop' : 'Save first and stop'}
            </Button>
          )}
          {canStop && (
            <Button
              variant="secondary"
              disabled={action.isPending}
              onClick={() => {
                startAction('stop');
              }}
            >
              {running ? 'Stop without saving' : 'Stop run'}
            </Button>
          )}
          <Failure error={action.error} />
        </div>
      </Dialog>
      {!dialog && <Failure error={action.error} />}
      {(action.data || action.isPending) && (
        <p role="status">{action.isPending ? 'Waiting for the run…' : action.data?.message}</p>
      )}
    </div>
  );
}
