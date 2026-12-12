import { useEffect, useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useEventStream, type StreamEvent } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';

export const runKey = (id: string) => ['training run', id];

export function useRun(id: string) {
  return useQuery({
    queryKey: runKey(id),
    queryFn: () => mrl().GET('/api/v1/runs/{run}', { path: { run: id } }),
    enabled: !!id,
    refetchInterval: 8000,
  });
}

function timestamp(value: unknown) {
  return typeof value === 'string' ? Date.parse(value) : undefined;
}

export function freshnessLabel(connected: boolean, now: number, updated: number) {
  if (!connected) return 'Disconnected';
  if (!updated) return 'Waiting for live updates';
  const age = Math.max(0, Math.floor((now - updated) / 1000));
  return age < 15 ? 'Live' : String(age) + ' seconds old';
}

export function useRunFeed(
  id: string,
  feed: 'state' | 'progress' | 'metrics' | 'logs',
  enabled: boolean,
  snapshotAt?: string | null,
  sourceTime?: (event: StreamEvent) => number | undefined,
) {
  const query = useQueryClient();
  const invalidating = useRef<Promise<void> | null>(null);
  const [updated, setUpdated] = useState(0);
  const [now, setNow] = useState(Date.now);
  const [eventCount, setEventCount] = useState(0);
  const stream = useEventStream(enabled && id ? 'run:' + id + ':' + feed : null, (event) => {
    if (
      event.type === 'resync' ||
      event.type === { state: 'state', progress: 'progress', metrics: 'metrics', logs: 'log' }[feed]
    ) {
      const time = event.type === 'resync' ? undefined : sourceTime?.(event);
      if (time && Number.isFinite(time)) setUpdated((previous) => Math.max(previous, time));
      setEventCount((count) => count + 1);
    }
  });
  // Read the durable snapshots after connecting, resyncing, or seeing new data.
  useEffect(() => {
    if (!enabled || stream.status !== 'live') return;
    const prefix = feed === 'state' ? runKey(id) : ['training run', id, feed];
    let current = true;
    const refresh = async () => {
      await invalidating.current;
      if (!current) return;
      const request = query.invalidateQueries(
        { queryKey: prefix, exact: feed === 'state' },
        { cancelRefetch: false },
      );
      invalidating.current = request;
      await request;
      if (invalidating.current === request) invalidating.current = null;
    };
    void refresh();
    return () => {
      current = false;
    };
  }, [id, feed, enabled, stream.status, eventCount, query]);
  useEffect(() => {
    if (!enabled) return;
    const timer = setInterval(() => {
      setNow(Date.now());
    }, 1000);
    return () => {
      clearInterval(timer);
    };
  }, [enabled]);
  const snapshot = timestamp(snapshotAt);
  return freshnessLabel(stream.status === 'live' && enabled, now, Math.max(updated, snapshot || 0));
}

export function useProgress(run: string) {
  return useQuery({
    queryKey: [...runKey(run), 'progress'],
    queryFn: () => mrl().GET('/api/v1/runs/{run}/metrics', { path: { run } }),
    refetchInterval: 8000,
  });
}

const words: Record<string, string> = {
  CREATED: 'Setting up',
  VALIDATING: 'Checking settings',
  QUEUED: 'Waiting for a machine',
  ALLOCATING: 'Choosing a machine',
  PREPARING: 'Preparing files',
  RUNNING: 'Learning',
  PAUSING: 'Saving progress before pausing',
  PAUSED: 'Paused',
  RESUMING: 'Getting ready to continue',
  FINALIZING: 'Checking the saved model',
  COMPLETED: 'Training finished',
  CANCELLING: 'Stopping',
  CANCELLED: 'Stopped',
  FAILED: 'Training stopped with a problem',
  REJECTED: 'Training could not start',
  RETRY_WAIT: 'Waiting to try again',
};

export function statusWords(state: string) {
  return words[state] ?? state;
}

export function progressLine(
  run: Schemas['Run'],
  progress: Schemas['RunProgressView'] | null | undefined,
) {
  if (run.state !== 'RUNNING' || !progress || progress.total_steps <= 0)
    return statusWords(run.state);
  const done = Math.max(0, Math.min(100, Math.round((progress.step / progress.total_steps) * 100)));
  const minutes = Math.ceil(progress.eta_seconds / 60);
  const remaining =
    minutes > 0
      ? ', about ' + String(minutes) + (minutes === 1 ? ' minute left' : ' minutes left')
      : '';
  return 'Learning… ' + String(done) + '%' + remaining;
}
