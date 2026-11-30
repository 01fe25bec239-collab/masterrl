import { describeError } from '@mrl/api-client';
import { useQuery } from '@tanstack/react-query';
import { useId, useState } from 'react';
import { z } from 'zod';
import { AsyncView, PageHeader, formatAge, useGuidance } from '@mrl/ui';
import { mrl } from '../../app/session';

/** `GET /queue` (its spec names the query as path parameters, so the typed call can't send them). */
const queueSchema = z.object({
  pool_id: z.string(),
  total: z.number(),
  jobs: z.array(
    z.object({
      job_id: z.string(),
      position: z.number(),
      priority: z.number(),
      project_id: z.string(),
      queued_at: z.string().nullish(),
      reason: z.string().nullish(),
      reason_code: z.string().nullish(),
      run_id: z.string().nullish(),
    }),
  ),
});
type Entry = z.infer<typeof queueSchema>['jobs'][number];

function Reason({ entry }: { entry: Entry }) {
  const g = useGuidance(entry.reason_code ?? undefined);
  return (
    <span>
      {entry.reason ?? 'Waiting for the scheduler.'}
      {entry.reason_code && g.known && (
        <span className="block text-sm text-fg-muted">
          {g.what_to_do.steps[0] ?? ''} ({entry.reason_code})
        </span>
      )}
    </span>
  );
}

/** What is waiting for a machine, in order, and why. */
export default function QueuePage() {
  const [choice, setChoice] = useState('');
  const poolId = useId();
  const pools = useQuery({
    queryKey: ['pools'],
    queryFn: () => mrl().GET('/api/v1/pools', { query: { limit: '200' } }),
  });
  const pool = choice || pools.data?.items[0]?.id || '';
  const queue = useQuery({
    queryKey: ['queue', pool],
    enabled: pool !== '',
    queryFn: () =>
      mrl().get(`/api/v1/queue?pool=${encodeURIComponent(pool)}&limit=500`, queueSchema),
    refetchInterval: 5000,
  });
  return (
    <>
      <PageHeader title="Queue" description="Work waiting for a machine, first in line first." />
      {(pools.data?.items.length ?? 0) > 1 && (
        <div className="mb-4 flex flex-col gap-1">
          <label htmlFor={poolId} className="font-medium">
            Pool
          </label>
          <select
            id={poolId}
            className="w-64 rounded-md border border-border bg-bg px-3 py-2"
            value={pool}
            onChange={(e) => {
              setChoice(e.target.value);
            }}
          >
            {pools.data?.items.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
        </div>
      )}
      <AsyncView
        noun="the queue"
        status={pool === '' ? pools.status : queue.status}
        data={pool ? queue.data : pools.data && { pool_id: '', jobs: [], total: 0 }}
        error={describeError(queue.error ?? pools.error)}
        onRetry={() => void (pool ? queue.refetch() : pools.refetch())}
        isEmpty={(q) => q.jobs.length === 0}
        empty={{
          title: 'Nothing waiting',
          description: 'Work you start runs as soon as a machine is free.',
        }}
      >
        {(q) => (
          <ol aria-label="Waiting work" className="flex flex-col gap-2">
            {q.jobs.map((j) => (
              <li
                key={j.job_id}
                className="flex flex-wrap items-start gap-3 rounded-md border border-border p-3"
              >
                <span className="font-semibold">#{j.position}</span>
                <span className="flex flex-col">
                  <code className="text-sm">{j.run_id ?? j.job_id}</code>
                  <span className="text-sm text-fg-muted">
                    {j.queued_at ? `waiting ${formatAge(new Date(j.queued_at))}` : 'Waiting'}
                    {j.priority !== 0 ? ` · priority ${j.priority.toString()}` : ''}
                  </span>
                </span>
                <Reason entry={j} />
              </li>
            ))}
          </ol>
        )}
      </AsyncView>
    </>
  );
}
