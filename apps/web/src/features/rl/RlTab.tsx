import { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Button, Histogram, LiveMetricsStore, TimeSeriesChart } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { Failure, panel } from '../models/registry-ui';
import { distribution } from '../rewards/preview';
import { runKey, useRunFeed } from '../runs/live';
import type { RunTabProps } from '../runs/run-tabs.registry';
import { batchSummary, chartPoints, groupSamples, metricLabel, versionSummary } from './charts';

type Series = Schemas['MetricSeriesPoints'];
const key = (run: string) => [...runKey(run), 'metrics', 'rl'];
const interval = 15000;

async function metrics(run: string, signal: AbortSignal) {
  const path = { run };
  const catalog = await mrl().GET('/api/v1/runs/{run}/metrics', { path, signal });
  const chosen = catalog.series.filter((item) => metricLabel(item.name));
  const result: Series[] = [];
  for (let i = 0; i < chosen.length; i += 20) {
    const series = chosen
      .slice(i, i + 20)
      .map((s) => s.series_id)
      .join(',');
    const data = await mrl().GET('/api/v1/runs/{run}/metrics/query', {
      path,
      query: { series, axis: 'step' },
      signal,
    });
    if (data.run_id !== run) throw new Error('The measurements belong to another run.');
    result.push(...data.series);
  }
  return result;
}

function Chart({ metric }: { metric: Series }) {
  const id = String(metric.series_id);
  const label = metricLabel(metric.name) ?? metric.name;
  const axis = metric.name.startsWith('reward/') ? 'Batch' : 'Step';
  const { store, last } = useMemo(() => {
    const points = chartPoints(metric.points);
    const store = new LiveMetricsStore();
    store.appendPoints(id, points);
    return { store, last: points.at(-1) };
  }, [id, metric.points]);
  return (
    <div className="min-w-0">
      <TimeSeriesChart
        title={label}
        store={store}
        xLabel={axis}
        series={[{ id, label }]}
        height={180}
      />
      {last && (
        <p>
          {metric.split} · {axis} {last[0]} · {last[1].toPrecision(4)}
        </p>
      )}
    </div>
  );
}

// The API pages oldest first. Read the tail too, and re-read mutable policy states on reconnect.
async function history(
  run: string,
  kind: 'policy-versions' | 'rollout-batches',
  signal: AbortSignal,
) {
  let after: number | undefined;
  const rows = new Map<number, Schemas['RlHistoryRecord']>();
  for (;;) {
    const page: Schemas['RlHistoryPage'] = await mrl().GET(`/api/v1/runs/{run}/${kind}`, {
      path: { run },
      query: { after },
      signal,
    });
    for (const row of page.items) rows.set(row.id, row);
    if (page.next_after == null) return [...rows.values()].reverse();
    if (!Number.isSafeInteger(page.next_after) || page.next_after <= (after ?? 0))
      throw new Error('The run history cursor did not advance.');
    after = page.next_after;
  }
}

function History({
  runId: run,
  kind,
}: RunTabProps & { kind: 'policy-versions' | 'rollout-batches' }) {
  const records = useQuery({
    queryKey: [...key(run), kind],
    queryFn: ({ signal }) => history(run, kind, signal),
    refetchInterval: interval,
  });
  const [count, show] = useState(20);
  const policies = kind === 'policy-versions';
  return (
    <section className={panel}>
      <h2 className="text-xl font-semibold">{policies ? 'Policy timeline' : 'Rollout batches'}</h2>
      <Failure error={records.error} />
      {!records.isError && !records.data?.length && (
        <p>{policies ? 'Waiting for a policy version.' : 'Waiting for generated answers.'}</p>
      )}
      <ol className="grid gap-3">
        {records.data?.slice(0, count).map((row) => {
          const parsed = (policies ? versionSummary : batchSummary).safeParse(row.summary);
          if (!parsed.success) return <li key={row.id}>Could not read record {row.id}.</li>;
          const data = parsed.data;
          return (
            <li key={row.id} className="grid gap-1 border-l-2 border-accent pl-3">
              {'policy_version' in data ? (
                <>
                  <strong>
                    Policy {data.policy_version} ·{' '}
                    {data.state.replace('POLICY_VERSION_STATE_', '').toLowerCase()}
                  </strong>
                  <span>
                    Step {data.trainer_step} · {data.acked_workers} workers confirmed
                  </span>
                  {data.abort_reason && <span>{data.abort_reason}</span>}
                </>
              ) : (
                <>
                  <strong>
                    Batch {data.batch_no} · Step {data.trainer_step}
                  </strong>
                  <span>
                    Policies {data.policy_version_min}–{data.policy_version_max} · {data.n_prompts}{' '}
                    prompts · {data.n_samples} answers · {(100 * data.truncated_frac).toFixed(1)}%
                    cut short
                  </span>
                </>
              )}
              <small className="break-all">{row.attempt_id}</small>
            </li>
          );
        })}
      </ol>
      {(records.data?.length ?? 0) > count && (
        <Button
          onClick={() => {
            show(count + 20);
          }}
        >
          Show older records
        </Button>
      )}
    </section>
  );
}

interface SampleWindow {
  cursor?: string;
  rows: Schemas['SampleView'][];
}

// A cursor points into immutable batches. Re-read the last page so new answers appear
// even if the previous response ended without a next cursor.
async function samples(
  run: string,
  signal: AbortSignal,
  previous?: SampleWindow,
): Promise<SampleWindow> {
  let cursor = previous?.cursor;
  const seen = new Set<string>();
  const rows = previous?.cursor ? previous.rows.slice() : [];
  for (;;) {
    const page = await mrl().GET('/api/v1/runs/{run}/samples', {
      path: { run },
      query: { limit: '500', cursor },
      signal,
    });
    for (const item of page.items) rows.push(item);
    if (!page.next_cursor) {
      const unique = new Map(
        rows.map((row) => [JSON.stringify([row.attempt_id, row.batch_id, row.sample_id]), row]),
      );
      const recent = [...unique.values()].slice(-500);
      return { cursor, rows: recent };
    }
    if (seen.has(page.next_cursor)) throw new Error('The answer cursor did not advance.');
    seen.add(page.next_cursor);
    cursor = page.next_cursor;
    if (rows.length > 1000) rows.splice(0, rows.length - 500);
  }
}

function Samples({ runId: run }: RunTabProps) {
  const queryKey = [...key(run), 'samples'];
  const query = useQuery({
    queryKey,
    queryFn: ({ signal, client }) =>
      samples(run, signal, client.getQueryData<SampleWindow>(queryKey)),
    refetchInterval: interval,
    gcTime: 0,
  });
  const groups = groupSamples(query.isError ? [] : (query.data?.rows ?? []));
  const values = groups.flatMap((group) =>
    group.rows.flatMap((row) => (row.reward_total == null ? [] : [row.reward_total])),
  );
  const [count, show] = useState(10);
  return (
    <section className={panel}>
      <h2 className="text-xl font-semibold">Group samples</h2>
      <Failure error={query.error} />
      <Histogram title="Reward distribution" bins={distribution(values)} valueLabel="Score" />
      <p>Up to 500 recent answers. Masked answers are excluded from the distribution.</p>
      {groups
        .map(({ key, rows }) => ({ key, rows, first: rows[0] }))
        .slice(0, count)
        .map(
          ({ key, rows, first }) =>
            first && (
              <article key={key} className="grid gap-2 border-t border-border pt-3">
                <h3 className="font-semibold">
                  Group {first.group_id || '—'} · Step {first.step} · Policy {first.policy_version}
                </h3>
                <p className="whitespace-pre-wrap break-words">{first.prompt}</p>
                <ol className="grid gap-3">
                  {rows.map((row, i) => (
                    <li key={i} className="grid gap-1 border-l-2 border-accent pl-3">
                      <p className="whitespace-pre-wrap break-words">{row.completion}</p>
                      <strong>
                        {row.reward_total == null ? 'Masked' : 'Reward ' + String(row.reward_total)}
                        {row.truncated ? ' · Cut short' : ''}
                      </strong>
                      <span>
                        {Object.entries(row.reward_components)
                          .map(([name, value]) => name + ' ' + String(value))
                          .join(' · ')}
                      </span>
                    </li>
                  ))}
                </ol>
              </article>
            ),
        )}
      {groups.length > count && (
        <Button
          onClick={() => {
            show(count + 10);
          }}
        >
          Show more groups
        </Button>
      )}
    </section>
  );
}

/** Metrics SSE invalidates every snapshot under the same run and feed, including on resync. */
export default function RlTab({ runId }: RunTabProps) {
  const series = useQuery({
    queryKey: [...key(runId), 'series'],
    queryFn: ({ signal }) => metrics(runId, signal),
    refetchInterval: interval,
  });
  const freshness = useRunFeed(
    runId,
    'metrics',
    true,
    series.dataUpdatedAt ? new Date(series.dataUpdatedAt).toISOString() : undefined,
  );
  return (
    <div className="grid min-w-0 gap-4">
      <section className={panel}>
        <h2 className="text-xl font-semibold">Reinforcement learning</h2>
        <p>
          {freshness} · Rewards show how answers score. KL measures how far the model moves from its
          reference. Entropy measures variety. Clip fraction tracks how often updates are limited.
        </p>
        <Failure error={series.error} />
        {!series.data?.length && !series.isError && (
          <p>Waiting for reward and training measurements.</p>
        )}
        <div className="grid min-w-0 gap-4 lg:grid-cols-2">
          {series.data?.map((metric) => (
            <Chart key={metric.series_id} metric={metric} />
          ))}
        </div>
      </section>
      <Samples runId={runId} />
      <div className="grid gap-4 lg:grid-cols-2">
        <History runId={runId} kind="policy-versions" />
        <History runId={runId} kind="rollout-batches" />
      </div>
    </div>
  );
}
