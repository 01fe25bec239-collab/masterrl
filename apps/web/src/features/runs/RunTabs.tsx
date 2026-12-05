import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { z } from 'zod';
import { Button, LiveMetricsStore, TimeSeriesChart } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { CheckpointList } from '../checkpoints/CheckpointList';
import { Failure, linkClass, recordHref, usePages } from '../models/registry-ui';
import { runKey, statusWords, useProgress, useRun, useRunFeed } from './live';
import type { RunTabProps } from './run-tabs.registry';

function View({ title, error, children }: { title: string; error?: unknown; children: ReactNode }) {
  return (
    <div className="grid gap-3">
      <h2 className="text-lg font-semibold">{title}</h2>
      <Failure error={error} />
      {children}
    </div>
  );
}

export function Overview({ runId }: RunTabProps) {
  const run = useRun(runId);
  const progress = useProgress(runId);
  const why = run.data?.state_reason as {
    message?: string;
    problems?: { message: string; hint?: string }[];
  } | null;
  return (
    <View title="Overview" error={run.error ?? progress.error}>
      {why?.message && <p>{why.message}</p>}
      {why?.problems?.map((issue, i) => (
        <p key={i}>
          {issue.message} {issue.hint}
        </p>
      ))}
      {run.data && (
        <dl>
          <dt>Training method</dt>
          <dd>{run.data.algorithm_id}</dd>
          <dt>Started</dt>
          <dd>{new Date(run.data.created_at).toLocaleString()}</dd>
          <dt>Model version</dt>
          <dd>
            <a
              className={linkClass}
              href={recordHref('model-versions', run.data.base_model_version_id)}
            >
              View model
            </a>
          </dd>
          {run.data.parent_run_id && (
            <>
              <dt>Started from</dt>
              <dd>
                <a
                  className={linkClass}
                  href={recordHref('runs', run.data.parent_run_id) + '/dashboard'}
                >
                  View parent run
                </a>
              </dd>
            </>
          )}
        </dl>
      )}
    </View>
  );
}

const seriesLabel = (name: string) => (name === 'train/loss' ? 'Training loss' : name);

const metricEvent = z.object({
  runs: z.array(
    z.object({
      run_id: z.string(),
      series: z.array(
        z.object({
          series_id: z.number(),
          points: z.array(z.tuple([z.number(), z.number(), z.number()])),
        }),
      ),
    }),
  ),
});

export function Metrics({ runId }: RunTabProps) {
  const path = { run: runId };
  const [chosen, choose] = useState('');
  const catalog = useQuery({
    queryKey: [...runKey(runId), 'metrics', 'catalog'],
    queryFn: () => mrl().GET('/api/v1/runs/{run}/metrics', { path }),
  });
  const series = catalog.data?.series.filter((s) => !s.name.startsWith('resource/')) ?? [];
  const option =
    series.find((s) => String(s.series_id) === chosen) ??
    series.find((s) => s.name === 'train/loss') ??
    series[0];
  const selection = String(option?.series_id ?? '');
  const points = useQuery({
    queryKey: [...runKey(runId), 'metrics', selection],
    enabled: !!selection,
    queryFn: () =>
      mrl().GET('/api/v1/runs/{run}/metrics/query', { path, query: { series: selection } }),
  });
  const freshness = useRunFeed(runId, 'metrics', catalog.data !== undefined, undefined, (event) => {
    const payload = metricEvent.safeParse(event.json);
    const current = payload.success
      ? payload.data.runs.find((run) => run.run_id === runId)
      : undefined;
    return current?.series.reduce(
      (latest, series) => series.points.reduce((max, [, , at]) => Math.max(max, at), latest),
      0,
    );
  });
  const metric = points.data?.series[0];
  const bucket = metric?.points.at(-1);
  const tail = useQuery({
    queryKey: [...runKey(runId), 'metrics', selection, 'tail', bucket?.x],
    enabled: !!bucket && bucket.n > 1,
    queryFn: () =>
      mrl().GET('/api/v1/runs/{run}/metrics/query', {
        path,
        query: { series: selection, from_step: String(bucket?.x), max_points: '10000' },
      }),
  });
  const last = tail.data?.series[0]?.points.at(-1) ?? bucket;
  const store = useMemo(() => {
    const next = new LiveMetricsStore();
    if (metric)
      next.appendPoints(
        selection,
        metric.points.map((p) => [p.x, p.value]),
      );
    return next;
  }, [metric, selection]);
  return (
    <View title="Metrics" error={catalog.error ?? points.error ?? tail.error}>
      <p>{freshness}</p>
      {series.length ? (
        <>
          <label>
            Metric{' '}
            <select
              value={selection}
              onChange={(e) => {
                choose(e.target.value);
              }}
            >
              {series.map((item) => (
                <option key={item.series_id} value={item.series_id}>
                  {seriesLabel(item.name)} · {item.split}
                </option>
              ))}
            </select>
          </label>
          {last && (
            <p>
              <span data-testid="metric-latest">
                {last.n === 1 ? 'Latest value' : 'Latest interval average'}:{' '}
                {last.value.toPrecision(4)} at step {last.x}
              </span>
            </p>
          )}
          {option && metric && (
            <TimeSeriesChart
              title={seriesLabel(option.name)}
              store={store}
              series={[{ id: selection, label: seriesLabel(option.name) }]}
              xLabel="Step"
            />
          )}
        </>
      ) : (
        <p>Measurements appear here after training starts.</p>
      )}
    </View>
  );
}

export function Samples({ runId }: RunTabProps) {
  const samples = usePages([...runKey(runId), 'samples'], (cursor) =>
    mrl().GET('/api/v1/runs/{run}/samples', { path: { run: runId }, query: { cursor } }),
  );
  const rows = samples.data?.pages.flatMap((page) => page.items) ?? [];
  return (
    <View title="Samples" error={samples.error}>
      {rows.length === 0 && <p>No training samples recorded yet.</p>}
      {rows.map((sample, index) => (
        <details key={index} className="rounded border border-border p-3">
          <summary>
            Sample {index + 1} · Step {sample.step}
          </summary>
          <h3 className="font-medium">Prompt</h3>
          <p className="whitespace-pre-wrap break-words">{sample.prompt}</p>
          <h3 className="font-medium">Answer</h3>
          <p className="whitespace-pre-wrap break-words">{sample.completion}</p>
        </details>
      ))}
      <div className="flex gap-2">
        <Button variant="secondary" onClick={() => void samples.refetch()}>
          Refresh samples
        </Button>
        {samples.hasNextPage && (
          <Button onClick={() => void samples.fetchNextPage()}>More samples</Button>
        )}
      </div>
    </View>
  );
}

export function Logs({ runId }: RunTabProps) {
  const [filter, setFilter] = useState('');
  const logs = usePages([...runKey(runId), 'logs', filter], (cursor) =>
    mrl().GET('/api/v1/runs/{run}/logs', {
      path: { run: runId },
      query: { cursor, q: filter || undefined },
    }),
  );
  const { data, fetchNextPage, hasNextPage, isFetching, isSuccess } = logs;
  const rows = data?.pages.flatMap((page) => page.items) ?? [];
  const following = useRef<string | null>(null);
  useEffect(() => {
    if (!isSuccess || isFetching) return;
    // Once the reader reaches the tail, keep fetching until caught up after a burst or reconnect.
    if (!hasNextPage) following.current = filter;
    else if (following.current === filter) void fetchNextPage();
  }, [data, fetchNextPage, filter, hasNextPage, isFetching, isSuccess]);
  const freshness = useRunFeed(runId, 'logs', data !== undefined, rows.at(-1)?.received_at);
  const download = useMutation({
    mutationFn: async () => {
      const response = await mrl().stream(
        `/api/v1/runs/${encodeURIComponent(runId)}/logs:download`,
        { signal: AbortSignal.timeout(120_000) },
      );
      const href = URL.createObjectURL(await response.blob());
      const link = document.createElement('a');
      link.href = href;
      link.download = runId + '.log';
      link.click();
      setTimeout(() => {
        URL.revokeObjectURL(href);
      }, 1000);
    },
  });
  return (
    <View title="Logs" error={logs.error ?? download.error}>
      <div className="flex flex-wrap items-center gap-3">
        <p>{freshness}</p>
        <Button
          disabled={download.isPending}
          variant="secondary"
          onClick={() => {
            download.mutate();
          }}
        >
          Download full log
        </Button>
      </div>
      <form
        className="flex gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          const value = new FormData(e.currentTarget).get('search');
          const next = typeof value === 'string' ? value.trim() : '';
          if (next !== filter) following.current = null;
          setFilter(next);
        }}
      >
        <label>
          Find in logs <input name="search" type="search" />
        </label>
        <Button type="submit" variant="secondary">
          Search
        </Button>
      </form>
      {rows.length ? (
        <pre
          aria-label="Run log"
          role="region"
          // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- keyboard users need to scroll this region.
          tabIndex={0}
          className="max-h-96 overflow-auto rounded border border-border p-3 whitespace-pre-wrap break-words"
        >
          {rows.map((line) => (
            <span key={line.id}>
              [{line.stream}] {line.text}
              {line.text.endsWith('\n') ? '' : '\n'}
            </span>
          ))}
        </pre>
      ) : (
        <p>No log entries found.</p>
      )}
      {logs.hasNextPage && (
        <div>
          <p>More entries are available before the live end of the log.</p>
          <Button disabled={logs.isFetching} onClick={() => void logs.fetchNextPage()}>
            More log entries
          </Button>
        </div>
      )}
    </View>
  );
}

export function Checkpoints({ runId }: RunTabProps) {
  return (
    <View title="Checkpoints">
      <CheckpointList runId={runId} />
    </View>
  );
}

export function Timeline({ runId }: RunTabProps) {
  const timeline = usePages([...runKey(runId), 'timeline'], (cursor) =>
    mrl().GET('/api/v1/runs/{run}/timeline', { path: { run: runId }, query: { cursor } }),
  );
  return (
    <View title="Timeline" error={timeline.error}>
      <ol className="grid gap-2">
        {timeline.data?.pages
          .flatMap((page) => page.items)
          .map((event) => {
            const payload = event.payload as { to?: string; reason?: string };
            return (
              <li key={event.aggregate_id + ':' + String(event.aggregate_seq)}>
                <time dateTime={event.at}>{new Date(event.at).toLocaleString()}</time>
                {' · '}
                {payload.to ? statusWords(payload.to) : event.type.replaceAll(/[._]/g, ' ')}
                {typeof payload.reason === 'string' && <p>{payload.reason}</p>}
              </li>
            );
          })}
      </ol>
      {timeline.hasNextPage && (
        <div>
          <Button onClick={() => void timeline.fetchNextPage()}>More events</Button>
        </div>
      )}
    </View>
  );
}

export function Config({ runId }: RunTabProps) {
  const config = useQuery({
    queryKey: [...runKey(runId), 'config'],
    queryFn: () => mrl().GET('/api/v1/runs/{run}/config', { path: { run: runId } }),
  });
  return (
    <View title="Settings used for training" error={config.error}>
      {config.data && (
        <pre
          aria-label="Resolved training settings"
          role="region"
          // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- keyboard users need to scroll this region.
          tabIndex={0}
          className="max-h-96 overflow-auto rounded border border-border p-3"
        >
          {JSON.stringify(config.data.resolved, null, 2)}
        </pre>
      )}
    </View>
  );
}

const memory = (amount?: number | null) =>
  amount == null ? 'Unknown' : amount.toFixed(2) + ' GiB';

export function Resources({ runId }: RunTabProps) {
  const resources = useQuery({
    queryKey: [...runKey(runId), 'resources'],
    queryFn: () => mrl().GET('/api/v1/runs/{run}/resources', { path: { run: runId } }),
    refetchInterval: 8000,
  });
  const phases = resources.data?.phases ?? [];
  const actual = resources.data?.actual ?? [];
  return (
    <View title="Estimated and measured memory" error={resources.error}>
      {phases.length > 0 && (
        <table>
          <thead>
            <tr>
              <th scope="col">Phase</th>
              <th scope="col">Estimate</th>
              <th scope="col">Peak use</th>
            </tr>
          </thead>
          <tbody>
            {phases.map((phase) => (
              <tr key={phase.phase}>
                <th scope="row">{phase.phase}</th>
                <td>{memory(phase.estimate_gib?.expected)}</td>
                <td>{memory(phase.actual_peak_gib)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {resources.data && !phases.length && (
        <p>Estimated memory: {memory(resources.data.estimate?.per_gpu_memory_gib?.expected)}</p>
      )}
      <ul>
        {actual.map((row: Schemas['ResourceActual'], index) => (
          <li key={index}>
            {row.phase} · {row.device || 'This machine'} · {row.signal.replaceAll('_', ' ')} ·{' '}
            {memory(row.peak_gib)}
          </li>
        ))}
      </ul>
    </View>
  );
}
