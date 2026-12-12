import { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { Button, LiveMetricsStore, PageHeader, TimeSeriesChart } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { Failure, linkClass, Project, recordHref } from '../models/registry-ui';
import { useRuns } from '../runs/RunsPage';

function Overlay({
  metric,
  runs,
}: {
  metric: Schemas['RunCompareSeries'];
  runs: Schemas['RunCompareRun'][];
}) {
  const store = new LiveMetricsStore();
  const series = runs
    .filter((r) => metric.runs[r.run_id])
    .map((r) => {
      store.appendPoints(
        r.run_id,
        (metric.runs[r.run_id] ?? []).map((p) => [p.x, p.value]),
      );
      return { id: r.run_id, label: r.name, overlay: true };
    });
  return (
    <TimeSeriesChart
      title={metric.name + ' · ' + metric.split}
      store={store}
      series={series}
      xLabel="Step"
    />
  );
}

function Compare({ project }: { project: string }) {
  const runs = useRuns(project);
  const [selected, select] = useState<string[]>([]);
  const result = useMutation({
    mutationFn: (run_ids: string[]) => mrl().POST('/api/v1/runs:compare', { body: { run_ids } }),
  });
  const data = result.data;
  return (
    <>
      <PageHeader
        title="Compare runs"
        description="See how training measurements and settings differ."
      />
      <Failure error={runs.error ?? result.error} />
      <fieldset className="grid gap-2">
        <legend>Choose two to ten runs</legend>
        {runs.data?.pages
          .flatMap((p) => p.items)
          .map((run) => (
            <label key={run.id}>
              <input
                type="checkbox"
                checked={selected.includes(run.id)}
                disabled={!selected.includes(run.id) && selected.length >= 10}
                onChange={(e) => {
                  select(
                    e.target.checked
                      ? [...selected, run.id]
                      : selected.filter((id) => id !== run.id),
                  );
                }}
              />{' '}
              {run.name}
            </label>
          ))}
      </fieldset>
      <div className="flex gap-2">
        {runs.hasNextPage && (
          <Button variant="secondary" onClick={() => void runs.fetchNextPage()}>
            More runs
          </Button>
        )}
        <Button
          disabled={selected.length < 2 || result.isPending}
          onClick={() => {
            result.mutate(selected);
          }}
        >
          Compare selected runs
        </Button>
      </div>
      {data && (
        <>
          <h2 className="font-semibold">Compared runs</h2>
          <ul>
            {data.runs.map((run) => (
              <li key={run.run_id}>
                <a className={linkClass} href={recordHref('runs', run.run_id) + '/dashboard'}>
                  {run.name}
                </a>
              </li>
            ))}
          </ul>
          {data.metrics.map((metric) => (
            <Overlay key={metric.name + metric.split} metric={metric} runs={data.runs} />
          ))}
          {!data.metrics.length && <p>These runs do not have measurements in common yet.</p>}
          <h2 className="font-semibold">Settings that differ</h2>
          {data.config_diff.length ? (
            <table>
              <thead>
                <tr>
                  <th scope="col">Setting</th>
                  {data.runs.map((run) => (
                    <th key={run.run_id} scope="col">
                      {run.name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.config_diff.map((diff) => (
                  <tr key={diff.path}>
                    <th scope="row">{diff.path}</th>
                    {data.runs.map((run) => (
                      <td key={run.run_id}>{JSON.stringify(diff.values[run.run_id])}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p>These runs used the same settings.</p>
          )}
        </>
      )}
    </>
  );
}

export default function ComparePage() {
  return <Project>{(project) => <Compare key={project} project={project} />}</Project>;
}
