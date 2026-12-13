import { useEffect, useState } from 'react';
import { useMutation, useInfiniteQuery, useQuery, useQueryClient } from '@tanstack/react-query';
import { Button, Histogram, type JsonObject } from '@mrl/ui';
import { mrl, type MrlApiClient, type Schemas } from '../../app/session';
import { Failure, panel } from '../models/registry-ui';
import { submitReward } from './submission';
import { control } from '../providers/shared';
import { object, text } from '../training/draft';
import { ArtifactField } from './ArtifactField';
import { widgetFor } from './components.registry';
import { reweight, type Draft, type CatalogItem } from './model';
import { readRows, distribution } from './preview';

type Report = Schemas['RewardReport'];
type Request =
  | { mode: 'test' | 'regression' }
  | { mode: 'preview'; samples: Schemas['RewardPreviewRequest'] }
  | { mode: 'compare'; samples: Schemas['RewardPreviewRequest']; other: string };
function check(
  rwdv: string,
  request: Request,
  headers: Record<string, string>,
  client: MrlApiClient,
) {
  const path = { rwdv };
  switch (request.mode) {
    case 'test':
      return client.POST('/api/v1/reward-versions/{rwdv}:test', { path, headers });
    case 'regression':
      return client.POST('/api/v1/reward-versions/{rwdv}:regression', { path, headers });
    case 'preview':
      return client.POST('/api/v1/reward-versions/{rwdv}:preview', {
        path,
        body: request.samples,
        headers,
      });
    case 'compare':
      return client.POST('/api/v1/rewards:compare', {
        body: { a: rwdv, b: request.other, samples: request.samples },
        headers,
      });
  }
}

interface ScoresProps {
  saved: Draft;
  draft: Draft;
  catalog: CatalogItem[];
}
function Preview({ art, saved, draft, catalog }: ScoresProps & { art: string }) {
  const rows = useQuery({
    queryKey: ['reward answers', art],
    queryFn: ({ signal }) => readRows(art, signal),
    gcTime: 0,
    retry: false,
  });
  if (rows.isError)
    return (
      <>
        <p role="alert">
          Could not download sample scores. The report is still available below. Check your storage
          connection and try again.
        </p>
        <Button onClick={() => void rows.refetch()}>Retry download</Button>
      </>
    );
  if (!rows.data) return <p role="status">Loading sample scores…</p>;
  const scores = reweight(saved, draft, rows.data);
  const shown = scores ?? rows.data;
  const totals = shown.flatMap((row) => (row.total === null ? [] : [row.total]));
  const live = scores !== null && scores !== rows.data;
  return (
    <div className="grid min-w-0 gap-3">
      {!scores && (
        <p>Showing the saved version. Save and preview again to include these changes.</p>
      )}
      <Histogram
        title={live ? 'Estimated distribution with edited weights' : 'Reward distribution'}
        bins={distribution(totals)}
        valueLabel="Total score"
      />
      <p role="status">
        {live ? 'Estimated mean' : 'Mean reward'} ·{' '}
        {totals.length
          ? totals.reduce((a, b) => a + b / totals.length, 0).toFixed(3)
          : 'No scored answers'}
      </p>
      <div className="overflow-auto">
        <table className="w-full text-left [&_td]:p-2 [&_th]:p-2">
          <caption>Scores by answer</caption>
          <thead>
            <tr>
              <th>Answer</th>
              {saved.policy.spec.components.map((c) => (
                <th key={c.id}>{c.id}</th>
              ))}
              <th>Total</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((row, index) => (
              <tr key={index} className="border-t border-border">
                <th scope="row" className="max-w-sm break-words font-normal">
                  {row.completion || 'Sample ' + String(row.i + 1)}
                </th>
                {saved.policy.spec.components.map((c) => (
                  <td key={c.id}>{row.components[c.id] ?? '—'}</td>
                ))}
                <td>
                  {row.total ?? 'Masked'} {row.resolution !== 'SCORED' && row.resolution}{' '}
                  {row.flags.join(', ')}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {saved.policy.spec.components.map((c) => (
        <p key={c.id}>
          <strong>{c.id}</strong> ·{' '}
          {widgetFor(c.use).explain(catalog.find((item) => item.ref === c.use))}
        </p>
      ))}
    </div>
  );
}

function score(value: unknown, fallback = '—') {
  return typeof value === 'number' ? String(value) : fallback;
}

function Summary({ report }: { report: Report }) {
  const results: JsonObject = report.results ?? {};
  const comparison = object(results.comparison);
  const summary = object(results.summary);
  return (
    <>
      {report.mode === 'test' && (
        <p>
          {Number(results.passed_cases)} of {Number(results.cases)} tests passed.
        </p>
      )}
      {report.mode === 'preview' && (
        <p>
          {Number(summary.samples)} samples · Saved mean {score(object(summary.total).mean)}{' '}
          {text(object(summary.learnability).message)}
        </p>
      )}
      {report.mode === 'compare' && (
        <p>
          Equal scores on{' '}
          {typeof comparison.agreement === 'number'
            ? (100 * comparison.agreement).toFixed(1) + '%'
            : '—'}{' '}
          of paired answers. Mean change {score(comparison.mean_delta)}.
        </p>
      )}
      {report.mode === 'regression' && Array.isArray(results.newly_failing) && (
        <p>New failures · {results.newly_failing.map(text).join(', ') || 'None'}</p>
      )}
      <details>
        <summary>Full report</summary>
        <pre className="overflow-auto whitespace-pre-wrap break-words">
          {JSON.stringify(results, null, 2)}
        </pre>
      </details>
    </>
  );
}

interface Props extends ScoresProps {
  version: Schemas['RewardVersion'];
  versions: Schemas['RewardVersionSummary'][];
  dirty: boolean;
}

export function Reports({ version, versions, dirty, ...scores }: Props) {
  const rwdv = version.id;
  const query = useQueryClient();
  const key = ['reward reports', rwdv];
  const reports = useInfiniteQuery({
    queryKey: key,
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam: cursor, signal }) =>
      mrl().GET('/api/v1/reward-versions/{rwdv}/reports', {
        path: { rwdv },
        query: { cursor },
        signal,
      }),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
    refetchInterval: (q) =>
      q.state.data?.pages.some((p) => p.items.some((r) => r.state === 'PENDING')) ? 1500 : 10000,
    staleTime: 0,
  });
  const list = reports.data?.pages.flatMap((p) => p.items) ?? [];
  const latest = list.find((r) => r.mode === 'preview' && r.version_id === rwdv);
  const settled = JSON.stringify(list.filter((r) => r.state !== 'PENDING').map((r) => r.job_id));
  useEffect(() => {
    void query.invalidateQueries({ queryKey: ['reward version', rwdv] });
  }, [query, rwdv, settled]);
  const run = useMutation({
    mutationFn: async (request: Request) => {
      const receipt = await submitReward('reward check:' + rwdv, request, (headers, client) =>
        check(rwdv, request, headers, client),
      );
      await receipt.acknowledge?.();
      return receipt.value;
    },
    onSettled: async () => {
      await Promise.all([
        query.invalidateQueries({ queryKey: key }),
        query.invalidateQueries({ queryKey: ['reward version', rwdv] }),
      ]);
    },
  });
  const [artifact, setArtifact] = useState('');
  const [count, setCount] = useState('5');
  const [seed, setSeed] = useState('0');
  const [other, compare] = useState('');
  const [generate, setGenerate] = useState(false);
  const [model, setModel] = useState('');
  const samples = {
    dataset_artifact_id: artifact.trim(),
    n: Number(count),
    seed: Number(seed),
    ...(generate
      ? { completions: 'generate', model_artifact_id: model.trim(), num_generations: 2 }
      : { completions: 'stored' }),
  };
  const pending = (mode: string) => list.some((r) => r.mode === mode && r.state === 'PENDING');
  const invalid =
    !artifact.trim() ||
    !Number.isInteger(samples.n) ||
    samples.n < 1 ||
    !Number.isSafeInteger(samples.seed) ||
    samples.seed < 0 ||
    (generate && !model.trim());
  const frozen = ['PUBLISHED', 'DEPRECATED'].includes(version.state);
  return (
    <section className={panel}>
      <h2 className="text-xl font-semibold">Checks and preview</h2>
      {dirty && (
        <p>
          Save your edits to run new checks. The reports below belong to version{' '}
          {version.version_no}.
        </p>
      )}
      <fieldset disabled={dirty || run.isPending} className="grid min-w-0 gap-3">
        {!frozen && (
          <div className="flex flex-wrap gap-3">
            <Button
              disabled={
                pending('test') || version.state === 'TESTING' || version.test_cases.length === 0
              }
              onClick={() => {
                run.mutate({ mode: 'test' });
              }}
            >
              Run tests
            </Button>
            {versions.some((v) => v.state === 'PUBLISHED') && (
              <Button
                variant="secondary"
                disabled={pending('regression')}
                onClick={() => {
                  run.mutate({ mode: 'regression' });
                }}
              >
                Check for regressions
              </Button>
            )}
          </div>
        )}
        {version.test_cases.map((c) => {
          const result: JsonObject = c.last_result ?? {};
          return c.last_result ? (
            <p key={c.position}>
              {c.name} · {result.passed ? 'Passed' : 'Failed'} · Score{' '}
              {score(result.total, 'masked')}{' '}
              {Array.isArray(result.failures) && result.failures.map(text).join(' ')}
            </p>
          ) : null;
        })}
        <ArtifactField project={version.project_id} value={artifact} onChange={setArtifact} />
        <p>
          Each row needs a prompt and reference. Include a completion or generate answers with a
          model.
        </p>
        <label>
          <input
            type="checkbox"
            checked={generate}
            onChange={(e) => {
              setGenerate(e.target.checked);
            }}
          />{' '}
          Generate two answers per prompt
        </label>
        {generate && (
          <label>
            Model artifact ID
            <input
              className={control}
              value={model}
              onChange={(e) => {
                setModel(e.target.value);
              }}
            />
          </label>
        )}
        <div className="flex flex-wrap items-end gap-3">
          <label>
            Sample count
            <input
              className={control}
              type="number"
              min={1}
              value={count}
              onChange={(e) => {
                setCount(e.target.value);
              }}
            />
          </label>
          <label>
            Random seed
            <input
              className={control}
              type="number"
              min={0}
              value={seed}
              onChange={(e) => {
                setSeed(e.target.value);
              }}
            />
          </label>
          <Button
            disabled={invalid || pending('preview')}
            onClick={() => {
              run.mutate({ mode: 'preview', samples });
            }}
          >
            Preview scores
          </Button>
        </div>
        {versions.length > 1 && (
          <div className="flex flex-wrap items-end gap-3">
            <label>
              Compare with
              <select
                className={control}
                value={other}
                onChange={(e) => {
                  compare(e.target.value);
                }}
              >
                <option value="">Choose a version</option>
                {versions
                  .filter((v) => v.id !== rwdv)
                  .map((v) => (
                    <option key={v.id} value={v.id}>
                      Version {v.version_no}
                    </option>
                  ))}
              </select>
            </label>
            <Button
              disabled={invalid || !other || pending('compare')}
              onClick={() => {
                run.mutate({ mode: 'compare', other, samples });
              }}
            >
              Compare scores
            </Button>
          </div>
        )}
      </fieldset>
      <Failure error={run.error ?? reports.error} />
      {list.some((r) => r.state === 'PENDING') && <p role="status">Checking in the sandbox…</p>}
      {latest?.state === 'READY' && latest.artifact_id && (
        <Preview art={latest.artifact_id} {...scores} />
      )}
      {list.map((report) => (
        <article key={report.job_id} className="grid min-w-0 gap-2 border-t border-border pt-3">
          <h3 className="font-medium">
            {report.mode} · {report.state} · {new Date(report.created_at).toLocaleString()}
          </h3>
          {report.other_version_id && (
            <p>
              Versions {report.version_id} and {report.other_version_id}
            </p>
          )}
          {report.reason && <p role="alert">{report.reason}</p>}
          {report.state === 'READY' && <Summary report={report} />}
        </article>
      ))}
      {reports.hasNextPage && (
        <Button variant="secondary" onClick={() => void reports.fetchNextPage()}>
          Older reports
        </Button>
      )}
    </section>
  );
}
