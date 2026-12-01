import { Link, useParams } from '@tanstack/react-router';
import { useId, useState } from 'react';
import { describeError } from '@mrl/api-client';
import { AsyncView, Button, KeyValueList, PageHeader, PlainError } from '@mrl/ui';
import { usePrefs } from '../../app/prefs';
import {
  formatInterval,
  useComparison,
  useEvaluation,
  useSamples,
  warningsOf,
  type Evaluation,
} from './api';
import { ResultsMatrix, StateBadge, WarningList } from './parts';

const verdictWords: Record<string, string> = {
  better: 'Better',
  worse: 'Worse',
  inconclusive: 'No clear difference',
};

function Comparison({ e }: { e: Evaluation }) {
  const cmp = useComparison(e.id, e.baseline_evaluation_id);
  if (!e.baseline_evaluation_id) return null;
  return (
    <section aria-labelledby="cmp-title" className="flex flex-col gap-2">
      <h2 id="cmp-title" className="text-lg font-semibold">
        Compared with its baseline
      </h2>
      <p className="text-sm text-fg-muted">
        Item by item against{' '}
        <Link to={`/evals/${e.baseline_evaluation_id}`} className="text-accent underline">
          the baseline evaluation
        </Link>
        . A change counts only when its 95% interval leaves out zero.
      </p>
      <AsyncView
        noun="the comparison"
        status={cmp.status}
        data={cmp.data}
        error={describeError(cmp.error)}
        onRetry={() => void cmp.refetch()}
        empty={{ title: '', description: '' }}
      >
        {(c) => (
          <>
            {c.caution && <p>Many metrics are compared at once, so one may differ by chance.</p>}
            <table className="w-full text-left">
              <caption className="sr-only">Change per task and metric</caption>
              <thead>
                <tr className="border-b border-border">
                  <th scope="col" className="py-2 pr-4">
                    Task · metric
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Change (candidate − baseline)
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Verdict
                  </th>
                </tr>
              </thead>
              <tbody>
                {c.rows.map((r) => (
                  <tr key={`${r.task}-${r.metric}`} className="border-b border-border align-top">
                    <th scope="row" className="py-2 pr-4 font-normal">
                      {r.task} · {r.metric}
                    </th>
                    <td className="py-2 pr-4">
                      {formatInterval(r.delta, r.delta_ci_lo, r.delta_ci_hi)}
                      <span className="block text-sm text-fg-muted">
                        {r.n_paired} items paired
                        {r.higher_is_better ? ', higher is better' : ', lower is better'}
                      </span>
                    </td>
                    <td className="py-2 pr-4">
                      <span className="font-medium">{verdictWords[r.verdict] ?? r.verdict}</span>
                      <span className="block text-sm text-fg-muted">{r.reason}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </AsyncView>
    </section>
  );
}

function Samples({ e }: { e: Evaluation }) {
  const tasks = [...new Set(e.results.map((r) => r.task))];
  const [task, setTask] = useState<string | undefined>(undefined);
  const [open, setOpen] = useState(false);
  const id = useId();
  const samples = useSamples(e.id, task, open);
  const error = samples.isError ? describeError(samples.error) : null;
  return (
    <section aria-labelledby="samples-title" className="flex flex-col gap-2">
      <h2 id="samples-title" className="text-lg font-semibold">
        Each item
      </h2>
      {!open ? (
        <div>
          <Button
            onClick={() => {
              setOpen(true);
            }}
          >
            Show each item&apos;s answer and scores
          </Button>
        </div>
      ) : (
        <>
          {tasks.length > 1 && (
            <div className="flex items-center gap-2">
              <label htmlFor={id}>Task</label>
              <select
                id={id}
                className="rounded-md border border-border bg-bg px-2 py-1"
                value={task ?? ''}
                onChange={(ev) => {
                  setTask(ev.target.value || undefined);
                }}
              >
                <option value="">All tasks</option>
                {tasks.map((t) => (
                  <option key={t} value={t}>
                    {t}
                  </option>
                ))}
              </select>
            </div>
          )}
          {error && error.code === 'MRL-PERM-320' ? (
            <p>This suite is sealed: only people who approve promotions see its items.</p>
          ) : (
            <AsyncView
              noun="items"
              status={samples.status}
              data={samples.data?.pages.flatMap((p) => p.items)}
              error={error}
              onRetry={() => void samples.refetch()}
              isEmpty={(items) => items.length === 0}
              empty={{ title: 'No items', description: 'This evaluation saved no items.' }}
            >
              {(items) => (
                <>
                  <ul aria-label="Items" className="flex flex-col divide-y divide-border">
                    {items.map((s) => (
                      <li key={`${s.task}-${s.sample_id}`} className="py-2">
                        <details>
                          <summary className="cursor-pointer">
                            {s.task} · item {s.sample_id}:{' '}
                            {Object.entries(s.scores as Record<string, number>)
                              .map(([k, v]) => `${k} ${v.toFixed(3)}`)
                              .join(', ') || 'not scored'}
                          </summary>
                          <dl className="mt-2 grid grid-cols-[8rem_1fr] gap-x-3 gap-y-1 text-sm">
                            <dt className="text-fg-muted">Prompt</dt>
                            <dd className="whitespace-pre-wrap">{s.input}</dd>
                            <dt className="text-fg-muted">Expected</dt>
                            <dd className="whitespace-pre-wrap">{s.reference ?? '—'}</dd>
                            <dt className="text-fg-muted">Answer</dt>
                            <dd className="whitespace-pre-wrap">{s.prediction}</dd>
                          </dl>
                        </details>
                      </li>
                    ))}
                  </ul>
                  {samples.hasNextPage && (
                    <div>
                      <Button
                        disabled={samples.isFetchingNextPage}
                        onClick={() => void samples.fetchNextPage()}
                      >
                        {samples.isFetchingNextPage ? 'Loading…' : 'Load more items'}
                      </Button>
                    </div>
                  )}
                </>
              )}
            </AsyncView>
          )}
        </>
      )}
    </section>
  );
}

function Details({ e }: { e: Evaluation }) {
  const { mode } = usePrefs();
  const reason = e.state_reason as { code?: string; message?: string } | null | undefined;
  return (
    <div className="flex flex-col gap-6">
      <div className="flex items-center gap-3">
        <StateBadge state={e.state} />
        {e.state === 'SCORING' && <span>The run is done; its answers are being scored.</span>}
      </div>
      {e.state === 'FAILED' && reason && (
        <PlainError headingLevel={2} code={reason.code} detail={reason.message} />
      )}
      <WarningList warnings={warningsOf(e)} />
      {e.results.length > 0 && (
        <section aria-labelledby="results-title">
          <h2 id="results-title" className="mb-2 text-lg font-semibold">
            Results
          </h2>
          <ResultsMatrix
            results={e.results}
            caption="Mean per task and metric, with its 95% interval in brackets."
          />
        </section>
      )}
      <Comparison e={e} />
      <Samples e={e} />
      {mode === 'advanced' && (
        <KeyValueList
          items={[
            { key: 'Evaluation', value: e.id },
            { key: 'Suite version', value: e.suite_version_id },
            { key: 'Run', value: e.run_id },
            { key: 'Job', value: `${e.job_id} (${e.job_state})` },
            { key: 'Subject', value: e.subject.checkpoint_id ?? e.subject.model_version_id },
          ]}
        />
      )}
      <p>
        <Link
          to={`/model-versions/${e.subject.model_version_id}#promotion`}
          className="text-accent underline"
        >
          Promotion of this model version
        </Link>
      </p>
    </div>
  );
}

/** One evaluation: results with intervals, warnings, the baseline comparison and each item. */
export default function EvaluationPage() {
  const evr = useParams({ strict: false, select: (p: Record<string, string>) => p.evaluationId });
  const e = useEvaluation(evr);
  return (
    <>
      <PageHeader
        title={e.data ? `${e.data.suite_name} v${String(e.data.suite_seq)}` : 'Evaluation'}
        description="One model version or checkpoint tested on one suite version."
      />
      <AsyncView
        noun="the evaluation"
        status={e.status}
        data={e.data}
        error={describeError(e.error)}
        onRetry={() => void e.refetch()}
        empty={{ title: '', description: '' }}
      >
        {(data) => <Details e={data} />}
      </AsyncView>
    </>
  );
}
