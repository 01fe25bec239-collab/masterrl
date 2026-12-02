import { useParams } from '@tanstack/react-router';
import { useState } from 'react';
import { describeError } from '@mrl/api-client';
import { AsyncView, Button, PageHeader, PlainError } from '@mrl/ui';
import { usePrefs } from '../../app/prefs';
import { useProjectId } from '../evals/api';
import { StateBadge } from '../evals/parts';
import { useBenchmark, type BenchmarkVersion } from './api';
import { VersionWizard } from './VersionWizard';

const stateNote: Record<string, string> = {
  IMPORTING: 'Reading the rows and checking them.',
  CHECKING: 'Scoring 5 items with their expected answers as a check.',
  READY: 'Ready: suites can use this version.',
  INVALID: "This version can't be used.",
};

function Version({ v }: { v: BenchmarkVersion }) {
  const { mode } = usePrefs();
  const reason = v.state_reason as { code?: string; message?: string } | null | undefined;
  const dry = (v.dry_run as { metrics?: { metric?: string; scored?: number }[] } | null)?.metrics;
  return (
    <li className="flex flex-col gap-2 py-3">
      <span className="flex flex-wrap items-center gap-2">
        <span className="font-medium">Version {v.seq}</span>
        <StateBadge state={v.state} />
        <code className="text-sm text-fg-muted">{v.id}</code>
      </span>
      <span className="text-sm">
        {stateNote[v.state] ?? ''}
        {v.row_count !== null && v.row_count !== undefined ? ` ${String(v.row_count)} items.` : ''}
        {v.has_script ? ' Scored with your script in the sandbox.' : ''}
      </span>
      {v.contamination.length > 0 && (
        <ul
          aria-label={`Overlap with training data, version ${String(v.seq)}`}
          className="flex flex-col gap-1"
        >
          {v.contamination.map((c) => (
            <li
              key={c.training_dataset_version_id}
              className="rounded-md border border-accent/40 bg-surface p-2 text-sm"
            >
              <span className="font-medium">Possible contamination:</span> {c.overlapping_rows}{' '}
              items ({(c.overlap_ratio * 100).toFixed(1)}%) also appear in training data{' '}
              <code>{c.training_dataset_version_id}</code>. Results of models trained on it may look
              better than they are.
            </li>
          ))}
        </ul>
      )}
      {v.state === 'INVALID' && reason && (
        <PlainError headingLevel={3} code={reason.code} detail={reason.message} />
      )}
      {dry && dry.length > 0 && (
        <span className="text-sm text-fg-muted">
          Check run:{' '}
          {dry.map((m) => `${m.metric ?? '?'} scored ${String(m.scored ?? 0)} of 5`).join(', ')}.
        </span>
      )}
      {mode === 'advanced' && (
        <details>
          <summary className="cursor-pointer text-sm">What it was built from</summary>
          <pre className="mt-1 overflow-auto rounded bg-surface p-2 text-xs">
            {JSON.stringify({ spec: v.spec, resolved: v.resolved }, null, 2)}
          </pre>
        </details>
      )}
    </li>
  );
}

/** One benchmark: its immutable versions, their checks and contamination, and a new version. */
export default function BenchmarkPage() {
  const bm = useParams({ strict: false, select: (p: Record<string, string>) => p.benchmarkId });
  const prj = useProjectId();
  const b = useBenchmark(bm);
  const [adding, setAdding] = useState(false);
  return (
    <>
      <PageHeader
        title={b.data?.name ?? 'Benchmark'}
        description={
          b.data?.description || 'A test set you brought, in versions that never change.'
        }
      />
      <AsyncView
        noun="the benchmark"
        status={b.status}
        data={b.data}
        error={describeError(b.error)}
        onRetry={() => void b.refetch()}
        empty={{ title: '', description: '' }}
      >
        {(data) => (
          <div className="flex flex-col gap-4">
            <p className="text-sm text-fg-muted">
              Used for {data.reuse_count} promotion decisions.
              {data.reuse_count >= 10 &&
                ' Reusing one test set for many decisions lets models fit it; consider a fresh version.'}
            </p>
            {adding && prj ? (
              <VersionWizard
                prj={prj}
                bm={data.id}
                onDone={() => {
                  setAdding(false);
                }}
              />
            ) : (
              <div>
                <Button
                  variant="primary"
                  onClick={() => {
                    setAdding(true);
                  }}
                >
                  New version
                </Button>
              </div>
            )}
            <section aria-labelledby="versions-title">
              <h2 id="versions-title" className="text-lg font-semibold">
                Versions
              </h2>
              {data.versions.length === 0 ? (
                <p>No versions yet.</p>
              ) : (
                <ul className="flex flex-col divide-y divide-border">
                  {data.versions.map((v) => (
                    <Version key={v.id} v={v} />
                  ))}
                </ul>
              )}
            </section>
          </div>
        )}
      </AsyncView>
    </>
  );
}
