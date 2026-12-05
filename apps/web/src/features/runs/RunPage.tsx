import { useParams } from '@tanstack/react-router';
import { lazy, Suspense, useEffect, useState } from 'react';
import { LoadingState, PageHeader } from '@mrl/ui';
import { z } from 'zod';
import { usePrefs } from '../../app/prefs';
import { guidedTrySlots } from '../guided/guided-slots.registry';
import { Failure, linkClass, recordHref } from '../models/registry-ui';
import { ordered } from '../training/draft';
import { progressLine, useProgress, useRun, useRunFeed } from './live';
import { RunActions } from './RunActions';
import { runTabs } from './run-tabs.registry';

const stateEvent = z.object({ aggregate_id: z.string(), at: z.string() });

const tabs = ordered(runTabs).map((tab) => ({ ...tab, Page: lazy(tab.load) }));
const trySlots = guidedTrySlots.map((slot) => ({ id: slot.id, Page: lazy(slot.load) }));

const search = () => new URLSearchParams(window.location.hash.split('?')[1]);

function Run({ runId }: { runId: string }) {
  const [active, activate] = useState(() => search().get('tab') ?? 'overview');
  const [guided, setGuided] = useState(() => search().get('guided') === '1');
  useEffect(() => {
    const update = () => {
      activate(search().get('tab') ?? 'overview');
      setGuided(search().get('guided') === '1');
    };
    window.addEventListener('hashchange', update);
    return () => {
      window.removeEventListener('hashchange', update);
    };
  }, []);
  const run = useRun(runId);
  const progress = useProgress(runId);
  const freshness = useRunFeed(
    runId,
    'state',
    run.isSuccess,
    progress.data?.progress?.updated_at ?? run.data?.created_at,
    (event) => {
      const state = stateEvent.safeParse(event.json);
      return state.success && state.data.aggregate_id === run.data?.job_id
        ? Date.parse(state.data.at)
        : undefined;
    },
  );
  useRunFeed(runId, 'progress', run.isSuccess);
  const { mode } = usePrefs();
  const visible = tabs.filter((tab) => tab.level !== 'advanced' || mode === 'advanced');
  const tab = visible.find((tab) => tab.id === active) ?? visible[0];
  const href = (id: string) =>
    recordHref('runs', runId) + '/dashboard?tab=' + id + (guided ? '&guided=1' : '');
  return (
    <>
      <PageHeader
        title={run.data?.name ?? 'Training run'}
        actions={
          <a className={linkClass} href="#/runs">
            All runs
          </a>
        }
      />
      <Failure error={run.error} />
      {run.isPending && <LoadingState label="Loading the training run" />}
      {run.data && (
        <>
          <p role="status" className="text-lg font-semibold">
            {progressLine(run.data, progress.data?.progress)}
          </p>
          <p className="text-sm">{freshness}</p>
          <RunActions run={run.data} />
          {guided && run.data.state === 'COMPLETED' && (
            <section className="grid gap-2 rounded border border-border p-4">
              <h2 className="font-semibold">Try your model</h2>
              {trySlots.length ? (
                trySlots.map(({ id, Page }) => (
                  <Suspense key={id}>
                    <Page runId={runId} />
                  </Suspense>
                ))
              ) : (
                <>
                  <p>See the examples and evaluation results recorded for this run.</p>
                  <div className="flex flex-wrap gap-4">
                    <a className={linkClass} href={href('samples')}>
                      Open training samples
                    </a>
                    <a className={linkClass} href={href('evaluations')}>
                      Open evaluation results
                    </a>
                  </div>
                </>
              )}
            </section>
          )}
          <nav aria-label="Run views" className="flex flex-wrap gap-3">
            {visible.map((item) => (
              <a
                key={item.id}
                href={href(item.id)}
                aria-current={item.id === tab?.id ? 'page' : undefined}
                className={linkClass}
              >
                {item.label}
              </a>
            ))}
          </nav>
          {tab && (
            <section aria-label={tab.label + ' view'}>
              <Suspense fallback={<LoadingState label={'Loading ' + tab.label.toLowerCase()} />}>
                <tab.Page runId={runId} />
              </Suspense>
            </section>
          )}
        </>
      )}
    </>
  );
}

export default function RunPage() {
  const runId = useParams({ strict: false, select: (params) => params.runId ?? '' });
  return <Run key={runId} runId={runId} />;
}
