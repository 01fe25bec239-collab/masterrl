import { AsyncView, LoadingState, PageHeader } from '@mrl/ui';
import { useQuery } from '@tanstack/react-query';
import { createRoute, Link } from '@tanstack/react-router';
import { lazy, Suspense } from 'react';
import { usePrefs } from '../app/prefs';
import { mrl } from '../app/session/session';
import { runTabs } from '../features/runs/run-tabs.registry';
import { rootRoute } from './__root';

const panels = new Map(runTabs.map((tab) => [tab.id, lazy(tab.load)]));

export const runRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/runs/$runId',
  validateSearch: (search: Record<string, unknown>): { tab?: string } =>
    typeof search.tab === 'string' ? { tab: search.tab } : {},
  component: RunPage,
});

function RunPage() {
  const { runId } = runRoute.useParams();
  const { tab } = runRoute.useSearch();
  const { mode } = usePrefs();
  const run = useQuery({
    queryKey: ['run', runId],
    queryFn: () => mrl().GET('/api/v1/runs/{run}', { path: { run: runId } }),
  });
  const tabs = runTabs
    .filter((entry) => entry.level !== 'advanced' || mode === 'advanced')
    .sort((a, b) => a.order - b.order);
  const selected = tabs.find((entry) => entry.id === tab);
  const Panel = selected && panels.get(selected.id);
  return (
    <AsyncView
      noun="run"
      status={run.status}
      data={run.data}
      error={run.error ? { detail: run.error.message } : undefined}
      empty={{ title: 'Run unavailable', description: 'Choose an existing run.' }}
      onRetry={() => void run.refetch()}
    >
      {(data) => (
        <>
          <PageHeader title={data.name} description={data.state} />
          {tabs.length > 0 && (
            <nav aria-label="Run sections" className="mb-4 flex gap-4">
              <Link
                to="/runs/$runId"
                params={{ runId }}
                search={{}}
                aria-current={selected ? undefined : 'page'}
                className="underline"
              >
                Overview
              </Link>
              {tabs.map((entry) => (
                <Link
                  key={entry.id}
                  to="/runs/$runId"
                  params={{ runId }}
                  search={{ tab: entry.id }}
                  aria-current={selected?.id === entry.id ? 'page' : undefined}
                  className="underline"
                >
                  {entry.label}
                </Link>
              ))}
            </nav>
          )}
          {Panel ? (
            <Suspense fallback={<LoadingState label={`Loading ${selected?.label}`} />}>
              <Panel runId={runId} />
            </Suspense>
          ) : (
            <dl>
              <dt>Method</dt>
              <dd>{data.algorithm_id}</dd>
              <dt>Run ID</dt>
              <dd>{data.id}</dd>
            </dl>
          )}
        </>
      )}
    </AsyncView>
  );
}
