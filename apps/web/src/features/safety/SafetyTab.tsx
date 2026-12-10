import { useInfiniteQuery, useQuery } from '@tanstack/react-query';
import { describeError } from '@mrl/api-client';
import { AsyncView, Button } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { usePrefs } from '../../app/prefs';
import { AlertActionText, AlertList } from '../alerts/AlertList';
import type { RunTabProps } from '../runs/run-tabs.registry';

const labels: Record<Schemas['SafetyMonitorStatus'], string> = {
  unavailable: 'Waiting for readings',
  watching: 'Watching',
  warning: 'Warning',
  critical: 'Needs attention',
};

/** The run's safety alerts in time order, and its detector status in Advanced mode. */
export default function SafetyTab({ runId }: RunTabProps) {
  const { mode } = usePrefs();
  const monitors = useQuery({
    queryKey: ['safety-monitors', runId],
    queryFn: () => mrl().GET('/api/v1/runs/{run}/safety', { path: { run: runId } }),
    enabled: mode === 'advanced',
    refetchInterval: 5000,
  });
  const history = useInfiniteQuery({
    queryKey: ['safety-events', runId],
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam }) =>
      mrl().GET('/api/v1/runs/{run}/safety-events', {
        path: { run: runId },
        query: { cursor: pageParam },
      }),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
    refetchInterval: 5000,
  });
  return (
    <section aria-labelledby="safety-heading" className="flex flex-col gap-4">
      <h2 id="safety-heading" className="text-lg font-semibold">
        Safety timeline
      </h2>
      <AsyncView
        empty={{
          title: 'No safety events',
          description: 'Guard and training actions appear here.',
        }}
        noun="safety events"
        status={history.status}
        data={history.data?.pages.some((page) => page.items.length > 0) ? history.data : undefined}
        error={describeError(history.error)}
        onRetry={() => void history.refetch()}
      >
        {(data) => (
          <>
            <ol className="flex flex-col gap-3">
              {data.pages
                .flatMap((page) => page.items)
                .map((event) => (
                  <li className="rounded-md border border-border p-4" key={event.id}>
                    <h3 className="font-semibold">{event.title}</h3>
                    <AlertActionText details={event.details} title={event.title} />
                    <time className="text-sm text-muted" dateTime={event.at}>
                      {new Date(event.at).toLocaleString()}
                    </time>
                  </li>
                ))}
            </ol>
            {history.hasNextPage && (
              <Button
                variant="secondary"
                disabled={history.isFetchingNextPage}
                onClick={() => void history.fetchNextPage()}
              >
                Load older safety events
              </Button>
            )}
          </>
        )}
      </AsyncView>
      <section aria-labelledby="safety-alerts" className="flex flex-col gap-3">
        <h3 id="safety-alerts" className="font-semibold">
          Alerts
        </h3>
        <AlertList runId={runId} />
      </section>
      {mode === 'advanced' && (
        <>
          <h3 className="font-semibold">Training checks</h3>
          <AsyncView
            empty={{
              title: 'No training checks yet',
              description: 'Checks report once this run starts sending readings.',
            }}
            noun="training checks"
            status={monitors.status}
            data={monitors.data}
            error={describeError(monitors.error)}
            onRetry={() => void monitors.refetch()}
          >
            {(items) => (
              <dl className="divide-y divide-border">
                {items.map((item) => (
                  <div key={item.id} className="flex flex-wrap justify-between gap-2 py-2">
                    <dt>{item.title}</dt>
                    <dd>{labels[item.status]}</dd>
                  </div>
                ))}
              </dl>
            )}
          </AsyncView>
        </>
      )}
    </section>
  );
}
