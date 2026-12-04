import { useQuery } from '@tanstack/react-query';
import { describeError } from '@mrl/api-client';
import { AsyncView } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { usePrefs } from '../../app/prefs';
import { AlertList } from '../alerts/AlertList';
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
  return (
    <section aria-labelledby="safety-heading" className="flex flex-col gap-4">
      <h2 id="safety-heading" className="text-lg font-semibold">
        Safety timeline
      </h2>
      <AlertList runId={runId} />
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
