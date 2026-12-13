import { Link, useNavigate } from '@tanstack/react-router';
import { useInfiniteQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { describeError } from '@mrl/api-client';
import { AsyncView, Button, PlainError, useGuidance } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { usePrefs } from '../../app/prefs';

type Alert = Schemas['AlertView'];

const actions: Record<string, string> = {
  checkpoint: 'The machine requested an extra checkpoint.',
  pause: 'Training was asked to pause.',
  stop_without_checkpoint: 'Training was asked to stop and keep its last saved checkpoint.',
  hold: 'Training was asked to stop for a safety review.',
  review_resume: 'Review the run before restarting it.',
};

function AlertItem({ alert, showRun }: { alert: Alert; showRun: boolean }) {
  const query = useQueryClient();
  const navigate = useNavigate();
  const { mode } = usePrefs();
  const explanation = useGuidance(alert.code);
  const change = useMutation({
    mutationFn: (action: 'ack' | 'resolve') => {
      const path = action === 'ack' ? '/api/v1/alerts/{alr}:ack' : '/api/v1/alerts/{alr}:resolve';
      return mrl().POST(path, { path: { alr: alert.id } });
    },
    onSuccess: () => query.invalidateQueries({ queryKey: ['guardian-alerts'] }),
  });
  const Heading = showRun ? 'h2' : 'h3';
  const timestamp = new Date(alert.last_fired_at);
  const details: Record<string, unknown> = alert.details;
  const action = details.action;
  const checkpointId =
    typeof details.resume_checkpoint_id === 'string' ? details.resume_checkpoint_id : null;
  const resume = useMutation({
    mutationFn: ({ checkpoint, run }: { checkpoint: string; run: string }) =>
      mrl().POST('/api/v1/runs/{run}:resume', {
        path: { run },
        headers: { 'Idempotency-Key': `resume-${alert.id}-${checkpoint}` },
        body: { checkpoint_id: checkpoint },
      }),
    onSuccess: async (result) => {
      await navigate({ to: '/runs/$runId', params: { runId: result.id }, search: {} });
    },
  });
  const summary =
    typeof action === 'string' && Object.hasOwn(actions, action) ? actions[action] : null;
  const state = alert.state === 'RESOLVED' ? 'Resolved' : alert.state === 'ACKED' ? 'Seen' : 'Open';
  return (
    <li className="flex flex-col gap-2 rounded-md border border-border p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <Heading className="font-semibold">
          {explanation.known ? explanation.title : alert.title}
        </Heading>
        <span className="text-sm text-muted">{state}</span>
      </div>
      {summary && <p>{summary}</p>}
      {explanation.known && <p>{explanation.why}</p>}
      {explanation.known && explanation.what_to_do.steps.length > 0 && (
        <ul className="list-disc space-y-1 pl-5">
          {explanation.what_to_do.steps.map((step) => (
            <li key={step}>{step}</li>
          ))}
        </ul>
      )}
      <div className="flex flex-wrap items-center gap-3">
        <time dateTime={alert.last_fired_at} className="text-sm text-muted">
          {timestamp.toLocaleString()}
        </time>
        {showRun && alert.scope_kind === 'run' && alert.scope_id && (
          <Link
            className="text-accent underline"
            to="/runs/$runId"
            params={{ runId: alert.scope_id }}
            search={{ tab: 'safety' }}
          >
            Open run
          </Link>
        )}
        {alert.scope_kind === 'node' && alert.scope_id && (
          <Link
            className="text-accent underline"
            to="/machines/$machineId"
            params={{ machineId: alert.scope_id }}
          >
            Open machine
          </Link>
        )}
        {checkpointId &&
          alert.scope_kind === 'run' &&
          alert.scope_id &&
          alert.state !== 'RESOLVED' && (
            <Button
              variant="secondary"
              disabled={resume.isPending}
              onClick={() => {
                if (alert.scope_id)
                  resume.mutate({ checkpoint: checkpointId, run: alert.scope_id });
              }}
            >
              Resume from saved checkpoint
            </Button>
          )}
        {alert.state === 'OPEN' && (
          <Button
            variant="secondary"
            disabled={change.isPending}
            onClick={() => {
              change.mutate('ack');
            }}
          >
            Mark as seen
          </Button>
        )}
        {alert.state !== 'RESOLVED' && (
          <Button
            variant="secondary"
            disabled={change.isPending}
            onClick={() => {
              change.mutate('resolve');
            }}
          >
            Resolve
          </Button>
        )}
      </div>
      {resume.isError && <PlainError headingLevel={3} {...describeError(resume.error)} />}
      {change.isError && <PlainError headingLevel={3} {...describeError(change.error)} />}
      {mode === 'advanced' && (
        <details>
          <summary>Details</summary>
          <p>
            {alert.code}. Reported {alert.fire_count} time{alert.fire_count === 1 ? '' : 's'}.
          </p>
        </details>
      )}
    </li>
  );
}

/** The alert centre and run timeline use the same alerts and actions. */
export function AlertList({ runId }: { runId?: string }) {
  const alerts = useInfiniteQuery({
    queryKey: ['guardian-alerts', runId],
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam }) =>
      mrl().GET('/api/v1/alerts', { query: { run: runId, cursor: pageParam } }),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
    refetchInterval: 5000,
  });
  return (
    <AsyncView
      empty={{ title: 'No alerts', description: 'Machine and training warnings will appear here.' }}
      noun="alerts"
      status={alerts.status}
      data={alerts.data}
      error={describeError(alerts.error)}
      onRetry={() => void alerts.refetch()}
    >
      {(data) => {
        const items = data.pages.flatMap((page) => page.items);
        return (
          <>
            {items.length === 0 ? (
              <p>No alerts have been reported.</p>
            ) : (
              <ul className="flex flex-col gap-3">
                {items.map((alert) => (
                  <AlertItem key={alert.id} alert={alert} showRun={!runId} />
                ))}
              </ul>
            )}
            {alerts.hasNextPage && (
              <Button
                variant="secondary"
                disabled={alerts.isFetchingNextPage}
                onClick={() => void alerts.fetchNextPage()}
              >
                Load older alerts
              </Button>
            )}
          </>
        );
      }}
    </AsyncView>
  );
}
