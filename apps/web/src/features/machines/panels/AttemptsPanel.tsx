import { Link } from '@tanstack/react-router';
import { describeError } from '@mrl/api-client';
import { useQuery } from '@tanstack/react-query';
import { AsyncView, StateChip, formatDateTime, type StateOf } from '@mrl/ui';
import { mrl } from '../../../app/session';
import type { MachinePanelProps } from '../machine-panels.registry';

/** The work running on the machine now. */
export default function AttemptsPanel({ machineId }: MachinePanelProps) {
  const attempts = useQuery({
    queryKey: ['machines', machineId, 'attempts'],
    queryFn: () => mrl().GET('/api/v1/machines/{node}/attempts', { path: { node: machineId } }),
    refetchInterval: 5000,
  });
  return (
    <AsyncView
      noun="running work"
      status={attempts.status}
      data={attempts.data}
      error={describeError(attempts.error)}
      onRetry={() => void attempts.refetch()}
      isEmpty={(d) => d.items.length === 0 && d.hidden === 0}
      empty={{
        title: 'Nothing running',
        description: 'Work you start on this machine shows here.',
      }}
    >
      {(d) => (
        <div className="flex flex-col gap-2">
          <ul aria-label="Running work" className="flex flex-col gap-1">
            {d.items.map((a) => (
              <li key={a.attempt_id} className="flex flex-wrap items-center gap-2">
                <StateChip machine="job" state={a.state as StateOf<'job'>} />
                <span>{a.kind}</span>
                <span className="text-fg-muted">({a.role})</span>
                {a.run_id && (
                  <Link
                    to="/runs/$runId"
                    params={{ runId: a.run_id }}
                    search={{}}
                    className="text-sm underline"
                  >
                    <code>{a.run_id}</code>
                  </Link>
                )}
                {a.started_at && (
                  <span className="text-sm text-fg-muted">
                    since {formatDateTime(new Date(a.started_at))}
                  </span>
                )}
              </li>
            ))}
          </ul>
          {d.hidden > 0 && (
            <p className="text-sm text-fg-muted">And {d.hidden} you can&apos;t see.</p>
          )}
        </div>
      )}
    </AsyncView>
  );
}
