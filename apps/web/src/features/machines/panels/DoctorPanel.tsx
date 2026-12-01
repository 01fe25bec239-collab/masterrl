import { describeError } from '@mrl/api-client';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { AsyncView, Button, formatDateTime } from '@mrl/ui';
import { usePrefs } from '../../../app/prefs';
import { mrl, type Schemas } from '../../../app/session';
import type { MachinePanelProps } from '../machine-panels.registry';
import { gbRange, platformWords, RequestError } from '../shared';
import TaskEnvironments from './TaskEnvironments';

type Report = Schemas['MachineDoctorReport'];

function Tasks({
  title,
  tasks,
  can,
}: {
  title: string;
  tasks: Schemas['MachineDoctorTask'][];
  can: boolean;
}) {
  return (
    <section aria-label={title}>
      <h3 className="font-semibold">{title}</h3>
      {tasks.length === 0 ? (
        <p className="text-fg-muted">Nothing here.</p>
      ) : (
        <ul className="ml-5 list-disc">
          {tasks.map((t) => (
            <li key={t.task}>
              {t.name}
              {t.note ? ` (${t.note})` : ''}
              {!can && t.blocked_by ? `: ${t.blocked_by}` : ''}
              {can && t.download_first_gb_low !== null && t.download_first_gb_low !== undefined
                ? ` · first time downloads ${gbRange(t.download_first_gb_low, t.download_first_gb_high)}`
                : ''}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function ReportView({ report, mode }: { report: Report; mode: 'beginner' | 'advanced' }) {
  return (
    <div className="flex flex-col gap-3">
      <p>
        {platformWords[report.platform] ?? report.platform}
        {report.fits ? ` · fits ${report.fits}` : ''}
      </p>
      <Tasks title="Can" tasks={report.can} can />
      <Tasks title="Can't" tasks={report.cannot} can={false} />
      <section aria-label="To install">
        <h3 className="font-semibold">To install</h3>
        {report.to_install.length === 0 ? (
          <p className="text-fg-muted">Nothing to install.</p>
        ) : (
          <ul className="ml-5 list-disc">
            {report.to_install.map((i) => (
              <li key={i.id}>
                {i.name} ({gbRange(i.download_gb_low, i.download_gb_high)}
                {i.system ? ', installed on the system' : ', installed by the app'}): {i.summary}
              </li>
            ))}
          </ul>
        )}
      </section>
      {mode === 'advanced' && (
        <section aria-label="Checks">
          <h3 className="font-semibold">Checks</h3>
          <ul className="ml-5 list-disc">
            {report.checks.map((c) => (
              <li key={c.check}>
                <span className="font-medium">{c.outcome}</span> {c.summary}
                {c.code ? ` (${c.code})` : ''}
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

/** The machine's Environment Doctor report: what it can do, can't do, and what to install. */
export default function DoctorPanel({ machineId }: MachinePanelProps) {
  const queryClient = useQueryClient();
  const { mode } = usePrefs();
  const key = ['machines', machineId, 'doctor'];
  const doctor = useQuery({
    queryKey: key,
    queryFn: () => mrl().GET('/api/v1/machines/{node}/doctor', { path: { node: machineId } }),
  });
  const run = useMutation({
    mutationFn: () =>
      mrl().POST('/api/v1/machines/{node}/doctor/run', { path: { node: machineId } }),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: key }),
  });
  return (
    <AsyncView
      noun="the Doctor report"
      status={doctor.status}
      data={doctor.data}
      error={describeError(doctor.error)}
      onRetry={() => void doctor.refetch()}
      empty={{ title: 'No report', description: 'Run the Doctor to see what this machine can do.' }}
    >
      {(state) => (
        <div className="flex flex-col gap-3">
          {state.latest ? (
            <>
              <p className="text-sm text-fg-muted">
                Checked {formatDateTime(new Date(state.latest.taken_at))}
              </p>
              <ReportView report={state.latest.report} mode={mode} />
            </>
          ) : (
            <p>No report yet.</p>
          )}
          {state.can_run ? (
            <div>
              <Button
                disabled={run.isPending}
                onClick={() => {
                  run.mutate();
                }}
              >
                {run.isPending ? 'Checking the machine…' : 'Run the Doctor again'}
              </Button>
            </div>
          ) : (
            state.how && <p>{state.how}</p>
          )}
          {run.isError && <RequestError error={run.error} />}
          {state.can_run && (
            <TaskEnvironments
              key={machineId}
              machineId={machineId}
              advanced={mode === 'advanced'}
              tasks={state.latest?.report.can ?? []}
            />
          )}
        </div>
      )}
    </AsyncView>
  );
}
