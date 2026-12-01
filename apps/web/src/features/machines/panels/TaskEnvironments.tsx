import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Button } from '@mrl/ui';
import { useState } from 'react';
import { mrl, type Schemas } from '../../../app/session';
import { gbRange, RequestError } from '../shared';

const phaseText: Record<Schemas['EnvironmentPhase'], string> = {
  queued: 'Waiting for the machine…',
  checking: 'Checking the runtime…',
  installing: 'Downloading and installing…',
  verifying: 'Verifying the download…',
  ready: 'Ready.',
  failed: 'The machine could not finish.',
};

function pending(request: Schemas['EnvironmentRequest']) {
  return request.update.phase !== 'ready' && request.update.phase !== 'failed';
}

export default function TaskEnvironments({
  machineId,
  advanced,
  tasks,
}: {
  machineId: string;
  advanced: boolean;
  tasks: Schemas['MachineDoctorTask'][];
}) {
  const client = useQueryClient();
  const [selected, setSelected] = useState('');
  const path = { node: machineId };
  const queryKey = ['machines', machineId, 'task-environments'];
  const result = useQuery({
    queryKey,
    queryFn: () => mrl().GET('/api/v1/machines/{node}/doctor/environment', { path }),
    refetchInterval: (query) => (query.state.data?.some(pending) ? 1500 : false),
  });
  const action = useMutation({
    mutationFn: (body: Schemas['EnvironmentAction']) =>
      mrl().POST('/api/v1/machines/{node}/doctor/environment', { path, body }),
    onSuccess: () => client.invalidateQueries({ queryKey }),
  });

  const catalog = result.data?.find((request) => request.operation === 'list');
  const profiles = catalog?.update.profiles ?? [];
  const task = profiles.find((profile) => profile.task === selected) ?? profiles[0];
  const plan = tasks.find((item) => item.task === task?.task);
  const prepare = result.data?.find(
    (request) => request.operation === 'prepare' && request.task === task?.task,
  );
  const disabled = action.isPending || (result.data?.some(pending) ?? false);

  return (
    <section className="flex flex-col items-start gap-2" aria-label="Task environments">
      <h3 className="font-semibold">Task environments</h3>
      <Button
        disabled={disabled}
        onClick={() => {
          action.mutate({ operation: 'list' });
        }}
      >
        {catalog ? 'Refresh task environments' : 'Load task environments'}
      </Button>
      {result.isError && <RequestError error={result.error} />}
      {action.isError && <RequestError error={action.error} />}
      {catalog?.update.phase === 'ready' && profiles.length === 0 && (
        <p>Ask the machine operator to add a task environment in the agent settings.</p>
      )}
      {task && (
        <>
          <label className="flex flex-col gap-1">
            Task
            <select
              className="rounded border bg-bg px-2 py-1"
              value={task.task}
              disabled={disabled}
              onChange={(event) => {
                setSelected(event.target.value);
              }}
            >
              {profiles.map((profile) => (
                <option key={profile.task} value={profile.task}>
                  {tasks.find((item) => item.task === profile.task)?.name ?? profile.task}
                </option>
              ))}
            </select>
          </label>
          {plan?.download_first_gb_low != null && (
            <p>
              First download estimate{' '}
              {gbRange(plan.download_first_gb_low, plan.download_first_gb_high)}
            </p>
          )}
          <Button
            disabled={disabled}
            onClick={() => {
              action.mutate({ operation: 'prepare', task: task.task });
            }}
          >
            {prepare?.update.phase === 'failed' ? 'Resume download' : 'Prepare this task'}
          </Button>
          {advanced &&
            (task.can_check_python ? (
              <Button
                disabled={disabled}
                onClick={() => {
                  action.mutate({ operation: 'check', task: task.task });
                }}
              >
                Check my Python
              </Button>
            ) : (
              <p>
                To check your own Python, set its path and adapter package in the agent settings.
              </p>
            ))}
        </>
      )}
      <div role="status" aria-live="polite">
        {result.data?.map(({ operation, task, update }) => {
          if (operation === 'list' && update.phase === 'ready') return null;
          if (operation === 'check' && !advanced && !pending({ operation, task, update })) {
            return null;
          }
          const label = operation === 'check' ? 'Python check' : 'Environment';
          return (
            <p key={operation}>
              {task ? `${task} · ${label} · ` : ''}
              {update.detail ?? phaseText[update.phase]}
            </p>
          );
        })}
      </div>
    </section>
  );
}
