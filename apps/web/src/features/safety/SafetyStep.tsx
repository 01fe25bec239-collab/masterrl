import { Link } from '@tanstack/react-router';
import { useQuery } from '@tanstack/react-query';
import { describeError } from '@mrl/api-client';
import { AsyncView } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import type { WizardStepProps } from '../training/wizard-steps.registry';

const labels: Record<Schemas['SafetyAction'], string> = {
  default: 'Use recommended actions',
  alert: 'Tell me about training problems',
  pause: 'Pause when a check warns',
};

/** Selects a run's safety action before it is submitted. */
export default function SafetyStep({ draft, level, onChange }: WizardStepProps) {
  const schema = useQuery({
    queryKey: ['safety-schema'],
    queryFn: () => mrl().GET('/api/v1/safety/monitor-schema'),
  });
  const config =
    draft.config && typeof draft.config === 'object' && !Array.isArray(draft.config)
      ? draft.config
      : {};
  const settings =
    config.safety && typeof config.safety === 'object' && !Array.isArray(config.safety)
      ? config.safety
      : {};
  const action = typeof settings.action === 'string' ? settings.action : 'default';
  return (
    <AsyncView
      empty={{
        title: 'No safety options',
        description: 'You can continue with the recommended settings.',
      }}
      noun="training safety options"
      status={schema.status}
      data={schema.data}
      error={describeError(schema.error)}
      onRetry={() => void schema.refetch()}
    >
      {(data) => (
        <div className="flex flex-col gap-3">
          <label className="flex flex-col gap-1">
            When a training check finds a problem
            <select
              className="max-w-md rounded border border-border bg-surface p-2"
              value={action}
              onChange={(event) => {
                onChange({
                  ...draft,
                  config: { ...config, safety: { action: event.currentTarget.value } },
                });
              }}
            >
              {data.actions.map((option) => (
                <option key={option} value={option}>
                  {labels[option]}
                </option>
              ))}
            </select>
          </label>
          <p>
            Change memory and battery limits in the machine’s Guardian panel.{' '}
            <Link to="/machines" className="text-accent underline">
              Open Machines
            </Link>
          </p>
          {level === 'advanced' && (
            <details>
              <summary>Training checks</summary>
              <ul className="list-disc pl-5">
                {data.detectors.map((detector) => (
                  <li key={detector.id}>{detector.title}</li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}
    </AsyncView>
  );
}
