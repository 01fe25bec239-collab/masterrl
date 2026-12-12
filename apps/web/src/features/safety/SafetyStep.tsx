import { useQuery } from '@tanstack/react-query';
import { describeError } from '@mrl/api-client';
import { AsyncView, type JsonObject } from '@mrl/ui';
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
  const detectors =
    settings.detectors &&
    typeof settings.detectors === 'object' &&
    !Array.isArray(settings.detectors)
      ? settings.detectors
      : {};
  const rollback = settings.rollback;
  const automatic =
    !!rollback &&
    typeof rollback === 'object' &&
    !Array.isArray(rollback) &&
    rollback.policy === 'auto_resume' &&
    rollback.mitigation === 'halve_learning_rate';
  const update = (patch: JsonObject) => {
    onChange({ ...draft, config: { ...config, safety: { ...settings, ...patch } } });
  };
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
                update({ action: event.currentTarget.value });
              }}
            >
              {data.actions.map((option) => (
                <option key={option} value={option}>
                  {labels[option]}
                </option>
              ))}
            </select>
          </label>
          {(detectors['D-DV-01'] ?? action) === 'default' && (
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={automatic}
                onChange={(event) => {
                  update({
                    rollback: event.currentTarget.checked
                      ? { policy: 'auto_resume', mitigation: 'halve_learning_rate' }
                      : { policy: 'hold' },
                  });
                }}
              />
              If training diverges, start one recovery run at half the learning rate
            </label>
          )}
          <fieldset className="flex flex-col gap-2">
            <legend className="font-semibold">Resource limits for this run</legend>
            <p>
              Leave a field empty to use the machine setting. A run can ask for more protection.
            </p>
            <label className="flex flex-col gap-1">
              Memory to keep free (%)
              <input
                type="number"
                min={4}
                max={35}
                step="any"
                className="max-w-md rounded border border-border bg-surface p-2"
                value={
                  typeof settings.memory_headroom === 'number'
                    ? Math.round(settings.memory_headroom * 10000) / 100
                    : ''
                }
                onChange={(event) => {
                  update({
                    memory_headroom:
                      event.currentTarget.value === ''
                        ? null
                        : event.currentTarget.valueAsNumber / 100,
                  });
                }}
              />
            </label>
            <label className="flex flex-col gap-1">
              Pause on battery at (%)
              <input
                type="number"
                min={15}
                max={90}
                className="max-w-md rounded border border-border bg-surface p-2"
                value={
                  typeof settings.battery_pause_percent === 'number'
                    ? settings.battery_pause_percent
                    : ''
                }
                onChange={(event) => {
                  update({
                    battery_pause_percent:
                      event.currentTarget.value === '' ? null : event.currentTarget.valueAsNumber,
                  });
                }}
              />
            </label>
          </fieldset>
          {level === 'advanced' && (
            <details>
              <summary>Training checks</summary>
              <ul className="flex flex-col gap-3">
                {data.detectors.map((detector) => {
                  const selected = detectors[detector.id];
                  return (
                    <li key={detector.id}>
                      <label className="flex flex-col gap-1">
                        {detector.title}
                        <span className="text-sm text-muted">{detector.condition}</span>
                        <select
                          className="max-w-md rounded border border-border bg-surface p-2"
                          value={typeof selected === 'string' ? selected : ''}
                          onChange={(event) => {
                            update({
                              detectors: {
                                ...detectors,
                                [detector.id]: event.currentTarget.value || null,
                              },
                            });
                          }}
                        >
                          <option value="">Use the run action</option>
                          {data.actions.map((option) => (
                            <option key={option} value={option}>
                              {labels[option]}
                            </option>
                          ))}
                        </select>
                      </label>
                    </li>
                  );
                })}
              </ul>
            </details>
          )}
        </div>
      )}
    </AsyncView>
  );
}
