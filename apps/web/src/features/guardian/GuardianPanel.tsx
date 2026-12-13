import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { describeError } from '@mrl/api-client';
import { AsyncView, Button, PlainError } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { usePrefs } from '../../app/prefs';
import type { MachinePanelProps } from '../machines/machine-panels.registry';

type Settings = Schemas['GuardianSettings'];

function GuardianForm({ machineId, data }: MachinePanelProps & { data: Settings }) {
  const { mode } = usePrefs();
  const queries = useQueryClient();
  const save = useMutation({
    mutationFn: (body: Settings) =>
      mrl().PUT('/api/v1/machines/{node}/guardian', { path: { node: machineId }, body }),
    onSuccess: (settings) => queries.setQueryData(['guardian-settings', machineId], settings),
  });
  return (
    <form
      className="flex max-w-md flex-col items-start gap-3"
      onSubmit={(event) => {
        event.preventDefault();
        const fields = new FormData(event.currentTarget);
        save.mutate({
          auto_resume: fields.has('auto-resume'),
          memory_headroom:
            mode === 'advanced' ? Number(fields.get('headroom')) / 100 : data.memory_headroom,
          battery_pause_percent:
            mode === 'advanced' ? Number(fields.get('battery')) : data.battery_pause_percent,
        });
      }}
    >
      <label className="flex items-center gap-2">
        <input type="checkbox" name="auto-resume" defaultChecked={data.auto_resume} />
        Resume automatically after the machine restarts
      </label>
      {mode === 'advanced' && (
        <>
          <label className="flex flex-col gap-1">
            Memory to keep free (%)
            <input
              className="rounded border border-border bg-surface p-2"
              type="number"
              name="headroom"
              min={4}
              max={35}
              step="any"
              required
              defaultValue={Math.round(data.memory_headroom * 1000) / 10}
            />
          </label>
          <label className="flex flex-col gap-1">
            Pause on battery at (%)
            <input
              className="rounded border border-border bg-surface p-2"
              type="number"
              name="battery"
              min={15}
              max={90}
              required
              defaultValue={data.battery_pause_percent}
            />
          </label>
        </>
      )}
      <Button type="submit" disabled={save.isPending}>
        Save settings
      </Button>
      {save.isSuccess && <p role="status">Settings saved.</p>}
      {save.isError && <PlainError {...describeError(save.error)} />}
    </form>
  );
}

/** Machine-level resource and recovery preferences. */
export default function GuardianPanel({ machineId }: MachinePanelProps) {
  const settings = useQuery({
    queryKey: ['guardian-settings', machineId],
    queryFn: () => mrl().GET('/api/v1/machines/{node}/guardian', { path: { node: machineId } }),
  });
  return (
    <AsyncView
      empty={{
        title: 'No Guardian settings',
        description: 'Check whether this machine is still registered.',
      }}
      noun="Guardian settings"
      status={settings.status}
      data={settings.data}
      error={describeError(settings.error)}
      onRetry={() => void settings.refetch()}
    >
      {(data) => <GuardianForm key={machineId} machineId={machineId} data={data} />}
    </AsyncView>
  );
}
