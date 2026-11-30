import { describeError } from '@mrl/api-client';
import { useMutation } from '@tanstack/react-query';
import { useState } from 'react';
import { Button, ConfirmDialog, Icon } from '@mrl/ui';
import { mrl } from '../../../app/session';
import type { MachinePanelProps } from '../machine-panels.registry';
import { RequestError, useMachines } from '../shared';

/** On a Windows machine with WSL2: turn on mirrored networking and open the Link Doctor's ports. */
export default function WslPanel({ machineId }: MachinePanelProps) {
  const machine = useMachines().data?.items.find((m) => m.id === machineId);
  const [confirm, setConfirm] = useState(false);
  const [restart, setRestart] = useState(false);
  const call = (body: { confirm: boolean; restart: boolean }) =>
    mrl().POST('/api/v1/machines/{node}/wsl-networking', {
      path: { node: machineId },
      body,
    });
  const plan = useMutation({ mutationFn: () => call({ confirm: false, restart: false }) });
  const apply = useMutation({ mutationFn: () => call({ confirm: true, restart }) });
  if (machine?.platform !== 'PLATFORM_WSL2') {
    return <p>This machine doesn&apos;t run WSL2, so there is nothing to change here.</p>;
  }
  const result = apply.data;
  return (
    <div className="flex flex-col gap-3">
      <p>
        Training across machines needs WSL2 to share Windows&apos; network address (mirrored
        networking) and the ports the machines use.
      </p>
      <div>
        <Button
          onClick={() => {
            plan.mutate();
          }}
          disabled={plan.isPending}
        >
          See what changes
        </Button>
      </div>
      {plan.isError && <RequestError error={describeError(plan.error)} />}
      {plan.data && (
        <section aria-label="Changes" className="flex flex-col gap-2">
          <ol className="ml-5 list-decimal">
            {plan.data.changes.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ol>
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={restart}
              onChange={(e) => {
                setRestart(e.target.checked);
              }}
            />
            Restart WSL2 now (running work there stops)
          </label>
          <div>
            <Button
              variant="primary"
              onClick={() => {
                setConfirm(true);
              }}
            >
              Make these changes
            </Button>
          </div>
        </section>
      )}
      <ConfirmDialog
        open={confirm}
        title="Change this machine's network settings?"
        description="The app signs in to the machine over SSH and changes its WSL2 and firewall settings. A backup of .wslconfig is kept."
        actionLabel="Make the changes"
        onCancel={() => {
          setConfirm(false);
        }}
        onConfirm={() => {
          setConfirm(false);
          apply.mutate();
        }}
      />
      {apply.isError && <RequestError error={describeError(apply.error)} />}
      {result && (
        <ul aria-label="What changed" className="flex flex-col gap-1">
          {result.steps.map((s) => (
            <li key={s.name} className="flex items-start gap-2">
              <Icon name={s.ok ? 'check' : 'x'} />
              <span>{s.detail}</span>
            </li>
          ))}
          {result.restart_needed && (
            <li>
              Restart WSL2 (run <code>wsl --shutdown</code>) for this to work.
            </li>
          )}
        </ul>
      )}
    </div>
  );
}
