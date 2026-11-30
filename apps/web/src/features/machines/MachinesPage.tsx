import { describeError } from '@mrl/api-client';
import { Link } from '@tanstack/react-router';
import { useState } from 'react';
import { AsyncView, Button, PageHeader, StateChip, type StateOf } from '@mrl/ui';
import { AddMachine } from './AddMachine';
import { LinkDoctor } from './LinkDoctor';
import { gb, platformWords, transportLabel, useMachines, type Machine } from './shared';

function MachineRow({ m }: { m: Machine }) {
  return (
    <li className="flex flex-wrap items-center gap-3 rounded-md border border-border p-3">
      <Link to={`/machines/${m.id}`} className="font-medium text-accent underline">
        {m.hostname}
      </Link>
      <StateChip machine="node" state={m.status as StateOf<'node'>} />
      <span>{m.platform ? (platformWords[m.platform] ?? m.platform) : 'System not known yet'}</span>
      <span>
        {m.gpu_count > 0 ? m.gpu_models.join(', ') : 'No GPU'}
        {m.memory_bytes ? ` · ${gb(m.memory_bytes)}` : ''}
      </span>
      <span className="text-sm text-fg-muted">
        {m.this_computer ? 'This computer' : transportLabel(m.transport)}
        {m.running_attempts > 0 ? ` · ${m.running_attempts.toString()} running` : ''}
      </span>
    </li>
  );
}

/** Your machines: add one, see each, and check two can train together. */
export default function MachinesPage() {
  const machines = useMachines();
  const [adding, setAdding] = useState(false);
  return (
    <>
      <PageHeader
        title="Machines"
        description="The computers that run your training: this one and any you add."
        actions={
          <Button
            variant="primary"
            aria-expanded={adding}
            onClick={() => {
              setAdding(!adding);
            }}
          >
            {adding ? 'Close' : 'Add a machine'}
          </Button>
        }
      />
      {adding && (
        <section aria-labelledby="add-h" className="mb-6 rounded-md border border-border p-4">
          <h2 id="add-h" className="mb-2 text-lg font-semibold">
            Add a machine
          </h2>
          <AddMachine
            thisComputerAdded={machines.data?.items.some((m) => m.this_computer) ?? false}
          />
        </section>
      )}
      <section aria-labelledby="list-h" className="mb-6">
        <h2 id="list-h" className="mb-2 text-lg font-semibold">
          Your machines
        </h2>
        <AsyncView
          noun="machines"
          status={machines.status}
          data={machines.data}
          error={describeError(machines.error)}
          onRetry={() => void machines.refetch()}
          isEmpty={(d) => d.items.length === 0}
          empty={{ title: 'No machines yet', description: 'Add a machine to train on it.' }}
        >
          {(d) => (
            <ul aria-label="Machines" className="flex flex-col gap-2">
              {d.items.map((m) => (
                <MachineRow key={m.id} m={m} />
              ))}
            </ul>
          )}
        </AsyncView>
      </section>
      {(machines.data?.items.length ?? 0) > 1 && (
        <section aria-labelledby="link-h">
          <h2 id="link-h" className="mb-2 text-lg font-semibold">
            Link Doctor
          </h2>
          <p className="mb-2">Check that two machines can train together, and how fast.</p>
          <LinkDoctor machines={machines.data?.items ?? []} />
        </section>
      )}
    </>
  );
}
