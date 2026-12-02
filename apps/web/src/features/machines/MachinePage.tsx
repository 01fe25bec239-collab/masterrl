import { describeError } from '@mrl/api-client';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useNavigate, useParams } from '@tanstack/react-router';
import { Suspense, lazy, useMemo, useState } from 'react';
import {
  AsyncView,
  Button,
  ConfirmDialog,
  KeyValueList,
  LoadingState,
  PageHeader,
  StateChip,
  formatDateTime,
  type StateOf,
} from '@mrl/ui';
import { visibleFor } from '../../app/pages';
import { usePrefs } from '../../app/prefs';
import { mrl } from '../../app/session';
import { InstallProgress } from './AddMachine';
import { machinePanels } from './machine-panels.registry';
import {
  MACHINES_KEY,
  RequestError,
  gb,
  platformWords,
  transportLabel,
  useMachines,
} from './shared';

function Actions({ id, canUpdate, name }: { id: string; canUpdate: boolean; name: string }) {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const [confirm, setConfirm] = useState<'drain' | 'remove' | null>(null);
  const done = async () => {
    await queryClient.invalidateQueries({ queryKey: MACHINES_KEY, exact: true });
    await queryClient.invalidateQueries({ queryKey: ['nodes', id] });
  };
  const drain = useMutation({
    mutationFn: () => mrl().POST('/api/v1/nodes/{node}:drain', { path: { node: id } }),
    onSuccess: done,
  });
  const remove = useMutation({
    mutationFn: () => mrl().POST('/api/v1/nodes/{node}:decommission', { path: { node: id } }),
    onSuccess: async () => {
      await done();
      await navigate({ to: '/machines' });
    },
  });
  const update = useMutation({
    mutationFn: () => mrl().POST('/api/v1/machines/{node}/update-agent', { path: { node: id } }),
  });
  const transfer = useMutation({
    mutationFn: () => mrl().POST('/api/v1/machines/{node}/transfer-check', { path: { node: id } }),
  });
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap gap-2">
        <Button
          onClick={() => {
            setConfirm('drain');
          }}
        >
          Stop new work
        </Button>
        {canUpdate && (
          <Button
            disabled={update.isPending}
            onClick={() => {
              update.mutate();
            }}
          >
            Update the agent
          </Button>
        )}
        <Button
          disabled={transfer.isPending}
          onClick={() => {
            transfer.mutate();
          }}
        >
          {transfer.isPending ? 'Checking file transfers…' : 'Check file transfers'}
        </Button>
        <Button
          variant="danger"
          onClick={() => {
            setConfirm('remove');
          }}
        >
          Remove
        </Button>
      </div>
      <ConfirmDialog
        open={confirm === 'drain'}
        title={`Stop new work on ${name}?`}
        description="Running work finishes; nothing new starts there until you add it again."
        actionLabel="Stop new work"
        onCancel={() => {
          setConfirm(null);
        }}
        onConfirm={() => {
          setConfirm(null);
          drain.mutate();
        }}
      />
      <ConfirmDialog
        open={confirm === 'remove'}
        title={`Remove ${name}?`}
        description="The app stops using this machine. To use it again, add it again."
        actionLabel="Remove machine"
        danger
        onCancel={() => {
          setConfirm(null);
        }}
        onConfirm={() => {
          setConfirm(null);
          remove.mutate();
        }}
      />
      {update.data && <InstallProgress key={update.data.id} id={update.data.id} />}
      {transfer.isSuccess && <p role="status">Upload and download verified.</p>}
      {[drain, remove, update, transfer].map(
        (m, i) => m.isError && <RequestError key={i} error={describeError(m.error)} />,
      )}
    </div>
  );
}

/** One machine: hardware, live use, running work, and its panels (Doctor, Link Doctor…). */
export default function MachinePage() {
  const id = useParams({
    strict: false,
    select: (p) => (p as { machineId?: string }).machineId ?? '',
  });
  const { mode } = usePrefs();
  const summary = useMachines().data?.items.find((m) => m.id === id);
  const node = useQuery({
    queryKey: ['nodes', id],
    queryFn: () => mrl().GET('/api/v1/nodes/{node}', { path: { node: id } }),
  });
  const panels = useMemo(
    () =>
      visibleFor(machinePanels, mode)
        .toSorted((a, b) => a.order - b.order)
        .map((p) => ({ ...p, Panel: lazy(p.load) })),
    [mode],
  );
  return (
    <AsyncView
      noun="the machine"
      status={node.status}
      data={node.data}
      error={describeError(node.error)}
      onRetry={() => void node.refetch()}
      empty={{ title: 'No such machine', description: 'Go back to Machines and pick one.' }}
    >
      {(n) => (
        <>
          <PageHeader
            title={n.hostname}
            meta={<StateChip machine="node" state={n.status as StateOf<'node'>} />}
            actions={
              <Actions
                key={id}
                id={id}
                canUpdate={Boolean(summary?.ssh || summary?.this_computer)}
                name={n.hostname}
              />
            }
          />
          <section aria-labelledby="hw-h" className="mb-6">
            <h2 id="hw-h" className="mb-2 text-lg font-semibold">
              Hardware
            </h2>
            <KeyValueList
              items={[
                {
                  key: 'System',
                  value: summary?.platform
                    ? (platformWords[summary.platform] ?? summary.platform)
                    : '—',
                },
                { key: 'Memory', value: gb(summary?.memory_bytes) },
                {
                  key: 'GPUs',
                  value:
                    n.gpus.length === 0
                      ? 'None'
                      : n.gpus.map((g) => `${g.model} (${gb(g.vram_total_bytes)})`).join(', '),
                },
                {
                  key: 'Connected by',
                  value: summary?.this_computer
                    ? 'This computer'
                    : transportLabel(summary?.transport) || '—',
                },
                { key: 'Agent', value: n.agent_version ?? '—' },
                {
                  key: 'Last heard from',
                  value: n.last_heartbeat_at
                    ? formatDateTime(new Date(n.last_heartbeat_at))
                    : 'Never',
                },
                ...(n.status_reason ? [{ key: 'Why', value: n.status_reason }] : []),
              ]}
            />
          </section>
          {panels.map(({ id: panelId, title, Panel }) => (
            <section key={panelId} aria-labelledby={`${panelId}-h`} className="mb-6">
              <h2 id={`${panelId}-h`} className="mb-2 text-lg font-semibold">
                {title}
              </h2>
              <Suspense fallback={<LoadingState label={`Loading ${title}`} />}>
                <Panel key={id} machineId={id} />
              </Suspense>
            </section>
          ))}
        </>
      )}
    </AsyncView>
  );
}
