import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useParams, useNavigate, useRouterState } from '@tanstack/react-router';
import { Button, PageHeader } from '@mrl/ui';
import { describeError } from '@mrl/api-client';
import type { Schemas } from '../../app/session';
import { usePrefs } from '../../app/prefs';
import { SignInButtons, useMe } from '../account/sign-in';
import { control } from '../providers/shared';
import { Failure, formValue } from '../models/registry-ui';
import { TeamUsage } from '../usage/TeamUsage';
import { Sharing, Transport, box } from './Sharing';
import { activeAddress, switchWorkspace, soloClient } from './active';

declare module '@tanstack/react-router' {
  interface HistoryState {
    teamAddress?: string;
  }
}

function parseInvite(link: string) {
  const token = link.trim().replace(/^masterrl:\/\/team\/join\?invite=/, '');
  if (!/^[\w-]{1,980}\.[\w-]{43}$/.test(token)) return null;
  try {
    const data: unknown = JSON.parse(
      atob((token.split('.')[0] ?? '').replaceAll('-', '+').replaceAll('_', '/')),
    );
    if (data && typeof data === 'object' && 'address' in data && typeof data.address === 'string') {
      return { address: data.address, invite: token };
    }
  } catch {
    return null;
  }
  return null;
}

function Create({ onInstalled }: { onInstalled: (address: string) => void }) {
  const [node, setNode] = useState('');
  const machines = useQuery({
    queryKey: ['team-solo', 'machines'],
    queryFn: () => soloClient().GET('/api/v1/machines'),
  });
  const install = useMutation({
    mutationFn: (body: Schemas['TeamInstall']) =>
      soloClient().POST('/api/v1/team/install', { body }),
    onSuccess: (_, body) => {
      onInstalled(body.address);
    },
  });
  return (
    <form
      className={box}
      onSubmit={(e) => {
        e.preventDefault();
        const f = new FormData(e.currentTarget);
        install.mutate({
          name: formValue(f, 'name'),
          node,
          address: formValue(f, 'address'),
          transport: formValue(f, 'transport'),
        });
      }}
    >
      <h2 className="text-lg font-semibold">Create or upgrade a team</h2>
      <p>
        Choose a connected machine that can stay on. It runs the team server and a separate
        database.
      </p>
      <label>
        Machine
        <select
          className={control}
          required
          value={node}
          onChange={(e) => {
            setNode(e.target.value);
          }}
        >
          <option value="">Choose a machine</option>
          {machines.data?.items
            .filter((m) => m.status === 'ONLINE')
            .map((m) => (
              <option key={m.id} value={m.id}>
                {m.hostname}
              </option>
            ))}
        </select>
      </label>
      {machines.data?.items.every((m) => m.status !== 'ONLINE') && (
        <p>Connect a machine to continue.</p>
      )}
      <Failure error={machines.error} />
      <label>
        Team name
        <input required className={control} name="name" maxLength={100} />
      </label>
      <Transport />
      <label>
        Team server address
        <input
          required
          type="url"
          name="address"
          className={control}
          placeholder="https://lab.example.org:8443"
        />
      </label>
      <p className="text-sm text-fg-muted">
        Add this address to team.trusted_cores in your app settings. For a direct connection,
        install the HTTPS certificate on the machine first. Upgrading restarts the team service.
      </p>
      <Button type="submit" disabled={!node || install.isPending}>
        {install.isPending ? 'Installing team server…' : 'Install team server'}
      </Button>
      <Failure error={install.error} />
    </form>
  );
}

function Queue({ data }: { data: Schemas['TeamOverview'] }) {
  const name = (id: string) => data.members.find((m) => m.user === id)?.name || 'Former member';
  return (
    <div className="grid items-start gap-4 lg:grid-cols-2">
      <section className={box} aria-labelledby="queue-heading">
        <h2 id="queue-heading" className="text-lg font-semibold">
          Team queue
        </h2>
        <p className="text-sm text-fg-muted">
          Within each priority, the person with the fewest GPU hours in the past seven days goes
          first.
        </p>
        {data.queue.length === 0 ? (
          <p>No jobs waiting.</p>
        ) : (
          <ol className="grid gap-3">
            {data.queue.map((j, index) => (
              <li key={j.job} className="grid gap-1 border-t border-border pt-2">
                <span className="font-medium">
                  {index + 1}. {name(j.member)} · {j.name}
                </span>
                <span>{j.reason}</span>
                <span className="text-sm text-fg-muted">
                  {j.high ? 'High' : 'Normal'} priority ·{' '}
                  {j.eta_seconds == null
                    ? 'Start time unknown'
                    : 'Estimated wait about ' + Math.ceil(j.eta_seconds / 60).toString() + ' min'}
                </span>
              </li>
            ))}
          </ol>
        )}
      </section>
      <div className={box}>
        <TeamUsage data={data} name={name} />
      </div>
    </div>
  );
}

function ImportedHistory({ address }: { address: string }) {
  const [after, setAfter] = useState<string>();
  const page = useQuery({
    queryKey: ['team-history', address, after],
    enabled: after !== undefined,
    queryFn: () =>
      soloClient().POST('/api/v1/team/desktop', { body: { address, history_after: after } }),
    gcTime: 0,
  });
  const { project, next } = page.data?.history ?? {};
  if (after === undefined)
    return (
      <Button
        onClick={() => {
          setAfter('');
        }}
      >
        View imported history
      </Button>
    );
  return (
    <div className="grid gap-2">
      <Failure error={page.error} />
      {page.isLoading && <p role="status">Loading history…</p>}
      {page.isSuccess && !project && <p>No imported history.</p>}
      {project && (
        <section key={project.source} className={box}>
          <h2 className="font-semibold">Imported history for {project.name}</h2>
          <ul>
            {project.runs.map((run) => (
              <li key={run.id}>
                {project.experiments.find((e) => e.id === run.experiment)?.name} · {run.name} ·{' '}
                {run.status}
                {run.parent && <> · From {project.runs.find((r) => r.id === run.parent)?.name}</>}
              </li>
            ))}
          </ul>
        </section>
      )}
      <div className="flex gap-2">
        {next && (
          <Button
            onClick={() => {
              setAfter(next);
            }}
          >
            Next project
          </Button>
        )}
        {after && (
          <Button
            onClick={() => {
              setAfter('');
            }}
          >
            First project
          </Button>
        )}
        <Button
          onClick={() => {
            setAfter(undefined);
          }}
        >
          Hide history
        </Button>
      </div>
    </div>
  );
}

function Workspace({ address, close }: { address: string; close: () => void }) {
  const cache = useQueryClient();
  const { mode } = usePrefs();
  const key = ['team', address];
  const view = useQuery({
    queryKey: key,
    queryFn: () => soloClient().POST('/api/v1/team/desktop', { body: { address } }),
    retry: false,
    refetchInterval: 15000,
    gcTime: 0,
  });
  const update = useMutation({
    mutationFn: (body: Schemas['TeamConnect']) =>
      soloClient().POST('/api/v1/team/desktop', { body }),
    onSuccess: async (r, variables) => {
      if (variables.change?.action === 'delete') {
        if (activeAddress() === address) await switchWorkspace();
        close();
        await cache.resetQueries();
        return;
      }
      if (r.overview) cache.setQueryData(key, r);
      if (variables.project) await cache.invalidateQueries({ queryKey: ['team-history', address] });
    },
  });
  const identity = view.data?.identity;
  const overview = view.data?.overview;
  return (
    <div className="grid gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold">{identity?.name ?? address}</h2>
          {identity && <p>Your role is {identity.role}.</p>}
          {mode === 'advanced' && identity && (
            <code>
              {identity.address} · {identity.org}
            </code>
          )}
        </div>
        <div className="flex gap-2">
          <Button size="sm" onClick={() => void view.refetch()}>
            Refresh
          </Button>
          <Button size="sm" onClick={close}>
            Leave view
          </Button>
        </div>
      </div>
      {view.isPending && <p role="status">Opening the team…</p>}
      {view.isError &&
        (describeError(view.error).code === 'MRL-LINK-432' ? (
          <p role="alert">Team server unreachable — your running jobs are safe</p>
        ) : (
          <Failure error={view.error} />
        ))}
      {update.isError && <Failure error={update.error} />}
      {update.isSuccess && !update.data.invite && (
        <p role="status">{update.variables.project ? 'Project copied.' : 'Changes saved.'}</p>
      )}
      {!view.isError && identity && overview && (
        <>
          <Queue data={overview} />
          <ImportedHistory address={address} />
          <fieldset className="grid gap-4" disabled={update.isPending}>
            <legend className="sr-only">Team access</legend>
            <Sharing
              key={overview.revision}
              data={overview}
              identity={identity}
              change={(change) => {
                update.mutate({ address, change });
              }}
              copy={(project) => {
                update.mutate({ address, project });
              }}
              invite={update.data?.invite ?? ''}
            />
          </fieldset>
          {identity.role === 'owner' && (
            <Button
              disabled={update.isPending}
              onClick={() => {
                if (window.confirm('Delete this team and remove access for everyone?'))
                  update.mutate({
                    address,
                    change: { action: 'delete', revision: overview.revision },
                  });
              }}
            >
              Delete team
            </Button>
          )}
        </>
      )}
      {identity?.role === 'annotator' && <p>Your owner can assign feedback tasks to you.</p>}
    </div>
  );
}

export default function TeamPage() {
  const params = useParams({ strict: false, select: (p: Record<string, string>) => p });
  const token = params.payload && params.signature ? params.payload + '.' + params.signature : '';
  return <TeamEntry key={token} token={token} />;
}
function TeamEntry({ token }: { token: string }) {
  const navigate = useNavigate();
  const [link, setLink] = useState(token);
  const joined = useRouterState({ select: (s) => s.location.state.teamAddress });
  const [address, setAddress] = useState(token ? '' : (joined ?? activeAddress() ?? ''));
  const [entry, setEntry] = useState('');
  const me = useMe();
  const active = me.data?.sign_in === 'active';
  const profile = useQuery({
    queryKey: ['workspaces', 'team-profile'],
    enabled: active,
    queryFn: () => soloClient().GET('/api/v1/sync/profile'),
  });
  const invite = parseInvite(link);
  const cache = useQueryClient();
  const join = useMutation({
    mutationFn: (body: Schemas['TeamConnect']) =>
      soloClient().POST('/api/v1/team/desktop', { body }),
    onSuccess: (_, body) => {
      setLink('');
      setAddress(body.address);
      void cache.invalidateQueries({ queryKey: ['workspaces'] });
      void navigate({ to: '/team', replace: true, state: { teamAddress: body.address } });
    },
    gcTime: 0,
  });
  return (
    <>
      <PageHeader
        title="Team"
        description="Share machines, manage access and see whose work is waiting."
      />
      <Failure error={me.error} />
      {!active ? (
        <div className={box}>
          <h2 className="font-semibold">Sign in to open a team</h2>
          <SignInButtons />
        </div>
      ) : address ? (
        <Workspace
          key={address}
          address={address}
          close={() => {
            setAddress('');
            join.reset();
            void navigate({ to: '/team', replace: true, state: {} });
          }}
        />
      ) : (
        <div className="grid items-start gap-4 lg:grid-cols-2">
          <div className="grid gap-4">
            <section className={box} aria-labelledby="your-teams">
              <h2 id="your-teams" className="text-lg font-semibold">
                Your teams
              </h2>
              {profile.data?.team_memberships?.map((t) => (
                <Button
                  key={t.address}
                  onClick={() => {
                    setAddress(t.address);
                  }}
                >
                  {t.name} · {t.role}
                </Button>
              ))}
              <form
                className="grid gap-2"
                onSubmit={(e) => {
                  e.preventDefault();
                  setAddress(entry.trim());
                }}
              >
                <label>
                  Existing server address
                  <input
                    required
                    type="url"
                    className={control}
                    value={entry}
                    onChange={(e) => {
                      setEntry(e.target.value);
                    }}
                  />
                </label>
                <Button type="submit">Open team</Button>
              </form>
            </section>
            <form
              className={box}
              onSubmit={(e) => {
                e.preventDefault();
                if (invite) join.mutate(invite);
              }}
            >
              <h2 className="text-lg font-semibold">Join a team</h2>
              <label>
                Invite link
                <input
                  className={control}
                  value={link}
                  autoComplete="off"
                  onChange={(e) => {
                    setLink(e.target.value);
                  }}
                  required
                />
              </label>
              {link && !invite && <p role="alert">Paste the complete invite link.</p>}
              {invite && (
                <p>
                  Check <strong className="break-all">{invite.address}</strong> with the team owner
                  before joining.
                </p>
              )}
              <Button type="submit" disabled={!invite || join.isPending}>
                Join team
              </Button>
              <Failure error={join.error} />
            </form>
          </div>
          <Create onInstalled={setAddress} />
        </div>
      )}
    </>
  );
}
