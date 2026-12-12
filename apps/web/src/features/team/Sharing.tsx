import type { Schemas } from '../../app/session';
import { resolveScope } from '../../app/scopes';
import { useQuery } from '@tanstack/react-query';
import { soloClient } from './active';
import { usePrefs } from '../../app/prefs';
import { Button } from '@mrl/ui';
import { formValue } from '../models/registry-ui';
import { control } from '../providers/shared';
import { useState } from 'react';

export const box = 'grid gap-3 rounded-lg border border-border p-4';
type Overview = Schemas['TeamOverview'];
type Change = Schemas['TeamChange'];

export function Transport({ initial = 'tailscale' }: { initial?: string }) {
  const [value, setValue] = useState(initial);
  const advice: Record<string, string> = {
    lan: 'On the same network, use the machine’s HTTPS address.',
    ssh: 'If you already use SSH, forward a local port to port 8443 on the server.',
    tailscale: 'For separate networks, use the machine’s Tailscale HTTPS address.',
    cloudflare_tunnel:
      'For outbound-only networks, point the HTTPS tunnel at the server’s loopback port 8443.',
  };
  return (
    <label className="grid gap-1">
      Connection
      <select
        name="transport"
        className={control}
        value={value}
        onChange={(e) => {
          setValue(e.target.value);
        }}
      >
        <option value="lan">Same network (LAN)</option>
        <option value="ssh">SSH</option>
        <option value="tailscale">Tailscale</option>
        <option value="cloudflare_tunnel">Cloudflare Tunnel</option>
      </select>
      <span className="text-sm text-fg-muted">{advice[value]}</span>
    </label>
  );
}

function Role({ initial = 'researcher', owner = false }: { initial?: string; owner?: boolean }) {
  return (
    <label className="grid gap-1">
      Role
      <select className={control} name="role" defaultValue={initial}>
        {owner && <option value="owner">Owner</option>}
        <option value="maintainer">Maintainer</option>
        <option value="researcher">Researcher</option>
        <option value="annotator">Annotator</option>
        <option value="viewer">Viewer</option>
      </select>
    </label>
  );
}

function Machines({
  data,
  selected,
  legend,
}: {
  data: Overview;
  selected: string[];
  legend: string;
}) {
  return (
    <fieldset className="grid gap-1">
      <legend className="mb-1 font-medium">{legend}</legend>
      {data.machines.length === 0 && <p>No machines connected yet.</p>}
      {data.machines.map((m) => (
        <label className="flex items-center gap-2" key={m.id}>
          <input
            type="checkbox"
            name="machines"
            defaultChecked={selected.includes(m.id)}
            value={m.id}
          />
          {m.name} · {m.status.toLowerCase()}
        </label>
      ))}
    </fieldset>
  );
}

function Member({
  entry,
  edit,
  self,
  data,
  change,
}: {
  entry: Schemas['TeamMember'];
  edit: boolean;
  self: boolean;
  data: Overview;
  change: (c: Change) => void;
}) {
  const [limited, setLimited] = useState(Boolean(entry.limits));
  const [remove, setRemove] = useState(false);
  const l = entry.limits;
  const commit = (role: string | null, limits: Schemas['TeamLimits'] | null) => {
    change({ action: 'member', user: entry.user, role, limits, revision: data.revision });
  };
  return (
    <li className="border-t border-border py-2">
      <div className="flex items-center justify-between gap-2">
        <span className="font-medium">{entry.name}</span>
        <span>
          {entry.role}
          {l?.high ? ' · High priority' : ''}
        </span>
      </div>
      {edit && (
        <details className="mt-2">
          <summary className="cursor-pointer text-sm text-accent">
            Manage access for {entry.name}
          </summary>
          <form
            className="mt-3 grid gap-3"
            onSubmit={(e) => {
              e.preventDefault();
              const f = new FormData(e.currentTarget);
              commit(
                self ? entry.role : formValue(f, 'role'),
                limited
                  ? {
                      max_gpus: Number(f.get('gpus')),
                      max_queued: Number(f.get('queued')),
                      max_seconds: Number(f.get('seconds')),
                      machines: f.getAll('machines').map(String),
                      high: f.has('high'),
                    }
                  : null,
              );
            }}
          >
            {!self && <Role initial={entry.role} owner />}
            <label>
              <input
                type="checkbox"
                checked={limited}
                onChange={(e) => {
                  setLimited(e.target.checked);
                }}
              />{' '}
              Set limits and priority
            </label>
            {limited && (
              <>
                <div className="grid gap-2 md:grid-cols-3">
                  <label>
                    GPUs at once
                    <input
                      className={control}
                      name="gpus"
                      type="number"
                      required
                      min={0}
                      max={4096}
                      defaultValue={l?.max_gpus ?? 1}
                    />
                  </label>
                  <label>
                    Queued jobs
                    <input
                      className={control}
                      name="queued"
                      type="number"
                      required
                      min={0}
                      max={10000}
                      defaultValue={l?.max_queued ?? 5}
                    />
                  </label>
                  <label>
                    Run limit in seconds
                    <input
                      className={control}
                      name="seconds"
                      required
                      type="number"
                      min={1}
                      max={31536000}
                      defaultValue={l?.max_seconds ?? 3600}
                    />
                  </label>
                </div>
                <label>
                  <input type="checkbox" name="high" defaultChecked={l?.high} /> High priority
                </label>
                <Machines
                  data={data}
                  selected={l?.machines ?? []}
                  legend="Allowed machines (leave blank for all shared machines)"
                />
              </>
            )}
            <div className="flex flex-wrap gap-2">
              <Button type="submit">Save access</Button>
              {!self && (
                <Button
                  type="button"
                  onClick={() => {
                    setRemove(!remove);
                  }}
                >
                  {remove ? 'Keep member' : 'Remove member'}
                </Button>
              )}
              {remove && (
                <Button
                  type="button"
                  onClick={() => {
                    commit(null, null);
                  }}
                >
                  Confirm removal of {entry.name}
                </Button>
              )}
            </div>
          </form>
        </details>
      )}
    </li>
  );
}

export function Sharing({
  identity,
  data,
  change,
  copy,
  invite,
}: {
  identity: Schemas['TeamIdentity'];
  data: Overview;
  change: (c: Change) => void;
  copy: (project: string) => void;
  invite: string;
}) {
  const owner = identity.role === 'owner';
  const { mode, scope } = usePrefs();
  const local = useQuery({
    queryKey: ['team-solo', 'scopes'],
    enabled: owner,
    queryFn: () => soloClient().GET('/api/v1/me/scopes'),
  });
  const [chosen, choose] = useState('');
  const projects = local.data?.orgs.flatMap((o) => o.workspaces.flatMap((w) => w.projects)) ?? [];
  const project =
    projects.find((p) => p.id === chosen) ?? resolveScope(local.data, scope).project ?? projects[0];
  return (
    <>
      <section className={box} aria-labelledby="team-members">
        <h2 className="text-lg font-semibold" id="team-members">
          Members
        </h2>
        {owner && (
          <form
            className="grid gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              const f = new FormData(e.currentTarget);
              change({
                action: 'invite',
                role: formValue(f, 'role'),
                hours: Number(f.get('hours')),
              });
            }}
          >
            <div className="grid items-end gap-2 sm:grid-cols-3">
              <Role />
              <label>
                Valid for (hours)
                <input
                  className={control}
                  type="number"
                  name="hours"
                  required
                  min={1}
                  max={168}
                  defaultValue={24}
                />
              </label>
              <Button type="submit">Create invite</Button>
            </div>
            {invite && (
              <label className="grid gap-1">
                Single-use invite link
                <input
                  className={control}
                  value={invite}
                  readOnly
                  onFocus={(e) => {
                    e.target.select();
                  }}
                />
                <span className="text-sm text-fg-muted">
                  Share privately. Anyone with this link can join once.
                </span>
              </label>
            )}
          </form>
        )}
        <ul>
          {data.members.map((m) => (
            <Member
              key={m.user}
              data={data}
              entry={m}
              change={change}
              edit={owner}
              self={identity.user === m.user}
            />
          ))}
        </ul>
      </section>
      {owner && (
        <form
          className={box}
          onSubmit={(e) => {
            e.preventDefault();
            const f = new FormData(e.currentTarget);
            change({
              action: 'settings',
              revision: data.revision,
              transport: formValue(f, 'transport'),
              personal: f.getAll('machines').map(String),
              preemption: f.has('preemption'),
            });
          }}
        >
          <h2 className="text-lg font-semibold">Sharing settings</h2>
          <Machines data={data} selected={data.personal} legend="Personal while in use" />
          <p className="text-sm text-fg-muted">
            Checked machines finish current jobs and take no new work.
          </p>
          <label>
            <input type="checkbox" name="preemption" defaultChecked={data.preemption} /> Let high
            priority work pause other training after a checkpoint
          </label>
          <p className="text-sm text-fg-muted">
            Paused training returns to the queue automatically.
          </p>
          <Transport initial={data.transport} />
          <p className="text-sm text-fg-muted">
            This saves the team’s connection choice. Upgrade the server at the same address to
            change its network settings.
          </p>
          <Button type="submit">Save sharing settings</Button>
        </form>
      )}
      {owner && project && (
        <section className={box}>
          <h2 className="text-lg font-semibold">Copy a Solo project</h2>
          {projects.length > 1 && (
            <label>
              Solo project
              <select
                className={control}
                value={project.id}
                onChange={(e) => {
                  choose(e.target.value);
                }}
              >
                {projects.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </label>
          )}
          <p>
            Copy {project.name}, its experiments and run history. Files and live jobs stay on this
            computer.
          </p>
          {mode === 'advanced' && <code>{project.id}</code>}
          <Button
            onClick={() => {
              copy(project.id);
            }}
          >
            Copy project to team
          </Button>
        </section>
      )}
    </>
  );
}
