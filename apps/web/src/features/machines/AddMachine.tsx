import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link } from '@tanstack/react-router';
import { useEffect, useId, useState } from 'react';
import { Button, Icon } from '@mrl/ui';
import { usePrefs } from '../../app/prefs';
import { mrl, type Schemas } from '../../app/session';
import { CodeError, MACHINES_KEY, RequestError, transportWords, type Transport } from './shared';

type Answer = 'yes' | 'no' | 'unsure';
const QUESTIONS = [
  {
    key: 'same_network',
    text: 'Is the machine on the same network as this computer (same Wi-Fi or router)?',
  },
  { key: 'ssh', text: 'Can this computer sign in to it with SSH?' },
  {
    key: 'outbound_only',
    text: 'Can the machine only make outgoing connections (a work or school network)?',
  },
] as const;
type Answers = Record<(typeof QUESTIONS)[number]['key'], Answer>;

const inputClass = 'rounded-md border border-border bg-bg px-3 py-2';

function Steps({ steps, label }: { steps: Schemas['Check'][]; label: string }) {
  return (
    <ul aria-label={label} className="flex flex-col gap-1">
      {steps.map((s) => (
        <li key={s.name} className="flex items-start gap-2">
          <Icon name={s.ok ? 'check' : 'x'} />
          <span>
            <span className="sr-only">{s.ok ? 'Done: ' : 'Failed: '}</span>
            {s.detail}
          </span>
        </li>
      ))}
    </ul>
  );
}

function Questions({ onAdvice }: { onAdvice: (a: Schemas['MachinesTransportAdvice']) => void }) {
  const [answers, setAnswers] = useState<Answers>({
    same_network: 'unsure',
    ssh: 'unsure',
    outbound_only: 'unsure',
  });
  const name = useId();
  const advice = useMutation({
    mutationFn: () =>
      mrl().POST('/api/v1/machines/transport-advice', {
        // "Not sure" counts as no: the advice then picks the way that needs the least.
        body: {
          same_network: answers.same_network === 'yes',
          ssh: answers.ssh === 'yes',
          outbound_only: answers.outbound_only === 'yes',
        },
      }),
    onSuccess: onAdvice,
  });
  return (
    <form
      className="flex flex-col gap-4"
      onSubmit={(e) => {
        e.preventDefault();
        advice.mutate();
      }}
    >
      {QUESTIONS.map((q) => (
        <fieldset key={q.key} className="flex flex-col gap-1">
          <legend className="font-medium">{q.text}</legend>
          <div className="flex gap-4">
            {(['yes', 'no', 'unsure'] as const).map((v) => (
              <label key={v} className="flex items-center gap-1">
                <input
                  type="radio"
                  name={`${name}-${q.key}`}
                  checked={answers[q.key] === v}
                  onChange={() => {
                    setAnswers({ ...answers, [q.key]: v });
                  }}
                />
                {v === 'yes' ? 'Yes' : v === 'no' ? 'No' : 'Not sure'}
              </label>
            ))}
          </div>
        </fieldset>
      ))}
      <div>
        <Button type="submit" variant="primary" disabled={advice.isPending}>
          {advice.isPending ? 'Thinking…' : 'Suggest a way to connect'}
        </Button>
      </div>
      {advice.isError && <RequestError error={advice.error} />}
    </form>
  );
}

/** The pools machines join. A new install has none: the first machine makes "My machines". */
function usePool(wanted: boolean, chosen: string) {
  const queryClient = useQueryClient();
  const pools = useQuery({
    queryKey: ['pools'],
    queryFn: () => mrl().GET('/api/v1/pools', { query: { limit: '200' } }),
  });
  const create = useMutation({
    mutationFn: () => mrl().POST('/api/v1/pools', { body: { name: 'My machines' } }),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['pools'] }),
  });
  const none = pools.isSuccess && pools.data.items.length === 0;
  useEffect(() => {
    if (wanted && none && create.isIdle) create.mutate();
  }, [wanted, none, create]);
  return {
    pools,
    pool: chosen || pools.data?.items[0]?.id || '',
    error: pools.error ?? create.error,
  };
}

export function InstallProgress({ id }: { id: string }) {
  const queryClient = useQueryClient();
  const install = useQuery({
    queryKey: ['machines', 'installs', id],
    queryFn: async () => {
      const view = await mrl().GET('/api/v1/machines/installs/{install}', {
        path: { install: id },
      });
      // Exact: this query sits under the same key and must not refetch itself.
      if (view.state !== 'RUNNING')
        await queryClient.invalidateQueries({ queryKey: MACHINES_KEY, exact: true });
      return view;
    },
    refetchInterval: (q) => (q.state.data?.state === 'RUNNING' ? 1500 : false),
  });
  const view = install.data;
  const name = view?.target === 'this_computer' ? 'This computer' : view?.target;
  if (install.isError) return <RequestError error={install.error} />;
  if (!view) return <p role="status">Starting the install…</p>;
  return (
    <section aria-labelledby={`${id}-h`} className="flex flex-col gap-2">
      <h3 id={`${id}-h`} className="font-semibold">
        {view.state === 'RUNNING'
          ? `Installing on ${name ?? ''}…`
          : view.state === 'SUCCEEDED'
            ? `${name ?? ''} is ready`
            : `The install on ${name ?? ''} stopped`}
      </h3>
      <div role="status" aria-live="polite">
        <Steps steps={view.steps} label="Install steps" />
      </div>
      {view.state === 'FAILED' && view.code && (
        <CodeError code={view.code} detail={view.detail ?? ''} />
      )}
      {view.state === 'SUCCEEDED' && view.node_id && (
        <Link to={`/machines/${view.node_id}`} className="text-accent underline">
          Open {view.target === 'this_computer' ? 'this computer' : name} and its Doctor report
        </Link>
      )}
    </section>
  );
}

function SshConnect({ pool }: { pool: string }) {
  const { mode } = usePrefs();
  const [host, setHost] = useState('');
  const [user, setUser] = useState('');
  const [port, setPort] = useState('');
  const [password, setPassword] = useState('');
  const [installId, setInstallId] = useState<string | null>(null);
  const ids = { host: useId(), user: useId(), port: useId(), password: useId(), hosts: useId() };
  const hosts = useQuery({
    queryKey: ['machines', 'ssh-hosts'],
    queryFn: () => mrl().GET('/api/v1/machines/ssh-hosts'),
  });
  const target = () => ({
    host: host.trim(),
    user: user.trim() || null,
    port: port ? Number(port) : null,
    password: password || null,
  });
  const check = useMutation({
    mutationFn: () => mrl().POST('/api/v1/machines/ssh-check', { body: target() }),
  });
  const trust = useMutation({
    mutationFn: (fingerprint: string) =>
      mrl().POST('/api/v1/machines/ssh-trust', {
        body: { host: host.trim(), port: port ? Number(port) : null, fingerprint },
      }),
    onSuccess: () => {
      check.mutate();
    },
  });
  const install = useMutation({
    mutationFn: () => {
      const t = target();
      return mrl().POST('/api/v1/machines/installs', {
        body: { pool, target: t.host, user: t.user, port: t.port, password: t.password },
      });
    },
    onSuccess: (v) => {
      setInstallId(v.id);
    },
  });
  const result = check.data;
  return (
    <div className="flex flex-col gap-3">
      <form
        className="flex max-w-md flex-col gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          if (host.trim()) check.mutate();
        }}
      >
        <label htmlFor={ids.host} className="font-medium">
          Machine name or address
        </label>
        <input
          id={ids.host}
          className={inputClass}
          list={ids.hosts}
          placeholder="192.168.1.20 or laptop-a"
          value={host}
          onChange={(e) => {
            setHost(e.target.value);
          }}
        />
        <datalist id={ids.hosts}>
          {(hosts.data ?? []).map((h) => (
            <option key={h.alias} value={h.alias}>
              {h.user}@{h.hostname}
            </option>
          ))}
        </datalist>
        {mode === 'advanced' && (
          <>
            <label htmlFor={ids.user} className="font-medium">
              User (optional)
            </label>
            <input
              id={ids.user}
              className={inputClass}
              value={user}
              onChange={(e) => {
                setUser(e.target.value);
              }}
            />
            <label htmlFor={ids.port} className="font-medium">
              SSH port (optional)
            </label>
            <input
              id={ids.port}
              type="number"
              min={1}
              max={65535}
              className={`${inputClass} w-32`}
              value={port}
              onChange={(e) => {
                setPort(e.target.value);
              }}
            />
          </>
        )}
        <label htmlFor={ids.password} className="font-medium">
          Password (only if your SSH key isn't set up; it is used once and not kept)
        </label>
        <input
          id={ids.password}
          type="password"
          autoComplete="off"
          className={inputClass}
          value={password}
          onChange={(e) => {
            setPassword(e.target.value);
          }}
        />
        <div>
          <Button type="submit" disabled={!host.trim() || check.isPending}>
            {check.isPending ? 'Checking…' : 'Check the connection'}
          </Button>
        </div>
      </form>
      {check.isError && <RequestError error={check.error} />}
      {result && (
        <section aria-label="Connection check" className="flex flex-col gap-2">
          <Steps steps={result.steps} label="Check steps" />
          {result.code === 'MRL-LINK-185' && result.fingerprint && (
            <div className="flex flex-col gap-2 rounded-md border border-border p-3">
              <p>
                This is the first time this computer meets {host}. Its key is{' '}
                <code className="break-all">{result.fingerprint}</code>. Trust it only if it matches
                the machine (run <code>ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub</code>{' '}
                there).
              </p>
              <div>
                <Button
                  disabled={trust.isPending}
                  onClick={() => {
                    if (result.fingerprint) trust.mutate(result.fingerprint);
                  }}
                >
                  Trust this machine&apos;s key
                </Button>
              </div>
            </div>
          )}
          {!result.ok && result.code && result.code !== 'MRL-LINK-185' && (
            <CodeError code={result.code} detail={''} />
          )}
          {result.ok && !installId && (
            <div>
              <Button
                variant="primary"
                disabled={install.isPending}
                onClick={() => {
                  install.mutate();
                }}
              >
                {install.isPending ? 'Starting…' : 'Install the agent'}
              </Button>
            </div>
          )}
        </section>
      )}
      {trust.isError && <RequestError error={trust.error} />}
      {install.isError && <RequestError error={install.error} />}
      {installId && <InstallProgress id={installId} />}
    </div>
  );
}

/** Installs the agent on the computer the app runs on. */
function ThisComputer({ pool }: { pool: string }) {
  const [installId, setInstallId] = useState<string | null>(null);
  const install = useMutation({
    mutationFn: () =>
      mrl().POST('/api/v1/machines/installs', { body: { pool, target: 'this_computer' } }),
    onSuccess: (v) => {
      setInstallId(v.id);
    },
  });
  const { mutate, isIdle } = install;
  useEffect(() => {
    if (isIdle) mutate();
  }, [isIdle, mutate]);
  if (install.isError) return <RequestError error={install.error} />;
  return installId ? <InstallProgress id={installId} /> : <p role="status">Starting…</p>;
}

const systems = [
  { value: 'linux', label: 'Linux' },
  { value: 'windows', label: 'Windows (WSL2)' },
  { value: 'macos', label: 'macOS' },
] as const;

function endpointFor(transport: Transport, address: string): Schemas['Endpoint'] {
  if (transport === 'cloudflare_tunnel') return { kind: 'cloudflare_tunnel', hostname: address };
  if (transport === 'tailscale') return { kind: 'tailscale', address };
  return { kind: 'direct', address };
}

function CommandConnect({ pool, transport }: { pool: string; transport: Transport }) {
  const [system, setSystem] = useState<(typeof systems)[number]['value']>('linux');
  const [address, setAddress] = useState('');
  const [copied, setCopied] = useState(false);
  const ids = { system: useId(), address: useId() };
  const command = useMutation({
    mutationFn: () =>
      mrl().POST('/api/v1/machines/install-command', {
        body: { pool, system, endpoint: endpointFor(transport, address.trim()) },
      }),
  });
  const test = useMutation({
    mutationFn: () =>
      mrl().POST('/api/v1/machines/connection-test', {
        body: { endpoint: endpointFor(transport, address.trim()) },
      }),
  });
  const placeholder =
    transport === 'cloudflare_tunnel'
      ? 'agent.example.com'
      : transport === 'tailscale'
        ? '100.64.0.9:7443'
        : '192.168.1.20:7443';
  return (
    <div className="flex flex-col gap-3">
      <form
        className="flex max-w-md flex-col gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          if (address.trim()) command.mutate();
        }}
      >
        <label htmlFor={ids.system} className="font-medium">
          The machine&apos;s system
        </label>
        <select
          id={ids.system}
          className={inputClass}
          value={system}
          onChange={(e) => {
            setSystem(e.target.value as typeof system);
          }}
        >
          {systems.map((s) => (
            <option key={s.value} value={s.value}>
              {s.label}
            </option>
          ))}
        </select>
        <label htmlFor={ids.address} className="font-medium">
          {transport === 'cloudflare_tunnel' ? 'Tunnel address' : 'Where the agent will listen'}
        </label>
        <input
          id={ids.address}
          className={inputClass}
          placeholder={placeholder}
          value={address}
          onChange={(e) => {
            setAddress(e.target.value);
          }}
        />
        <div>
          <Button type="submit" variant="primary" disabled={!address.trim() || command.isPending}>
            Show the install command
          </Button>
        </div>
      </form>
      {command.isError && <RequestError error={command.error} />}
      {command.data && (
        <section aria-label="Install command" className="flex flex-col gap-2">
          <p>{command.data.before}</p>
          <code className="rounded bg-surface p-2 text-sm break-all select-all">
            {command.data.command}
          </code>
          <div className="flex gap-2">
            <Button
              size="sm"
              onClick={() =>
                void navigator.clipboard.writeText(command.data.command).then(() => {
                  setCopied(true);
                })
              }
            >
              <Icon name="copy" />
              {copied ? 'Copied' : 'Copy'}
            </Button>
            <Button
              size="sm"
              disabled={test.isPending}
              onClick={() => {
                test.mutate();
              }}
            >
              {test.isPending ? 'Testing…' : 'Test the connection'}
            </Button>
          </div>
        </section>
      )}
      {test.isError && <RequestError error={test.error} />}
      {test.data && (
        <section aria-label="Connection test" className="flex flex-col gap-2">
          <Steps steps={test.data.steps} label="Test steps" />
          {!test.data.ok && test.data.code && <CodeError code={test.data.code} detail={''} />}
        </section>
      )}
    </div>
  );
}

/** Add a machine: a few questions, a suggested way to connect, then the install. */
export function AddMachine({ thisComputerAdded = false }: { thisComputerAdded?: boolean }) {
  const [advice, setAdvice] = useState<Schemas['MachinesTransportAdvice'] | null>(null);
  const [transport, setTransport] = useState<Transport | null>(null);
  const [poolChoice, setPoolChoice] = useState('');
  const [here, setHere] = useState(false);
  const { pools, pool, error: poolError } = usePool(advice !== null || here, poolChoice);
  const poolId = useId();
  const choiceName = useId();
  const chosen = transport ?? advice?.recommended ?? null;
  return (
    <div className="flex flex-col gap-4">
      {(!thisComputerAdded || here) && (
        <div className="flex flex-col gap-2">
          <p>Train on this computer too: the app installs the agent here and checks it.</p>
          <div>
            <Button
              disabled={here}
              onClick={() => {
                setHere(true);
              }}
            >
              Add this computer
            </Button>
          </div>
          {here && pool && <ThisComputer pool={pool} />}
          {here && poolError && <RequestError error={poolError} />}
        </div>
      )}
      <Questions
        onAdvice={(a) => {
          setAdvice(a);
          setTransport(null);
        }}
      />
      {advice && (
        <section aria-labelledby={`${choiceName}-h`} className="flex flex-col gap-2">
          <h3 id={`${choiceName}-h`} className="font-semibold">
            Suggested: {transportWords[advice.recommended]}
          </h3>
          <p>{advice.reason}</p>
          <fieldset className="flex flex-col gap-1">
            <legend className="font-medium">How the app reaches the machine</legend>
            {advice.options.map((o) => (
              <label key={o.transport} className="flex items-start gap-2">
                <input
                  type="radio"
                  name={choiceName}
                  checked={chosen === o.transport}
                  onChange={() => {
                    setTransport(o.transport);
                  }}
                />
                <span>
                  {o.label}
                  {o.recommended ? ' (suggested)' : ''}
                  <span className="block text-sm text-fg-muted">{o.when}</span>
                </span>
              </label>
            ))}
          </fieldset>
          {(pools.data?.items.length ?? 0) > 1 && (
            <>
              <label htmlFor={poolId} className="font-medium">
                Pool
              </label>
              <select
                id={poolId}
                className={inputClass}
                value={pool}
                onChange={(e) => {
                  setPoolChoice(e.target.value);
                }}
              >
                {pools.data?.items.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </>
          )}
          {poolError && <RequestError error={poolError} />}
          {pool && chosen === 'ssh' && <SshConnect pool={pool} />}
          {pool && chosen && chosen !== 'ssh' && (
            <CommandConnect key={chosen} pool={pool} transport={chosen} />
          )}
        </section>
      )}
    </div>
  );
}
