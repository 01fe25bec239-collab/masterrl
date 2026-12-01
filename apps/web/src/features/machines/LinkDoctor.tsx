import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useId, useState } from 'react';
import { Button } from '@mrl/ui';
import { useCurrentScope } from '../../app/scopes';
import { usePrefs } from '../../app/prefs';
import { mrl, type Schemas } from '../../app/session';
import { Finding, RequestError, type Machine } from './shared';

type Check = Schemas['LinkCheckView'];

const ratingWords: Record<string, string> = {
  good: 'Good: fast enough to train together',
  usable: 'Usable: training together works, a bit slower',
  poor: 'Poor: training on one machine may be faster',
};

const stateWords: Record<string, string> = {
  RUNNING: 'Measuring…',
  DONE: 'Done',
  REFUSED: "Can't train together",
  FAILED: "Couldn't measure",
};

function mbps(v: number | null) {
  return v === null ? '—' : `${Math.round(v).toString()} Mbit/s`;
}

/** One check: measurements, findings with fixes, alternatives. */
export function LinkCheckResult({ check }: { check: Check }) {
  const r = check.result;
  return (
    <section
      aria-label={`Link check ${check.node_a.name} and ${check.node_b.name}`}
      className="flex flex-col gap-2"
    >
      <h3 className="font-semibold">
        {check.node_a.name} ↔ {check.node_b.name}: {stateWords[check.state] ?? check.state}
      </h3>
      <div role="status" aria-live="polite">
        {check.state === 'RUNNING' && check.waiting_for.length > 0 && (
          <p>Waiting for {check.waiting_for.join(' and ')} to start the check.</p>
        )}
        {r.rating && <p className="font-medium">{ratingWords[r.rating] ?? r.rating}</p>}
      </div>
      {r.a_to_b_mbps !== null && (
        <dl className="grid grid-cols-[max-content_1fr] gap-x-4">
          <dt>
            {check.node_a.name} → {check.node_b.name}
          </dt>
          <dd>{mbps(r.a_to_b_mbps)}</dd>
          <dt>
            {check.node_b.name} → {check.node_a.name}
          </dt>
          <dd>{mbps(r.b_to_a_mbps)}</dd>
          {r.method && (
            <>
              <dt>Measurement</dt>
              <dd>{r.method === 'nccl' ? 'TCP and NCCL' : r.method.toUpperCase()}</dd>
            </>
          )}
          {r.nccl_mbps != null && (
            <>
              <dt>NVIDIA all-reduce</dt>
              <dd>{mbps(r.nccl_mbps)}</dd>
            </>
          )}
          <dt>Round trip</dt>
          <dd>{r.rtt_ms === null ? '—' : `${r.rtt_ms.toFixed(1)} ms`}</dd>
          {r.wifi.length > 0 && (
            <>
              <dt>On Wi-Fi</dt>
              <dd>{r.wifi.join(', ')}</dd>
            </>
          )}
        </dl>
      )}
      {r.findings.length > 0 && (
        <ul aria-label="What the Link Doctor found" className="flex flex-col gap-3">
          {r.findings.map((f) => (
            <li
              key={`${f.code}-${f.machine ?? ''}-${f.detail}`}
              className="rounded-md border border-border p-3"
            >
              {f.blocking && <span className="font-semibold text-danger">Must fix · </span>}
              <Finding code={f.code} detail={f.detail} fix={f.fix} />
            </li>
          ))}
        </ul>
      )}
      {r.alternatives.length > 0 && (
        <section aria-label="What you can do instead">
          <h4 className="font-medium">What you can do instead</h4>
          <ul className="ml-5 list-disc">
            {r.alternatives.map((a) => (
              <li key={a}>{a}</li>
            ))}
          </ul>
        </section>
      )}
    </section>
  );
}

/** Pick two machines and check whether they can train together. */
export function LinkDoctor({ machines }: { machines: Machine[] }) {
  const queryClient = useQueryClient();
  const { mode } = usePrefs();
  const { current } = useCurrentScope();
  const [a, setA] = useState(machines[0]?.id ?? '');
  const [b, setB] = useState(machines[1]?.id ?? '');
  const [address, setAddress] = useState('');
  const [nccl, setNccl] = useState(false);
  const [checkId, setCheckId] = useState<string | null>(null);
  const ids = { a: useId(), b: useId(), address: useId() };
  const start = useMutation({
    mutationFn: () =>
      mrl().POST('/api/v1/machines/link-checks', {
        body: {
          node_a: a,
          node_b: b,
          project_id: current.project?.id ?? null,
          address: address.trim() || null,
          ...(mode === 'advanced' && nccl ? { nccl: true } : {}),
        },
      }),
    onSuccess: (v) => {
      queryClient.setQueryData(['machines', 'link-checks', v.id], v);
      setCheckId(v.id);
    },
  });
  const check = useQuery({
    queryKey: ['machines', 'link-checks', checkId],
    enabled: checkId !== null,
    queryFn: () =>
      mrl().GET('/api/v1/machines/link-checks/{check}', { path: { check: checkId ?? '' } }),
    refetchInterval: (q) => (q.state.data?.state === 'RUNNING' ? 2000 : false),
  });
  const options = machines.map((m) => (
    <option key={m.id} value={m.id}>
      {m.hostname}
    </option>
  ));
  const ready = a !== '' && b !== '' && a !== b;
  return (
    <div className="flex flex-col gap-3">
      <form
        className="flex flex-wrap items-end gap-3"
        onSubmit={(e) => {
          e.preventDefault();
          if (ready) start.mutate();
        }}
      >
        <div className="flex flex-col">
          <label htmlFor={ids.a} className="font-medium">
            First machine (waits)
          </label>
          <select
            id={ids.a}
            className="rounded-md border border-border bg-bg px-3 py-2"
            value={a}
            onChange={(e) => {
              setA(e.target.value);
            }}
          >
            {options}
          </select>
        </div>
        <div className="flex flex-col">
          <label htmlFor={ids.b} className="font-medium">
            Second machine (connects)
          </label>
          <select
            id={ids.b}
            className="rounded-md border border-border bg-bg px-3 py-2"
            value={b}
            onChange={(e) => {
              setB(e.target.value);
            }}
          >
            {options}
          </select>
        </div>
        {mode === 'advanced' && (
          <div className="flex flex-col">
            <label htmlFor={ids.address} className="font-medium">
              First machine&apos;s address (optional)
            </label>
            <input
              id={ids.address}
              className="rounded-md border border-border bg-bg px-3 py-2"
              placeholder="192.168.1.20"
              value={address}
              onChange={(e) => {
                setAddress(e.target.value);
              }}
            />
          </div>
        )}
        {mode === 'advanced' && (
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={nccl}
              onChange={(e) => {
                setNccl(e.target.checked);
              }}
            />
            Measure with NVIDIA GPUs as well
          </label>
        )}
        <Button type="submit" variant="primary" disabled={!ready || start.isPending}>
          Check the link
        </Button>
      </form>
      {a !== '' && a === b && <p>Pick two different machines.</p>}
      {start.isError && <RequestError error={start.error} />}
      {check.isError && <RequestError error={check.error} />}
      {check.data && <LinkCheckResult check={check.data} />}
    </div>
  );
}
