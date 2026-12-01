import { useQuery } from '@tanstack/react-query';
import { describeError } from '@mrl/api-client';
import { PlainError, useGuidance } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';

export type Machine = Schemas['MachineSummary'];
export type Transport = Schemas['TransportKind'];

export const MACHINES_KEY = ['machines'] as const;

/** Every machine you can see. */
export function useMachines() {
  return useQuery({ queryKey: MACHINES_KEY, queryFn: () => mrl().GET('/api/v1/machines') });
}

export const transportWords: Record<Transport, string> = {
  direct: 'Same network',
  ssh: 'SSH',
  tailscale: 'Tailscale',
  cloudflare_tunnel: 'Cloudflare Tunnel',
};

/** "SSH", "Tailscale"…: how a machine is reached, in words. */
export function transportLabel(t: string | null | undefined): string {
  const words: Record<string, string | undefined> = transportWords;
  return t ? (words[t] ?? t) : '';
}

export const platformWords: Record<string, string> = {
  PLATFORM_LINUX: 'Linux',
  PLATFORM_MACOS: 'macOS',
  PLATFORM_WINDOWS: 'Windows',
  PLATFORM_WSL2: 'Windows (WSL2)',
};

/** "8 GB": memory in plain units. */
export function gb(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return '—';
  const v = bytes / 2 ** 30;
  return `${v >= 10 ? Math.round(v).toString() : v.toFixed(1)} GB`;
}

/** A size range like "1.2–2 GB". */
export function gbRange(low: number | null | undefined, high: number | null | undefined): string {
  if (low === null || low === undefined || high === null || high === undefined) return '';
  const f = (v: number) => (v >= 10 ? Math.round(v) : Number(v.toFixed(1))).toString();
  return low === high ? `${f(low)} GB` : `${f(low)}–${f(high)} GB`;
}

/** An error from a request, explained from the catalog. */
export function RequestError({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const e = describeError(error);
  return (
    <PlainError
      headingLevel={3}
      code={e.code}
      detail={e.detail}
      traceId={e.traceId}
      onRetry={onRetry}
    />
  );
}

/** A problem the server reported inside an answer (a check that didn't pass). */
export function CodeError({ code, detail }: { code: string; detail?: string | null }) {
  return <PlainError headingLevel={3} code={code} detail={detail ?? undefined} />;
}

/** A finding's catalog title, with its detail and fix steps. */
export function Finding({ code, detail, fix }: { code: string; detail: string; fix: string[] }) {
  const g = useGuidance(code);
  return (
    <div>
      <p className="font-medium">
        {g.title} <span className="text-sm text-fg-muted">({code})</span>
      </p>
      <p>{detail}</p>
      {fix.length > 0 && (
        <ol className="ml-5 list-decimal">
          {fix.map((step) => (
            <li key={step}>{step}</li>
          ))}
        </ol>
      )}
    </div>
  );
}
