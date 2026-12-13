import { ProblemError } from '@mrl/api-client';
import { createMrlClient, type MrlApiClient } from '@mrl/api-client/generated/mrl-api-v1';
import { getSession, proxiedFetch } from '../../app/session';
import { API_URL, MOCK_TOKEN, mocksEnabled } from '../../lib/api';
import { submitOnce } from '../models/submission';

export function canRetryTrainingAction(error: unknown) {
  return (
    !(error instanceof ProblemError) ||
    error.status >= 500 ||
    error.status === 429 ||
    error.code === 'MRL-IDEM-001'
  );
}

type LastCall = { keyed: boolean; response?: Response };

/**
 * A refusal of a call without the key is final: the keyed call already answered. For the keyed
 * call, only a recorded refusal (a replay) or an invalid request frees the key. Access checks can
 * hide a committed result, and a fresh 409 may be the original request still in flight: keep the
 * key, so the next try replays what the server recorded.
 */
function confirmedRefusal(error: unknown, last?: LastCall) {
  if (!(error instanceof ProblemError) || error.status < 400 || error.status >= 500) return false;
  if (last && !last.keyed) return !canRetryTrainingAction(error);
  if (last?.response?.headers.get('idempotent-replayed') === 'true') return true;
  return error.status === 400 || error.status === 422;
}

/** Preserve the key if the request may have committed without an answer. */
export async function submitTrainingAction<T>(
  scope: string,
  send: (headers: Record<string, string>, client: MrlApiClient) => Promise<T>,
) {
  const receipt = await submitOnce(scope, {}, async (headers) => {
    // ProblemError has no headers: note whether the failing call sent the key, and its response.
    const connection = await getSession().desktop?.core.connection();
    const transport = connection ? proxiedFetch(connection.proxyOrigin) : globalThis.fetch;
    let last: LastCall | undefined;
    const raw = createMrlClient({
      baseUrl: API_URL,
      token:
        connection?.token ?? import.meta.env.VITE_MRL_API_TOKEN ?? (mocksEnabled ? MOCK_TOKEN : ''),
      fetch: async (input, init) => {
        const response = await transport(input, init);
        if (last) last.response = response;
        return response;
      },
    });
    const client = new Proxy(raw, {
      get(target, name, receiver) {
        const method: unknown = Reflect.get(target, name, receiver);
        if (typeof method !== 'function') return method;
        return (...args: unknown[]) => {
          const options = args[1] as { headers?: Record<string, string> } | undefined;
          last = { keyed: Boolean(options?.headers?.['Idempotency-Key']) };
          return Reflect.apply(method, target, args) as unknown;
        };
      },
    });
    try {
      return { ok: true, value: await send(headers, client) } as const;
    } catch (error) {
      if (!confirmedRefusal(error, last)) throw error;
      return { ok: false, error } as const;
    }
  });
  if (!receipt.value.ok) {
    await receipt.acknowledge?.();
    throw receipt.value.error;
  }
  return { value: receipt.value.value, acknowledge: receipt.acknowledge };
}
