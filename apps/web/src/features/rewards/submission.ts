import { ProblemError } from '@mrl/api-client';
import { createMrlClient, type MrlApiClient } from '@mrl/api-client/generated/mrl-api-v1';
import { getSession, proxiedFetch } from '../../app/session';
import { API_URL, MOCK_TOKEN, mocksEnabled } from '../../lib/api';
import { submitOnce } from '../models/submission';

// Only these conflicts confirm the artifact or reward operation was refused.
const confirmedConflicts = new Set([
  'MRL-CONFLICT-110',
  'MRL-CONFLICT-170',
  'MRL-CONFLICT-190',
  'MRL-CONFLICT-290',
  'MRL-RWD-147',
  'MRL-STATE-170',
  'MRL-STATE-290',
  'MRL-STATE-291',
  'MRL-STATE-292',
]);

function confirmedRefusal(error: unknown, response?: Response) {
  if (!(error instanceof ProblemError)) return false;
  const status = response?.status ?? error.status;
  if (status < 400 || status >= 500) return false;
  if (response?.headers.get('idempotent-replayed') === 'true') return true;
  // Access checks can hide a committed result before the server looks up the key.
  if (status === 409) return confirmedConflicts.has(error.code ?? '');
  return ![401, 403, 404, 429].includes(status);
}

/** Keep the original request key on uncertain outcomes. Release a recorded refusal. */
export async function submitReward<T>(
  scope: string,
  body: unknown,
  send: (headers: Record<string, string>, client: MrlApiClient) => Promise<T>,
) {
  const receipt = await submitOnce(scope, body, async (headers) => {
    // ProblemError omits headers. Capture only this call's response before the client parses it.
    const connection = await getSession().desktop?.core.connection();
    const transport = connection ? proxiedFetch(connection.proxyOrigin) : globalThis.fetch;
    let response: Response | undefined;
    const client = createMrlClient({
      baseUrl: API_URL,
      token:
        connection?.token ?? import.meta.env.VITE_MRL_API_TOKEN ?? (mocksEnabled ? MOCK_TOKEN : ''),
      fetch: async (input, init) => {
        response = await transport(input, init);
        return response;
      },
    });
    try {
      return { ok: true, value: await send(headers, client) } as const;
    } catch (error) {
      if (!confirmedRefusal(error, response)) throw error;
      return { ok: false, error } as const;
    }
  });
  if (!receipt.value.ok) {
    await receipt.acknowledge?.();
    throw receipt.value.error;
  }
  return { value: receipt.value.value, acknowledge: receipt.acknowledge };
}
