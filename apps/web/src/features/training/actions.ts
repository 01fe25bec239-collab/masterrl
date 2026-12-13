import { ProblemError } from '@mrl/api-client';
import { submitOnce } from '../models/submission';

/**
 * Keep the key while the request may have committed: a lost or unreadable reply, a 5xx, or an
 * answer the core gives before it looks up the key (401 sign-in, 429 rate limit, 403/404 access
 * checks in the action handlers). MRL-IDEM-001 means the original is still running; a 409 with
 * no readable code may be that answer. Other 4xx come after the lookup and are final.
 */
export function canRetryTrainingAction(error: unknown) {
  return (
    !(error instanceof ProblemError) ||
    error.status >= 500 ||
    [401, 403, 404, 429].includes(error.status) ||
    (error.status === 409 && (error.code === undefined || error.code === 'MRL-IDEM-001'))
  );
}

/** Preserve the key if the request may have committed without an answer. */
export async function submitTrainingAction<T>(
  scope: string,
  send: (headers: Record<string, string>) => Promise<T>,
) {
  const receipt = await submitOnce(scope, {}, async (headers) => {
    try {
      return { ok: true, value: await send(headers) } as const;
    } catch (error) {
      if (canRetryTrainingAction(error)) throw error;
      return { ok: false, error } as const;
    }
  });
  if (!receipt.value.ok) {
    await receipt.acknowledge?.();
    throw receipt.value.error;
  }
  return { value: receipt.value.value, acknowledge: receipt.acknowledge };
}
