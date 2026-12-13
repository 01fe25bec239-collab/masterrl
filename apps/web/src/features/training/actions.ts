import { ProblemError } from '@mrl/api-client';
import { submitOnce } from '../models/submission';

/**
 * The core signs in (401) and rate-limits (429) before it looks up the key, so those answers are
 * not stored and may hide a committed request. Every other 4xx comes after the lookup: the core
 * stores it and returns it on each retry with that key, so it is final.
 */
export function canRetryTrainingAction(error: unknown) {
  return (
    !(error instanceof ProblemError) ||
    error.status >= 500 ||
    error.status === 401 ||
    error.status === 429 ||
    error.code === 'MRL-IDEM-001'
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
