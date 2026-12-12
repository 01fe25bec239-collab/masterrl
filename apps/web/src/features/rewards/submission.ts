import { ProblemError } from '@mrl/api-client';
import { submitOnce } from '../models/submission';
import { canRetryTrainingAction } from '../training/actions';

// Only these conflicts confirm the artifact or reward operation was refused.
const refused = new Set([
  'MRL-CONFLICT-190',
  'MRL-CONFLICT-290',
  'MRL-STATE-290',
  'MRL-STATE-291',
  'MRL-STATE-292',
]);

/** Keep the original request key on uncertain outcomes. Release a recorded refusal. */
export async function submitReward<T>(
  scope: string,
  body: unknown,
  send: (headers: Record<string, string>) => Promise<T>,
) {
  const receipt = await submitOnce(scope, body, async (headers) => {
    try {
      return { ok: true, value: await send(headers) } as const;
    } catch (error) {
      if (
        canRetryTrainingAction(error) ||
        (error instanceof ProblemError &&
          (error.status === 401 ||
            error.status === 403 ||
            (error.status === 409 && !refused.has(error.code ?? ''))))
      )
        throw error;
      return { ok: false, error } as const;
    }
  });
  if (!receipt.value.ok) {
    await receipt.acknowledge?.();
    throw receipt.value.error;
  }
  return { value: receipt.value.value, acknowledge: receipt.acknowledge };
}
