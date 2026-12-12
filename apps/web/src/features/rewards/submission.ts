import { submitOnce } from '../models/submission';
import { canRetryTrainingAction } from '../training/actions';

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
