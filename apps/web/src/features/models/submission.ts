import { useMutation } from '@tanstack/react-query';
import { useEffect, useEffectEvent } from 'react';
import { getPrefs } from '../../app/prefs';

type Receipt<T> = { value: T; acknowledge?: () => Promise<void> };

export function withStorageLock<T>(key: string, action: () => T): Promise<T> {
  return 'locks' in navigator ? navigator.locks.request(key, action) : Promise.resolve(action());
}

/** Keep the key until the UI accepts the result. Replay reads the result from the server. */
export async function submitOnce<T>(
  scope: string,
  body: unknown,
  send: (headers: Record<string, string>) => Promise<T>,
  work?: 'reuse' | 'new',
): Promise<Receipt<T>> {
  const serialized = JSON.stringify([scope, body], (_, value: unknown) =>
    value && typeof value === 'object' && !Array.isArray(value)
      ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)))
      : value,
  );
  const digest = new Uint8Array(
    await crypto.subtle.digest('SHA-256', new TextEncoder().encode(serialized)),
  );
  const key = 'mrl.pending.' + Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');
  const id = await withStorageLock(key, () => {
    const pending = (work !== 'new' && localStorage.getItem(key)) || crypto.randomUUID();
    localStorage.setItem(key, pending);
    return pending;
  });
  return {
    value: await send({ 'Idempotency-Key': id }),
    acknowledge: work
      ? undefined
      : () =>
          withStorageLock(key, () => {
            if (localStorage.getItem(key) === id) localStorage.removeItem(key);
          }),
  };
}

/** Accept a response only in the mounted view that started the request. */
export function useRegistrySubmission<T, Input>(
  submit: (input: Input) => Promise<Receipt<T>>,
  destination?: (result: T) => string | undefined,
) {
  const mutation = useMutation({
    mutationFn: async ({
      input,
      origin,
      scope,
    }: {
      input: Input;
      origin: string;
      scope: string;
    }) => ({
      ...(await submit(input)),
      origin,
      scope,
    }),
  });
  const accept = useEffectEvent((receipt: Receipt<T> & { origin: string; scope: string }) => {
    if (
      window.location.hash !== receipt.origin ||
      JSON.stringify(getPrefs().scope) !== receipt.scope
    )
      return;
    const next = destination?.(receipt.value);
    if (next) window.location.hash = next;
    void receipt.acknowledge?.();
  });
  useEffect(() => {
    if (mutation.data) accept(mutation.data);
  }, [mutation.data]);

  return {
    data: mutation.data?.value,
    error: mutation.error,
    isPending: mutation.isPending,
    mutate: (input: Input) => {
      mutation.mutate({
        input,
        origin: window.location.hash,
        scope: JSON.stringify(getPrefs().scope),
      });
    },
  };
}
