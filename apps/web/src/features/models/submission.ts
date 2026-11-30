/** Keep the same request key across retries until the server acknowledges the change. */
export async function submitOnce<T>(
  scope: string,
  body: unknown,
  send: (headers: Record<string, string>) => Promise<T>,
) {
  const bytes = new TextEncoder().encode(JSON.stringify([scope, body]));
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  const key = 'mrl.pending.' + Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');
  const id = localStorage.getItem(key) ?? crypto.randomUUID();
  localStorage.setItem(key, id);
  const result = await send({ 'Idempotency-Key': id });
  localStorage.removeItem(key);
  return result;
}
