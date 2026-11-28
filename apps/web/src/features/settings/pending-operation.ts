/** Keep the same command ID when a response is lost or the app closes mid-request. */
export async function pendingOperation<T>(
  name: string,
  send: (id: string) => Promise<T>,
): Promise<T> {
  const key = `mrl.desktop.pending.${name}`;
  const id = localStorage.getItem(key) ?? crypto.randomUUID();
  localStorage.setItem(key, id);
  const result = await send(id);
  if (localStorage.getItem(key) === id) localStorage.removeItem(key);
  return result;
}
