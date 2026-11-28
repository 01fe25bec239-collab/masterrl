/**
 * Keep the same command ID when a response is lost or the app closes mid-request, for as long
 * as the request is the same. The ID is bound to `snapshot` (what the command saves): a
 * different snapshot is a new operation and gets a new ID, so the core never answers it with
 * the receipt of an earlier, different save.
 */
export async function pendingOperation<T>(
  name: string,
  snapshot: string,
  send: (id: string) => Promise<T>,
): Promise<T> {
  const key = `mrl.desktop.pending.${name}`;
  // Only a hash is kept: the snapshot (like the setup profile) stays out of storage.
  const digest = await sha256(snapshot);
  const kept = read(localStorage.getItem(key));
  const id = kept?.snapshot === digest ? kept.id : crypto.randomUUID();
  const entry = JSON.stringify({ id, snapshot: digest });
  localStorage.setItem(key, entry);
  const result = await send(id);
  if (localStorage.getItem(key) === entry) localStorage.removeItem(key);
  return result;
}

async function sha256(text: string): Promise<string> {
  const hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return Array.from(new Uint8Array(hash), (b) => b.toString(16).padStart(2, '0')).join('');
}

function read(raw: string | null): { id: string; snapshot: string } | null {
  if (!raw) return null;
  try {
    const v: unknown = JSON.parse(raw);
    if (
      v &&
      typeof v === 'object' &&
      typeof (v as { id?: unknown }).id === 'string' &&
      typeof (v as { snapshot?: unknown }).snapshot === 'string'
    ) {
      return v as { id: string; snapshot: string };
    }
  } catch {
    // An entry from an older version: start a new operation.
  }
  return null;
}
