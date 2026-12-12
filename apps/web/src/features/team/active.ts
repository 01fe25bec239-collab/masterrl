import { createApiClient, type ClientOptions } from '@mrl/api-client';
import { createMrlClient } from '@mrl/api-client/generated/mrl-api-v1';
import { getSession, proxiedFetch, type Schemas, type Session } from '../../app/session/session';
import { API_URL, connectApi, MOCK_TOKEN, mocksEnabled } from '../../lib/api';

const selected = new WeakMap<Session, { address: string; solo: Session['client'] }>();
export function activeAddress() {
  return selected.get(getSession())?.address;
}

/** Local setup and copy sources stay on this computer even in a team workspace. */
export function soloClient() {
  const session = getSession();
  return selected.get(session)?.solo ?? session.client;
}

/** Capture one target for all calls in an upload, even across a workspace switch. */
export function uploadTarget() {
  const { client, desktop } = getSession();
  const address = activeAddress();
  return {
    client,
    address,
    sendPart: async (id: string, n: number, bytes: Blob) => {
      const connection = desktop
        ? await desktop.core.connection()
        : {
            proxyOrigin: API_URL,
            token: import.meta.env.VITE_MRL_API_TOKEN ?? (mocksEnabled ? MOCK_TOKEN : ''),
          };
      const path = '/uploads/' + encodeURIComponent(id) + '/parts/' + String(n);
      const target = address
        ? '/team/workspace' + path + '?address=' + encodeURIComponent(address)
        : path;
      return fetch(connection.proxyOrigin + '/api/v1' + target, {
        method: 'PUT',
        headers: {
          Authorization: 'Bearer ' + connection.token,
          'Content-Type': 'application/octet-stream',
        },
        body: bytes,
        redirect: 'error',
      });
    },
  };
}

async function encode(blob: Blob) {
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let text = '';
  for (let i = 0; i < bytes.length; i += 8192)
    text += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(text);
}
function teamFetch(address: string, local: typeof fetch): typeof fetch {
  return async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    // Account, profile, onboarding and team management belong to the local desktop.
    if (
      /^\/api\/v1\/(auth|sync|desktop|team|health)(\/|$)/.test(url.pathname) ||
      url.pathname === '/api/v1/me'
    )
      return local(input, init);
    const headers = new Headers(init?.headers);
    const binary = init?.body instanceof Blob;
    const body =
      init?.body instanceof Blob
        ? await encode(init.body)
        : typeof init?.body === 'string'
          ? init.body
          : undefined;
    const request: Schemas['TeamRequest'] = {
      address,
      method: init?.method ?? 'GET',
      path: url.pathname + url.search,
      body,
      binary,
      idempotency_key: headers.get('idempotency-key'),
      last_event_id: headers.get('last-event-id'),
      if_match: headers.get('if-match'),
      range: headers.get('range'),
    };
    const auth = headers.get('authorization');
    return local(new URL('/api/v1/team/workspace', url), {
      method: 'POST',
      signal: init?.signal,
      headers: { 'content-type': 'application/json', ...(auth ? { authorization: auth } : {}) },
      body: JSON.stringify(request),
    });
  };
}

/** Switch both typed requests and raw streaming calls together, after verifying membership. */
export async function switchWorkspace(address?: string) {
  const session = getSession();
  if (address) {
    const result = await session.client.POST('/api/v1/team/desktop', { body: { address } });
    if (result.identity?.address !== address) throw new Error('Check your team membership.');
  }
  const desktop = session.desktop ? await session.desktop.core.connection() : undefined;
  const local = desktop ? proxiedFetch(desktop.proxyOrigin) : globalThis.fetch.bind(globalThis);
  const options: ClientOptions = {
    baseUrl: desktop ? 'http://127.0.0.1:1' : API_URL,
    token: desktop?.token ?? import.meta.env.VITE_MRL_API_TOKEN ?? (mocksEnabled ? MOCK_TOKEN : ''),
    fetch: address ? teamFetch(address, local) : local,
  };
  const solo = soloClient();
  session.client = createMrlClient(options);
  connectApi(createApiClient(options));
  if (address) selected.set(session, { address, solo });
  else selected.delete(session);
}
