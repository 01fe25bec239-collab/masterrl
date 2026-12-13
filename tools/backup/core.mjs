import { randomUUID } from 'node:crypto';
import { readFileSync } from 'node:fs';

// Never send the desktop launch secret to a hostname, proxy, redirect or team core.
export function solo({ MRL_SERVER: origin, MRL_LAUNCH_SECRET, MRL_SECRET_FILE } = process.env) {
  if (!/^http:\/\/127\.0\.0\.1:[1-9]\d{0,4}$/.test(origin) || !new URL(origin).port)
    throw Error('Set MRL_SERVER to http://127.0.0.1 and the Solo API port.');
  return async (path, method = 'GET', body, timeout = 15000, stream = false) => {
    const secret = MRL_SECRET_FILE
      ? readFileSync(MRL_SECRET_FILE, 'utf8').trim()
      : MRL_LAUNCH_SECRET;
    if (!secret) throw Error('Set MRL_SECRET_FILE to the desktop launch-secret file.');
    const response = await fetch(origin + '/api/v1/' + path, {
      method,
      redirect: 'error',
      signal: AbortSignal.timeout(timeout),
      headers: {
        'x-mrl-launch-secret': secret,
        ...(body && { 'content-type': 'application/json' }),
        ...(method === 'POST' && { 'idempotency-key': 'release:' + randomUUID() }),
      },
      body: JSON.stringify(body),
    });
    if (!response.ok)
      throw Error(
        'Solo request failed (HTTP ' + response.status + '). Check the core before retrying.',
      );
    return stream ? response.body : response.json();
  };
}
