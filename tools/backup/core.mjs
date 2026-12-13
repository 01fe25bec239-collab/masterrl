import { randomUUID } from 'node:crypto';
import { readFileSync } from 'node:fs';

import { request } from 'node:http';
import { Readable } from 'node:stream';

function launchSecret({ MRL_SECRET_FILE, MRL_LAUNCH_SECRET }) {
  const value = MRL_SECRET_FILE ? readFileSync(MRL_SECRET_FILE, 'utf8') : MRL_LAUNCH_SECRET;
  if (!value || /[^!-~]/.test(value))
    throw Error('Check the desktop launch secret. Use a single line without spaces or controls.');
  return value;
}

export function childEnv(source, needsSolo = true) {
  const env = Object.fromEntries(
    Object.entries(source).filter(([key]) => !/_proxy$/i.test(key) && key !== 'MRL_TOKEN'),
  );
  env.NO_PROXY = env.no_proxy = '127.0.0.1,localhost';
  if (needsSolo) env.MRL_LAUNCH_SECRET = launchSecret(source);
  else {
    delete env.MRL_LAUNCH_SECRET;
    delete env.MRL_SECRET_FILE;
  }
  return env;
}

// Never send the desktop launch secret to a hostname, proxy, redirect or team core.
export function solo({ MRL_SERVER: origin, MRL_LAUNCH_SECRET, MRL_SECRET_FILE } = process.env) {
  if (!/^http:\/\/127\.0\.0\.1:[1-9]\d{0,4}$/.test(origin) || !new URL(origin).port)
    throw Error('Set MRL_SERVER to http://127.0.0.1 and the Solo API port.');
  return async (path, method = 'GET', body, timeout = 15000, stream = false) => {
    const secret = launchSecret({ MRL_SECRET_FILE, MRL_LAUNCH_SECRET });
    // A private Agent bypasses the global environment proxy. HTTP never follows redirects.
    const response = await new Promise((resolve, reject) => {
      const req = request(
        origin + '/api/v1/' + path,
        {
          agent: false,
          method,
          signal: AbortSignal.timeout(timeout),
          headers: {
            'x-mrl-launch-secret': secret,
            ...(body && { 'content-type': 'application/json' }),
            ...(method === 'POST' && { 'idempotency-key': 'release:' + randomUUID() }),
          },
        },
        resolve,
      );
      req.on('error', reject);
      req.end(JSON.stringify(body));
    });
    if (response.statusCode < 200 || response.statusCode >= 300) {
      response.destroy();
      throw Error(
        'Solo request failed (HTTP ' + response.statusCode + '). Check the core before retrying.',
      );
    }
    const result = new Response(Readable.toWeb(response));
    return stream ? result.body : result.json();
  };
}
