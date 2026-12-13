import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import * as core from '../../tools/backup/core.mjs';

const run = promisify(execFile);
async function listen(t, handler) {
  const server = createServer(handler);
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  t.after(() => server.close());
  return 'http://127.0.0.1:' + server.address().port;
}
for (const sdk of [false, true])
  test((sdk ? 'Python child' : 'Solo CLI') + ' bypasses environment proxies', async (t) => {
    let intercepted = false;
    const origin = await listen(t, (req, res) =>
      res.end(JSON.stringify(req.headers['x-mrl-launch-secret'] === 'example')),
    );
    const proxy = await listen(t, (_req, res) => {
      intercepted = true;
      res.end('false');
    });
    const env = {
      ...process.env,
      MRL_SERVER: origin,
      MRL_LAUNCH_SECRET: 'example',
      NO_PROXY: '',
      no_proxy: '',
      HTTP_PROXY: proxy,
      http_proxy: proxy,
      ALL_PROXY: proxy,
      NODE_USE_ENV_PROXY: '1',
    };
    const { stdout } = sdk
      ? await run(
          'python3',
          [
            '-c',
            `import os, urllib.request as u
r=u.Request(os.environ['MRL_SERVER'],headers={'x-mrl-launch-secret': os.environ['MRL_LAUNCH_SECRET']})
print(u.urlopen(r).read().decode())`,
          ],
          { env: core.childEnv(env) },
        )
      : await run(
          process.execPath,
          [
            '--input-type=module',
            '-e',
            "import {solo} from './tools/backup/core.mjs'; console.log(await solo()('desktop/state'))",
          ],
          { env },
        );
    assert.equal(intercepted, false);
    assert.equal(stdout.trim(), 'true');
  });
test('header validation never echoes malformed credentials', async () => {
  for (const secret of ['private-value\nsecond', 'private-value\t', 'private-value\x7f']) {
    await assert.rejects(
      run(process.execPath, ['tools/backup/backup.mjs', 'list'], {
        env: { MRL_SERVER: 'http://127.0.0.1:9', MRL_LAUNCH_SECRET: secret },
      }),
      (e) => !e.stderr.includes('private-value') && /launch.secret/i.test(e.stderr),
    );
  }
});

test('metadata commands never inherit proxy or Solo credentials', () => {
  const source = readFileSync('tools/gpu-session/run.mjs', 'utf8');
  assert.match(source, /execFileSync\('git',[^;]+childEnv\(process.env, false\)/);
  const env = core.childEnv(
    { HtTp_PrOxY: 'test', ALL_PROXY: 'test', MRL_SECRET_FILE: 'x', MRL_LAUNCH_SECRET: 'example' },
    false,
  );
  assert.deepEqual(env, { NO_PROXY: '127.0.0.1,localhost', no_proxy: '127.0.0.1,localhost' });
});
