// Exercise the installed binary, with a fresh database and no developer core override.
import { _electron as electron, expect } from '@playwright/test';
import assert from 'node:assert/strict';
import {
  mkdtempSync,
  mkdirSync,
  rmSync,
  writeFileSync,
  existsSync,
  readFileSync,
  readdirSync,
  createReadStream,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createServer } from 'node:http';
import { once } from 'node:events';
import { smokeLogs } from './smoke-logs.js';

const [exe, action] = process.argv.slice(2);
const update = action === '--update';
const resume = action === '--resume';
const home = update || resume ? process.argv[4] : mkdtempSync(join(tmpdir(), 'mrl-first-'));
const feed = createServer();
let desktop, coreStatus;
let stderr = '';
try {
  const env = {
    ...process.env,
    MRL_USER_DATA: join(home, 'app'),
    MRL_CORE_CONFIG: join(home, 'core.toml'),
    MRL_AGENT_CONFIG: join(home, 'agent.toml'),
    MRL_NO_PROTOCOL_REGISTER: '1',
    MRL_SMOKE_LOGS: '1',
    HOME: home,
    XDG_CACHE_HOME: join(home, 'cache'),
  };
  delete env.ELECTRON_RUN_AS_NODE;
  const previousBackup = () =>
    readdirSync(join(home, 'pg/backups')).find((f) => f.endsWith('-before-update.dump'));
  if (resume) {
    assert.equal(
      JSON.parse(readFileSync(join(home, 'app/core/last-good.json'))).version,
      '1.0.0-rc.1',
    );
    assert.ok(previousBackup());
  } else {
    mkdirSync(env.MRL_USER_DATA);
    writeFileSync(
      env.MRL_CORE_CONFIG,
      '[keychain]\nbackend="file"\n[pgbundle]\ndata_dir=' + JSON.stringify(join(home, 'pg')) + '\n',
    );
    writeFileSync(
      join(env.MRL_USER_DATA, 'desktop-settings.json'),
      JSON.stringify({ closeToTray: false, checkForUpdates: false }),
    );
  }
  if (update) {
    const dir = resolve('release/candidate');
    const manifest = JSON.parse(readFileSync(join(dir, 'latest-linux.yml'), 'utf8'));
    const image = manifest.files.find((f) => f.url.endsWith('.AppImage')).url;
    feed.on('request', (req, res) => {
      const url = req.url.split('?')[0];
      if (url === '/latest-linux.yml')
        return res.end(JSON.stringify({ ...manifest, stagingPercentage: 100 }));
      if (url === '/' + image) return createReadStream(join(dir, image)).pipe(res);
      res.writeHead(404).end();
    });
    feed.listen(0, '127.0.0.1');
    await once(feed, 'listening');
    env.MRL_SMOKE_FEED = 'http://127.0.0.1:' + feed.address().port + '/';
    env.APPIMAGE_EXTRACT_AND_RUN = '1';
  }
  desktop = await electron.launch({ executablePath: resolve(exe), env, timeout: 120000 });
  desktop.process().stderr?.on('data', (chunk) => {
    stderr = (stderr + chunk).slice(-16384);
  });
  const page = await desktop.firstWindow({ timeout: 120000 });
  await expect
    .poll(
      async () => {
        coreStatus = await page.evaluate(() => globalThis.mrl?.core.status());
        return coreStatus?.phase;
      },
      { timeout: 120000 },
    )
    .toBe('ready');
  assert.equal(
    await page.evaluate(() => globalThis.mrl.app.getVersion()),
    update ? '1.0.0-rc.1' : '1.0.0-rc.2',
  );
  assert.ok(existsSync(join(home, 'pg/pgdata/PG_VERSION')));
  assert.equal(
    JSON.parse(readFileSync(join(home, 'app/core/last-good.json'))).version,
    update ? '1.0.0-rc.1' : '1.0.0-rc.2',
  );
  if (resume) assert.ok(previousBackup());
  const resources = await desktop.evaluate(() => process.resourcesPath);
  for (const item of [
    'bin/guidance/catalog.json',
    'legal/NOTICE',
    'legal/sbom.cdx.json',
    'app-update.yml',
  ])
    assert.ok(existsSync(join(resources, item)), item);
  const components = JSON.parse(readFileSync(join(resources, 'legal/sbom.cdx.json'))).components;
  const notice = readFileSync(join(resources, 'legal/NOTICE'), 'utf8');
  for (const name of ['core-foundation-sys', 'linux-raw-sys', 'windows-sys']) {
    assert.ok(
      components.some((c) => c.name === name),
      name,
    );
    assert.ok(notice.includes(name + ' '), name);
  }
  assert.equal(await page.evaluate(() => typeof globalThis.require), 'undefined');
  if (update) {
    const status = await page.evaluate(() => globalThis.mrl.update.check());
    assert.equal(status.phase, 'available', JSON.stringify(status));
    const closed = once(desktop, 'close');
    await page.evaluate(() => globalThis.mrl.update.install()).catch(() => null);
    await Promise.race([
      closed,
      new Promise((_, reject) =>
        setTimeout(() => reject(Error('Update did not quit')), 120000).unref(),
      ),
    ]);
    assert.ok(readdirSync(join(home, 'pg/backups')).some((f) => f.endsWith('-before-update.dump')));
    desktop = null;
  }
  console.log('Passed first run', exe);
} catch (error) {
  console.error(smokeLogs(home, coreStatus, stderr));
  throw error;
} finally {
  try {
    await desktop?.close();
  } finally {
    feed.close();
    if (!update && !resume) rmSync(home, { recursive: true, force: true, maxRetries: 5 });
  }
}
