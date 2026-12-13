import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, rmSync, readFileSync, mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { createHash } from 'node:crypto';
import { protectImage } from '../../apps/desktop/scripts/appimage.js';
import { installedImage, remember, recover } from '../../apps/desktop/scripts/recovery.js';

const restored = 'MRL-INTERNAL-111; the database was put back from the backup /backup/b.dump\n';
test('only a confirmed database restore reverts the complete release across restarts', (t) => {
  const home = mkdtempSync(join(tmpdir(), 'mrl-recovery-'));
  t.after(() => rmSync(home, { recursive: true, force: true }));
  const dir = join(home, 'core'),
    app = join(home, 'release'),
    exe = join(app, 'MasterRL');
  mkdirSync(join(app, 'resources'), { recursive: true });
  const files = [
    'MasterRL',
    'resources/app.asar',
    'resources/postgres',
    'resources/mrl-server',
    'resources/agent',
  ];
  for (const file of files) writeFileSync(join(app, file), 'old ' + file);
  remember(dir, '1', exe, app);
  for (const file of files) writeFileSync(join(app, file), 'new ' + file);
  for (const message of [
    '',
    'MRL-INTERNAL-111',
    'MRL-INTERNAL-111; putting back the backup also failed: error',
  ])
    assert.equal(recover(dir, '2', exe, message), exe);
  const fallback = recover(dir, '2', exe, restored);
  for (const file of files)
    assert.equal(readFileSync(join(dirname(fallback), file), 'utf8'), 'old ' + file);
  assert.equal(recover(dir, '2', exe), fallback);
  assert.equal(recover(dir, '3', exe), exe);
  writeFileSync(join(dirname(fallback), 'resources/postgres'), 'broken');
  assert.throws(() => recover(dir, '2', exe), /Reinstall/);
  rmSync(join(dir, 'last-good.json'));
  assert.throws(() => recover(dir, '2', exe), /Reinstall/);
});
test('without a saved release a failed migration stops even after restart', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'mrl-missing-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  assert.throws(() => recover(dir, '2', 'new', restored), /Reinstall/);
  assert.throws(() => recover(dir, '2', 'new'), /Reinstall/);
});

test('an update from the recovery AppImage replaces the installed image and survives reopening', (t) => {
  const home = mkdtempSync(join(tmpdir(), 'mrl-reinstall-'));
  t.after(() => rmSync(home, { recursive: true, force: true }));
  const dir = join(home, 'core');
  const installed = join(home, 'MasterRL.AppImage');
  const download = join(home, 'candidate');
  writeFileSync(installed, 'v1');
  remember(dir, '1', installed, installed);
  writeFileSync(installed, 'v2');
  const running = recover(dir, '2', installed, restored);
  remember(dir, '1', running, running);
  writeFileSync(download, 'v3');
  const sha512 = createHash('sha512').update('v3').digest('base64');
  const updater = {
    installerPath: download,
    downloadedUpdateHelper: { downloadedFileInfo: { sha512 } },
  };
  let relaunched;
  protectImage(updater, installedImage(dir, running), (path) => (relaunched = path));
  updater.doInstall({ isForceRunAfter: true });
  assert.equal(readFileSync(running, 'utf8'), 'v1');
  assert.equal(relaunched, installed);
  const started = Date.now();
  remember(dir, '3', relaunched, relaunched);
  assert.ok(JSON.parse(readFileSync(join(dir, 'last-good.json'))).readyAt >= started);
  assert.equal(readFileSync(relaunched, 'utf8'), 'v3');
  assert.equal(readFileSync(recover(dir, '3', installed), 'utf8'), 'v3');
});

test('a failed healthy snapshot cannot roll a newer database back to a stale release', (t) => {
  const home = mkdtempSync(join(tmpdir(), 'mrl-stale-'));
  t.after(() => rmSync(home, { recursive: true, force: true }));
  const dir = join(home, 'core');
  const app = join(home, 'app');
  writeFileSync(app, 'v1');
  remember(dir, '1', app, app);
  rmSync(app);
  remember(dir, '2', app, app);
  assert.throws(() => recover(dir, '3', app, restored), /Reinstall/);
  assert.throws(() => recover(dir, '3', app), /Reinstall/);
  assert.equal(JSON.parse(readFileSync(join(dir, 'last-good.json'))).version, '2');
  writeFileSync(app, 'v2');
  remember(dir, '2', app, app);
  assert.equal(readFileSync(recover(dir, '3', app, restored), 'utf8'), 'v2');
});
