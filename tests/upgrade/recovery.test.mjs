import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, rmSync, readFileSync, mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { remember, recover } from '../../apps/desktop/scripts/recovery.js';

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
