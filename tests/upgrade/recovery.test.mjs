import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, rmSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { remember, recover } from '../../apps/desktop/scripts/recovery.js';

test('rollback is version-specific, persistent and requires confirmed database restore and intact core', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'mrl-recovery-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const dir = join(root, 'core'),
    exe = join(root, 'mrl-server');
  writeFileSync(exe, 'old');
  remember(dir, '1', exe);
  writeFileSync(exe, 'new');
  for (const message of [
    '',
    'MRL-INTERNAL-111',
    'MRL-INTERNAL-111; putting back the backup also failed: error',
  ])
    assert.equal(recover(dir, '2', exe, message), exe);
  const fallback = recover(
    dir,
    '2',
    exe,
    'MRL-INTERNAL-111; the database was put back from the backup /backup/b.dump\n',
  );
  assert.equal(readFileSync(fallback, 'utf8'), 'old');
  assert.equal(recover(dir, '2', exe), fallback);
  assert.equal(recover(dir, '3', exe), exe);
  writeFileSync(fallback, 'truncated');
  assert.equal(recover(dir, '2', exe), exe);
});
