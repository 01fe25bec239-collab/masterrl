import assert from 'node:assert/strict';
import { test } from 'vitest';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { smokeLogs } from './smoke-logs.js';

test('failed first run shows the reason and log tails without credentials', (t) => {
  const home = mkdtempSync(join(tmpdir(), 'mrl logs '));
  t.onTestFinished(() => rmSync(home, { recursive: true, force: true }));
  mkdirSync(join(home, 'pg'));
  mkdirSync(join(home, 'app/core'), { recursive: true });
  writeFileSync(
    join(home, 'app/core/core.log'),
    'old line\n' + 'startup\n'.repeat(25) + 'initdb failed: permission denied',
  );
  writeFileSync(
    join(home, 'pg/postgres.log'),
    'postgres://user:hidden@localhost/db\nserver stopped',
  );
  writeFileSync(join(home, 'pg/.initdb-pw'), 'hidden');
  const result = smokeLogs(
    home,
    { phase: 'failed', reason: 'exit 1 (MRL-INTERNAL-112)' },
    'desktop stopped\nMRL_LAUNCH_SECRET=hidden\n' + 'a'.repeat(64),
  );
  assert.match(result, /failed.*MRL-INTERNAL-112/);
  for (const text of ['desktop stopped', 'permission denied', 'server stopped'])
    assert.ok(result.includes(text));
  assert.doesNotMatch(result, /old line|hidden|a{32}/);
});
