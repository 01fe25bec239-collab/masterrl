import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, rmSync, writeFileSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { feed } from '../../tools/release/feed.mjs';

test('feeds include both Mac architectures and checksums, rejecting incomplete or mixed releases', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'mrl-feed-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const file = 'MasterRL-1.0.0-rc.2-mac-';
  for (const target of ['x64.dmg', 'x64.zip', 'arm64.dmg'])
    writeFileSync(join(dir, file + target), target);
  await assert.rejects(feed(dir, 20, ['mac']), /Missing/);
  writeFileSync(join(dir, file + 'arm64.zip'), 'arm64.zip');
  for (const p of [-1, 101, 3.5, NaN]) await assert.rejects(feed(dir, p, ['mac']), /rollout/);
  await feed(dir, 20, ['mac']);
  const data = JSON.parse(readFileSync(join(dir, 'latest-mac.yml')));
  assert.equal(data.stagingPercentage, 20);
  assert.equal(data.files.length, 4);
  assert.equal(data.files[0].sha512, createHash('sha512').update('arm64.zip').digest('base64'));
  assert.match(
    readFileSync(join(dir, 'SHA256SUMS'), 'utf8'),
    new RegExp(createHash('sha256').update('x64.zip').digest('hex')),
  );
  writeFileSync(join(dir, 'MasterRL-0.9.0-win-x64.exe'), 'previous');
  await assert.rejects(feed(dir, 20, ['mac']), /exactly one/);
});
