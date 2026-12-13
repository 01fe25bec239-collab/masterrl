import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { solo } from '../../tools/backup/core.mjs';
import { backup } from '../../tools/backup/backup.mjs';
import { soak } from '../../tools/soak/run.mjs';
import { verify } from '../../tools/upgrade/live.mjs';

const tmp = (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'mrl-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return join(dir, 'result');
};
test('never forward a launch secret off loopback', () => {
  for (const url of [
    'https://example.org',
    'http://127.0.0.1:4@host',
    'http://localhost:3000',
    'http://127.0.0.1:5/',
  ])
    assert.throws(() => solo({ MRL_SERVER: url }));
});
test('unsafe restores stop before writing', async () => {
  const name = 'masterrl-20261212T123456123Z-manual.dump';
  const call = async (path, method) => {
    assert.equal(method, undefined);
    return path.endsWith('activity') ? { running: [{}] } : { items: [{ name }] };
  };
  for (const args of [
    [name],
    ['../' + name, '--replace'],
    ['masterrl-20251212T123456123Z-daily.dump', '--replace'],
    [name, '--replace'],
  ])
    await assert.rejects(backup(call, ['restore', ...args]), /Use list|Choose|Wait/);
});
test('a failed sample is recorded without leaking errors or stopping the next sample', async (t) => {
  const file = tmp(t);
  let dropped = false;
  await assert.rejects(
    soak(
      async () => {
        if (!dropped) {
          dropped = true;
          throw Error('secret');
        }
        return { running: [], bundled_database: true };
      },
      file,
      2,
      1,
    ),
    /failed samples/,
  );
  const lines = readFileSync(file, 'utf8');
  assert.doesNotMatch(lines, /secret/);
  const [first, second] = lines
    .trim()
    .split('\n')
    .map((s) => JSON.parse(s));
  assert.ok(first.failed);
  assert.equal(second.running, 0);
  await assert.rejects(
    soak(() => {}, file, 1, 1),
    /EEXIST/,
  );
});
test('upgrade receipt requires checkpoint and backup and the same running jobs', async (t) => {
  const file = tmp(t);
  const job = { job_id: 'a', run_id: 'run_a', state: 'RUNNING' };
  const result = {
    version: '0.1.0',
    data_dir: 'solo',
    running: [job],
    backup: 'b',
    ready: true,
    items: [{ name: 'b' }],
    checkpoints: [],
  };
  const saved = { id: 'c', state: 'COMMITTED', step: 12, run_id: 'run_a' };
  const readyAt = Date.parse('2026-12-13T01:02:03Z');
  const later = {
    ...saved,
    id: 'd',
    step: 14,
    created_at: '2026-12-13T01:02:04Z',
    committed_at: '2026-12-13T01:02:08Z',
  };
  let latest = 'c';
  const call = async (path) =>
    path === 'checkpoints/c'
      ? saved
      : path === 'checkpoints/d'
        ? later
        : path === 'runs/run_a'
          ? { latest_committed_checkpoint_id: latest }
          : result;
  const metadata = tmp(t);
  const setVersion = (version, failed) =>
    writeFileSync(metadata, JSON.stringify({ version, failed, readyAt }));
  setVersion('1.0.0-rc.2');
  await assert.rejects(verify(call, 'before', file, metadata), /Stop/);
  result.checkpoints.push({ ...job, outcome: 'committed', checkpoint_id: 'c' });
  await verify(call, 'before', file, metadata);
  await assert.rejects(verify(call, 'after', file, metadata), /newer/);
  setVersion('1.0.0-rc.1');
  await assert.rejects(verify(call, 'after', file, metadata), /newer/);
  setVersion('1.0.0-rc.2', '1.0.0');
  await assert.rejects(verify(call, 'after', file, metadata), /recovery/);
  setVersion('1.0.0');
  await assert.rejects(verify(call, 'after', file, metadata), /progress/);
  latest = 'd';
  saved.state = 'CORRUPT';
  await assert.rejects(verify(call, 'after', file, metadata), /checkpoint/);
  saved.state = 'COMMITTED';
  later.run_id = 'run_b';
  await assert.rejects(verify(call, 'after', file, metadata), /progress/);
  later.run_id = 'run_a';
  // The new core can finish a pending commit staged by the old core without training.
  for (const field of ['created_at', 'committed_at']) {
    const valid = later[field];
    for (const at of ['2026-12-13T01:01:57Z', null, 'bad', '2026-12-13T01:02:03Z']) {
      later[field] = at;
      await assert.rejects(verify(call, 'after', file, metadata), /progress/);
    }
    later[field] = valid;
  }
  await verify(call, 'after', file, metadata);
  job.job_id = 'other';
  await assert.rejects(verify(call, 'after', file, metadata), /missing/);
});

test('a healthy but idle desktop cannot pass the laptop soak', async (t) => {
  const call = async () => ({ bundled_database: true, running: [{ state: 'QUEUED' }] });
  await assert.rejects(soak(call, tmp(t), 1, 1, true), /failed samples/);
});

test('late response cannot hide the final partial sampling interval', async (t) => {
  const file = tmp(t);
  await assert.rejects(
    soak(
      async (path) => {
        if (path === 'desktop/state') await new Promise((resolve) => setTimeout(resolve, 3050));
        return { bundled_database: true, running: [] };
      },
      file,
      3,
      2,
    ),
    /failed samples/,
  );
  assert.equal(JSON.parse(readFileSync(file, 'utf8').trim().split('\n')[1]).missed, true);
});
