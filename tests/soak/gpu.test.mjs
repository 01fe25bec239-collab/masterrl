import assert from 'node:assert/strict';
import { test } from 'node:test';
import { command, doctors } from '../../tools/gpu-session/run.mjs';
test('require working GPUs and a measured link before starting the suite', async () => {
  const items = ['a', 'b'].map((id) => ({ id, status: 'ONLINE', gpu_count: 1 }));
  const report = { can: ['sft'], checks: [] };
  const link = { id: 'link', state: 'DONE', result: { ready: false } };
  const call = async (path) =>
    path === 'machines' ? { items } : path.endsWith('doctor/run') ? { report } : link;
  await assert.rejects(doctors(call, ['a', 'a']), /different/);
  await assert.rejects(doctors(call, ['a', 'b']), /Link Doctor/);
  link.result.ready = true;
  const nodes = await doctors(call, ['a', 'b']);
  assert.equal(nodes[0].linkCheck, 'link');
  assert.throws(() => command('../wave-10', nodes, 'dir'), /supported wave/);
  report.checks.push({ outcome: 'fail' });
  await assert.rejects(doctors(call, ['a']), /Environment Doctor/);
  items[0].status = 'OFFLINE';
  await assert.rejects(doctors(call, ['a']), /online GPU/);
});

import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

test(
  'show unplug and unterminated reconnect prompts, forward Enter and redact the log',
  { timeout: 10000 },
  async (t) => {
    const dir = mkdtempSync(join(tmpdir(), 'mrl-prompts-'));
    t.after(() => rmSync(dir, { recursive: true, force: true }));
    const log = join(dir, 'log');
    const python = `print("Unplug B now.",flush=True)
input("Reconnect B and pass Link Doctor again. Press Enter when both agents are online. ")
print("continued hidden-value")`;
    const runner = spawn(process.execPath, [
      '--input-type=module',
      '-e',
      `
    import {runSuite} from './tools/gpu-session/run.mjs';
    process.exitCode=await runSuite(['python3','-c',${JSON.stringify(python)}],process.env,${JSON.stringify(log)},['hidden-value']);
  `,
    ]);
    t.after(() => runner.kill());
    let output = '';
    runner.stdout.on('data', (chunk) => {
      output += chunk;
      if (output.includes('Press Enter') && !runner.stdin.writableEnded) runner.stdin.end('\n');
    });
    assert.equal((await once(runner, 'close'))[0], 0);
    for (const text of [output, readFileSync(log, 'utf8')]) {
      assert.match(text, /Unplug B now\.[\s\S]*Reconnect B[\s\S]*continued/);
      assert.doesNotMatch(text, /hidden-value/);
    }
  },
);

test('soak requires an idle preflight and waits for work after Link Doctor', async () => {
  const { prepareSoak } = await import('../../tools/gpu-session/run.mjs');
  const order = [];
  let running = true;
  const call = async (path) => {
    order.push(path);
    if (path === 'desktop/activity') return { running: running ? [{ state: 'RUNNING' }] : [] };
    if (path === 'machines')
      return { items: ['a', 'b'].map((id) => ({ id, status: 'ONLINE', gpu_count: 1 })) };
    if (path.endsWith('doctor/run')) return { report: { can: ['train'], checks: [] } };
    if (path === 'machines/link-checks') return { state: 'DONE', result: { ready: true } };
    throw Error(path);
  };
  await assert.rejects(prepareSoak(call, ['a', 'b']), /idle/);
  assert.deepEqual(order, ['desktop/activity']);
  running = false;
  const chosen = await prepareSoak(call, ['a', 'b'], async () => {
    order.push('start');
    running = true;
  });
  assert.equal(chosen.length, 2);
  assert.deepEqual(order.slice(-3), ['machines/link-checks', 'start', 'desktop/activity']);
});
