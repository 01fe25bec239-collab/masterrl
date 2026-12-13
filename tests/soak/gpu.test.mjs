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
