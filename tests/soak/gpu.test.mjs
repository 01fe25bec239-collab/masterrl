import assert from 'node:assert/strict';
import { test } from 'node:test';
import { command, doctors, prepareSoak, sample } from '../../tools/gpu-session/run.mjs';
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

function soakSetup() {
  const jobs = ['a', 'b'].map((id) => ({
    id: 'job_' + id,
    run_id: 'run_' + id,
    current_attempt_id: 'att_' + id,
    state: 'RUNNING',
    kind: 'TRAIN',
    resource_request: { roles: [{ role: 'trainer', gpu_count: 1 }] },
  }));
  const placements = jobs.map((job) => ({
    job_id: job.id,
    run_id: job.run_id,
    attempt_id: job.current_attempt_id,
    role: 'trainer',
    state: 'RUNNING',
    kind: 'TRAIN',
  }));
  const reading = { status: 'ONLINE', running_attempts: 1, gpus: [{ memory_used_bytes: 1024 }] };
  const order = [];
  let running = true;
  const call = async (path) => {
    order.push(path);
    if (path === 'desktop/activity') return { running: running ? placements : [] };
    if (path.endsWith('/attempts'))
      return { items: [placements[path === 'machines/a/attempts' ? 0 : 1]] };
    if (path.startsWith('jobs/')) return jobs.find((j) => path === 'jobs/' + j.id);
    if (path.endsWith('/live'))
      return new Response('data: ' + JSON.stringify(reading) + '\n\n').body;
    if (path === 'machines')
      return {
        items: ['a', 'b'].map((id) => ({
          id,
          status: 'ONLINE',
          gpu_count: 1,
          running_attempts: running ? 1 : 0,
        })),
      };
    if (path.endsWith('doctor/run')) return { report: { can: ['train'], checks: [] } };
    if (path === 'machines/link-checks') return { state: 'DONE', result: { ready: true } };
    throw Error(path);
  };
  const begin = () => {
    running = false;
    return prepareSoak(call, ['a', 'b'], async () => {
      order.push('start');
      running = true;
    });
  };
  return { call, begin, order, jobs, placements, reading };
}

test('soak requires an idle preflight and waits for work after Link Doctor', async () => {
  const { call, begin, order } = soakSetup();
  await assert.rejects(prepareSoak(call, ['a', 'b']), /idle/);
  assert.deepEqual(order, ['desktop/activity']);
  const chosen = await begin();
  assert.equal(chosen.length, 2);
  const link = order.indexOf('machines/link-checks');
  assert.ok(link >= 0);
  assert.deepEqual(order.slice(link, link + 4), [
    'machines/link-checks',
    'start',
    'desktop/activity',
    'machines',
  ]);
  assert.deepEqual(
    chosen.map((n) => n.placement.job_id),
    ['job_a', 'job_b'],
  );
});

test('busy CPU attempts on both nodes cannot start a GPU soak', async () => {
  const { begin, jobs, reading } = soakSetup();
  reading.gpus[0].memory_used_bytes = 0;
  for (const job of jobs) job.resource_request.roles[0].gpu_count = 0;
  await assert.rejects(begin(), /GPU/);
});

test('a replacement GPU job, attempt or role cannot keep the soak alive', async () => {
  const { call, begin, placements, jobs } = soakSetup();
  const [node] = await begin();
  await sample(call, node, true);
  placements.reverse();
  await assert.rejects(sample(call, node, true), /workload/);
  placements.reverse();
  placements[0].attempt_id = jobs[0].current_attempt_id = 'att_new';
  await assert.rejects(sample(call, node, true), /workload/);
  placements[0].attempt_id = jobs[0].current_attempt_id = 'att_a';
  placements[0].role = jobs[0].resource_request.roles[0].role = 'rollout';
  await assert.rejects(sample(call, node, true), /workload/);
});

test('a zero GPU reading cannot count toward a soak', async () => {
  const { call, begin, reading } = soakSetup();
  const [node] = await begin();
  const count = node.samples;
  reading.gpus[0].memory_used_bytes = 0;
  await assert.rejects(sample(call, node, true), /GPU/);
  assert.equal(node.samples, count);
});

test('local suites and archived results cannot label a different machine as tested', async () => {
  const { bindWorkload } = await import('../../tools/gpu-session/run.mjs');
  for (const suite of ['wave-08', 'wave-09']) {
    assert.throws(() => bindWorkload(suite, [{ hostname: 'another-machine' }]), /local/);
  }
  const nodes = [{ id: 'a' }, { id: 'b' }];
  for (const ids of [['b', 'a'], ['a', 'x'], undefined]) {
    assert.throws(
      () => bindWorkload('wave-08', nodes, { node_ids: ids, revision: 'a'.repeat(40) }),
      /recorded/,
    );
  }
  assert.equal(
    bindWorkload('wave-08', nodes, { node_ids: ['a', 'b'], revision: 'a'.repeat(40) }),
    'archived',
  );
});
test('isolated measurements come from the executed suite and its actual node', async () => {
  const { measure } = await import('../../tools/gpu-session/run.mjs');
  const node = { hostname: 'mac' };
  const summary = {
    hostname: 'mac',
    ok: true,
    steps: { stack: { node: 'local-session' } },
    numbers: { peak_memory_gib: 3 },
  };
  measure('wave-08', node, summary);
  assert.equal(node.peakBytes, 3 * 2 ** 30);
  assert.equal(node.workloadNode, 'local-session');
  assert.throws(() => measure('wave-07', node, summary), /measurements/);
  const m1 = {
    hostname: 'laptop',
    ok: true,
    steps: { connect: { node: 'ssh-session' } },
    cases: { full: { peak_gib: 2 } },
  };
  assert.throws(() => measure('wave-07', node, m1), /measurements/);
  node.hostname = 'laptop';
  measure('wave-07', node, m1);
  assert.equal(node.peakBytes, 2 * 2 ** 30);
  assert.equal(node.workloadNode, 'ssh-session');
});
