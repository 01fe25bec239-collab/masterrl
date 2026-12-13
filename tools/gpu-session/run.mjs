#!/usr/bin/env node
import { execFileSync, spawn } from 'node:child_process';
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
  appendFileSync,
} from 'node:fs';
import { tmpdir, hostname } from 'node:os';
import { dirname, join } from 'node:path';
import { parseArgs } from 'node:util';
import { setTimeout as wait } from 'node:timers/promises';
import { solo, childEnv } from '../backup/core.mjs';

function required(key) {
  const value = process.env[key];
  if (!value || value.startsWith('-')) throw Error('Set ' + key + ' before starting.');
  return value;
}

function nodeId(name) {
  return process.env['MRL_NODE_' + name.replaceAll('-', '_').toUpperCase()] ?? name;
}

export async function doctors(call, names) {
  const machines = (await call('machines')).items;
  const selected = names.map((name) => {
    const id = nodeId(name);
    const matches = machines.filter((m) => m.id === id || m.hostname === id);
    if (matches.length !== 1 || matches[0].status !== 'ONLINE' || !matches[0].gpu_count)
      throw Error('Choose one online GPU machine for ' + name + '.');
    return matches[0];
  });
  if (new Set(selected.map((m) => m.id)).size !== names.length)
    throw Error('Use different machines.');
  const results = [];
  for (const { id, hostname, agent_version, gpu_models } of selected) {
    const { report } = await call(
      'machines/' + encodeURIComponent(id) + '/doctor/run',
      'POST',
      undefined,
      240000,
    );
    if (!report.can.length || report.checks.some((c) => c.outcome === 'fail'))
      throw Error('Resolve Environment Doctor failures on ' + id + ' first.');
    results.push({
      id,
      hostname,
      agent_version,
      gpu_models,
      platform: report.platform,
      peakBytes: 0,
      samples: 0,
    });
  }
  if (selected.length === 2) {
    let link = await call('machines/link-checks', 'POST', {
      node_a: selected[0].id,
      node_b: selected[1].id,
      nccl: true,
    });
    for (let i = 0; link.state === 'RUNNING' && i < 100; i++) {
      await wait(3000);
      link = await call('machines/link-checks/' + encodeURIComponent(link.id));
    }
    if (link.state !== 'DONE' || !link.result.ready) throw Error('Link Doctor did not pass.');
    results[0].linkCheck = link.id;
  }
  return results;
}

// Pin the training placement chosen after Link Doctor. Heartbeats include CPU work.
async function checkPlacement(call, node) {
  const { items } = await call('machines/' + encodeURIComponent(node.id) + '/attempts');
  const attempts = items.filter((a) => a.kind === 'TRAIN' && a.state === 'RUNNING');
  if (!node.placement && !attempts.length) return false;
  const matches = [];
  for (const { job_id, run_id, attempt_id, role } of attempts) {
    const job = await call('jobs/' + encodeURIComponent(job_id));
    if (
      job.id === job_id &&
      job.run_id === run_id &&
      run_id &&
      job.current_attempt_id === attempt_id &&
      attempt_id &&
      job.state === 'RUNNING' &&
      job.resource_request.roles.some((r) => r.role === role && r.gpu_count > 0)
    )
      matches.push({ job_id, run_id, attempt_id, role });
  }
  if (
    matches.length !== 1 ||
    (node.placement &&
      Object.entries(node.placement).some(([key, value]) => matches[0][key] !== value))
  )
    throw Error(
      'Keep the same GPU training workload on each selected machine for the entire soak.',
    );
  node.placement = matches[0];
  return true;
}

export async function prepareSoak(
  call,
  names,
  start = () =>
    console.log(
      'Checks passed. Start one long GPU training workload on each selected machine now. Waiting up to 30 minutes.',
    ),
) {
  if ((await call('desktop/activity')).running.length)
    throw Error('Start the soak with idle GPUs. Link Doctor needs free GPUs on both machines.');
  const nodes = await doctors(call, names);
  await start();
  for (let attempt = 0; attempt < 360; attempt++) {
    if ((await call('desktop/activity')).running.some((job) => job.state === 'RUNNING')) {
      // Wait for the selected agents' first busy heartbeat before timing the soak.
      const { items } = await call('machines');
      if (
        nodes.every((node) =>
          items.some((m) => m.id === node.id && m.status === 'ONLINE' && m.running_attempts > 0),
        )
      ) {
        const ready = await Promise.all(nodes.map((node) => sample(call, node, true, true)));
        if (ready.every(Boolean)) return nodes;
      }
    }
    await wait(5000);
  }
  throw Error('No running workload. Start a new session on idle machines.');
}

export function bindWorkload(suite, nodes, archive) {
  if (suite === 'wave-08' && nodes.length === 2) {
    if (
      !Array.isArray(archive?.node_ids) ||
      archive.node_ids.length !== 2 ||
      !/^[a-f0-9]{40}$/.test(archive.revision) ||
      nodes[0].id === nodes[1].id ||
      !nodes.every((n, i) => n.id === archive.node_ids[i])
    )
      throw Error('Check the recorded commit and the trainer and rollout node IDs in order.');
    return 'archived';
  }
  if (
    nodes.length === 1 &&
    ['wave-08', 'wave-09'].includes(suite) &&
    nodes[0].hostname !== hostname()
  )
    throw Error('Select the local machine for this suite.');
  return suite === 'wave-07' || suite === 'wave-08' ? 'isolated' : 'live';
}

export function measure(suite, node, summary) {
  const mac = suite === 'wave-08';
  const actual = summary.steps?.[mac ? 'stack' : 'connect']?.node;
  const peaks = mac
    ? [summary.numbers?.peak_memory_gib]
    : Object.values(summary.cases ?? {}).map((c) => c.peak_gib);
  const peak = Math.max(...peaks.filter(Number.isFinite));
  if (!summary.ok || summary.hostname !== node.hostname || !actual || !(peak > 0))
    throw Error('Missing measurements for the selected machine.');
  node.peakBytes = Math.round(peak * 2 ** 30);
  node.workloadNode = actual;
  node.samples = peaks.filter(Number.isFinite).length;
}

export function command(suite, nodes, dir) {
  const [a, b] = nodes;
  const isolated = [
    'uv',
    'run',
    '--locked',
    'python',
    'tools/gpu-session/isolated.py',
    suite,
    a.hostname,
    join(dir, 'summary.json'),
  ];
  if (suite === 'wave-07' && !b)
    return [
      ...isolated,
      '--ssh-host',
      required('MRL_SSH_HOST'),
      '--host-fingerprint',
      required('MRL_HOST_FINGERPRINT'),
      '--remote-checkout',
      required('MRL_REMOTE_CHECKOUT'),
      '--vram',
      required('MRL_VRAM'),
    ];
  if (suite === 'wave-08' && !b && process.platform === 'darwin' && process.arch === 'arm64')
    return isolated;
  if (suite === 'wave-08' && b) {
    required('MRL_M2_GPU_RESULTS');
    return ['uv', 'run', '--locked', 'pytest', '-q', 'tests/gpu/m2'];
  }
  if (suite === 'wave-09' && !b && process.platform === 'linux')
    return [
      'python/adapters/mrl-adapter-trl/.venv/bin/python',
      'tests/gpu/s13/readiness.py',
      '--model',
      required('MODEL'),
      '--gb',
      required('MRL_VRAM'),
      '--output',
      join(dir, 's13.json'),
    ];
  if (suite === 'wave-09' && b)
    return [
      'uv',
      'run',
      '--locked',
      'python',
      'tests/gpu/distributed/laptops.py',
      '--project',
      required('MRL_PROJECT'),
      '--model',
      required('MRL_MODEL'),
      '--dataset',
      required('MRL_DATASET'),
      '--a',
      a.id,
      '--b',
      b.id,
    ];
  if (suite === 'wave-10')
    return ['node', 'tools/soak/run.mjs', join(dir, 'soak.jsonl'), '--require-job'];
  throw Error('Choose a supported wave and machine count. See tools/gpu-session/README.md.');
}

export async function sample(call, machine, requireAttempt, starting = false) {
  if ((starting || machine.placement) && !(await checkPlacement(call, machine))) return false;
  const stream = await call(
    'machines/' + encodeURIComponent(machine.id) + '/live',
    'GET',
    undefined,
    10000,
    true,
  );
  let text = '';
  for await (const chunk of stream.pipeThrough(new TextDecoderStream())) {
    text += chunk;
    if (text.length > 65536) break;
    const data = /^data: ?(.+)\r?\n/m.exec(text);
    if (!data) continue;
    const reading = JSON.parse(data[1]);
    const used = reading.unified_memory
      ? [reading.ram_used_bytes]
      : reading.gpus.map((g) => g.memory_used_bytes);
    if (reading.status !== 'ONLINE' || !used.length || !used.every(Number.isSafeInteger)) break;
    if (requireAttempt && !(reading.running_attempts > 0)) break;
    if (machine.placement && !used.some((bytes) => bytes > 0)) {
      if (starting) return false;
      break;
    }
    machine.peakBytes = Math.max(machine.peakBytes, ...used);
    machine.samples++;
    return true;
  }
  throw Error('No live GPU memory sample.');
}

export async function runSuite([file, ...args], env, log, secrets) {
  const child = spawn(file, args, { env, stdio: ['inherit', 'pipe', 'pipe'] });
  const print = (line) => {
    for (const secret of secrets) line = line.replaceAll(secret, '[redacted]');
    if (/token|secret|password|authorization|invite=|postgres:\/\//i.test(line))
      line = '[private line omitted]';
    appendFileSync(log, line + '\n', { mode: 0o600 });
    process.stdout.write(line + '\n');
  };
  for (const stream of [child.stdout, child.stderr]) {
    let pending = '';
    stream.setEncoding('utf8');
    stream.on('data', (data) => {
      pending += data;
      const lines = pending.split(/\r?\n/);
      pending = lines.pop();
      for (const line of lines) print(line);
      // Python input() flushes this prompt without a newline, then waits for stdin.
      if (pending.endsWith('Press Enter when both agents are online. ')) {
        print(pending);
        pending = '';
      }
    });
    stream.on('end', () => {
      if (pending) print(pending);
    });
  }
  return new Promise((resolve, reject) => child.once('error', reject).once('close', resolve));
}

async function run() {
  const { values } = parseArgs({
    options: { machines: { type: 'string' }, suite: { type: 'string' } },
  });
  const names = values.machines?.split(',') ?? [];
  const suite = values.suite;
  if (
    !/^wave-(07|08|09|10)$/.test(suite) ||
    !names.length ||
    names.length > 2 ||
    names.some((n) => !/^\w[\w.-]{0,79}$/.test(n))
  )
    throw Error('Use --machines NAME[,NAME] --suite wave-NN.');
  const git = (...args) =>
    execFileSync('git', args, { encoding: 'utf8', env: childEnv(process.env, false) }).trim();
  const base = join(
    dirname(git('rev-parse', '--path-format=absolute', '--git-common-dir')),
    'docs/implementation/evidence',
    suite,
    'gpu',
  );
  mkdirSync(base, { recursive: true, mode: 0o700 });
  const dir = mkdtempSync(join(base, 'session-'));
  const scratch = mkdtempSync(join(tmpdir(), 'mrl-gpu-'));
  const log = join(dir, 'suite.log');
  const report = {
    suite,
    names,
    revision: git('rev-parse', 'HEAD'),
    node: process.version,
    started: new Date().toISOString(),
    passed: false,
    missed: 0,
  };
  const save = () =>
    writeFileSync(join(dir, 'result.json'), JSON.stringify(report, null, 2), {
      mode: 0o600,
      flush: true,
    });
  console.log('Private evidence:', dir);
  save();
  let timer;
  try {
    const archived = suite === 'wave-08' && names.length === 2;
    const call = archived ? null : solo();
    const nodes = (report.machines = archived
      ? names.map((name) => ({ id: nodeId(name) }))
      : suite === 'wave-10'
        ? await prepareSoak(call, names)
        : await doctors(call, names));
    const archive = archived
      ? JSON.parse(readFileSync(required('MRL_M2_GPU_RESULTS'), 'utf8'))
      : null;
    report.kind = bindWorkload(suite, nodes, archive);
    const [file, ...args] = command(suite, nodes, dir);
    const env = childEnv({ ...process.env, TMPDIR: scratch }, report.kind === 'live');
    if (archived) {
      // Validate exactly the private snapshot we retain. This is not a new hardware run.
      env.MRL_M2_GPU_RESULTS = join(dir, 'm2-results.json');
      writeFileSync(env.MRL_M2_GPU_RESULTS, JSON.stringify(archive), { mode: 0o600 });
      report.sourceRevision = archive.revision;
    }
    const secrets = [env.MRL_LAUNCH_SECRET, env.DATABASE_URL, env.MRL_DATABASE__URL].filter(
      Boolean,
    );
    let active = false;
    const collect = async () => {
      if (active) return;
      active = true;
      try {
        for (const machine of nodes)
          await sample(call, machine, suite === 'wave-10' || nodes.length === 2).catch(
            () => report.missed++,
          );
        save();
      } finally {
        active = false;
      }
    };
    if (report.kind === 'live') timer = setInterval(() => void collect(), 5000);
    report.code = await runSuite([file, ...args], env, log, secrets);
    clearInterval(timer);
    while (active) await wait(100);
    if (report.code !== 0) throw Error('The suite failed. Check the filtered log.');
    if (suite === 'wave-10') await collect();
    if (archived) {
      report.validated = true;
      delete report.passed;
      return;
    }
    if (report.kind === 'isolated')
      measure(suite, nodes[0], JSON.parse(readFileSync(join(dir, 'summary.json'))));
    if (suite === 'wave-09' && nodes.length === 1) {
      const device = JSON.parse(readFileSync(join(dir, 's13.json'))).device;
      if (!nodes[0].gpu_models.includes(device))
        throw Error('The GPU used by S13 differs from the selected machine.');
    }
    if ((suite === 'wave-10' && report.missed) || !nodes.every((n) => n.samples))
      throw Error('The suite or GPU measurements failed. Check the evidence.');
    report.passed = true;
  } finally {
    clearInterval(timer);
    rmSync(scratch, { recursive: true, force: true });
    report.ended = new Date().toISOString();
    save();
  }
}
if (import.meta.main) await run();
