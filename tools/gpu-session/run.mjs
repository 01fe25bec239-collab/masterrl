#!/usr/bin/env node
import { execFileSync, spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync, appendFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { parseArgs } from 'node:util';
import { setTimeout as wait } from 'node:timers/promises';
import { solo, childEnv } from '../backup/core.mjs';

function required(key) {
  const value = process.env[key];
  if (!value || value.startsWith('-')) throw Error('Set ' + key + ' before starting.');
  return value;
}

export async function doctors(call, names) {
  const machines = (await call('machines')).items;
  const selected = names.map((name) => {
    const id = process.env['MRL_NODE_' + name.replaceAll('-', '_').toUpperCase()] ?? name;
    const matches = machines.filter((m) => m.id === id || m.hostname === id);
    if (matches.length !== 1 || matches[0].status !== 'ONLINE' || !matches[0].gpu_count)
      throw Error('Choose one online GPU machine for ' + name + '.');
    return matches[0];
  });
  if (new Set(selected.map((m) => m.id)).size !== names.length)
    throw Error('Use different machines.');
  const results = [];
  for (const { id, agent_version, gpu_models } of selected) {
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

export async function prepareSoak(
  call,
  names,
  start = () =>
    console.log(
      'Checks passed. Start the long workload on the selected machines now. Waiting up to 30 minutes.',
    ),
) {
  if ((await call('desktop/activity')).running.length)
    throw Error('Start the soak with idle GPUs. Link Doctor needs free GPUs on both machines.');
  const nodes = await doctors(call, names);
  await start();
  for (let attempt = 0; attempt < 360; attempt++) {
    if ((await call('desktop/activity')).running.some((job) => job.state === 'RUNNING'))
      return nodes;
    await wait(5000);
  }
  throw Error('No running workload. Start a new session on idle machines.');
}

export function command(suite, nodes, dir) {
  const [a, b] = nodes;
  if (suite === 'wave-07' && !b)
    return [
      'uv',
      'run',
      '--script',
      'tests/gpu/m1/tier_g.py',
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
    return ['uv', 'run', '--locked', 'pytest', '-q', '-rs', 'tests/mac'];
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

async function sample(call, machine) {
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
    machine.peakBytes = Math.max(machine.peakBytes, ...used);
    machine.samples++;
    return;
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
  const git = (...args) => execFileSync('git', args, { encoding: 'utf8' }).trim();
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
    const call = solo();
    const nodes = (report.machines =
      suite === 'wave-10' ? await prepareSoak(call, names) : await doctors(call, names));
    const [file, ...args] = command(suite, nodes, dir);
    const env = childEnv({ ...process.env, TMPDIR: scratch, MRL_MAC_E2E: '1' });
    const secrets = [env.MRL_LAUNCH_SECRET, env.DATABASE_URL, env.MRL_DATABASE__URL].filter(
      Boolean,
    );
    let active = false;
    const collect = async () => {
      if (active) return;
      active = true;
      try {
        for (const machine of nodes) await sample(call, machine).catch(() => report.missed++);
        save();
      } finally {
        active = false;
      }
    };
    await collect();
    timer = setInterval(() => void collect(), 15000);
    report.code = await runSuite([file, ...args], env, log, secrets);
    if (
      report.code !== 0 ||
      (suite === 'wave-10' && report.missed) ||
      !nodes.every((n) => n.samples)
    )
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
