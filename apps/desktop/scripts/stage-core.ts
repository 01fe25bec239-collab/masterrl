// Copies the built core and agent into dist/bin, which the dev package ships as
// resources/bin (package.json `extraResources`). Electron main starts resources/bin/mrl-server
// when packaged; the core finds PostgreSQL in postgres/bin next to it, then on PATH.
//
// From MRL_BIN_DIR, else ../../target/release (`cargo build --release -p mrl-server -p mrl-agent`).
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  chmodSync,
  closeSync,
  copyFileSync,
  createReadStream,
  existsSync,
  mkdirSync,
  openSync,
  readFileSync,
  readSync,
  rmSync,
} from 'node:fs';
import path from 'node:path';

const here = import.meta.dirname;
const from = process.env.MRL_BIN_DIR ?? path.join(here, '../../../target/release');
const to = path.join(here, '../dist/bin');
const exe = (name: string) => (process.platform === 'win32' ? `${name}.exe` : name);

const missing = ['mrl-server', 'mrl-agent'].filter((n) => !existsSync(path.join(from, exe(n))));
if (missing.length > 0) {
  console.error(
    `stage-core: ${missing.map(exe).join(' and ')} not found in ${from}. ` +
      'Build them first: cargo build --release -p mrl-server -p mrl-agent (or set MRL_BIN_DIR).',
  );
  process.exit(1);
}
const agentDir = process.env.MRL_REMOTE_AGENT_DIR;
if (!agentDir && !process.argv.includes('--local-only')) {
  throw new Error('Set MRL_REMOTE_AGENT_DIR to the same-revision Linux agent build artifacts.');
}
const agents = [
  { name: 'mrl-agent-linux-x86_64', machine: 62 },
  { name: 'mrl-agent-linux-aarch64', machine: 183 },
];
if (agentDir) {
  const revision = execFileSync('git', ['rev-parse', 'HEAD'], {
    cwd: here,
    encoding: 'utf8',
  }).trim();
  for (const agent of agents) {
    const binary = path.join(agentDir, agent.name);
    const [expected, commit] = readFileSync(binary + '.manifest', 'utf8')
      .trim()
      .split(/\s+/);
    const header = Buffer.alloc(20);
    const fd = openSync(binary, 'r');
    try {
      if (
        readSync(fd, header, 0, header.length, 0) !== header.length ||
        header.subarray(0, 4).toString('hex') !== '7f454c46' ||
        header[4] !== 2 ||
        header[5] !== 1 ||
        header.readUInt16LE(18) !== agent.machine
      ) {
        throw new Error(`Unexpected Linux architecture in ${agent.name}.`);
      }
    } finally {
      closeSync(fd);
    }
    const hash = createHash('sha256');
    for await (const chunk of createReadStream(binary)) {
      if (!Buffer.isBuffer(chunk)) throw new Error(`Could not read ${agent.name} as binary data.`);
      hash.update(chunk);
    }
    if (hash.digest('hex') !== expected || revision !== commit) {
      throw new Error(`${agent.name} does not match the build manifest for this commit.`);
    }
  }
}
rmSync(to, { recursive: true, force: true });
mkdirSync(to, { recursive: true });
for (const name of ['mrl-server', 'mrl-agent']) {
  const target = path.join(to, exe(name));
  copyFileSync(path.join(from, exe(name)), target);
  chmodSync(target, 0o755);
  console.log(`stage-core: ${exe(name)} → dist/bin`);
}
if (agentDir) {
  for (const { name } of agents) {
    const target = path.join(to, name);
    copyFileSync(path.join(agentDir, name), target);
    chmodSync(target, 0o755);
  }
}
