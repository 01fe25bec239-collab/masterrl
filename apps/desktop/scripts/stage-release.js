import { execFileSync, execSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  readFileSync,
  writeFileSync,
  cpSync,
  mkdirSync,
  rmSync,
  readdirSync,
  statSync,
} from 'node:fs';
import { join, resolve } from 'node:path';
import { parse } from 'smol-toml';

const root = resolve('../..');
const bin = resolve('dist/bin');
const legal = resolve('dist/legal');
const resources = resolve(process.env.MRL_REMOTE_AGENT_DIR);
const pg = join(root, 'target/postgres');
const text = (path) => readFileSync(path, 'utf8');
const sha = (path) => createHash('sha256').update(readFileSync(path)).digest('hex');
const run = (cmd, args) =>
  execFileSync(cmd, args, { cwd: root, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });
const revision = run('git', ['rev-parse', 'HEAD']).trim();
const suffix = process.platform === 'win32' ? '.exe' : '';
for (const exe of ['postgres', 'pg_ctl', 'initdb', 'pg_dump', 'pg_restore', 'pg_upgrade', 'psql']) {
  if (!run(join(pg, 'bin', exe + suffix), ['-V']).includes('17.10'))
    throw Error('Expected PostgreSQL 17.10.');
}
cpSync(pg, join(bin, 'postgres'), { recursive: true, dereference: true });
for (const os of ['linux', 'macos']) {
  if (os === 'macos' && process.env.MRL_LINUX_ONLY === '1') continue;
  for (const arch of ['x86_64', 'aarch64']) {
    if (process.argv.includes('--native-only') && (os !== 'macos' || arch !== 'aarch64')) continue;
    const name = 'mrl-team-' + os + '-' + arch + '.tar.gz';
    const file = join(resources, name);
    if (text(file + '.manifest').trim() !== sha(file) + ' ' + revision)
      throw Error('Wrong team build: ' + name);
    cpSync(file, join(bin, name));
  }
}
cpSync(join(root, 'guidance/build/catalog.json'), join(bin, 'guidance/catalog.json'));
if (process.platform === 'darwin' && process.arch === 'arm64') {
  const tracked = run('git', [
    'ls-files',
    '-z',
    'python/mrl-runtime',
    'python/mrl-rewards',
    'python/adapters/mrl-adapter-mlx',
  ]);
  for (const file of tracked
    .split('\0')
    .filter((f) => f && /\/(src\/.*|pyproject\.toml|uv\.lock)$/.test(f)))
    cpSync(join(root, file), join(bin, file));
}
rmSync(legal, { recursive: true, force: true });
mkdirSync(legal);
cpSync(join(root, 'LICENSE'), join(legal, 'LICENSE'));
const components = new Map();
const notices = [
  'MasterRL — Apache-2.0. See LICENSE.',
  'PostgreSQL — see bin/postgres for distribution licenses.',
];
function add(kind, name, version, license, folder) {
  const purl = 'pkg:' + kind + '/' + name.replace('@', '%40') + '@' + version;
  if (components.has(purl)) return;
  const c = { type: 'library', name, version, purl };
  if (license) c.licenses = [{ license: { name: license } }];
  components.set(purl, c);
  notices.push(name + ' ' + version + ' ' + (license ?? ''));
  if (folder)
    for (const file of readdirSync(folder)) {
      const full = join(folder, file);
      if (/^(license|licence|copying|notice)([-.].*)?$/i.test(file) && statSync(full).isFile())
        notices.push(text(full));
    }
}
for (const pkg of JSON.parse(
  run('cargo', [
    'metadata',
    '--locked',
    '--format-version',
    '1',
    '--filter-platform',
    run('rustc', ['-vV']).match(/host: (\S+)/)[1],
  ]),
).packages)
  add('cargo', pkg.name, pkg.version, pkg.license, resolve(pkg.manifest_path, '..'));
const licenses = JSON.parse(
  execSync('pnpm licenses list --prod --json', {
    cwd: root,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
  }),
);
for (const pkg of Object.values(licenses).flat())
  for (const version of pkg.versions) add('npm', pkg.name, version, pkg.license, pkg.paths[0]);
add(
  'npm',
  'electron',
  JSON.parse(text('package.json')).devDependencies.electron,
  'MIT',
  'node_modules/electron',
);
add('generic', 'postgresql', '17.10', 'PostgreSQL');
for (const project of ['builtin-env', 'adapters/mrl-adapter-trl', 'adapters/mrl-adapter-mlx']) {
  for (const pkg of parse(text(join(root, 'python', project, 'uv.lock'))).package)
    add('pypi', pkg.name, pkg.version);
}
writeFileSync(join(legal, 'NOTICE'), notices.join('\n\n'));
writeFileSync(
  join(legal, 'sbom.cdx.json'),
  JSON.stringify({
    bomFormat: 'CycloneDX',
    specVersion: '1.5',
    version: 1,
    metadata: { component: { type: 'application', name: 'MasterRL', version: revision } },
    components: [...components.values()],
  }),
);
