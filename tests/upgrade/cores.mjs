// CPU upgrade with real migrations, Solo restore, and active job/member records on a team core.
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { once } from 'node:events';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { networkInterfaces } from 'node:os';
import { resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { remember, recover } from '../../apps/desktop/scripts/recovery.js';
import { backup } from '../../tools/backup/backup.mjs';
import { solo } from '../../tools/backup/core.mjs';
import { soak } from '../../tools/soak/run.mjs';

const [old, current] = process.argv.slice(2).map((p) => resolve(p));
assert.ok(current, 'Pass paths to previous and candidate mrl-server');
const root = mkdtempSync('/tmp/mrl-upgrade-');
const socket = root + '/socket';
const team = root + '/team.toml';
const pg = (...args) => execFileSync('pg_ctl', ['-D', root + '/cluster', '-w', ...args]);
const sql = (query) =>
  execFileSync(
    'psql',
    ['-X', '-v', 'ON_ERROR_STOP=1', '-At', '-h', socket, '-U', 'masterrl', 'postgres', '-c', query],
    { encoding: 'utf8' },
  ).trim();

async function run(binary, mode, check) {
  const secret = randomBytes(32).toString('hex');
  const home = root + '/' + mode;
  const proc = spawn(
    binary,
    ['--mode', mode, '--stop-on-stdin-close', ...(mode === 'team' ? ['--config', team] : [])],
    {
      cwd: root,
      stdio: ['pipe', 'pipe', check ? 'inherit' : 'pipe'],
      env: {
        PATH: process.env.PATH,
        HOME: root,
        MRL_LAUNCH_SECRET: secret,
        MRL_KEYCHAIN__BACKEND: 'file',
        MRL_SERVER__LISTENERS__GRPC: '127.0.0.1:0',
        MRL_SERVER__LISTENERS__API: '127.0.0.1:0',
        MRL_SERVER__LISTENERS__INTERNAL: '127.0.0.1:0',
        MRL_PGBUNDLE__DATA_DIR: home,
        MRL_OBJECT_STORE__URL: 'file://' + home + '/objects',
        ...(mode === 'team'
          ? { MRL_DATABASE__URL: 'postgres://masterrl@localhost/postgres?host=' + socket }
          : {}),
      },
    },
  );
  let failure = '';
  proc.stderr?.on('data', (chunk) => (failure += chunk));
  const exited = once(proc, 'close');
  const timeout = setTimeout(() => proc.kill('SIGKILL'), 180000);
  try {
    const lines = createInterface({ input: proc.stdout });
    for await (const line of lines) {
      if (!line.startsWith('{')) continue;
      const message = JSON.parse(line);
      if (message.event !== 'listening') continue;
      const origin = 'http://127.0.0.1:' + message.port;
      const client = solo({ MRL_SERVER: origin, MRL_LAUNCH_SECRET: secret });
      if (mode === 'solo') {
        for (const suffix of ['state', 'backups', 'activity']) {
          const r = await fetch(origin + '/api/v1/desktop/' + suffix, { redirect: 'error' });
          assert.ok(
            [401, 403].includes(r.status),
            'Unprotected desktop API: ' + suffix + ' ' + r.status,
          );
        }
        for (const addr of Object.values(networkInterfaces())
          .flat()
          .filter((n) => !n.internal && n.family === 'IPv4')) {
          for (const port of [message.port, message.grpc_port, message.internal_port].filter(
            Boolean,
          )) {
            const url = 'http://' + addr.address + ':' + port + '/healthz';
            await assert.rejects(
              fetch(url, { signal: AbortSignal.timeout(2000) }),
              (e) => e.cause?.code === 'ECONNREFUSED',
            );
          }
        }
      }
      await check(client);
      return;
    }
    if (!check) {
      await exited;
      return failure;
    }
    throw Error('Core stopped before readiness');
  } finally {
    proc.stdin.end();
    const [code] = await exited;
    clearTimeout(timeout);
    assert.equal(code, check ? 0 : 1, 'Core failed');
  }
}

let started = false;
try {
  let chosen;
  await run(old, 'solo', async (call) => {
    await call('desktop/onboarding', 'PUT', { step: 'check' });
    chosen = await backup(call, ['create']);
    assert.ok(chosen.size_bytes > 0);
    await call('desktop/onboarding', 'PUT', { step: 'done' });
    assert.equal((await call('desktop/state')).onboarding.step, 'done');
    const result = await call('desktop/update/prepare', 'POST', undefined, 90000);
    assert.ok(result.ready && result.backup);
  });
  // Exercise P11 against a real name collision in the candidate's first new migration.
  const ddl = (input) =>
    execFileSync('postgres', ['--single', '-D', root + '/solo/pgdata', 'masterrl'], {
      input: input + ';\n',
    });
  ddl('CREATE TABLE playground_sessions (id int)');
  const failure = await run(current, 'solo', null);
  assert.match(failure, /MRL-INTERNAL-111/);
  const dir = root + '/recovery';
  remember(dir, 'previous', old, old);
  const fallback = recover(dir, 'candidate', current, failure);
  assert.notEqual(fallback, current, failure.slice(-900));
  assert.equal(recover(dir, 'candidate', current), fallback);
  await run(fallback, 'solo', async (call) =>
    assert.equal((await call('desktop/state')).onboarding.step, 'done'),
  );
  ddl('DROP TABLE playground_sessions');
  console.log('Restored the database and restarted the previous release after migration failure');
  await run(current, 'solo', async (call) => {
    assert.equal((await call('desktop/state')).onboarding.step, 'done');
    assert.ok((await backup(call, ['list'])).items.some((b) => b.reason === 'before-update'));
    const result = await backup(call, ['restore', chosen.name, '--replace']);
    assert.ok(result.restart_required);
  });
  await run(current, 'solo', async (call) => {
    assert.equal((await call('desktop/state')).onboarding.step, 'check');
    assert.ok((await backup(call, ['list'])).items.some((b) => b.reason === 'before-restore'));
    await soak(call, root + '/samples', 3, 1);
  });
  console.log('Solo upgrade, exposure checks, backup, restore and short soak passed');
  writeFileSync(
    team,
    `[auth]
supabase_url = "http://127.0.0.1:9"
supabase_anon_key = "public-anon"
keychain_service = "masterrl-upgrade"
[team.bootstrap]
name = "Lab"
address = "http://127.0.0.1:48143"
transport = "ssh"
owner = "09db70aa-a971-4565-a33e-f9c22ab4cc93"
`,
  );
  execFileSync('mkdir', [socket]);
  execFileSync('initdb', [
    '-D',
    root + '/cluster',
    '-U',
    'masterrl',
    '--auth-local=trust',
    '--auth-host=reject',
    '-E',
    'UTF8',
    '--no-locale',
  ]);
  pg('start', '-l', root + '/pg.log', '-o', "-h '' -k " + socket);
  started = true;
  const rows = () =>
    sql(`SELECT org_id,principal_id,role FROM role_bindings ORDER BY 1,2,3;
 SELECT id,org_id,project_id,state,epoch FROM jobs ORDER BY id`);
  let expected;
  await run(old, 'team', async () => {
    sql(`WITH member AS (INSERT INTO users(id,supabase_user_id) VALUES(gen_random_uuid(),gen_random_uuid()) RETURNING id)
    INSERT INTO role_bindings(id,org_id,principal_kind,principal_id,role,scope_kind,scope_id)
    SELECT gen_random_uuid(),org_id,'user',member.id,'researcher','org',org_id FROM member,team_settings;
    INSERT INTO projects(id,org_id,workspace_id,slug,name)
    SELECT gen_random_uuid(),org_id,id,'test','Test' FROM workspaces LIMIT 1;
    INSERT INTO jobs(id,org_id,project_id,kind,state,resource_request,retry_policy,created_by,started_at,epoch)
    SELECT gen_random_uuid(),org_id,id,'DATA_PREP','RUNNING','{}','{}','seed',now(),3 FROM projects LIMIT 1;`);
    expected = rows();
    for (const label of ['owner', 'researcher', 'RUNNING|3'])
      assert.ok(expected.includes(label), label);
  });
  await run(current, 'team', async () => assert.equal(rows(), expected));
  console.log('Team upgrade preserved owner, researcher and running job identity and epoch');
} finally {
  if (started) pg('stop', '-m', 'fast');
  rmSync(root, { recursive: true, force: true });
}
