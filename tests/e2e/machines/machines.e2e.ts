// Adding a machine end to end: the desktop app (dev build, real Solo core) signs in, then on
// Machines adds a containerized SSH server in one click (first-use key confirm, agent upload,
// enroll, online) and shows its Environment Doctor report; every screen passes axe.
//
// Needs what the desktop suite needs (tests/e2e/desktop/desktop.e2e.ts), plus an SSH server
// that takes this user's SSH agent key: MRL_E2E_SSH_ADDR (host:port), MRL_E2E_SSH_USER, and
// MRL_E2E_AGENT_BUILD (an mrl-agent built for that server's system). Without them the test
// skips, unless MRL_E2E_SSH_REQUIRED=1.
import { appendFileSync, copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { expect, test, type Page } from '../../../apps/desktop/e2e/pw';
import { Computer, MockSupabase, repo, type Desktop } from '../desktop/harness';

const addr = process.env.MRL_E2E_SSH_ADDR;
const user = process.env.MRL_E2E_SSH_USER ?? 'root';
const build = process.env.MRL_E2E_AGENT_BUILD;
const ALIAS = 'sshbox';

/** Axe findings on the current page, as `rule: targets`. */
async function axe(page: Page): Promise<string[]> {
  const source = createRequire(path.join(repo, 'apps/web/package.json')).resolve(
    'axe-core/axe.min.js',
  );
  // The app's CSP refuses injected <script> tags; evaluating over the DevTools protocol isn't
  // subject to it.
  await page.evaluate(readFileSync(source, 'utf8'));
  return page.evaluate(async () => {
    const run = (window as unknown as { axe: { run: (n: Node) => Promise<AxeResults> } }).axe;
    const results = await run.run(document);
    return results.violations.map(
      (v) => `${v.id}: ${v.nodes.map((n) => n.target.join(' ')).join(', ')}`,
    );
  });
}
interface AxeResults {
  violations: { id: string; nodes: { target: string[] }[] }[];
}

let supabase: MockSupabase;
let desktop: Desktop | null = null;

test.beforeAll(async () => {
  supabase = await MockSupabase.start();
});

test.afterAll(async () => {
  await desktop?.quit();
  supabase.stop();
});

test('add a machine over SSH in one click and read its Doctor report', async () => {
  if (!addr || !build) {
    if (process.env.MRL_E2E_SSH_REQUIRED === '1') throw new Error('MRL_E2E_SSH_ADDR is not set');
    test.skip(true, 'no SSH server (MRL_E2E_SSH_ADDR, MRL_E2E_AGENT_BUILD)');
    return;
  }
  const computer = new Computer('machines', supabase.url);
  // The agent builds the app copies, and the SSH server under an alias in ~/.ssh/config (the
  // port is not the default one).
  const builds = path.join(computer.home, 'agent-builds');
  mkdirSync(builds, { recursive: true });
  for (const arch of ['x86_64', 'aarch64'])
    copyFileSync(build, path.join(builds, `mrl-agent-linux-${arch}`));
  appendFileSync(
    path.join(computer.home, 'core.toml'),
    `\n[machines]\nagent_builds = ${JSON.stringify(builds)}\nverify_seconds = 300\n`,
  );
  const [host, port] = addr.split(':');
  mkdirSync(path.join(computer.home, '.ssh'), { recursive: true, mode: 0o700 });
  writeFileSync(
    path.join(computer.home, '.ssh/config'),
    `Host ${ALIAS}\n  HostName ${host ?? ''}\n  Port ${port ?? '22'}\n  User ${user}\n`,
  );

  desktop = await computer.launch();
  const { page } = desktop;
  await expect(page.getByText('Step 1 of 4: Welcome')).toBeVisible({ timeout: 180_000 });
  await page.getByRole('button', { name: 'Get started' }).click();
  await page.getByRole('button', { name: 'Continue with GitHub' }).click();
  await desktop.approveSignIn();
  await expect(page.getByText('Step 3 of 4: Restore my setup')).toBeVisible();
  await page.getByRole('button', { name: 'Next' }).click();
  await page.getByRole('button', { name: 'Start using MasterRL' }).click({ timeout: 120_000 });

  await page.getByRole('link', { name: 'Machines' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Machines' })).toBeVisible();
  await page.getByRole('button', { name: 'Add a machine' }).click();
  await page
    .getByRole('group', { name: 'Can this computer sign in to it with SSH?' })
    .getByRole('radio', { name: 'Yes' })
    .check();
  await page.getByRole('button', { name: 'Suggest a way to connect' }).click();
  await expect(page.getByRole('heading', { name: 'Suggested: SSH' })).toBeVisible();
  expect(await axe(page)).toEqual([]);

  await page.getByLabel('Machine name or address').fill(ALIAS);
  await page.getByRole('button', { name: 'Check the connection' }).click();
  // First use: the app shows the key and waits for the person to trust it.
  await page.getByRole('button', { name: "Trust this machine's key" }).click();
  await page.getByRole('button', { name: 'Install the agent' }).click();
  await expect(page.getByRole('heading', { name: `${ALIAS} is ready` })).toBeVisible({
    timeout: 420_000,
  });
  expect(await axe(page)).toEqual([]);

  await page.getByRole('link', { name: `Open ${ALIAS} and its Doctor report` }).click();
  await expect(page.getByRole('heading', { name: 'Environment Doctor' })).toBeVisible();
  await expect(page.getByRole('region', { name: 'Can', exact: true })).toBeVisible({
    timeout: 60_000,
  });
  await expect(page.getByRole('region', { name: "Can't" })).toBeVisible();
  await expect(page.getByText('Online', { exact: true }).first()).toBeVisible();
  expect(await axe(page)).toEqual([]);
});
