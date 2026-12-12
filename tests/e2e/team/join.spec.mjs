import { fileURLToPath } from 'node:url';
import { test, expect } from '../../../apps/desktop/node_modules/@playwright/test/index.mjs';

async function accessible(page) {
  await page.addScriptTag({
    path: fileURLToPath(
      new URL('../../../apps/web/node_modules/axe-core/axe.min.js', import.meta.url),
    ),
  });
  const issues = await page.evaluate(async () =>
    (await window.axe.run('main')).violations.map((v) => [v.id, ...v.nodes.map((n) => n.target)]),
  );
  expect(issues).toEqual([]);
}

test('an owner creates a team and invites a second desktop to the shared queue and usage', async ({
  page,
  context,
}) => {
  const address = process.env.MRL_TEAM_ADDRESS;
  const member = await context.newPage();
  const calls = [];
  let unreachable = false;
  for (const [tab, local] of [
    [page, process.env.MRL_OWNER_API],
    [member, process.env.MRL_MEMBER_API],
  ]) {
    await tab.route('http://127.0.0.1:7843/api/v1/**', async (route) => {
      const req = route.request();
      const url = new URL(req.url());
      if (unreachable && tab === member && url.pathname === '/api/v1/team/desktop') {
        return route.fulfill({
          status: 503,
          contentType: 'application/problem+json',
          json: {
            code: 'MRL-LINK-432',
            title: 'Team server unreachable',
            status: 503,
            type: 'https://docs.masterrl.dev/errors/MRL-LINK-432',
          },
        });
      }
      if (url.pathname === '/api/v1/machines') {
        return route.fulfill({
          json: { items: [{ id: 'node_lab', status: 'ONLINE', hostname: 'Always on' }] },
        });
      }
      // The testkit started the matching headless core instead of installing a user service.
      if (url.pathname === '/api/v1/team/install') {
        calls.push(req.postDataJSON());
        return route.fulfill({ json: {} });
      }
      const response = await tab.request.fetch(local + url.pathname + url.search, {
        method: req.method(),
        headers: {
          'x-mrl-launch-secret': process.env.MRL_TEST_LAUNCH,
          'content-type': 'application/json',
        },
        data: req.postDataBuffer() ?? undefined,
      });
      return route.fulfill({ response });
    });
  }
  await page.goto('/#/team');
  await page.getByRole('combobox', { name: 'Machine', exact: true }).selectOption('node_lab');
  await page.getByLabel('Team name').fill('Lab');
  await page.getByRole('combobox', { name: /Connection/ }).selectOption('ssh');
  await page.getByLabel('Team server address').fill(address);
  await accessible(page);
  await page.getByRole('button', { name: 'Install team server' }).click();
  await expect(page.getByText('Your role is owner.')).toBeVisible();
  expect(calls).toEqual([{ name: 'Lab', address, transport: 'ssh', node: 'node_lab' }]);
  await page.getByRole('button', { name: 'Create invite' }).click();
  const invite = await page.getByLabel('Single-use invite link').inputValue();
  expect(invite.startsWith('masterrl://team/join?invite=')).toBeTruthy();
  await accessible(page);
  const [payload, signature] = new URL(invite).searchParams.get('invite').split('.');
  await member.goto('/#/team/join/' + payload + '/' + signature);
  await expect(member.getByRole('button', { name: 'Join team' })).toBeEnabled();
  await accessible(member);
  await member.getByRole('button', { name: 'Join team' }).click();
  await expect(member.getByText('Your role is researcher.')).toBeVisible();
  await expect(member.getByRole('region', { name: 'Team queue' })).toContainText('Mira');
  await expect(member.getByRole('region', { name: 'GPU hours' })).toContainText('1.00 h');
  await member.getByRole('button', { name: 'By project' }).click();
  await expect(member.getByRole('region', { name: 'GPU hours' })).toContainText('Data');
  await accessible(member);
  await page.getByRole('button', { name: 'Refresh', exact: true }).click();
  await expect(page.getByRole('region', { name: 'Members' })).toContainText('Riya');
  unreachable = true;
  await member.getByRole('button', { name: 'Refresh', exact: true }).click();
  await expect(
    member.getByText('Team server unreachable — your running jobs are safe'),
  ).toBeVisible();
  await accessible(member);
  unreachable = false;
  await member.getByRole('button', { name: 'Refresh', exact: true }).click();
  await expect(member.getByRole('region', { name: 'Team queue' })).toContainText('Mira');
  await member.getByRole('button', { name: 'Leave view' }).click();
  await expect(member.getByRole('button', { name: 'Lab · researcher' })).toBeVisible();
});
