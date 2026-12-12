import { createRequire } from 'node:module';
import { test, expect } from '../../../apps/desktop/node_modules/@playwright/test/index.mjs';

const webRequire = createRequire(new URL('../../../apps/web/package.json', import.meta.url));

async function accessible(page) {
  await page.addScriptTag({ path: webRequire.resolve('axe-core/axe.min.js') });
  expect(
    await page.evaluate(async () =>
      (await window.axe.run()).violations.map(({ id, nodes }) => ({
        id,
        targets: nodes.map((n) => n.target),
      })),
    ),
  ).toEqual([]);
}

test('chat, compare four models, save prompts, mark a preference and copy a private endpoint', async ({
  page,
  context,
}) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  const sessions = [];
  const tasks = [];
  const sets = [];
  const calls = [];
  const receipts = new Map();
  const lost = new Set(['Give a short example:0.7', 'Give a short example:0.4']);
  let items = [];
  const versions = [];
  const keys = [];
  const busy = new Set(['/sessions', '/chat']);
  const retried = new Map();
  const models = ['Base', 'Candidate', 'Step 100', 'Step 200'].map((label, i) => ({
    label,
    id: 'mv_' + i,
    run_id: i === 1 ? 'run_demo' : null,
  }));
  await page.route('http://127.0.0.1:7810/api/v1/**', async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname.slice(7);
    const reply = (json) => route.fulfill({ json });
    const body = () => request.postDataJSON();
    if (path === '/auth/me')
      return reply({
        principal_kind: 'user',
        user: { id: 'usr_author' },
        roles: [],
        sign_in: 'not_configured',
      });
    if (path === '/me/scopes')
      return reply({
        orgs: [
          {
            id: 'org_lab',
            name: 'Lab',
            workspaces: [{ id: 'ws_lab', name: 'Lab', projects: [{ id: 'prj_lab', name: 'Lab' }] }],
          },
        ],
      });
    if (path.endsWith('/playground'))
      return reply({
        team: true,
        sessions,
        models,
        prompt_sets: sets,
        machines: [{ id: 'node_mac', label: 'Studio' }],
        engines: [
          { id: 'hf-generate', label: 'CPU' },
          { id: 'vllm', label: 'NVIDIA', unavailable: 'NVIDIA serving is paused.' },
        ],
      });
    if (path.endsWith('/sessions') || path.endsWith('/chat')) {
      const routeName = path.slice(path.lastIndexOf('/'));
      const key = request.headers()['idempotency-key'];
      if (busy.delete(routeName)) {
        retried.set(routeName, { key, body: body() });
        return route.fulfill({
          status: 409,
          headers: { 'retry-after': '1' },
          json: { type: 'about:blank', status: 409, code: 'MRL-IDEM-001', title: 'In progress' },
        });
      }
      if (retried.has(routeName)) {
        expect({ key, body: body() }).toEqual(retried.get(routeName));
        retried.delete(routeName);
      }
      keys.push(key);
    }
    if (path.endsWith('/sessions')) {
      sessions.push({
        ...body(),
        owner: true,
        version: 0,
        state: 'READY',
        members: [],
        warning: sessions.length === 1,
      });
      return reply({ id: body().id });
    }
    if (path.endsWith('/prompts')) {
      sets.push(body());
      return route.fulfill({ status: 204 });
    }
    if (path.includes('/sessions/') && request.method() === 'PUT') {
      const session = sessions.find((s) => path.endsWith(s.id));
      versions.push(body().version);
      session.members = body().members;
      session.version++;
      return route.fulfill({ status: 204 });
    }
    if (path.endsWith('/chat')) {
      const key = keys.at(-1);
      if (!receipts.has(key)) {
        calls.push(body());
        receipts.set(key, { text: 'Answer ' + calls.length, warning: false });
        if (lost.delete(body().messages.at(-1).content + ':' + body().temperature))
          return route.abort('failed');
      }
      return reply(receipts.get(key));
    }
    if (path.endsWith('/token'))
      return reply({ base_url: 'http://127.0.0.1:51400/v1', key: 'private-token' });
    if (path.endsWith('/feedback/tasks')) {
      if (request.method() === 'POST') {
        tasks.push({ ...body(), id: 'ft_test', state: 'OPEN' });
        return reply(tasks[0]);
      }
      return reply({ items: tasks });
    }
    if (path.endsWith('/feedback/tasks/ft_test/items')) {
      items = body().items;
      return reply({ ids: items.map((_, i) => String(i)) });
    }
    return route.fulfill({ status: 404, json: { title: 'Missing route', status: 404 } });
  });
  await page.goto('/#/playground/run_demo');
  const model = page.getByLabel('Model or checkpoint');
  await expect(model).toHaveValue('mv_1');
  const button = (name) => page.getByRole('button', { name, exact: true });
  await button('Start serving').press('Enter');
  const input = page.getByRole('textbox', { name: 'Prompt', exact: true });
  await expect(input).toBeVisible();
  await input.fill('Give a short example');
  await page.getByText('Saved prompts', { exact: true }).click();
  await page.getByLabel('Set name').fill('Examples');
  await button('Save prompt').click();
  await expect(button('Give a short example')).toBeVisible();
  const turns = page.getByRole('article').filter({ hasText: 'Give a short example' });
  await button('Send').press('Enter');
  await expect(turns).toHaveCount(1);
  expect(retried.size).toBe(0);
  await expect(input).toHaveValue('Give a short example');
  await button('Send').click();
  await expect.poll(() => keys.length).toBe(3);
  expect(keys[2]).toBe(keys[1]);
  await expect(page.getByText('Answer 1', { exact: true })).toBeVisible();
  await input.fill('Another');
  await button('Send').click();
  await expect(page.getByText('Answer 2', { exact: true })).toBeVisible();
  expect(calls[1].messages.map((m) => m.content)).toEqual([
    'Give a short example',
    'Answer 1',
    'Another',
  ]);
  await page.getByText('Use in another app').first().click();
  await button('Create local token').click();
  await button('Copy endpoint').click();
  await expect(page.getByText('Endpoint copied.')).toBeVisible();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(
    'http://127.0.0.1:51400/v1',
  );
  const share = page.getByLabel('Share with team members');
  await share.check();
  await page.getByLabel('Member IDs', { exact: false }).fill('user_one, user_two');
  await button('Save access').click();
  await expect.poll(() => sessions[0].members).toEqual(['user_one', 'user_two']);
  await share.uncheck();
  await button('Save access').click();
  await expect.poll(() => sessions[0].members).toEqual([]);
  await accessible(page);
  for (const i of [0, 2, 3]) {
    await model.selectOption('mv_' + i);
    await button('Start serving').click();
    await expect(page.getByRole('checkbox', { name: models[i].label, exact: true })).toBeChecked();
  }
  await expect(page.getByText(/template differs/)).toBeVisible();
  await page.getByText('Saved prompts', { exact: true }).click();
  await button('Give a short example').click();
  await page.getByLabel('Temperature').fill('0.4');
  const beforeCompare = keys.length;
  await button('Compare').click();
  await expect(turns).toHaveCount(1);
  await expect(input).toHaveValue('Give a short example');
  await expect(page.getByText('Answer 6', { exact: true })).toBeVisible();
  await expect(page.getByText('Finding feedback tasks…')).toHaveCount(0);
  await expect(button('Create a pairwise task to mark a better answer')).toHaveCount(0);
  await expect(turns.getByRole('button', { name: /^Better/ })).toHaveCount(0);
  await button('Compare').click();
  await expect(input).toHaveValue('');
  await expect(turns).toHaveCount(1);
  expect(keys.slice(beforeCompare)).toHaveLength(5); // Four panes and one lost response.
  await button('Create a pairwise task to mark a better answer').click();
  await button('Better · 2 · Base').press('Enter');
  await expect(page.getByText('Saved 3 pairwise items in Feedback.')).toBeVisible();
  expect(calls).toHaveLength(6);
  for (const call of calls.slice(2)) {
    expect(call.messages).toEqual([{ role: 'user', content: 'Give a short example' }]);
    expect([call.temperature, call.top_p, call.max_tokens]).toEqual([0.4, 1, 128]);
  }
  expect(items.map((item) => item.origin.model_a)).toEqual(['mv_0', 'mv_0', 'mv_0']);
  expect(items.map((item) => item.origin.model_b)).toEqual(['mv_1', 'mv_2', 'mv_3']);
  expect.soft(tasks[0].name).toMatch(/^playground-[a-f0-9-]{36}$/);
  expect.soft(items.map((item) => item.origin.made_by)).toEqual(Array(3).fill('usr_author'));
  expect.soft(versions).toEqual([0, 1]);
  expect.soft(keys.every(Boolean)).toBeTruthy();
  await accessible(page);
  await input.fill('Give a short example');
  await button('Compare').click();
  await expect(input).toHaveValue('');
  expect(calls).toHaveLength(10);
});
