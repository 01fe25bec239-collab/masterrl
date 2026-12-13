import { createRequire } from 'node:module';
import { test, expect } from '../../../apps/desktop/node_modules/@playwright/test/index.mjs';

const web = createRequire(new URL('../../../apps/web/package.json', import.meta.url));

async function accessible(page) {
  await page.addScriptTag({ path: web.resolve('axe-core/axe.min.js') });
  expect(
    await page.evaluate(async () =>
      (await window.axe.run()).violations.map((v) => [v.id, v.nodes.map((n) => n.target)]),
    ),
  ).toEqual([]);
}

test('inspect, compare the new version in Playground and approve a trial', async ({ page }) => {
  const versions = ['Base', 'Other'].map((name, i) => ({
    name,
    id: 'mv_' + i,
    state: 'READY',
    stage: 'EXPERIMENTAL',
    kind: 'full_weights',
    seq: 1,
  }));
  const live = [],
    sessions = [],
    chats = [];
  let inspected = false;
  const attempts = [];
  const retries = { advance: [], start_eval: [] };
  await page.route('http://127.0.0.1:7810/api/v1/**', async (route) => {
    const req = route.request(),
      url = new URL(req.url()),
      path = url.pathname;
    const get = req.method() === 'GET',
      body = get ? {} : req.postDataJSON();
    const reply = (json) => route.fulfill({ json });
    if (path.endsWith('/auth/me'))
      return reply({
        principal_kind: 'user',
        user: { id: 'usr_lab' },
        roles: [],
        sign_in: 'not_configured',
      });
    if (path.endsWith('/me/scopes'))
      return reply({
        orgs: [
          {
            id: 'org_lab',
            name: 'Lab',
            workspaces: [{ id: 'ws_lab', name: 'Lab', projects: [{ id: 'prj_lab', name: 'Lab' }] }],
          },
        ],
      });
    if (path.endsWith('/weight-lab')) {
      if (get && !url.searchParams.has('version')) return reply({ versions });
      if (get)
        return reply(
          inspected
            ? {
                state: 'COMPLETED',
                stats: {
                  parameters: 4,
                  sampled: true,
                  tensors: [
                    {
                      name: 'model.layers.0.q_proj',
                      count: 4,
                      samples: 2,
                      sampled: true,
                      norm: 4,
                      mean: 2,
                      std: 1,
                      sparsity: 0,
                      change: 2,
                      bins: [1, 1],
                      min: 1,
                      max: 3,
                    },
                  ],
                },
              }
            : { state: 'NEW' },
        );
      if (!body.control) {
        inspected = true;
        return reply({ job_id: 'job_stats' });
      }
      expect(body.control).toMatchObject({ method: 'linear', ratio: 0.5, other: 'mv_1' });
      versions.unshift({ ...versions[0], id: 'mv_out', seq: 2 });
      return reply({ model_version_id: 'mv_out' });
    }
    if (path.endsWith('/playground'))
      return reply({
        sessions: live,
        models: [],
        prompt_sets: [],
        machines: [{ id: 'node_cpu', label: 'CPU' }],
        engines: [{ id: 'hf-generate', label: 'CPU' }],
      });
    if (path.endsWith('/sessions')) {
      live.push({ ...body, state: 'READY' });
      return reply(live.at(-1));
    }
    if (path.endsWith('/chat')) {
      chats.push(body);
      return reply({ text: 'Answer ' + chats.length });
    }
    if (path.endsWith('/machines'))
      return reply({ items: [{ id: 'node_cpu', hostname: 'Local', status: 'ONLINE' }] });
    if (path.endsWith('/providers'))
      return reply({ items: [{ id: 'prv_mock', name: 'Local planner' }] });
    if (
      (!get && path.endsWith('/tools') && body.name === 'start_eval') ||
      (path.endsWith('/experimenter') && body.action === 'advance')
    ) {
      const ids = retries[body.name ?? body.action];
      ids.push(body.id);
      if (body.id === ids[0])
        return route.fulfill({
          status: 422,
          json: { code: 'MRL-VAL-003', detail: 'Check this request.' },
        });
      return reply({ run_id: 'run_ok' });
    }
    if (path.endsWith('/experimenter')) {
      if (get) return reply({ sessions });
      if (body.action === 'open') {
        expect(body.plan.mode).toBe('ask_every_time');
        expect(body.plan.machines).toEqual(['node_cpu']);
        sessions.push({
          id: body.session,
          plan: { ...body.plan, benchmark: 'suite', template: { config: {} } },
          deadline: new Date(Date.now() + 60000).toISOString(),
          spend: 0,
          runs: 0,
          gpu_seconds: 0,
          journal: [],
        });
      }
      if (body.action === 'step') {
        attempts.push(body.id);
        if (attempts.length === 1)
          return route.fulfill({
            status: 422,
            json: { code: 'MRL-VAL-003', detail: 'Provider did not answer.' },
          });
      }
      if (body.action === 'step')
        sessions[0].journal.push({
          id: 'request',
          tool: 'apply_weight_control',
          state: 'pending',
          reason: 'Review this trial.',
          at: new Date().toISOString(),
          arguments: { control: { ratio: 0.4 } },
        });
      if (body.action === 'approve') {
        expect(body.id).toBe('request');
        sessions[0].journal[0].state = 'done';
      }
      return reply({ session: body.session });
    }
    return reply({ items: [] });
  });
  await page.goto('/#/weight-lab');
  const button = (name) => page.getByRole('button', { name, exact: true });
  await button('Inspect weights').click();
  await expect(page.getByText('Biggest changes')).toBeVisible();
  await page.getByText('model.layers.0.q_proj · sampled').click();
  await accessible(page);
  await button('Controls').click();
  await page.getByRole('combobox', { name: 'Second version', exact: true }).selectOption('mv_1');
  await button('Create experimental version').click();
  await button('Start preview').click();
  await button('Compare answers').click();
  await expect(page.getByText('Answer 10')).toBeVisible();
  expect(chats.length).toBe(10);
  expect(live.map((s) => s.subject)).toEqual(['mv_0', 'mv_out']);
  await accessible(page);
  await button('Experimenter').click();
  await page.getByLabel('Goal', { exact: true }).fill('Improve accuracy');
  await page
    .getByRole('combobox', { name: 'Approvals', exact: true })
    .selectOption('ask_every_time');
  await page.getByRole('combobox', { name: 'AI provider', exact: true }).selectOption('prv_mock');
  await page.getByRole('combobox', { name: 'Merge with', exact: true }).selectOption('mv_1');
  await page.getByRole('combobox', { name: 'Machine', exact: true }).selectOption('node_cpu');
  await accessible(page);
  await button('Start session').click();
  await button('Try next setting').click();
  await button('Start a fresh suggestion').click({ timeout: 4000 });
  await expect(button('Approve')).toBeVisible();
  expect(new Set(attempts).size).toBe(2);
  await accessible(page);
  await button('Approve').click();
  await expect(page.getByText('apply weight control · done')).toBeVisible();
  for (const [action, start, fresh] of [
    ['advance', 'Run best trial at full size', 'Start a fresh full-size run'],
    ['start_eval', 'Start evaluation', 'Start a fresh evaluation'],
  ]) {
    const ids = retries[action];
    await button(start).click();
    await expect.poll(() => ids.length).toBe(1);
    await button(start).click();
    await expect.poll(() => ids.length).toBe(2);
    expect(ids[1]).toEqual(ids[0]);
    await expect(button(fresh)).toBeVisible();
    await button(fresh).click();
    await expect.poll(() => ids.length).toBe(3);
    expect(ids[2]).not.toEqual(ids[0]);
    await expect(button(fresh)).toBeHidden();
  }
});
