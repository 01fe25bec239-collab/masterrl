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

test('adds a local provider, checks its selected machine, labels pairs and exports', async ({
  page,
}) => {
  let provider;
  let labelPolls = 0;
  let labelStarted = false;
  let labelKey;
  let checked = false;
  let probePolls = 0;
  let exported = false;
  const task = {
    id: 'fbt_pair',
    name: 'Pairs',
    project_id: 'prj_lab',
    kind: 'pairwise',
    state: 'OPEN',
    complete: 0,
    items: 2,
  };
  await page.route('http://127.0.0.1:7809/api/v1/**', async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname.slice('/api/v1'.length);
    const reply = (json, status = 200) => route.fulfill({ status, json });
    switch (path) {
      case '/auth/me':
        return reply({ principal_kind: 'local_owner', roles: [], sign_in: 'not_configured' });
      case '/me/scopes':
        return reply({
          orgs: [
            {
              id: 'org_lab',
              name: 'Lab',
              workspaces: [
                { id: 'ws_lab', name: 'Lab', projects: [{ id: 'prj_lab', name: 'Lab' }] },
              ],
            },
          ],
        });
      case '/projects/prj_lab/providers':
        if (request.method() === 'POST') {
          const body = request.postDataJSON();
          expect(body).toMatchObject({
            name: 'local-judge',
            kind: 'local',
            server: 'ollama',
            model: 'judge',
            open_weight: true,
          });
          provider = { ...body, id: 'prv_local' };
          return reply(provider, 201);
        }
        return reply({ items: provider ? [provider] : [], commands_available: false });
      case '/machines':
        return reply({ items: [{ id: 'node_a', status: 'ONLINE', hostname: 'Lab machine' }] });
      case '/providers/prv_local:test':
        expect(request.postDataJSON()).toEqual({ node_id: 'node_a' });
        expect(request.headers()['idempotency-key']).toBeTruthy();
        checked = true;
        return reply({ job_id: 'job_probe' }, 202);
      case '/jobs/job_probe':
        if (++probePolls === 1)
          return reply({ id: 'job_probe', state: 'FINALIZING', finished_at: null });
        return reply({ id: 'job_probe', state: 'COMPLETED', finished_at: '2026-12-10T00:00:00Z' });
      case '/projects/prj_lab/feedback/tasks':
        return reply({ items: [task] });
      case '/feedback/tasks/fbt_pair':
        return reply(task);
      case '/feedback/tasks/fbt_pair/agreement':
        return reply({ annotators: [], disputed: [], complete: 0 });
      case '/providers/prv_local/notice':
        return reply({ blocked: false, notices: [], alternatives: [] });
      case '/feedback/tasks/fbt_pair:label':
        expect(request.postDataJSON()).toEqual({ provider_id: 'prv_local', node_id: 'node_a' });
        const key = request.headers()['idempotency-key'];
        expect(key).toBeTruthy();
        if (!labelKey) {
          labelKey = key;
          return route.abort();
        }
        expect(key).toBe(labelKey);
        labelStarted = true;
        return reply({ id: 'judge', state: 'RUNNING' }, 202);
      case '/feedback/tasks/fbt_pair/labelings':
        if (!labelStarted) return reply({ items: [] });
        return reply({
          items: [
            {
              id: 'judge',
              provider_id: 'prv_local',
              state: labelPolls++ ? 'DONE' : 'RUNNING',
              counts: { labelled: 1, inconsistent: 1 },
            },
          ],
        });
      case '/projects/prj_lab/datasets':
        return reply({ items: [{ id: 'ds_review', name: 'Reviewed pairs' }] });
      case '/feedback/tasks/fbt_pair:export':
        expect(request.postDataJSON()).toMatchObject({ dataset_id: 'ds_review', source: 'ai' });
        expect(request.headers()['idempotency-key']).toBeTruthy();
        exported = true;
        return reply(
          { dataset_version_id: 'dsv_review', rows: 1, schema_id: 'pref.pairwise.v1' },
          202,
        );
      case '/feedback/tasks/fbt_pair/exports':
        return reply({ items: exported ? [{ dataset_version_id: 'dsv_review' }] : [] });
      default:
        return reply({ title: 'Missing test route', status: 404 }, 404);
    }
  });
  await page.goto('/#/settings');
  await page.getByText('Add provider', { exact: true }).click();
  await page.getByLabel('Provider name').fill('local-judge');
  await page.getByLabel('Model name').fill('judge');
  await page.getByRole('button', { name: 'Save provider' }).click();
  await page.getByRole('combobox', { name: 'Machine', exact: true }).selectOption('node_a');
  await page.getByRole('button', { name: 'Test connection' }).click();
  await expect(page.getByText('The provider answered on the selected machine.')).toBeVisible();
  expect(checked).toBe(true);
  await accessible(page);

  await page.goto('/#/feedback');
  await page.getByRole('link', { name: 'Pairs', exact: true }).click();
  await page.getByRole('combobox', { name: 'Provider', exact: true }).selectOption('prv_local');
  await page.getByRole('combobox', { name: 'Machine', exact: true }).selectOption('node_a');
  const start = page.getByRole('button', { name: 'Start AI labelling' });
  await start.click();
  await expect(page.getByRole('alert')).toBeVisible();
  await start.click();
  await expect(
    page.getByText('1 labelled · 1 inconsistent · 0 unreadable or failed'),
  ).toBeVisible();
  await page.getByRole('combobox', { name: 'Dataset', exact: true }).selectOption('ds_review');
  await page.getByLabel('Label source').selectOption('ai');
  await page.getByRole('button', { name: 'Export dataset version' }).click();
  await expect(page.getByRole('link', { name: 'Open dataset version' })).toHaveAttribute(
    'href',
    '#/dataset-versions/dsv_review',
  );
  await accessible(page);
});
