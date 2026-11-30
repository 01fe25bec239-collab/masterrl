import { test, expect } from '../../../../apps/desktop/node_modules/@playwright/test/index.mjs';
import { createRequire } from 'node:module';
import { createHash } from 'node:crypto';
const webRequire = createRequire(new URL('../../../../apps/web/package.json', import.meta.url));
async function accessible(page) {
  await page.addScriptTag({ path: webRequire.resolve('axe-core/axe.min.js') });
  const violations = await page.evaluate(async () =>
    (await window.axe.run(document.querySelector('main'))).violations.map((v) => ({
      id: v.id,
      nodes: v.nodes.map((n) => n.target),
    })),
  );
  expect(violations).toEqual([]);
}
test('import, resume across a reload, preview a transform and trace its parent', async ({
  page,
}) => {
  test.setTimeout(90000);
  const items = (items) => ({ items, next_cursor: null });
  let modelPoll = 0,
    datasetPoll = 0,
    imported = false,
    prepared = false,
    created = false,
    derived = false,
    previewed = false,
    interrupted = true;
  const parts = new Map(),
    writes = [];
  let upload;
  const model = { id: 'mdl_one', name: 'tiny-model', project_id: 'prj_a' };
  const mv = {
    id: 'mv_a',
    model_id: model.id,
    seq: 1,
    state: 'READY',
    stage: 'EXPERIMENTAL',
    license: { acknowledged: true },
    compatibility: {},
    files: [],
  };
  const ds = {
    id: 'ds_one',
    project_id: 'prj_a',
    name: 'Small corpus',
    sensitivity: 'internal',
    license: 'unknown',
  };
  const version = {
    id: 'dsv_one',
    dataset_id: ds.id,
    seq: 1,
    state: 'READY',
    schema_id: 'pretrain.text.v1',
    row_count: 2,
  };
  await page.route('http://127.0.0.1:7801/api/v1/**', async (route) => {
    const req = route.request(),
      path = new URL(req.url()).pathname.slice('/api/v1'.length),
      method = req.method();
    const json = (value, status = 200) => route.fulfill({ status, json: value });
    if (path === '/me/scopes')
      return json({
        orgs: [
          {
            id: 'org_a',
            name: 'Org',
            workspaces: [
              { id: 'ws_a', name: 'Workspace', projects: [{ id: 'prj_a', name: 'Project' }] },
            ],
          },
        ],
      });
    if (path === '/auth/me')
      return json({ principal_kind: 'local_owner', roles: [], sign_in: 'not_configured' });
    if (path === '/projects/prj_a/models') return json(items(imported ? [model] : []));
    if (path === '/projects/prj_a/models:import') {
      expect(req.postDataJSON().source).toEqual({
        kind: 'hub',
        repo: 'sample/tiny',
        revision: 'main',
      });
      imported = true;
      return json({ ...mv, state: 'IMPORTING' }, 202);
    }
    if (path === '/model-versions/mv_a')
      return json({ ...mv, state: modelPoll++ ? 'READY' : 'IMPORTING' });
    if (path === '/models/mdl_one') return json(model);
    if (path === '/models/mdl_one/versions') return json(items([mv]));
    if (path === '/projects/prj_a/datasets' && method === 'POST') {
      created = true;
      return json(ds, 201);
    }
    if (path === '/projects/prj_a/datasets') return json(items(created ? [ds] : []));
    if (path === '/datasets/ds_one') return json(ds);
    if (path === '/uploads' && method === 'POST') {
      expect(upload).toBeUndefined();
      upload = {
        ...req.postDataJSON(),
        id: 'up_a',
        state: 'OPEN',
        part_count: 4,
        part_size: 12,
        parts_received: [],
      };
      return json(upload, 201);
    }
    if (path === '/uploads/up_a') return json({ ...upload, parts_received: [...parts.keys()] });
    if (path.startsWith('/uploads/up_a/parts/')) {
      const n = Number(path.split('/').pop());
      if (n === 3 && interrupted) return route.abort('connectionreset');
      writes.push(n);
      parts.set(n, req.postDataBuffer());
      return json({ part: n });
    }
    if (path === '/uploads/up_a:complete') {
      const bytes = Buffer.concat([...parts.keys()].sort().map((n) => parts.get(n)));
      expect(createHash('sha256').update(bytes).digest('hex')).toBe(upload.sha256);
      upload.state = 'COMPLETED';
      return json(upload);
    }
    if (path === '/datasets/ds_one/versions' && method === 'POST') {
      const body = req.postDataJSON();
      if (body.source === 'transform') {
        expect(previewed).toBe(true);
        expect(body.parent_version_id).toBe(version.id);
        derived = true;
        return json({ ...version, id: 'dsv_two', seq: 2 }, 202);
      }
      expect(body.uploads).toEqual(['up_a']);
      prepared = true;
      return json(version, 202);
    }
    if (path === '/datasets/ds_one/versions') return json(items(prepared ? [version] : []));
    if (path === '/dataset-versions/dsv_one')
      return json({ ...version, state: datasetPoll++ ? 'READY' : 'VALIDATING' });
    if (path === '/dataset-versions/dsv_two') return json({ ...version, id: 'dsv_two', seq: 2 });
    if (path.endsWith('/records')) return json(items([{ index: 0, record: { text: 'hello' } }]));
    if (path.endsWith(':transform-preview')) return json({ job_id: 'job_preview' }, 202);
    if (path.endsWith('/work/job_preview')) {
      previewed = true;
      return json({ state: 'SUCCEEDED', report: { rows: [{ text: 'hello' }] } });
    }
    if (path === '/lineage/dsv_two' && derived)
      return json({
        root: 'dsv_two',
        nodes: ['dsv_one', 'dsv_two'].map((id) => ({ id, redacted: false, kind: 'dsv' })),
        edges: [{ from: 'dsv_two', to: 'dsv_one', relation: 'derived_from' }],
        truncated: false,
      });
    return json({ title: 'Missing test route', status: 404, detail: path }, 404);
  });
  await page.goto('/#/models');
  await page.getByText('Import model', { exact: true }).click();
  await page.getByLabel('Model name').fill(model.name);
  await page.getByLabel('Repository (owner/name)').fill('sample/tiny');
  await accessible(page);
  await page.getByRole('button', { name: 'Start import' }).click();
  await expect(page.getByText('READY · EXPERIMENTAL')).toBeVisible();
  await accessible(page);
  await page.getByRole('link', { name: 'All versions' }).click();
  await expect(page.getByRole('link', { name: 'Version 1' })).toBeVisible();
  await accessible(page);
  await page.goto('/#/datasets');
  await page.getByText('Create dataset', { exact: true }).first().click();
  await page.getByLabel('Dataset name').fill(ds.name);
  await accessible(page);
  await page.getByRole('button', { name: 'Create dataset' }).click();
  const file = {
    name: 'records.jsonl',
    mimeType: 'application/json',
    buffer: Buffer.from('{"text":"hello"}\n{"text":"welcome to training"}\n'),
  };
  await page.getByLabel('Choose files').setInputFiles(file);
  await page.getByRole('button', { name: 'Upload or resume' }).click();
  await expect(page.getByText('records.jsonl · 3 of 4 parts saved')).toBeVisible();
  await accessible(page);
  await page.reload();
  interrupted = false;
  await page.getByLabel('Choose files').setInputFiles(file);
  await page.getByRole('button', { name: 'Upload or resume' }).click();
  await expect(page.getByText('Files uploaded.')).toBeVisible();
  expect(writes.sort()).toEqual([0, 1, 2, 3]);
  await page.getByRole('button', { name: 'Prepare version' }).click();
  await expect(page.getByText('READY · 2 records')).toBeVisible();
  await accessible(page);
  await page.getByRole('button', { name: 'Transform', exact: true }).click();
  await page.getByRole('button', { name: 'Preview transform' }).click();
  await page.getByRole('button', { name: 'Create transformed version' }).click();
  await expect(page.getByRole('heading', { name: 'Dataset version 2' })).toBeVisible();
  await page.getByRole('link', { name: 'View lineage' }).click();
  await expect(page.getByRole('img', { name: /Lineage connections/ })).toBeVisible();
  await accessible(page);
  await page.getByRole('button', { name: 'Show as table' }).focus();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('row', { name: 'dsv_two derived from dsv_one' })).toBeVisible();
  await accessible(page);
  await page.goto('/#/lineage');
  await expect(page.getByRole('button', { name: 'Find connections' })).toBeVisible();
  await accessible(page);
});
