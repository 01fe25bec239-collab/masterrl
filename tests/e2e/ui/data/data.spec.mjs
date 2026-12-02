import { test, expect } from '../../../../apps/desktop/node_modules/@playwright/test/index.mjs';
import { createRequire } from 'node:module';
import { createHash } from 'node:crypto';
const webRequire = createRequire(new URL('../../../../apps/web/package.json', import.meta.url));
async function accessible(page) {
  await page.addScriptTag({ path: webRequire.resolve('axe-core/axe.min.js') });
  const violations = await page.evaluate(async () =>
    (await window.axe.run()).violations.map((v) => ({
      id: v.id,
      nodes: v.nodes.map((n) => n.target),
    })),
  );
  expect(violations).toEqual([]);
}

test('imports only a resolved Hub commit and honors the opened version’s approval scope', async ({
  page,
}) => {
  const repo = 'owner/model';
  const first = 'ab'.repeat(20);
  const commit = 'cd'.repeat(20);
  const card = `https://huggingface.co/${repo}/blob/${commit}/README.md`;
  const license = `https://huggingface.co/${repo}/blob/${commit}/LICENSE`;
  const version = {
    id: 'mv_hub',
    model_id: 'mdl_hub',
    seq: 1,
    state: 'READY',
    stage: 'EXPERIMENTAL',
    license: {},
    requires_remote_code: true,
    revision: commit,
    scope: { project_id: 'prj_other', can_approve_remote_code: false },
  };
  let firstImport;
  let branchAdvanced = false;
  await page.route('http://127.0.0.1:7801/api/v1/**', async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const json = (value, status = 200) => route.fulfill({ status, json: value });
    switch (url.pathname) {
      case '/api/v1/auth/me':
        return json({ principal_kind: 'local_owner', roles: [], sign_in: 'not_configured' });
      case '/api/v1/me/scopes':
        return json({ orgs: [] });
      case '/api/v1/projects/prj_a/models':
        return json({ items: [] });
      case '/api/v1/projects/prj_a/models:resolve-hub':
        expect(url.searchParams.get('repo')).toBe(repo);
        if (url.searchParams.get('revision') === 'main') return json({ commit: first });
        expect(url.searchParams.get('revision')).toBe('release');
        return json({
          commit: branchAdvanced ? first : commit,
          card_url: card,
          license_url: license,
        });
      case '/api/v1/projects/prj_a/models:import': {
        const body = request.postDataJSON();
        expect(body.source).toEqual({ kind: 'hub', repo, revision: commit });
        const key = request.headers()['idempotency-key'];
        expect(key).toBeTruthy();
        if (!firstImport) {
          firstImport = { body, key };
          branchAdvanced = true;
          return route.abort('connectionreset');
        }
        expect({ body, key }).toEqual(firstImport);
        return json(version, 202);
      }
      case '/api/v1/model-versions/mv_hub':
        return json(version);
      case '/api/v1/model-versions/mv_hub/source-docs':
        return json({ card: null, license: null });
      default:
        return json({ title: 'Missing test route', status: 404 }, 404);
    }
  });
  await page.goto('/#/models');
  await page.getByLabel('Project ID', { exact: true }).fill('prj_a');
  await page.getByRole('button', { name: 'Open project' }).click();
  await page.getByText('Import model', { exact: true }).click();
  await page.getByLabel('Repository (owner/name)').fill(repo);
  const start = page.getByRole('button', { name: 'Start import' });
  const resolve = page.getByRole('button', { name: 'Resolve revision' });
  await expect(start).toBeDisabled();
  await resolve.click();
  await expect(page.getByText(`Pinned commit · ${first}`)).toBeVisible();
  await page.getByLabel('Revision', { exact: true }).fill('release');
  await expect(start).toBeDisabled();
  await resolve.click();
  await expect(page.getByRole('link', { name: 'Model card on the Hub' })).toHaveAttribute(
    'href',
    card,
  );
  await expect(page.getByRole('link', { name: 'License on the Hub' })).toHaveAttribute(
    'href',
    license,
  );
  await page.getByLabel('Model name').fill('Hub model');
  await start.click();
  await expect.poll(() => branchAdvanced).toBe(true);
  await page.reload();
  await page.getByLabel('Project ID', { exact: true }).fill('prj_a');
  await page.getByRole('button', { name: 'Open project' }).click();
  await page.getByText('Import model', { exact: true }).click();
  await expect(page.getByText(`Hub model · ${repo} · Pinned commit ${commit}`)).toBeVisible();
  await page.getByRole('button', { name: 'Retry saved Hub import' }).click();
  await expect(page.getByText(/files can run hidden code/)).toBeVisible();
  await expect(page.getByRole('button', { name: 'Approve code for this revision' })).toHaveCount(0);
});

test('Hub drafts stay separate across tabs and survive closing the renderer', async ({
  context,
  page,
}) => {
  const sent = [];
  const commits = { 'owner/first': 'ab'.repeat(20), 'owner/second': 'cd'.repeat(20) };
  await context.route('http://127.0.0.1:7801/api/v1/**', async (route) => {
    const req = route.request();
    const url = new URL(req.url());
    switch (url.pathname) {
      case '/api/v1/auth/me':
        return route.fulfill({
          json: { principal_kind: 'local_owner', roles: [], sign_in: 'not_configured' },
        });
      case '/api/v1/me/scopes':
        return route.fulfill({ json: { orgs: [] } });
      case '/api/v1/projects/prj_a/models':
        return route.fulfill({ json: { items: [] } });
      case '/api/v1/projects/prj_a/models:resolve-hub':
        return route.fulfill({ json: { commit: commits[url.searchParams.get('repo')] } });
      case '/api/v1/projects/prj_a/models:import':
        sent.push({ source: req.postDataJSON().source, key: req.headers()['idempotency-key'] });
        if (sent.length === 4) return route.fulfill({ status: 202, json: { id: 'mv_accepted' } });
        return route.abort('connectionreset');
      default:
        return route.fulfill({ status: 404, json: { title: 'Missing test route' } });
    }
  });
  const prepare = async (tab, repo) => {
    await tab.goto('/#/models');
    await tab.getByLabel('Project ID', { exact: true }).fill('prj_a');
    await tab.getByRole('button', { name: 'Open project' }).click();
    await tab.getByText('Import model', { exact: true }).click();
    await tab.getByLabel('Model name').fill(repo);
    await tab.getByLabel('Repository (owner/name)').fill(repo);
    await tab.getByRole('button', { name: 'Resolve revision' }).click();
    await expect(tab.getByText(`Pinned commit · ${commits[repo]}`)).toBeVisible();
  };
  const other = await context.newPage();
  await prepare(page, 'owner/first');
  await prepare(other, 'owner/second');
  await page.getByRole('button', { name: 'Start import' }).click();
  await expect.poll(() => sent.length).toBe(1);
  await other.getByRole('button', { name: 'Start import' }).click();
  await expect.poll(() => sent.length).toBe(2);
  expect(sent.map((entry) => entry.source)).toEqual(
    Object.entries(commits).map(([repo, revision]) => ({ kind: 'hub', repo, revision })),
  );
  expect(new Set(sent.map((entry) => entry.key)).size).toBe(2);
  await page.close();
  await other.close();
  const replacement = await context.newPage();
  await prepare(replacement, 'owner/second');
  await replacement.getByRole('button', { name: 'Start import' }).click();
  await expect.poll(() => sent.length).toBe(3);
  expect(sent[2]).toEqual(sent[1]);

  const accepting = await context.newPage();
  await prepare(accepting, 'owner/second');
  await accepting.getByRole('button', { name: 'Start import' }).click();
  await expect(accepting).toHaveURL(/model-versions\/mv_accepted/);
  await expect
    .poll(() =>
      replacement.evaluate(
        () => JSON.parse(localStorage.getItem('mrl.models.hub-import.prj_a')).length,
      ),
    )
    .toBe(1);
  await replacement.getByRole('button', { name: 'Retry saved Hub import' }).last().click();
  await expect.poll(() => sent.length).toBe(5);
  expect(sent[4]).toEqual(sent[1]);
});

test('the run detail Lineage tab has an accessible diagram and keyboard-operated table', async ({
  page,
}) => {
  await page.route('http://127.0.0.1:7801/api/v1/**', async (route) => {
    switch (new URL(route.request().url()).pathname) {
      case '/api/v1/auth/me':
        return route.fulfill({
          json: { principal_kind: 'local_owner', roles: [], sign_in: 'not_configured' },
        });
      case '/api/v1/me/scopes':
        return route.fulfill({ json: { orgs: [] } });
      case '/api/v1/runs/run_fixture':
        return route.fulfill({
          json: { id: 'run_fixture', name: 'Fixture run', state: 'COMPLETED', algorithm_id: 'sft' },
        });
      case '/api/v1/lineage/run_fixture':
        return route.fulfill({
          json: {
            root: 'run_fixture',
            nodes: [
              { id: 'run_fixture', kind: 'run', redacted: false },
              { id: 'ckpt_fixture', kind: 'ckpt', redacted: false },
            ],
            edges: [{ from: 'run_fixture', to: 'ckpt_fixture', relation: 'produced' }],
            truncated: false,
          },
        });
      default:
        return route.fulfill({ status: 404, json: { title: 'Missing test route' } });
    }
  });
  await page.goto('/#/runs/run_fixture');
  await expect(page.getByRole('heading', { name: 'Fixture run' })).toBeVisible();
  await page
    .getByRole('navigation', { name: 'Run sections' })
    .getByRole('link', { name: 'Lineage' })
    .click();
  await expect(page.getByRole('img', { name: /Lineage connections/ })).toBeVisible();
  await accessible(page);
  await page.getByRole('button', { name: 'Show as table' }).focus();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('row', { name: 'run_fixture produced ckpt_fixture' })).toBeVisible();
  await accessible(page);
});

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
    interrupted = true,
    acknowledged = false,
    approved = false,
    importKey,
    reportErrors = 0;
  const uploads = new Map();
  const model = { id: 'mdl_one', name: 'tiny-model', project_id: 'prj_a' };
  const mv = {
    id: 'mv_a',
    model_id: model.id,
    seq: 1,
    state: 'READY',
    stage: 'EXPERIMENTAL',
    license: { acknowledged: false, spdx: 'apache-2.0', sha256: 'ba'.repeat(32) },
    revision: 'test-revision',
    requires_remote_code: true,
    remote_code_approved: false,
    compatibility: {},
    files: [],
    scope: { project_id: 'prj_other', can_approve_remote_code: true },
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
        kind: 'upload',
        files: { 'config.json': 'up_config.json', 'model.safetensors': 'up_model.safetensors' },
      });
      if (!imported) {
        imported = true;
        importKey = req.headers()['idempotency-key'];
        expect(importKey).toBeTruthy();
        return route.abort('connectionreset');
      }
      expect(req.headers()['idempotency-key']).toBe(importKey);
      return json({ ...mv, state: 'IMPORTING' }, 202);
    }
    if (path === '/model-versions/mv_a')
      return json({
        ...mv,
        license: { ...mv.license, acknowledged },
        remote_code_approved: approved,
        state: modelPoll++ ? 'READY' : 'IMPORTING',
      });
    if (path === '/model-versions/mv_a/source-docs')
      return json({ card: '# The stored model card', license: 'The exact stored license.' });
    if (path === '/model-versions/mv_a:acknowledge-license') {
      expect(req.postDataJSON()).toEqual({ license_sha256: mv.license.sha256 });
      acknowledged = true;
      return json(mv);
    }
    if (path === '/model-versions/mv_a:approve-remote-code') {
      expect(req.postDataJSON()).toEqual({ revision: mv.revision });
      approved = true;
      return json(mv);
    }
    if (path === '/models/mdl_one') return json(model);
    if (path === '/models/mdl_one/versions') return json(items([mv]));
    if (path === '/projects/prj_a/datasets' && method === 'POST') {
      created = true;
      return json(ds, 201);
    }
    if (path === '/projects/prj_a/datasets') return json(items(created ? [ds] : []));
    if (path === '/datasets/ds_one') return json(ds);
    if (path === '/uploads' && method === 'POST') {
      const body = req.postDataJSON();
      const id = 'up_' + body.filename;
      expect(uploads.has(id)).toBe(false);
      const upload = {
        ...body,
        id,
        state: 'OPEN',
        expires_at: new Date(Date.now() + 60_000).toISOString(),
        part_count: Math.ceil(body.size / 12),
        part_size: 12,
        parts_received: [],
      };
      uploads.set(id, { upload, parts: new Map(), writes: [] });
      return json(upload, 201);
    }
    const uploadPath = /^\/uploads\/([^/:]+)(?:(:complete)|\/parts\/(\d+))?$/.exec(path);
    if (uploadPath) {
      const { upload, parts, writes } = uploads.get(uploadPath[1]);
      const part = uploadPath[3];
      if (part !== undefined) {
        expect(path).not.toContain('up_expired');
        const n = Number(part);
        if (upload.filename === 'second.jsonl' && n === 3 && interrupted)
          return route.abort('connectionreset');
        writes.push(n);
        parts.set(n, req.postDataBuffer());
        // The core kept these bytes even though the client missed the response.
        if (upload.filename === 'second.jsonl' && n === 1) return route.abort('connectionreset');
        return json({ part: n });
      }
      if (uploadPath[2]) {
        const bytes = Buffer.concat([...parts.keys()].sort().map((n) => parts.get(n)));
        expect(createHash('sha256').update(bytes).digest('hex')).toBe(upload.sha256);
        upload.state = 'COMPLETED';
      }
      return json({ ...upload, parts_received: [...parts.keys()] });
    }
    if (path === '/datasets/ds_one/versions' && method === 'POST') {
      const body = req.postDataJSON();
      if (body.source === 'transform') {
        expect(previewed).toBe(true);
        expect(body.parent_version_id).toBe(version.id);
        derived = true;
        return json({ ...version, id: 'dsv_two', seq: 2 }, 202);
      }
      expect(body.uploads).toEqual(['up_records.jsonl', 'up_second.jsonl']);
      prepared = true;
      return json(version, 202);
    }
    if (path === '/datasets/ds_one/versions') return json(items(prepared ? [version] : []));
    if (path === '/dataset-versions/dsv_one')
      return json({ ...version, state: datasetPoll++ ? 'READY' : 'VALIDATING' });
    if (path === '/dataset-versions/dsv_two') return json({ ...version, id: 'dsv_two', seq: 2 });
    if (path.endsWith('/records')) return json(items([{ index: 0, record: { text: 'hello' } }]));
    if (path.endsWith('/validation'))
      return json({
        report: {
          passed: true,
          valid: 4,
          invalid: 0,
          duplicates: 0,
          examples: [],
          checks: { schema: 'full', duplicates: 'sampled', leakage: 'skipped' },
          check_passed: { schema: true, duplicates: false, leakage: null },
        },
      });
    if (path.endsWith('/stats'))
      return json({
        field_lengths: { text: { min: 5, mean: 7, max: 15 } },
        field_length_histograms: { text: [{ low: 5, high: 15, count: 4 }] },
      });
    if (path.endsWith(':tokenize-preview')) {
      expect(req.postDataJSON()).toEqual({ model_version_id: mv.id });
      return json({ job_id: 'job_tokens' }, 202);
    }
    if (path.endsWith('/work/job_tokens'))
      return json({
        state: 'COMPLETED',
        report: {
          over_context_pct: 50,
          histogram: [
            { low: 0, high: 512, count: 1 },
            { low: 512, high: null, count: 1 },
          ],
          samples: [
            {
              record: 1,
              text: '🐢x',
              tokens: 3,
              segments: [],
              token_offsets: [[0, 1], [1, 2], null],
            },
          ],
        },
      });
    if (path.endsWith(':transform-preview')) {
      expect(req.headers()['idempotency-key']).toBeTruthy();
      return json({ job_id: 'job_preview' }, 202);
    }
    if (path.endsWith('/work/job_preview')) {
      if (reportErrors++ < 3) return json({ title: 'Temporarily unavailable', status: 503 }, 503);
      previewed = true;
      return json({
        state: 'COMPLETED',
        report: {
          truncated: true,
          rows: [
            { index: 0, before: { text: 'hello' }, after: { text: 'hello' }, split: 'train' },
            { index: 1, before: null, after: null, truncated: true },
          ],
        },
      });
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
  await page.getByLabel('Import from').selectOption('upload');
  const modelFiles = [
    { name: 'config.json', mimeType: 'application/json', buffer: Buffer.from('{}') },
    {
      name: 'model.safetensors',
      mimeType: 'application/octet-stream',
      buffer: Buffer.from('tiny model test upload'),
    },
  ];
  await page.getByLabel('Choose files').setInputFiles(modelFiles);
  await expect(page.getByRole('button', { name: 'Start import' })).toBeDisabled();
  await accessible(page);
  await page.getByRole('button', { name: 'Upload or resume' }).click();
  await expect(page.getByText('Files uploaded.')).toBeVisible();
  await accessible(page);
  await page.getByRole('button', { name: 'Start import' }).click();
  await expect(
    page.getByText('The app could not reach its core service on this computer.'),
  ).toBeVisible();
  await page.getByRole('button', { name: 'Start import' }).click();
  await expect(page.getByText('READY · EXPERIMENTAL')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Acknowledge license' })).toBeDisabled();
  await expect(page.getByText(/files can run hidden code/)).toBeVisible();
  await page.getByText('Stored license text', { exact: true }).click();
  await expect(page.getByText('The exact stored license.')).toBeVisible();
  await page.getByText('Stored model card', { exact: true }).click();
  await expect(page.getByText('# The stored model card')).toBeVisible();
  await accessible(page);
  await page.getByLabel('I accept this license for the project').check();
  await page.getByRole('button', { name: 'Acknowledge license' }).click();
  await expect(page.getByText('License accepted')).toBeVisible();
  await page.getByRole('button', { name: 'Approve code for this revision' }).click();
  await expect(page.getByRole('button', { name: 'Approve code for this revision' })).toHaveCount(0);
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
  const sha = createHash('sha256').update(file.buffer).digest('hex');
  const expired = {
    id: 'up_expired',
    state: 'OPEN',
    expires_at: '2000-01-01T00:00:00Z',
    project_id: 'prj_a',
    filename: file.name,
    sha256: sha,
  };
  uploads.set(expired.id, { upload: expired, parts: new Map(), writes: [] });
  await page.evaluate(
    ({ filename, sha256, id }) =>
      localStorage.setItem(
        JSON.stringify(['mrl.upload.v1', 'prj_a', filename, sha256]),
        JSON.stringify({ id }),
      ),
    expired,
  );
  await page.getByLabel('Choose files').setInputFiles([file, { ...file, name: 'second.jsonl' }]);
  await page.getByRole('button', { name: 'Upload or resume' }).click();
  await expect(page.getByText('second.jsonl · 3 of 4 parts saved')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Prepare version' })).toBeDisabled();
  await expect(
    page.getByText('The app could not reach its core service on this computer.'),
  ).toBeVisible();
  await accessible(page);
  await page.reload();
  interrupted = false;
  await page.getByLabel('Choose files').setInputFiles([file, { ...file, name: 'second.jsonl' }]);
  await page.getByRole('button', { name: 'Upload or resume' }).click();
  await expect(page.getByText('Files uploaded.')).toBeVisible();
  for (const { upload, writes } of uploads.values())
    expect(writes.sort()).toEqual(Array.from({ length: upload.part_count ?? 0 }, (_, n) => n));
  await page.getByRole('button', { name: 'Prepare version' }).click();
  await expect(page.getByText('READY · 2 records')).toBeVisible();
  await accessible(page);
  await page.getByRole('button', { name: 'Validation', exact: true }).click();
  await expect(page.getByText(/Validation passed/)).toBeVisible();
  await expect(page.getByText('schema · full · Passed')).toBeVisible();
  await expect(page.getByText('duplicates · sampled · Failed')).toBeVisible();
  await expect(page.getByText('leakage · skipped · Not run')).toBeVisible();
  await accessible(page);
  await page.getByRole('button', { name: 'Statistics', exact: true }).click();
  await expect(page.getByText('Field lengths (characters)')).toBeVisible();
  await expect(page.getByText('text length distribution')).toBeVisible();
  await accessible(page);
  await page.getByRole('button', { name: 'Tokenization', exact: true }).click();
  await page.getByLabel('Ready model version ID').fill(mv.id);
  await page.getByRole('button', { name: 'Preview tokens' }).click();
  await expect(page.getByText('Over 512 tokens: 1 sequences')).toBeVisible();
  await page.getByText('Token offsets', { exact: true }).click();
  await expect(page.getByText('"🐢"', { exact: true })).toBeVisible();
  await expect(page.getByText('"x"', { exact: true })).toBeVisible();
  await expect(page.getByText('Special token')).toBeVisible();
  await accessible(page);
  await page.getByRole('button', { name: 'Transform', exact: true }).click();
  await page.getByRole('button', { name: 'Preview transform' }).click();
  await expect(page.getByRole('cell', { name: 'train', exact: true })).toBeVisible();
  await expect(page.getByText(/Record is too large/)).toBeVisible();
  await accessible(page);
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
