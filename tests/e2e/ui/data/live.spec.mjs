import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { test, expect } from '../../../../apps/desktop/node_modules/@playwright/test/index.mjs';

test('import and transform with a running Solo core and CPU worker', async ({ page }) => {
  const config = process.env.MRL_UI_LIVE_CONFIG;
  test.skip(!config, 'Requires an isolated Solo project and an enrolled CPU worker.');
  const { url, secret, fixture } = JSON.parse(readFileSync(config, 'utf8'));
  const core = new URL(url);
  expect(core.hostname).toBe('127.0.0.1');
  test.setTimeout(420000);
  const name = 'browser-' + Date.now();
  const transformJobs = [];
  let drop = false,
    countWrites = false,
    firstWrites = 0;
  // The desktop main process normally exchanges the renderer token for the launch secret.
  await page.route('http://127.0.0.1:7801/api/v1/**', async (route) => {
    const req = route.request(),
      path = new URL(req.url());
    if (req.method() === 'PUT' && path.pathname.includes('/parts/')) {
      if (path.pathname.endsWith('/1') && drop) return route.abort('connectionreset');
      if (countWrites && path.pathname.endsWith('/0')) firstWrites++;
    }
    const response = await route.fetch({
      url: core.origin + path.pathname + path.search,
      headers: {
        ...(req.headers()['idempotency-key']
          ? { 'idempotency-key': req.headers()['idempotency-key'] }
          : {}),
        'x-mrl-launch-secret': secret,
        'content-type': req.headers()['content-type'] ?? 'application/json',
      },
      maxRedirects: 0,
    });
    if (req.method() === 'POST' && path.pathname.endsWith(':transform-preview')) {
      expect(response.status()).toBe(202);
      transformJobs.push((await response.json()).job_id);
    }
    await route.fulfill({ response });
  });
  await page.goto('/#/models');
  await page.getByLabel('Workspace', { exact: true }).selectOption({ label: 'Browser tests' });
  await page.getByText('Import model', { exact: true }).click();
  await page.getByLabel('Model name').fill(name);
  await page.getByLabel('Import from').selectOption('upload');
  const files = readdirSync(fixture, { withFileTypes: true })
    .filter((file) => file.isFile())
    .map((file) => join(fixture, file.name));
  await page.getByLabel('Choose files').setInputFiles(files);
  await page.getByRole('button', { name: 'Upload or resume' }).click();
  await expect(page.getByText('Files uploaded.')).toBeVisible({ timeout: 30_000 });
  await page.getByRole('button', { name: 'Start import' }).click();
  await expect(page.getByText('READY · EXPERIMENTAL')).toBeVisible({ timeout: 180000 });
  const mv = page.url().split('/').pop();
  await page.goto('/#/datasets');
  await page.getByText('Create dataset', { exact: true }).first().click();
  await page.getByLabel('Dataset name').fill(name);
  await page.getByRole('button', { name: 'Create dataset' }).click();
  const file = {
    name: 'example.jsonl',
    mimeType: 'application/json',
    buffer: Buffer.from(
      Array.from({ length: 3000 }, (_, i) =>
        JSON.stringify({ text: 'Line ' + i + ' ' + 'A sentence for training. '.repeat(30) }),
      ).join('\n'),
    ),
  };
  drop = true;
  countWrites = true;
  await page.getByLabel('Choose files').setInputFiles(file);
  await page.getByRole('button', { name: 'Upload or resume' }).click();
  await expect(page.getByText(/1 of 2 parts saved/)).toBeVisible({ timeout: 20000 });
  await page.reload();
  drop = false;
  await page.getByLabel('Choose files').setInputFiles(file);
  await page.getByRole('button', { name: 'Upload or resume' }).click();
  await expect(page.getByText('Files uploaded.')).toBeVisible();
  expect(firstWrites).toBe(1);
  countWrites = false;
  await page.getByRole('button', { name: 'Prepare version' }).click();
  await expect(page.getByText(/READY · .* records/)).toBeVisible({ timeout: 120000 });
  const parentUrl = page.url();
  const parent = parentUrl.split('/').pop();
  await page.getByRole('button', { name: 'Validation', exact: true }).click();
  await expect(page.getByText('schema · full · Passed')).toBeVisible();
  await page.getByRole('button', { name: 'Statistics', exact: true }).click();
  await expect(page.getByText('text length distribution')).toBeVisible();
  await page.getByRole('button', { name: 'Tokenization', exact: true }).click();
  await page.getByLabel('Ready model version ID').fill(mv);
  await page.getByRole('button', { name: 'Preview tokens' }).click();
  await expect(page.getByText('Token offsets', { exact: true }).first()).toBeVisible({
    timeout: 120000,
  });
  await page.getByRole('button', { name: 'Transform', exact: true }).click();
  const preview = page.getByRole('button', { name: 'Preview transform', exact: true });
  await preview.click();
  await expect.poll(() => transformJobs.length).toBe(1);
  await preview.click();
  await expect.poll(() => transformJobs.length).toBe(2);
  expect(transformJobs[1]).toBe(transformJobs[0]);
  const commit = page.getByRole('button', { name: 'Create transformed version' });
  await expect(commit).toBeEnabled({ timeout: 120000 });
  await commit.click();
  await expect(page.getByRole('heading', { name: 'Dataset version 2' })).toBeVisible();
  await expect(page.getByText(/READY · .* records/)).toBeVisible({ timeout: 120000 });
  await page.getByRole('link', { name: 'View lineage' }).click();
  await page.getByRole('button', { name: 'Show as table' }).click();
  await expect(page.getByRole('cell', { name: parent, exact: true }).first()).toBeVisible();

  await page.goto(parentUrl);
  await page.getByRole('link', { name: 'All dataset versions' }).click();
  await page.getByLabel('Choose files').setInputFiles({
    name: 'invalid.jsonl',
    mimeType: 'application/json',
    buffer: Buffer.from('{"wrong":"This record has no text field."}'),
  });
  await page.getByRole('button', { name: 'Upload or resume' }).click();
  await expect(page.getByText('Files uploaded.')).toBeVisible();
  await page.getByRole('button', { name: 'Prepare version' }).click();
  await expect(page.getByText(/INVALID · .* records/)).toBeVisible({ timeout: 120000 });
  await page.getByRole('button', { name: 'Validation', exact: true }).click();
  await expect(page.getByText(/Validation failed/)).toBeVisible();
});
