import { createRequire } from 'node:module';
import { test, expect } from '../../../../apps/desktop/node_modules/@playwright/test/index.mjs';

const webRequire = createRequire(new URL('../../../../apps/web/package.json', import.meta.url));
const origin = process.env.MRL_UI_TRAINING_URL;
const inputs = JSON.parse(process.env.MRL_UI_TRAINING_INPUTS ?? '{}');
const headers = { Authorization: 'Bearer training-browser' };

async function accessible(page) {
  await page.addScriptTag({ path: webRequire.resolve('axe-core/axe.min.js') });
  expect(
    await page.evaluate(async () =>
      (await window.axe.run()).violations.map((violation) => ({
        id: violation.id,
        nodes: violation.nodes.map((node) => node.target),
      })),
    ),
  ).toEqual([]);
}

async function api(request, method, path, data, key) {
  return request.fetch(origin + '/api/v1' + path, {
    method,
    data,
    timeout: 180_000,
    headers: { ...headers, ...(key ? { 'Idempotency-Key': key } : {}) },
  });
}

async function start(page, path) {
  await page.goto('/#' + path);
  for (const [label, id] of [
    ['Organization', inputs.org],
    ['Workspace', inputs.workspace],
    ['Project', inputs.project],
  ]) {
    const picker = page.getByLabel(label, { exact: true });
    await expect(picker).toBeVisible();
    if ((await picker.inputValue()) !== id) await picker.selectOption(id);
  }
}

async function validate(page) {
  await page.getByRole('button', { name: 'Check settings' }).click();
  await expect(page.getByText('These settings can start.')).toBeVisible({ timeout: 100_000 });
}

test('the guided planner is repeatable and agrees with preflight', async ({ request }) => {
  test.skip(!origin, 'Requires the enrolled CPU stack.');
  const body = {
    project_id: inputs.project,
    goal_id: 'learn-basics',
    data: { dataset_version_id: inputs.data },
    base_model_version_id: inputs.model,
  };
  const plan = async () => {
    const answer = await api(request, 'POST', '/guided/plan', body);
    expect(answer.status()).toBe(200);
    return (await answer.json()).plans;
  };
  const plans = await plan();
  expect(await plan()).toEqual(plans);
  const runnable = plans.find((p) => p.submission);
  expect(runnable).toBeTruthy();
  const checked = await api(request, 'POST', '/runs:preflight', {
    project_id: inputs.project,
    run: runnable.submission,
  });
  expect(checked.status()).toBe(200);
  expect((await checked.json()).verdict).toEqual(runnable.verdict);
});

test('Guided training through the saved model, with axe on every screen', async ({ page }) => {
  test.skip(!origin, 'Requires the enrolled CPU stack.');
  await start(page, '/guided');
  await expect(page.getByRole('heading', { name: 'What should your model learn?' })).toBeVisible();
  await accessible(page);
  await page.getByRole('button', { name: /Just learn how fine-tuning works/ }).click();
  await page.getByLabel('Where are your examples?').selectOption('sample');
  await page.getByRole('button', { name: 'Prepare examples' }).click();
  await page.getByRole('button', { name: 'Use these examples' }).click({ timeout: 120_000 });
  await accessible(page);
  await page.getByRole('button', { name: 'Find a training plan' }).click();
  await page.getByRole('button', { name: 'Change plan' }).click({ timeout: 160_000 });
  await page
    .getByRole('article')
    .filter({ hasText: 'Main processor' })
    .getByRole('button', { name: 'Use this plan' })
    .click();
  await accessible(page);
  await validate(page);
  await page.getByRole('button', { name: 'Review and start' }).click();
  await accessible(page);
  await page.getByRole('button', { name: 'Start training' }).click();
  await expect(page.getByRole('heading', { name: 'Try your model' })).toBeVisible({
    timeout: 240_000,
  });
  await accessible(page);
  await page.getByRole('link', { name: 'Open training samples' }).click();
  await expect(page.getByRole('heading', { name: 'Samples', exact: true })).toBeVisible();
  await accessible(page);
  await page.getByRole('link', { name: 'Open evaluation results' }).click();
  await expect(page.getByRole('heading', { name: 'Evaluations', exact: true })).toBeVisible();
  await accessible(page);
});

test('Advanced refusal, training, live loss, pause, resume, promotion and restart', async ({
  page,
  request,
}) => {
  test.skip(!origin, 'Requires the enrolled CPU stack.');
  await start(page, '/runs/new');
  const next = page.getByRole('button', { name: 'Next', exact: true });
  await page
    .getByRole('combobox', { name: 'Model', exact: true })
    .selectOption({ label: 'tiny-llama' });
  await page.getByLabel('Model version').selectOption(inputs.model);
  await accessible(page);
  await next.click();
  const methods = page.getByLabel('Training method');
  await expect.poll(() => methods.locator('option').count()).toBeGreaterThan(1);
  const sft = await methods
    .locator('option')
    .evaluateAll(
      (opts) =>
        opts.find((option) => option.value.includes('trl@') && option.value.endsWith('/sft'))
          ?.value,
    );
  expect(sft).toBeTruthy();
  await methods.selectOption(sft);
  await page.getByLabel('How to update the model').selectOption('lora');
  await accessible(page);
  await next.click();
  await page
    .getByRole('combobox', { name: 'Dataset', exact: true })
    .selectOption({ label: 'Dev seed pretrain.text.v1' });
  await page.getByLabel('Dataset version').selectOption(inputs.wrong);
  await accessible(page);
  await next.click();
  await page.getByRole('button', { name: 'Use main processor' }).click();
  await accessible(page);
  await next.click();
  await page.getByLabel('Settings level').selectOption('advanced');
  await accessible(page);
  await next.click();
  await page.getByRole('button', { name: 'Check settings' }).click();
  await expect(page.getByText('Fix these settings before starting.')).toBeVisible({
    timeout: 100_000,
  });
  await expect(page.getByText(/sft\.messages\.v1|prompt_completion/)).toBeVisible();
  await page.getByRole('button', { name: /^Dataset/ }).click();
  await page
    .getByRole('combobox', { name: 'Dataset', exact: true })
    .selectOption({ label: 'Dev seed sft.messages.v1' });
  await page.getByLabel('Dataset version').selectOption(inputs.data);
  await page.getByRole('button', { name: /^Training settings/ }).click();
  await page.getByLabel('Preset').selectOption('sft-lora-beginner');
  await page.getByLabel('Settings level').selectOption('advanced');
  await page.getByLabel(/max.steps/i).fill('300');
  await page.getByLabel(/logging.steps/i).fill('1');
  await next.click();
  await validate(page);
  await accessible(page);
  await next.click();
  await page.getByLabel('Run name').fill('Advanced CPU test');
  await accessible(page);
  await page.getByRole('button', { name: 'Start training' }).click();
  const metrics = page.getByRole('link', { name: 'Metrics', exact: true });
  await metrics.click({ timeout: 120_000 });
  await expect(page.getByText(/Latest value:/)).toBeVisible({ timeout: 180_000 });
  await accessible(page);
  const run = /#\/runs\/([^/]+)/.exec(page.url())[1];
  const saved = await api(
    request,
    'POST',
    '/runs/' + run + ':checkpoint',
    undefined,
    'checkpoint-browser',
  );
  expect(saved.status()).toBe(200);
  const outcome = await saved.json();
  expect(outcome.checkpoint_id).toMatch(/^ckpt_/);
  const replay = await api(
    request,
    'POST',
    '/runs/' + run + ':checkpoint',
    undefined,
    'checkpoint-browser',
  );
  expect(await replay.json()).toEqual(outcome);
  await page.getByRole('button', { name: 'Pause', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Resume', exact: true })).toBeVisible({
    timeout: 90_000,
  });
  await page.getByRole('button', { name: 'Resume', exact: true }).click();
  await expect(page.getByRole('status').filter({ hasText: /^Learning/ })).toBeVisible({
    timeout: 120_000,
  });
  const attempts = await api(request, 'GET', '/runs/' + run + '/attempts');
  expect((await attempts.json()).items.some((attempt) => attempt.attempt_no === 2)).toBe(true);

  const restart = request.post(origin + '/restart-test-core', { headers });
  await expect(page.getByText('Disconnected', { exact: true }).first()).toBeVisible({
    timeout: 35_000,
  });
  expect((await restart).status()).toBe(204);
  await expect(page.getByText('Live', { exact: true }).first()).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText(/Latest value:/)).toBeVisible();
  const afterRestart = await api(
    request,
    'POST',
    '/runs/' + run + ':checkpoint',
    undefined,
    'checkpoint-browser',
  );
  expect(await afterRestart.json()).toEqual(outcome);

  for (const tab of ['Overview', 'Logs', 'Timeline', 'Config', 'Resources', 'Checkpoints']) {
    await page.getByRole('link', { name: tab, exact: true }).last().click();
    await expect(
      page.getByRole('region', { name: tab + ' view', exact: true }).first(),
    ).toBeVisible();
    await accessible(page);
  }
  await page.getByRole('button', { name: 'Promote to Model Registry' }).first().click();
  await expect(page.getByRole('link', { name: 'Open model version' })).toBeVisible({
    timeout: 120_000,
  });

  await page.goto('/#/runs/compare');
  await page.getByRole('checkbox', { name: 'Advanced CPU test' }).check();
  await page.getByRole('checkbox', { name: 'Just learn how fine-tuning works' }).check();
  await page.getByRole('button', { name: 'Compare selected runs' }).click();
  await expect(page.getByRole('heading', { name: 'Compared runs' })).toBeVisible();
  await accessible(page);
  await page.goto('/#/checkpoints');
  await page.getByLabel('Training run').selectOption(run);
  await expect(page.getByRole('heading', { name: 'Retention' })).toBeVisible();
  await accessible(page);
  await page.goto('/#/runs');
  await expect(page.getByRole('heading', { name: 'Training runs' })).toBeVisible();
  await accessible(page);
});
