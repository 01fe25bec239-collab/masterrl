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

// Steps between settings and the check (Safety & resources, lane steps) vary; walk to the check.
// The step heading changes synchronously on Next; the step body loads lazily, so wait on the heading.
async function toCheck(page, next) {
  const heading = page.getByRole('region', { name: 'New training run' }).getByRole('heading', {
    level: 2,
  });
  for (let step = 0; step < 5; step++) {
    const title = (await heading.textContent())?.trim();
    if (title === 'Check and estimate') break;
    await accessible(page);
    await next.click();
    await expect(heading).not.toHaveText(title ?? '');
  }
  await expect(heading).toHaveText('Check and estimate');
  await expect(page.getByRole('button', { name: 'Check settings' })).toBeVisible();
}

async function validate(page) {
  await page.getByRole('button', { name: 'Check settings' }).click();
  await expect(page.getByText('These settings can start.')).toBeVisible({ timeout: 100_000 });
}

test('the guided planner is repeatable and reuses an explicit preflight estimate', async ({
  request,
}) => {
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
  expect(runnable.verdict).toBe('unknown');
  const checked = await api(request, 'POST', '/runs:preflight', {
    project_id: inputs.project,
    run: runnable.submission,
  });
  expect(checked.status()).toBe(200);
  const verified = (await plan()).find(
    (item) => JSON.stringify(item.submission) === JSON.stringify(runnable.submission),
  );
  expect(verified?.verdict).toEqual((await checked.json()).verdict);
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
  await accessible(page);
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
  await expect(page.getByRole('status').filter({ hasText: /^Learning/ })).toBeVisible({
    timeout: 120_000,
  });
  await accessible(page);
  await expect(page.getByRole('heading', { name: 'Try your model' })).toBeVisible({
    timeout: 240_000,
  });
  await expect(page).toHaveURL(/#\/runs\/run_[^/?]+\?guided=1$/);
  await page.reload();
  await expect(page.getByRole('heading', { name: 'Try your model' })).toBeVisible();
  await accessible(page);
  await page.getByRole('link', { name: 'Open training samples' }).click();
  await expect(page.getByRole('heading', { name: 'Samples', exact: true })).toBeVisible();
  await accessible(page);
  await page.getByRole('link', { name: 'Open evaluation results' }).click();
  await expect(page.getByText('Not evaluated yet', { exact: true })).toBeVisible();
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
  await toCheck(page, next);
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
  await page.getByLabel(/max.steps/i).fill('5000');
  await page.getByLabel(/logging.steps/i).fill('1');
  await page.getByLabel('Seed', { exact: true }).fill('19');
  await page.getByRole('button', { name: 'Edit YAML' }).click();
  const editor = page.locator('.monaco-editor .view-lines');
  await expect(editor).toContainText(/seed:\s*19/);
  await accessible(page);
  const seedLine = editor.locator('.view-line').filter({ hasText: /seed:\s*19$/ });
  await seedLine.click();
  await page.keyboard.press('End');
  await page.keyboard.press('Shift+ArrowLeft');
  await page.keyboard.press('Shift+ArrowLeft');
  await page.keyboard.insertText('29');
  await expect(editor).toContainText(/seed:\s*29/);
  await expect(page.getByText('No problems found.', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Use the form' }).click();
  await expect(page.getByLabel('Seed', { exact: true })).toHaveValue('29');

  await page.getByRole('link', { name: 'Use Guided training' }).click();
  await page.getByRole('button', { name: /Just learn how fine-tuning works/ }).click();
  await expect(page.getByLabel('Dataset version')).toHaveValue(inputs.data);
  await page.getByRole('button', { name: 'Find a training plan' }).click();
  await page.getByRole('button', { name: 'Change plan' }).click({ timeout: 160_000 });
  await page
    .getByRole('article')
    .filter({ hasText: 'Main processor' })
    .getByRole('button', { name: 'Use this plan' })
    .click();
  await page.getByRole('button', { name: 'Keep my settings' }).click();
  await page.getByRole('link', { name: 'Use Advanced training' }).click();
  await expect(page.getByLabel('Model version')).toHaveValue(inputs.model);
  for (let step = 0; step < 4; step++) await next.click();
  await expect(page.getByRole('heading', { name: 'Training settings' })).toBeVisible();
  await page.getByLabel('Settings level').selectOption('advanced');
  await expect(page.getByLabel(/max.steps/i)).toHaveValue('5000');
  await expect(page.getByLabel('Seed', { exact: true })).toHaveValue('29');
  await toCheck(page, next);
  await validate(page);
  await accessible(page);
  await next.click();
  await page.getByLabel('Run name').fill('Advanced CPU test');
  await accessible(page);
  await page.getByRole('button', { name: 'Start training' }).click();
  const metrics = page.getByRole('link', { name: 'Metrics', exact: true });
  await metrics.click({ timeout: 120_000 });
  const metric = page.getByTestId('metric-latest');
  const metricStep = async () => Number(/at step (\d+)$/.exec(await metric.innerText())?.[1]);
  await expect(metric).toHaveText(/Latest value:/, { timeout: 180_000 });
  const firstStep = await metricStep();
  await expect.poll(metricStep, { timeout: 30_000 }).toBeGreaterThan(firstStep);
  await accessible(page);
  await expect(page).toHaveURL(/#\/runs\/run_[^/?]+\?tab=metrics$/);
  const run = /#\/runs\/([^/?]+)/.exec(page.url())[1];
  const checkpointResponse = page.waitForResponse((response) =>
    response.url().endsWith('/runs/' + run + ':checkpoint'),
  );
  await page.getByRole('button', { name: 'Checkpoint now' }).click();
  const saved = await checkpointResponse;
  expect(saved.status()).toBe(200);
  const outcome = await saved.json();
  expect(outcome.checkpoint_id).toMatch(/^ckpt_/);
  const key = (await saved.request().allHeaders())['idempotency-key'];
  expect(key).toBeTruthy();
  await expect(page.getByText('Checkpoint saved.', { exact: true })).toBeVisible();
  const replay = await api(request, 'POST', '/runs/' + run + ':checkpoint', undefined, key);
  expect(await replay.json()).toEqual(outcome);
  await page.getByRole('button', { name: 'Pause', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Resume', exact: true })).toBeVisible({
    timeout: 90_000,
  });
  const paused = await api(request, 'GET', '/runs/' + run);
  const checkpoint = (await paused.json()).latest_committed_checkpoint_id;
  expect(checkpoint).toMatch(/^ckpt_/);
  await page.getByRole('button', { name: 'Resume', exact: true }).click();
  await expect(page.getByRole('status').filter({ hasText: /^Learning/ })).toBeVisible({
    timeout: 120_000,
  });
  const pinned = await request.post(origin + '/check-test-resume', {
    headers,
    data: { run, checkpoint },
  });
  expect(pinned.status()).toBe(204);
  const beforeRestart = await metricStep();
  const restart = request.post(origin + '/restart-test-core', { headers });
  await expect(page.getByText('Disconnected', { exact: true }).first()).toBeVisible({
    timeout: 35_000,
  });
  expect((await restart).status()).toBe(204);
  await expect(page.getByText('Live', { exact: true }).first()).toBeVisible({ timeout: 60_000 });
  await expect.poll(metricStep, { timeout: 60_000 }).toBeGreaterThan(beforeRestart);
  const afterRestart = await api(request, 'POST', '/runs/' + run + ':checkpoint', undefined, key);
  expect(await afterRestart.json()).toEqual(outcome);

  for (const [tab, content] of [
    ['Overview', page.getByRole('link', { name: 'View model' })],
    ['Logs', page.getByRole('region', { name: 'Run log' })],
    ['Timeline', page.getByRole('listitem')],
    ['Config', page.getByRole('region', { name: 'Resolved training settings' })],
    ['Resources', page.getByRole('table').or(page.getByText(/^Estimated memory:/))],
    ['Checkpoints', page.getByRole('button', { name: 'Promote to Model Registry' })],
  ]) {
    await page.getByRole('link', { name: tab, exact: true }).last().click();
    const view = page.getByRole('region', { name: tab + ' view', exact: true });
    await expect(view.locator(content).first()).toBeVisible();
    await accessible(page);
  }
  const promote = page.getByRole('button', { name: 'Promote to Model Registry' }).first();
  const promoteRoute = /\/api\/v1\/checkpoints\/[^/]+:promote$/;
  let firstPromotion;
  let promotionKey;
  await page.route(promoteRoute, async (route) => {
    const response = await route.fetch();
    if (!firstPromotion) {
      expect(response.status()).toBe(202);
      firstPromotion = (await response.json()).id;
      promotionKey = (await route.request().allHeaders())['idempotency-key'];
      expect(promotionKey).toBeTruthy();
      await route.abort();
    } else {
      expect((await route.request().allHeaders())['idempotency-key']).toBe(promotionKey);
      expect((await response.json()).id).toBe(firstPromotion);
      await route.fulfill({ response });
    }
  });
  await promote.click();
  await expect.poll(() => firstPromotion).toMatch(/^mv_/);
  await expect(promote).toBeEnabled({ timeout: 120_000 });
  await promote.click();
  await expect(page.getByRole('link', { name: 'Open model version' })).toHaveAttribute(
    'href',
    '#/model-versions/' + firstPromotion,
    { timeout: 120_000 },
  );
  await page.unroute(promoteRoute);
  await expect
    .poll(
      async () => {
        const response = await api(request, 'GET', '/model-versions/' + firstPromotion);
        return (await response.json()).state;
      },
      { timeout: 120_000 },
    )
    .toBe('READY');

  await expect(page.getByRole('button', { name: 'Checkpoint now' })).toBeVisible();
  await page.getByRole('button', { name: 'Stop run', exact: true }).click();
  await accessible(page);
  const runPath = '/runs/' + run;
  const runState = async () => (await (await api(request, 'GET', runPath)).json()).state;
  const lastAttempt = async () =>
    (await (await api(request, 'GET', runPath + '/attempts')).json()).items.at(-1);
  const previousAttempt = await lastAttempt();
  const checkpointRoute = '**/api/v1' + runPath + ':checkpoint';
  const cancelRoute = '**/api/v1' + runPath + ':cancel';
  let stopCheckpoint;
  let stopKey;
  await page.route(checkpointRoute, async (route) => {
    const response = await route.fetch({ timeout: 120_000 });
    expect(response.status()).toBe(200);
    const { checkpoint_id: checkpointId } = await response.json();
    const key = (await route.request().allHeaders())['idempotency-key'];
    if (!stopCheckpoint) {
      expect(key).toBeTruthy();
      stopKey = key;
      stopCheckpoint = checkpointId;
      await route.abort();
    } else {
      expect(key).toBe(stopKey);
      expect(checkpointId).toBe(stopCheckpoint);
      await route.fulfill({ response });
    }
  });
  const saveAndStop = page.getByRole('button', { name: 'Save first and stop', exact: true });
  const retryStop = page.getByRole('button', { name: 'Retry save and stop', exact: true });
  const stopError = page.getByRole('dialog').getByRole('alert');
  await saveAndStop.click();
  await expect.poll(() => stopCheckpoint, { timeout: 120_000 }).toMatch(/^ckpt_/);
  await expect(stopError).toBeVisible();
  expect(await runState()).toBe('RUNNING');

  const pause = await api(
    request,
    'POST',
    runPath + ':pause',
    undefined,
    'pause-before-stop-retry',
  );
  expect(pause.status()).toBe(200);
  await expect.poll(runState, { timeout: 90_000 }).toBe('PAUSED');
  const resume = await api(request, 'POST', runPath + ':resume', {}, 'resume-before-stop-retry');
  expect(resume.ok()).toBeTruthy();
  await expect.poll(runState, { timeout: 120_000 }).toBe('RUNNING');
  const currentAttempt = await lastAttempt();
  expect(currentAttempt.id).not.toBe(previousAttempt.id);
  const staleStop = page.waitForResponse((response) =>
    response.url().endsWith(runPath + ':cancel'),
  );
  await retryStop.click();
  const refused = await staleStop;
  expect(refused.request().postDataJSON()).toEqual({ checkpoint_id: stopCheckpoint });
  expect(refused.status()).toBe(409);
  await expect(stopError).toContainText('belongs to an earlier attempt');
  expect(await runState()).toBe('RUNNING');
  expect((await lastAttempt()).id).toBe(currentAttempt.id);
  await page.unroute(checkpointRoute);

  let currentCheckpoint;
  await page.route(cancelRoute, async (route) => {
    const { checkpoint_id: checkpointId } = route.request().postDataJSON();
    const response = await route.fetch();
    expect(response.status()).toBe(200);
    if (!currentCheckpoint) {
      expect(checkpointId).toMatch(/^ckpt_/);
      expect(checkpointId).not.toBe(stopCheckpoint);
      currentCheckpoint = checkpointId;
      await route.abort();
    } else {
      expect(checkpointId).toBe(currentCheckpoint);
      await route.fulfill({ response });
    }
  });
  await saveAndStop.click();
  await expect(retryStop).toBeVisible({ timeout: 120_000 });
  await expect.poll(runState, { timeout: 120_000 }).toBe('CANCELLED');
  const replayedStop = page.waitForResponse((response) =>
    response.url().endsWith(runPath + ':cancel'),
  );
  await retryStop.click();
  expect((await replayedStop).status()).toBe(200);
  await expect(page.getByRole('dialog')).toBeHidden();
  await expect(page.getByRole('status').filter({ hasText: /^Stopped$/ })).toBeVisible();
  await page.unroute(cancelRoute);
  const stopped = await (await api(request, 'GET', runPath)).json();
  expect(stopped.latest_committed_checkpoint_id).toBe(currentCheckpoint);

  await page.getByRole('button', { name: 'Branch from checkpoint' }).click();
  await expect(page.getByRole('heading', { name: /Advanced CPU test.*branch/i })).toBeVisible();
  await expect(page).toHaveURL(/#\/runs\/run_[^/?]+$/);
  const branch = /#\/runs\/([^/?]+)/.exec(page.url())[1];
  expect(branch).not.toBe(run);
  const branchRun = await (await api(request, 'GET', '/runs/' + branch)).json();
  expect(branchRun.parent_run_id).toBe(run);
  expect(branchRun.parent_checkpoint_id).toBe(stopped.latest_committed_checkpoint_id);
  await page.getByRole('button', { name: 'Stop run', exact: true }).click();
  await page
    .getByRole('dialog')
    .getByRole('button', { name: /^Stop (run|without saving)$/ })
    .click();
  await expect(page.getByRole('status').filter({ hasText: /^Stopped$/ })).toBeVisible({
    timeout: 120_000,
  });

  await page.goto('/#/runs/compare');
  await page.getByRole('checkbox', { name: 'Advanced CPU test', exact: true }).check();
  await page.getByRole('checkbox', { name: 'Just learn how fine-tuning works' }).check();
  await page.getByRole('button', { name: 'Compare selected runs' }).click();
  await expect(page.getByRole('heading', { name: 'Compared runs' })).toBeVisible();
  await expect(page.getByRole('link', { name: 'Advanced CPU test', exact: true })).toHaveAttribute(
    'href',
    '#' + runPath,
  );
  await accessible(page);
  const projectCheckpoints = page.waitForResponse((response) =>
    response.url().endsWith('/projects/' + inputs.project + '/checkpoints'),
  );
  await page.goto('/#/checkpoints');
  expect((await projectCheckpoints).status()).toBe(200);
  await expect(
    page.getByRole('link', { name: 'Advanced CPU test', exact: true }).first(),
  ).toHaveAttribute('href', '#' + runPath);
  await page.getByLabel('Training run').selectOption(run);
  const retention = await api(request, 'GET', runPath + '/checkpoint-retention');
  expect(retention.status()).toBe(200);
  const policy = await retention.json();
  await expect(
    page
      .getByRole('region', { name: 'Retention' })
      .getByText('Keep newest checkpoints')
      .locator('..')
      .locator('dd'),
  ).toHaveText(String(policy.keep_last_n));
  await expect(
    page.getByRole('button', { name: 'Promote to Model Registry' }).first(),
  ).toBeVisible();
  await accessible(page);
  await page.goto('/#/runs');
  await expect(page.getByRole('link', { name: 'Advanced CPU test', exact: true })).toHaveAttribute(
    'href',
    '#' + runPath,
  );
  await accessible(page);
});
