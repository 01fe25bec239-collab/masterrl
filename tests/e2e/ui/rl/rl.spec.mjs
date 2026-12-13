import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import {
  test as base,
  expect,
} from '../../../../apps/desktop/node_modules/@playwright/test/index.mjs';
import { mockCore } from './core.mjs';

const web = createRequire(new URL('../../../../apps/web/package.json', import.meta.url));
const test = base.extend({
  core: async ({}, use) => {
    const core = await mockCore();
    try {
      await use(core);
    } finally {
      await core.close();
    }
  },
});
async function accessible(page) {
  await page.addScriptTag({ path: web.resolve('axe-core/axe.min.js') });
  expect(
    await page.evaluate(async () =>
      (await window.axe.run()).violations.map((v) => [v.id, v.nodes.map((n) => n.target)]),
    ),
  ).toEqual([]);
}
const button = (page, name) => page.getByRole('button', { name, exact: true });
const select = (page, name) => page.getByRole('combobox', { name, exact: true });

async function create(page, name) {
  await page.goto('/#/rewards');
  await page.getByLabel('Policy name').fill(name);
  await accessible(page);
  await button(page, 'Create policy').click();
  await expect(page.getByRole('heading', { name, exact: true })).toBeVisible();
}
async function published(page, core) {
  await create(page, 'math-check');
  await select(page, 'Component').selectOption('builtin/math.verify@1');
  await button(page, 'Add component').click();
  await page.getByLabel('Numeric tolerance').fill('0.1');
  await expect(page.getByText(/Gives \+1 when/)).toBeVisible();
  await accessible(page);
  await button(page, 'Save version').click();
  await expect(button(page, 'Publish version')).toBeDisabled();
  expect(core.versions[0].policy.spec.components[0].params.numeric_tolerance).toBe(0.1);
  expect(core.versions[0].policy.spec.failure.on_timeout.action).toBe('fail_batch');
  await button(page, 'Run tests').click();
  await expect(page.getByText('1 of 1 tests passed.')).toBeVisible();
  await page.getByLabel('Sample artifact ID').fill('art_examples');
  await button(page, 'Preview scores').click();
  await expect(page.getByText('Mean reward · 0.500')).toBeVisible();
  await page.getByLabel('Weight for math.verify').fill('3');
  await expect(page.getByText('Estimated mean · 1.500')).toBeVisible();
  await expect(button(page, 'Publish version')).toBeDisabled();
  await expect(page.getByRole('row', { name: /Five/ })).toContainText('3');
  await button(page, 'Discard edits').click();
  await accessible(page);
  await button(page, 'Publish version').click();
  await expect(button(page, 'Get better at checkable answers')).toBeVisible();
}

async function data(page) {
  await select(page, 'Dataset').selectOption('ds_a');
  await select(page, 'Dataset version').selectOption('dsv_a');
}
async function model(page) {
  await select(page, 'Model').selectOption('mdl_a');
  await select(page, 'Model version').selectOption('mv_a');
}
async function validate(page) {
  await button(page, 'Check settings').click();
  await expect(page.getByText(/The sample set is small/)).toBeVisible();
  await accessible(page);
}

async function start(page, core) {
  await button(page, 'Start training').click();
  await expect(page.getByRole('navigation', { name: 'Run sections' })).toBeVisible();
  expect(core.runs.at(-1)).toMatchObject({
    algorithm_id: 'grpo',
    base_model_version_id: 'mv_a',
    dataset_version_ids: ['dsv_a'],
    reward_version_id: 'rwdv_1',
  });
  expect(core.runs.at(-1)).not.toHaveProperty('guided');
  await accessible(page);
  await page.getByRole('link', { name: 'RL', exact: true }).click();
  for (const name of [
    'Reward distribution',
    'Mean reward',
    'Component · math.verify',
    'KL divergence',
    'Entropy',
    'Clip fraction',
    'Policy timeline',
    'Rollout batches',
    'Group samples',
  ])
    await expect(page.getByText(name, { exact: true }).first()).toBeVisible();
  await expect(page.getByText('Reward 1', { exact: true })).toHaveCount(1);
  await expect(page.getByText('Policy 1 · active')).toBeVisible();
  await accessible(page);
  await expect.poll(() => core.streams.size).toBeGreaterThan(0);
  core.advance(2);
  await expect(page.getByText('Policy 2 · active')).toBeVisible();
  await expect(page.getByText('train · Bucket starting at step 2 · 0.2000')).toBeVisible();
  core.advance(3, true);
  await expect.poll(() => core.resumed).toContain('m.1.3');
  await expect(page.getByText('Batch 3 · Step 3')).toBeVisible();
  await expect(page.getByText('Group addition · Step 3 · Policy 3')).toBeVisible();
}

test('publish a math policy, choose a Guided GRPO plan, follow scores and resume the stream', async ({
  page,
  core,
}) => {
  await published(page, core);
  await page.goto('/#/guided');
  await page.getByRole('button', { name: /Get better at math or code/ }).click();
  await data(page);
  await expect(button(page, 'Find a training plan')).toBeDisabled();
  await select(page, 'Published reward version').selectOption('rwdv_1');
  await accessible(page);
  await button(page, 'Find a training plan').click();
  await expect(page.getByText('Choose a ready model version to see plans.')).toBeVisible();
  await expect(select(page, 'Model')).toBeVisible();
  expect(core.requests.some((r) => r.path === '/guided/plan')).toBe(false);
  await model(page);
  await expect(page.getByText(/without a reward/)).toBeVisible();
  const refusal = page.getByText(/Won’t fit|This method needs a reward/);
  await expect(refusal).toHaveCount(0);
  await button(page, 'Use this plan').click();
  expect(core.requests.find((r) => r.path === '/guided/plan').body.goal_id).toBe(
    'checkable-answers',
  );
  await expect(page.getByText('Needs a check · Test machine')).toBeVisible();
  await validate(page);
  await expect(page.getByText('These settings can start.')).toBeVisible();
  await expect(refusal).toHaveCount(0);
  await expect(page.getByText(/without a reward/)).toHaveCount(0);
  await expect(page.getByText('Needs a check · Test machine')).toHaveCount(0);
  await button(page, 'Review and start').click();
  await start(page, core);
  expect(core.runs[0].config.engine).toMatchObject({
    num_generations: 4,
    per_device_train_batch_size: 8,
    learning_rate: 0.00001,
  });
});

test('Studio keeps the selected profile batch size and verifier in Guided', async ({
  page,
  core,
}) => {
  await published(page, core);
  await button(page, 'Get better at checkable answers').click();
  await model(page);
  await select(page, 'Where are your examples?').selectOption('template');
  const jsonl = await page
    .getByRole('textbox', { name: /Put one example on each line/ })
    .inputValue();
  const rows = jsonl.split('\n').map((line) => JSON.parse(line));
  await button(page, 'Prepare examples').click();
  await button(page, 'Use these examples').click();
  expect(core.requests.find((r) => r.path === '/uploads').body.sha256).toBe(
    createHash('sha256')
      .update(jsonl + '\n')
      .digest('hex'),
  );
  await expect(page.getByText(/without a reward/)).toBeVisible();
  await expect(page.getByText(/This method needs a reward/)).toHaveCount(0);
  await button(page, 'Apply GRPO plan').click();
  await validate(page);
  const checked = core.requests.find((r) => r.path.endsWith('runs:validate')).body;
  expect(checked).toMatchObject({
    reward_version_id: 'rwdv_1',
    config: { engine: { num_generations: 4, per_device_train_batch_size: 8 } },
  });
  const engine = checked.config.engine;
  expect(rows.length).toBeGreaterThanOrEqual(
    engine.per_device_train_batch_size / engine.num_generations,
  );
  expect(rows).toEqual([
    { prompt: 'What is 2 + 3?', reference: '5' },
    { prompt: 'What is 3 + 4?', reference: '7' },
  ]);
});

test('Advanced GRPO checks the schema, accepts published rewards and shows validation warnings', async ({
  page,
  core,
}) => {
  await published(page, core);
  await page.goto('/#/runs/new');
  const next = button(page, 'Next');
  await model(page);
  await accessible(page);
  await next.click();
  await select(page, 'Training method').selectOption('trl@1/grpo');
  await select(page, 'How to update the model').selectOption('lora');
  await accessible(page);
  await next.click();
  await data(page);
  await select(page, 'Dataset version').selectOption('dsv_bad');
  await accessible(page);
  await next.click();
  await button(page, 'Use main processor').click();
  await accessible(page);
  await next.click();
  await select(page, 'Settings level').selectOption('advanced');
  await accessible(page);
  await next.click();
  await expect(page.getByText(/This version uses sft.messages/)).toBeVisible();
  await expect(select(page, 'Published reward version')).toBeDisabled();
  await next.click();
  await expect(page.getByText('Choose a published reward version for this dataset.')).toBeVisible();
  await page.getByRole('button', { name: /^Dataset/ }).click();
  await select(page, 'Dataset version').selectOption('dsv_a');
  await next.click();
  await next.click();
  await next.click();
  await select(page, 'Published reward version').selectOption('rwdv_1');
  await validate(page);
  await next.click();
  await expect(page.getByText('Resource limits for this run')).toBeVisible();
  await accessible(page);
  await next.click();
  await expect(page.getByText('These settings can start.')).toBeVisible();
  await accessible(page);
  await next.click();
  await expect(button(page, 'Start training')).toBeEnabled();
  await accessible(page);
  await start(page, core);
});

test('a judge policy requires provider consent before saving and passing tests before publishing', async ({
  page,
  core,
}) => {
  await create(page, 'clarity');
  await select(page, 'Component').selectOption('judge/ai_judge@1');
  await button(page, 'Add component').click();
  await page.getByLabel('Criterion 1', { exact: true }).fill('Clear');
  await button(page, 'Add criterion').click();
  await page.getByLabel('Criterion 2', { exact: true }).fill('Complete');
  await page.getByLabel('Criterion 2 weight').fill('2');
  const save = button(page, 'Save version');
  const provider = select(page, 'Judge provider');
  await expect(provider).toHaveValue('');
  await expect(save).toBeDisabled();
  await provider.selectOption('prv_judge');
  await expect(page.getByText('Training use')).toBeVisible();
  await expect(save).toBeDisabled();
  await accessible(page);
  await button(page, 'I accept these terms').click();
  await expect(page.getByText('Accepted · version 3')).toBeVisible();
  await expect(save).toBeEnabled();
  await save.click();
  const publish = button(page, 'Publish version');
  await expect(publish).toBeDisabled();
  expect(core.requests.find((r) => r.path.endsWith('notice:acknowledge')).body).toEqual({
    notice: 'distillation',
    version: 3,
    use: 'judge_rewards',
  });
  expect(core.versions).toHaveLength(1);
  expect(core.versions[0].policy.spec.components[0]).toMatchObject({
    use: 'judge/ai_judge@1',
    params: {
      provider_id: 'prv_judge',
      criteria: [{ description: 'Clear' }, { description: 'Complete', weight: 2 }],
    },
  });
  await button(page, 'Run tests').click();
  await expect(page.getByText('1 of 1 tests passed.')).toBeVisible();
  await publish.click();
  await expect(page.getByText(/Published · Use this version/)).toBeVisible();
  expect(core.versions[0].state).toBe('PUBLISHED');
  await accessible(page);
});

test('a new version needs regression before publishing and can be compared and retired', async ({
  page,
  core,
}) => {
  await published(page, core);
  await page.getByLabel('Weight for math.verify').fill('2');
  await page.getByLabel('Expected score or checks (JSON)').fill('2');
  await button(page, 'Save new version').click();
  await button(page, 'Run tests').click();
  await expect(page.getByText('1 of 1 tests passed.')).toBeVisible();
  await expect(button(page, 'Publish version')).toBeDisabled();
  await button(page, 'Check for regressions').click();
  await expect(page.getByText('New failures · Addition')).toBeVisible();
  await page.getByLabel('Sample artifact ID').fill('art_examples');
  await select(page, 'Compare with').selectOption('rwdv_1');
  await button(page, 'Compare scores').click();
  await expect(page.getByText(/Equal scores on 50.0%/)).toBeVisible();
  await accessible(page);
  await button(page, 'Publish version').click();
  await page.getByText('Retire this version').click();
  await button(page, 'Deprecate version').click();
  await expect(page.getByText(/no longer available for new runs/)).toBeVisible();
});

test('custom Python and sandboxed test components survive a reload and a lost preview request', async ({
  page,
  core,
}) => {
  await create(page, 'code-check');
  await select(page, 'Component').selectOption('builtin/code.unit_tests@1');
  await button(page, 'Add component').click();
  await select(page, 'Component').selectOption('org/custom@1');
  await button(page, 'Add component').click();
  await page.getByLabel('Python reference').fill('org/readability@2');
  await page.getByLabel('Python settings (JSON)').fill('{"limit":12}');
  await page.getByLabel('Code artifact ID').fill('art_python');
  await accessible(page);
  await button(page, 'Save version').click();
  await expect(button(page, 'Run tests')).toBeVisible();
  expect(core.versions[0]).toMatchObject({
    code_artifact_id: 'art_python',
    policy: {
      spec: {
        components: [
          { use: 'builtin/code.unit_tests@1' },
          { use: 'org/readability@2', params: { limit: 12 } },
        ],
      },
    },
  });
  await page.reload();
  await expect(page.getByLabel('Python reference')).toHaveValue('org/readability@2');
  await expect(page.getByLabel('Code artifact ID')).toHaveValue('art_python');
  const endpoint = '**/reward-versions/rwdv_1:preview';
  let key;
  await page.route(
    endpoint,
    async (route) => {
      key = route.request().headers()['idempotency-key'];
      await route.abort();
    },
    { times: 1 },
  );
  await page.getByLabel('Sample artifact ID').fill('art_code');
  await button(page, 'Preview scores').click();
  await expect(page.getByRole('alert').first()).toBeVisible();
  await button(page, 'Preview scores').click();
  await expect(page.getByText('Mean reward · 0.500')).toBeVisible();
  expect(key).toBeTruthy();
  expect(core.requests.find((r) => r.path.endsWith(':preview')).headers['idempotency-key']).toBe(
    key,
  );
});

test('a policy URL from another project cannot open an editor', async ({ page, core }) => {
  await page.route('**/rewards/rwd_other', (route) =>
    route.fulfill({
      json: { id: 'rwd_other', project_id: 'prj_other', name: 'Private policy', versions: [] },
    }),
  );
  await page.goto('/#/rewards/rwd_other');
  await expect(page.getByText('Open this policy in its own project.')).toBeVisible();
  await expect(page.getByText('Private policy')).toHaveCount(0);
  await expect(button(page, 'Add component')).toHaveCount(0);
  expect(core.requests.some((r) => r.path.startsWith('/reward-versions/'))).toBe(false);
  await accessible(page);
});

// Auth and an unclassified conflict can precede the idempotency lookup.
async function retryRefusals(page, path, name, code) {
  const keys = [];
  const control = button(page, name);
  const url = '**/api/v1' + path;
  for (const problem of [
    { status: 401 },
    { status: 404, code: 'MRL-RES-001' },
    { status: 409 },
    { status: 409, code },
  ]) {
    const refuse = (route) => {
      if (route.request().method() !== 'POST') return route.continue();
      keys.push(route.request().headers()['idempotency-key']);
      return route.fulfill({
        status: problem.status,
        contentType: 'application/problem+json',
        json: { ...problem, type: 'about:blank', title: 'Check the current version.' },
      });
    };
    await page.route(url, refuse);
    const response = page.waitForResponse(
      (r) => r.url().endsWith(path) && r.status() === problem.status,
    );
    await control.click();
    await response;
    await expect(page.getByRole('alert').first()).toBeVisible();
    await page.unroute(url, refuse);
  }
  expect(keys[0]).toBeTruthy();
  expect.soft(new Set(keys).size, name).toBe(1);
  const next = page.waitForRequest((r) => r.method() === 'POST' && r.url().endsWith(path));
  await control.click();
  expect.soft((await next).headers()['idempotency-key'], name).not.toBe(keys.at(-1));
}

test('only definitive refusals release the key for each type of reward request', async ({
  page,
  core,
}) => {
  const retry = (path, name, code = 'MRL-STATE-291') => retryRefusals(page, path, name, code);
  await page.goto('/#/rewards');
  await page.getByLabel('Policy name').fill('math-check');
  await retry('/projects/prj_lab/rewards', 'Create policy', 'MRL-CONFLICT-290');
  await button(page, 'Add component').click();
  await retry('/rewards/rwd_math/versions', 'Save version');
  await retry('/reward-versions/rwdv_1:test', 'Run tests', 'MRL-STATE-292');
  await expect(page.getByText('1 of 1 tests passed.')).toBeVisible();
  await page.getByLabel('Sample artifact ID').fill('art_examples');
  await retry('/reward-versions/rwdv_1:preview', 'Preview scores', 'MRL-RWD-147');
  await expect(page.getByText('Mean reward · 0.500')).toBeVisible();
  await retry('/reward-versions/rwdv_1:publish', 'Publish version');
  await page.getByLabel('Weight for math.verify').fill('2');
  await button(page, 'Save new version').click();
  await retry('/reward-versions/rwdv_2:regression', 'Check for regressions', 'MRL-CONFLICT-170');
  await expect(page.getByText('New failures · Addition')).toBeVisible();
  await page.getByLabel('Sample artifact ID').fill('art_examples');
  await select(page, 'Compare with').selectOption('rwdv_1');
  await retry('/rewards:compare', 'Compare scores', 'MRL-STATE-170');
  await expect(page.getByText(/Equal scores on 50.0%/)).toBeVisible();
  await button(page, 'Publish version').click();
  await page.getByText('Retire this version').click();
  await retry('/reward-versions/rwdv_2:deprecate', 'Deprecate version', 'MRL-STATE-290');
  await expect.poll(() => core.versions[0].state).toBe('DEPRECATED');
});

test('a failed storage download explains how to retry and keeps the preview report', async ({
  page,
  core,
}) => {
  await create(page, 'download');
  await button(page, 'Add component').click();
  await button(page, 'Save version').click();
  await page.route(
    '**/artifacts/art_preview:download',
    (route) =>
      route.fulfill({
        json: {
          method: 'GET',
          presigned: true,
          url: 'https://storage.invalid/report',
          headers: { 'if-match': 'etag' },
        },
      }),
    { times: 1 },
  );
  await page.route('https://storage.invalid/**', (route) => route.abort());
  await page.getByLabel('Sample artifact ID').fill('art_examples');
  await button(page, 'Preview scores').click();
  await expect(button(page, 'Retry download')).toBeVisible();
  await expect(page.getByText(/Could not download sample scores/)).toBeVisible();
  await expect(page.getByText(/Saved mean 0.5/)).toBeVisible();
  await button(page, 'Retry download').click();
  await expect(page.getByText('Mean reward · 0.500')).toBeVisible();
  expect(core.versions).toHaveLength(1);
});

test('version notes require a content change and survive a duplicate response', async ({
  page,
  core,
}) => {
  await create(page, 'dedup');
  await button(page, 'Add component').click();
  await button(page, 'Save version').click();
  await expect(button(page, 'Save new version')).toBeVisible();
  const notes = page.getByLabel('Version notes');
  await notes.fill('Keep my notes');
  await expect.soft(button(page, 'Save new version')).toBeDisabled({ timeout: 1000 });
  await expect.soft(page.getByText(/Notes alone/)).toBeVisible({ timeout: 1000 });
  await page.getByLabel('Weight for math.verify').fill('2');
  await page.route('**/rewards/rwd_math/versions', (route) =>
    route.fulfill({
      json: {
        ...core.versions[0],
        policy: route.request().postDataJSON().policy,
        notes: 'Different notes',
      },
    }),
  );
  await button(page, 'Save new version').click();
  await expect(page.getByText(/already exists with different notes/)).toBeVisible();
  await expect(notes).toHaveValue('Keep my notes');
  await expect(page.getByLabel('Weight for math.verify')).toHaveValue('2');
});

async function pythonPolicy(page) {
  await create(page, 'python');
  await select(page, 'Component').selectOption('org/custom@1');
  await button(page, 'Add component').click();
  await page.getByLabel('Code artifact ID').fill('art_original');
  await button(page, 'Save version').click();
  await expect(button(page, 'Run tests')).toBeVisible();
}

for (const discard of [false, true]) {
  test(
    'delayed Python upload ' +
      (discard ? 'cannot restore a discarded draft' : 'preserves weight, case and notes edits'),
    async ({ page, core }) => {
      await pythonPolicy(page);
      const uploads = new Map();
      await page.route('**/api/v1/uploads', (route) => {
        const file = route.request().postDataJSON();
        const id = 'up_' + uploads.size;
        const upload = {
          ...file,
          id,
          state: 'COMPLETED',
          parts_received: [],
          created_at: '2026-01-01T00:00:00Z',
        };
        uploads.set(id, upload);
        return route.fulfill({ json: upload });
      });
      await page.route('**/api/v1/uploads/up_*', (route) =>
        route.fulfill({ json: uploads.get(route.request().url().split('/').at(-1)) }),
      );
      const started = Promise.withResolvers(),
        release = Promise.withResolvers();
      await page.route('**/api/v1/artifacts', async (route) => {
        started.resolve();
        await release.promise;
        await route.fulfill({ json: { id: 'art_new' } });
      });
      await page.getByText(/Upload components.yaml/).click();
      await page
        .getByRole('group', { name: 'Python bundle' })
        .getByLabel('Files', { exact: true })
        .setInputFiles(
          ['components.yaml', 'score.py'].map((name) => ({
            name,
            mimeType: 'text/plain',
            buffer: Buffer.from('example'),
          })),
        );
      if (discard) await button(page, 'Upload files').click();
      else await retryRefusals(page, '/artifacts', 'Upload files', 'MRL-CONFLICT-190');
      await started.promise;
      const weight = page.getByLabel('Weight for custom'),
        notes = page.getByLabel('Version notes'),
        prompt = page.getByRole('textbox', { name: 'Prompt', exact: true });
      await weight.fill('2');
      await notes.fill('Another version');
      await prompt.fill('New prompt');
      if (discard) await button(page, 'Discard edits').click();
      const response = page.waitForResponse((r) => r.url().endsWith('/api/v1/artifacts'));
      release.resolve();
      await response;
      await expect(button(page, 'Uploading…')).toHaveCount(0);
      await expect(page.getByLabel('Code artifact ID')).toHaveValue(
        discard ? 'art_original' : 'art_new',
      );
      await expect(weight).toHaveValue(discard ? '1' : '2');
      await expect(notes).toHaveValue(discard ? '' : 'Another version');
      await expect(prompt).toHaveValue(discard ? 'What is 2 + 3?' : 'New prompt');
      expect(core.versions).toHaveLength(1);
    },
  );
}

test('removing an invalid test case restores checks and saving', async ({ page, core }) => {
  await create(page, 'cases');
  await button(page, 'Add component').click();
  await button(page, 'Save version').click();
  await expect(button(page, 'Run tests')).toBeEnabled();
  await button(page, 'Add test case').click();
  await page.getByText('Token count and component checks').last().click();
  await page.getByLabel('Answer tokens').last().fill('-1');
  await expect(button(page, 'Save new version')).toBeDisabled();
  await button(page, 'Remove case 2').click();
  await expect(button(page, 'Run tests')).toBeEnabled();
  await expect(button(page, 'Discard edits')).toHaveCount(0);
  await page.getByLabel('Weight for math.verify').fill('2');
  await expect(button(page, 'Save new version')).toBeEnabled();
  expect(core.versions).toHaveLength(1);
});

test('an invalid JSON schema blocks checks until the invalid field is removed', async ({
  page,
  core,
}) => {
  await create(page, 'schema');
  await button(page, 'Add component').click();
  await button(page, 'Save version').click();
  await expect(button(page, 'Run tests')).toBeEnabled();
  await select(page, 'Component').selectOption('builtin/format.json_schema@1');
  await button(page, 'Add component').click();
  await page.getByLabel('Required JSON schema').fill('{');
  await expect(button(page, 'Save new version')).toBeDisabled();
  await button(page, 'Remove format.json_schema').click();
  await expect(button(page, 'Run tests')).toBeEnabled();
  expect(core.versions).toHaveLength(1);
});

test('invalid raw Python edits guard all actions until corrected or discarded', async ({
  page,
  core,
}) => {
  await pythonPolicy(page);
  const settings = page.getByLabel('Python settings (JSON)');
  await settings.fill('{');
  await expect.soft(button(page, 'Run tests')).toBeDisabled({ timeout: 1000 });
  await expect.soft(button(page, 'Discard edits')).toBeVisible({ timeout: 1000 });
  await settings.fill('{}');
  await button(page, 'Run tests').click();
  await expect(button(page, 'Publish version')).toBeEnabled();
  const ref = page.getByLabel('Python reference');
  await ref.fill('bad');
  await expect.soft(button(page, 'Publish version')).toBeDisabled({ timeout: 1000 });
  await ref.fill('org/custom@1');
  await button(page, 'Publish version').click();
  await page.getByText('Retire this version').click();
  await settings.fill('{');
  await expect.soft(button(page, 'Deprecate version')).toBeDisabled({ timeout: 1000 });
  await button(page, 'Discard edits').click();
  await expect(settings).toHaveValue('{}');
  await expect(button(page, 'Deprecate version')).toBeEnabled();
  expect(core.versions[0].state).toBe('PUBLISHED');
});
