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
  await expect(page.getByText('train · Step 2 · 0.2000')).toBeVisible();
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
  await button(page, 'Get better at checkable answers').click();
  await model(page);
  await data(page);
  await button(page, 'Apply GRPO plan').click();
  expect(core.requests.find((r) => r.path === '/guided/plan').body.goal_id).toBe(
    'checkable-answers',
  );
  await validate(page);
  await start(page, core);
  expect(core.runs[0].config.engine).toMatchObject({ num_generations: 4, learning_rate: 0.00001 });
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

test('a judge policy needs a current notice and shows the server refusal', async ({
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
  await select(page, 'Judge provider').selectOption('prv_judge');
  const publish = button(page, 'Publish judge policy');
  await expect(publish).toBeDisabled();
  await expect(page.getByText('Training use')).toBeVisible();
  await accessible(page);
  await button(page, 'I accept these terms').click();
  await expect(page.getByText('Accepted · version 3')).toBeVisible();
  await publish.click();
  await expect(page.getByText(/MRL-RWD-290 · This reward uses judge/)).toBeVisible();
  expect(core.requests.find((r) => r.path.endsWith('notice:acknowledge')).body).toEqual({
    notice: 'distillation',
    version: 3,
    use: 'judge_rewards',
  });
  expect(
    core.requests.find((r) => r.path === '/rewards/rwd_math/versions').body.policy.spec
      .components[0].params.criteria[1],
  ).toMatchObject({ description: 'Complete', weight: 2 });
  expect(core.versions).toHaveLength(0);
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
