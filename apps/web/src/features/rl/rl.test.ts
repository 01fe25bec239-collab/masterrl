import { describe, it, expect } from 'vitest';
import type { Schemas } from '../../app/session';
import { wizardSteps } from '../training/wizard-steps.registry';
import { applyGuidedPlan, submission } from '../training/draft';
import { recipeDraft } from '../rewards/GuidedLink';
import { acceptsDataset } from './Signals';
import { chartPoints, groupSamples, metricLabel } from './charts';

describe('RL setup', () => {
  it.each(['Advanced', 'Guided'])('removes a stale reward when %s changes to SFT', (flow) => {
    const draft = {
      algorithm_id: 'grpo',
      dataset_version_ids: ['dsv_a'],
      base_model_version_id: 'mv_a',
      reward_version_id: 'rwdv_old',
    };
    const sft = { algorithm_id: 'sft' };
    const next = flow === 'Guided' ? applyGuidedPlan(draft, sft, false) : { ...draft, ...sft };
    expect(submission(next)?.algorithm_id).toBe('sft');
    expect(submission(next)).not.toHaveProperty('reward_version_id');
    expect(submission(draft)?.reward_version_id).toBe('rwdv_old');
  });
  it('checks the current ready dataset and published version without leaking step state', () => {
    const step = wizardSteps.find((s) => s.id === 'signals');
    if (!step?.validate || !step.appliesTo) throw new Error('Signals step missing');
    for (const algorithm_id of ['grpo', 'gspo', 'dapo', 'dr_grpo', 'rloo', 'reinforce_pp'])
      expect(step.appliesTo({ algorithm_id })).toBe(true);
    expect(step.appliesTo({ algorithm_id: 'sft' })).toBe(false);
    const dataset = { id: 'dsv_a', state: 'READY', schema_id: 'rl.prompt.v1' };
    expect(acceptsDataset('dsv_a', dataset)).toBe(true);
    expect(acceptsDataset('dsv_a', { ...dataset, schema_id: 'sft.messages.v1' })).toBe(false);
    expect(acceptsDataset('dsv_a', { ...dataset, state: 'ARCHIVED' })).toBe(false);
    expect(acceptsDataset('dsv_b', dataset)).toBe(false);
    const draft = {
      algorithm_id: 'grpo',
      base_model_version_id: 'mv_a',
      dataset_version_ids: ['dsv_a'],
      reward_version_id: 'rwdv_a',
      guided: { signals: ['dsv_a', 'rwdv_a'] },
    };
    expect(step.validate(draft)).toBeNull();
    expect(step.validate({ ...draft, dataset_version_ids: ['dsv_b'] })).toBeTruthy();
    expect(step.validate({ ...draft, reward_version_id: null })).toBeTruthy();
    expect(submission(draft)).not.toHaveProperty('guided');
    expect(submission(draft)?.reward_version_id).toBe('rwdv_a');
  });

  it('attaches the verifier when Guided ranking cannot include a reward', () => {
    const plan = {
      recipe_id: 'grpo-verifiable',
      method: 'grpo',
      node_id: 'node_a',
      engine: 'trl@1',
    } as Schemas['GuidedPlan'];
    const candidate = recipeDraft(plan, 'mv_a', 'dsv_b', 'rwdv_c');
    expect(candidate).toMatchObject({
      algorithm_id: 'grpo',
      base_model_version_id: 'mv_a',
      dataset_version_ids: ['dsv_b'],
      reward_version_id: 'rwdv_c',
      config: { engine: { num_generations: 4, per_device_train_batch_size: 4 } },
    });
    expect(recipeDraft({ ...plan, node_id: null }, 'mv_a', 'dsv_b', 'rwdv_c')).toBeNull();
    for (const [min, max] of [
      [1.5, 4],
      [3, 14],
    ] as const)
      expect(
        recipeDraft({ ...plan, model_size_billions: { min, max } }, 'mv_a', 'dsv_b', 'rwdv_c'),
      ).toMatchObject({
        config: { engine: { num_generations: 4, per_device_train_batch_size: 8 } },
      });
    expect(
      recipeDraft({ ...plan, recipe_id: 'something-else' }, 'mv_a', 'dsv_b', 'rwdv_c'),
    ).toBeNull();
  });
});
describe('RL measurements', () => {
  it('uses the last snapshot value per step and drops invalid points', () => {
    expect(
      chartPoints([
        { x: 4, value: 2, n: 1 },
        { x: 2, value: 0, n: 1 },
        { x: 4, value: 3, n: 2 },
        { x: 5, value: NaN, n: 1 },
      ]),
    ).toEqual([
      { x: 2, value: 0, n: 1 },
      { x: 4, value: 3, n: 2 },
    ]);
    expect(metricLabel('rl/reward/component/math.verify/mean')).toBe('Component · math.verify');
    expect(metricLabel('reward/component/format')).toBe('Component · format');
    expect(metricLabel('rl/reward/component/math.verify/weight_share')).toBeUndefined();
    expect(metricLabel('rl/clip_fraction')).toBe('Clip fraction');
  });
  it('deduplicates replays without mixing attempts, steps, policies or questions', () => {
    const sample = {
      step: 1,
      policy_version: 1,
      attempt_id: 'a',
      batch_id: 5,
      group_id: 'g',
      sample_id: 's',
      prompt: 'Q',
      reward_total: 0,
    } as Schemas['SampleView'];
    const groups = groupSamples([
      sample,
      sample,
      { ...sample, sample_id: 'two' },
      { ...sample, step: 2 },
      { ...sample, attempt_id: 'b' },
      { ...sample, policy_version: 2 },
      { ...sample, prompt: 'A' },
    ]);
    expect(groups.map((g) => g.rows.length)).toEqual([1, 2, 1, 1, 1]);
  });
});
