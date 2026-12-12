import { describe, expect, it } from 'vitest';
import type { JsonObject } from '@mrl/ui';
import { runTabs } from '../runs/run-tabs.registry';
import { applyGuidedPlan, ordered, readDraft, submission, writeDraft } from './draft';
import { wizardSteps } from './wizard-steps.registry';

describe('training draft', () => {
  it('keeps Guided and Advanced settings through switches and project changes', () => {
    const guided: JsonObject = {
      guided: { goal: 'learn-basics', source: 'sample' },
      dataset: 'ds_one',
      base_model_version_id: 'mv_one',
      dataset_version_ids: ['dsv_one'],
      algorithm_id: 'sft',
      config: { common: { update: { strategy: 'lora' } } },
    };
    writeDraft(localStorage, 'one', guided);
    const advanced = {
      ...readDraft(localStorage, 'one'),
      resources: { roles: [{ role: 'trainer', gpu_count: 0 }] },
      config: { ...(guided.config as JsonObject), engine: { learning_rate: 0.001 } },
    };
    writeDraft(localStorage, 'one', advanced);
    expect(readDraft(localStorage, 'one')).toEqual(advanced);
    expect(readDraft(localStorage, 'two')).toEqual({});
    expect(submission(readDraft(localStorage, 'one'))).toMatchObject({
      config: advanced.config,
      resources: advanced.resources,
      dataset_version_ids: ['dsv_one'],
    });
    expect(submission(advanced)).not.toHaveProperty('guided');
  });

  it('keeps Advanced overrides when accepted and clears incompatible engine settings on change', () => {
    const draft: JsonObject = {
      algorithm_id: 'sft',
      resources: { roles: [{ role: 'trainer', gpu_count: 2 }] },
      config: {
        preset: 'custom',
        common: { engine: 'old@1', seed: 40, update: { strategy: 'full' } },
        engine: { learning_rate: 0.001, stale_option: true },
      },
    };
    const recommendation: JsonObject = {
      algorithm_id: 'sft',
      resources: { roles: [{ role: 'trainer', gpu_count: 1 }] },
      config: {
        common: { engine: 'new@1', update: { strategy: 'lora' } },
        engine: { learning_rate: 0.0002 },
      },
    };
    expect(applyGuidedPlan(draft, recommendation, true)).toMatchObject(draft);
    const switched = applyGuidedPlan(draft, recommendation, false);
    expect(switched.resources).toEqual(recommendation.resources);
    expect(switched.config).toEqual({
      common: { engine: 'new@1', seed: 40, update: { strategy: 'lora' } },
      engine: { learning_rate: 0.0002 },
    });
  });

  it('orders extension steps and keeps registry IDs unique', () => {
    const extension = {
      id: 'safety',
      title: 'Safety',
      order: 60,
      load: () => import('./AdvancedPage'),
    };
    const steps = ordered([...wizardSteps, extension]).map((entry) => entry.id);
    expect(steps.indexOf('settings')).toBeLessThan(steps.indexOf('safety'));
    expect(steps.indexOf('safety')).toBeLessThan(steps.indexOf('preflight'));
    const tabs = ordered(runTabs).map((entry) => entry.id);
    expect(new Set(tabs).size).toBe(tabs.length);
    expect(tabs).toContain('evaluations');
    expect(tabs).toContain('lineage');
    expect(tabs[0]).toBe('overview');
  });
});

it('applies a same-engine recommendation and keeps old overrides only on Keep', () => {
  const draft = {
    algorithm_id: 'sft',
    base_model_version_id: '',
    config: {
      common: { engine: 'trl@1', update: { strategy: 'full', lora: { r: 4 } } },
      engine: { learning_rate: 1, stale: true },
      preset: 'previous',
    },
  };
  const plan = {
    algorithm_id: 'sft',
    base_model_version_id: 'mv_selected',
    config: {
      common: { engine: 'trl@1', update: { strategy: 'lora' } },
      engine: { learning_rate: 0.01 },
      preset: 'suggested',
    },
  };
  expect(applyGuidedPlan(draft, plan, false)).toMatchObject(plan);
  expect(applyGuidedPlan(draft, plan, false).config).toEqual(plan.config);
  expect(applyGuidedPlan(draft, plan, true)).toMatchObject({
    ...draft,
    base_model_version_id: 'mv_selected',
  });
  expect(
    applyGuidedPlan(
      { ...draft, base_model_version_id: 'mv_chosen' },
      { ...plan, base_model_version_id: '' },
      false,
    ).base_model_version_id,
  ).toBe('mv_chosen');
});
