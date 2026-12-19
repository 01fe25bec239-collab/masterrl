import { describe, expect, it } from 'vitest';
import type { JsonObject } from '@mrl/ui';
import { runTabs } from '../runs/run-tabs.registry';
import { ordered, readDraft, submission, writeDraft } from './draft';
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
