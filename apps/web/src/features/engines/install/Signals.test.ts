import { expect, it } from 'vitest';
import { readDraft, submission, writeDraft } from '../../training/draft';
import { wizardSteps } from '../../training/wizard-steps.registry';

it.each(['ppo', 'grpo', 'dapo', 'dr_grpo', 'gspo', 'rloo', 'reinforce_pp', 'sft'])(
  'shows and submits the required reward for a restored %s draft',
  (method) => {
    const draft = {
      algorithm_id: method,
      base_model_version_id: 'mv_a',
      dataset_version_ids: ['dsv_a'],
      reward_version_id: 'rwdv_a',
      guided: { signals: ['dsv_a', 'rwdv_a'] },
    };
    writeDraft(localStorage, method, draft);
    const restored = readDraft(localStorage, method);
    const step = wizardSteps.find((entry) => entry.id === 'signals');
    expect(step?.appliesTo?.(restored)).toBe(method !== 'sft');
    expect(submission(restored)?.reward_version_id).toBe(method === 'sft' ? undefined : 'rwdv_a');
    expect(step?.validate?.(restored)).toBeNull();
  },
);
