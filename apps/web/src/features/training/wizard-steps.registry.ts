import type { ComponentType } from 'react';
import type { JsonObject, Level } from '@mrl/ui';

export interface WizardStepProps {
  /** The run draft being built; each step edits its own keys. */
  draft: JsonObject;
  onChange: (draft: JsonObject) => void;
  level: Level;
}

/** A step of the new-run wizard (Doc 10 §4.5). */
export interface WizardStepEntry {
  /** Stable kebab-case id. */
  id: string;
  title: string;
  /** Steps are shown in ascending order. */
  order: number;
  /** Skip the step for drafts it does not apply to (e.g. reward setup only for RL methods). */
  appliesTo?: (draft: JsonObject) => boolean;
  /** Plain message when the step is not done, or null. */
  validate?: (draft: JsonObject) => string | null;
  load: () => Promise<{ default: ComponentType<WizardStepProps> }>;
}

/**
 * One entry per feature (append-only, README §3.3). Example:
 *   { id: 'dataset', title: 'Choose your data', order: 20, load: () => import('./steps/DatasetStep') },
 */
export const wizardSteps: readonly WizardStepEntry[] = [
  // <mrl:entries P36> P36 entries go right below this line.
  {
    id: 'model',
    title: 'Model',
    order: 10,
    load: () => import('./steps').then((module) => ({ default: module.ModelStep })),
    validate: (draft) =>
      typeof draft.base_model_version_id === 'string' && draft.base_model_version_id
        ? null
        : 'Choose a ready model version.',
  },
  {
    id: 'method',
    title: 'Method',
    order: 20,
    load: () => import('./steps').then((module) => ({ default: module.MethodStep })),
    validate: (draft) => (draft.algorithm_id ? null : 'Choose a training method.'),
  },
  {
    id: 'dataset',
    title: 'Dataset',
    order: 30,
    load: () => import('./steps').then((module) => ({ default: module.DatasetStep })),
    validate: (draft) =>
      Array.isArray(draft.dataset_version_ids) && draft.dataset_version_ids.length
        ? null
        : 'Choose a ready dataset version.',
  },
  {
    id: 'machine',
    title: 'Machine and graphics processors',
    order: 40,
    load: () => import('./steps').then((module) => ({ default: module.MachineStep })),
    validate: (draft) => (draft.resources ? null : 'Choose a machine or use its main processor.'),
  },
  {
    id: 'settings',
    title: 'Training settings',
    order: 50,
    load: () => import('./steps').then((module) => ({ default: module.SettingsStep })),
  },
  {
    id: 'preflight',
    title: 'Check and estimate',
    order: 70,
    load: () => import('./steps').then((module) => ({ default: module.PreflightStep })),
  },
  {
    id: 'review',
    title: 'Review and start',
    order: 80,
    load: () => import('./steps').then((module) => ({ default: module.ReviewStep })),
  },
  // <mrl:entries P37> P37 entries go right below this line.
  {
    id: 'safety',
    title: 'Safety & resources',
    order: 60,
    load: () => import('../safety/SafetyStep'),
  },
  // <mrl:entries P41> P41 entries go right below this line.
  {
    id: 'signals',
    title: 'Signals',
    order: 55,
    appliesTo: (draft) =>
      typeof draft.algorithm_id === 'string' &&
      ['grpo', 'dapo', 'dr_grpo', 'gspo', 'rloo', 'reinforce_pp', 'ppo'].includes(
        draft.algorithm_id,
      ),
    validate: (draft) => {
      const data = draft.dataset_version_ids;
      const guided = draft.guided;
      const pair =
        guided && typeof guided === 'object' && !Array.isArray(guided) ? guided.signals : null;
      if (!Array.isArray(data) || data.length !== 1 || !data[0])
        return 'Choose one ready prompt dataset (rl.prompt.v1).';
      return draft.reward_version_id &&
        Array.isArray(pair) &&
        pair[0] === data[0] &&
        pair[1] === draft.reward_version_id
        ? null
        : 'Choose a published reward version for this dataset.';
    },
    load: () => import('../rl/Signals'),
  },
  // <mrl:entries P42> P42 entries go right below this line.
  // <mrl:entries P44> P44 entries go right below this line.
  // <mrl:entries P46> P46 entries go right below this line.
  // <mrl:entries P47> P47 entries go right below this line.
  // <mrl:entries P48> P48 entries go right below this line.
];
