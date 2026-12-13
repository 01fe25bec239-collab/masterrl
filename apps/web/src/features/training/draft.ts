import { resolveRef, type JsonSchema, type JsonObject, type JsonValue } from '@mrl/ui';
import { wizardSteps } from './wizard-steps.registry';
import type { Schemas } from '../../app/session';

export const object = (value: JsonValue | undefined): JsonObject =>
  value && typeof value === 'object' && !Array.isArray(value) ? value : {};

export const text = (value: JsonValue | undefined): string =>
  typeof value === 'string' ? value : '';

const key = (project: string) => 'mrl.training.draft.' + project;

export function readDraft(storage: Storage, project: string): JsonObject {
  try {
    return object(JSON.parse(storage.getItem(key(project)) ?? '{}') as JsonValue);
  } catch {
    return {};
  }
}

export function writeDraft(storage: Storage, project: string, draft: JsonObject) {
  storage.setItem(key(project), JSON.stringify(draft));
}

export function explicitStrategy(common: JsonObject) {
  return text(object(common.update).strategy) || text(common.update_strategy);
}

// Match the resolver's ordering without saving a default as a user override.
export function updateStrategy(config: JsonObject, doc?: Schemas['AlgorithmSchemaDoc']) {
  const selected = explicitStrategy(object(config.common));
  if (selected || !doc) return selected;
  const preset = doc.presets.find((p) => p.id === config.preset);
  const patch = object(preset?.patch);
  const schema = doc.config_schema as JsonSchema | undefined;
  const common = schema?.properties?.common;
  const update = schema && common && resolveRef(common, schema).properties?.update;
  return (
    explicitStrategy(object(patch.common)) ||
    text(object(update?.default).strategy) ||
    (schema && update && text(resolveRef(update, schema).properties?.strategy?.default)) ||
    explicitStrategy(object(common?.default))
  );
}

export function submission(
  draft: JsonObject,
  strategy = explicitStrategy(object(object(draft.config).common)),
): Schemas['RunSubmission'] | null {
  const model = text(draft.base_model_version_id);
  const method = text(draft.algorithm_id);
  const data = draft.dataset_version_ids;
  if (!model || !method || !Array.isArray(data) || !data.length) return null;
  const result = { ...draft, name: text(draft.name).trim() || 'Training run' };
  const request: JsonObject = result;
  if (strategy) {
    const config = object(draft.config);
    const common = object(config.common);
    request.config = {
      ...config,
      common: {
        ...common,
        update_strategy: strategy,
        update: { ...object(common.update), strategy },
      },
    };
  }
  delete request.guided;
  if (!wizardSteps.find((step) => step.id === 'signals')?.appliesTo?.(draft))
    delete request.reward_version_id;
  delete request.model;
  delete request.dataset;
  return result as unknown as Schemas['RunSubmission'];
}

/** Build the draft after an explicit choice about existing training settings. */
export function applyGuidedPlan(
  draft: JsonObject,
  plan: JsonObject,
  keepSettings: boolean,
): JsonObject {
  const name = text(draft.name) || text(plan.name);
  const chosen = keepSettings ? { ...plan, ...draft } : { ...draft, ...plan };
  chosen.name = name;
  chosen.base_model_version_id =
    text(chosen.base_model_version_id) ||
    text(draft.base_model_version_id) ||
    text(plan.base_model_version_id);
  if (keepSettings) return chosen;
  const config = { ...object(draft.config) };
  delete config.preset;
  delete config.engine;
  const common = { ...object(config.common) };
  delete common.update;
  delete common.update_strategy;
  const defaults = object(plan.config);
  return {
    ...chosen,
    config: { ...config, ...defaults, common: { ...common, ...object(defaults.common) } },
  };
}

export function ordered<T extends { order: number }>(entries: readonly T[]) {
  return [...entries].sort((a, b) => a.order - b.order);
}
