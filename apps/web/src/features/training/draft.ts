import type { JsonObject, JsonValue } from '@mrl/ui';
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

export function submission(draft: JsonObject): Schemas['RunSubmission'] | null {
  const model = text(draft.base_model_version_id);
  const method = text(draft.algorithm_id);
  const data = draft.dataset_version_ids;
  if (!model || !method || !Array.isArray(data) || !data.length) return null;
  const result = { ...draft, name: text(draft.name).trim() || 'Training run' };
  const request: JsonObject = result;
  delete request.guided;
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
  if (keepSettings) return { ...plan, ...draft, name };
  const { preset, ...config } = object(draft.config);
  const defaults = object(plan.config);
  const current = object(config.common);
  const suggested = object(defaults.common);
  const sameMethod =
    draft.algorithm_id === plan.algorithm_id && current.engine === suggested.engine;
  return {
    ...draft,
    ...plan,
    name,
    config: {
      ...config,
      ...defaults,
      ...(sameMethod && preset !== undefined ? { preset } : {}),
      common: {
        ...current,
        ...suggested,
        update: { ...(sameMethod ? object(current.update) : {}), ...object(suggested.update) },
      },
      engine: { ...object(defaults.engine), ...(sameMethod ? object(config.engine) : {}) },
    },
  };
}

export function ordered<T extends { order: number }>(entries: readonly T[]) {
  return [...entries].sort((a, b) => a.order - b.order);
}
