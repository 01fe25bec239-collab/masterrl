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

export function ordered<T extends { order: number }>(entries: readonly T[]) {
  return [...entries].sort((a, b) => a.order - b.order);
}
