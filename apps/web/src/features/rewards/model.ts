import {
  defaultsOf,
  validateValue,
  type JsonObject,
  type JsonSchema,
  type JsonValue,
} from '@mrl/ui';
import { z } from 'zod';
import type { Schemas } from '../../app/session';
import { object } from '../training/draft';

export type CatalogItem = Schemas['RewardComponentInfo'];
export const judgeRef = 'judge/ai_judge@1';
export const mathRef = 'builtin/math.verify@1';
export const customRef = 'org/custom@1';

const jsonObject = z.record(z.string(), z.json());
const component = z
  .object({
    id: z.string(),
    use: z.string(),
    weight: z.number(),
    params: jsonObject.optional(),
  })
  .catchall(z.json());
const policy = z
  .object({
    spec: z.object({ components: z.array(component) }).catchall(z.json()),
  })
  .catchall(z.json());
export type Component = z.infer<typeof component>;
export type TestCase = { name: string; sample: JsonObject; reference: string; expected: string };
export type Draft = {
  policy: z.infer<typeof policy>;
  code: string;
  cases: TestCase[];
  notes: string;
};

export function sampleCase(): TestCase {
  return {
    name: 'Addition',
    sample: { prompt: 'What is 2 + 3?', completion: '<answer>5</answer>' },
    reference: '"5"',
    expected: '1',
  };
}

/** Keep the entire saved policy, including rules set outside the app. */
export function editPolicy(name: string, version?: Schemas['RewardVersion']): Draft {
  if (version)
    return {
      policy: policy.parse(version.policy),
      code: version.code?.artifact_id ?? '',
      notes: version.notes,
      cases: version.test_cases.map(({ name, sample, expect }) => {
        const { reference, ...fields } = sample;
        const expected: JsonObject = expect;
        return {
          name,
          sample: fields,
          reference: JSON.stringify(reference ?? null),
          expected: JSON.stringify(
            (typeof expected.total === 'number' || expected.total === null) &&
              Object.keys(expected)
                .filter(
                  (k) =>
                    !['flags', 'absent_flags', 'components'].includes(k) ||
                    Object.keys(object(expected[k])).length ||
                    (Array.isArray(expected[k]) && expected[k].length),
                )
                .join() === 'total'
              ? expected.total
              : expected,
          ),
        };
      }),
    };
  return {
    policy: {
      apiVersion: 'mrl.dev/reward/v1',
      kind: 'RewardPolicy',
      metadata: { name, signal: 'scalar.sequence' },
      spec: {
        components: [],
        aggregation: { method: 'weighted_sum', where: 'platform' },
        failure: {
          on_timeout: { action: 'fail_batch' },
          on_error: { action: 'fail_batch' },
          max_failure_rate: 0.1,
        },
        tests: 'tests.jsonl',
      },
    },
    cases: [sampleCase()],
    code: '',
    notes: '',
  };
}

export function addComponent(items: Component[], ref: string, schema?: JsonSchema): Component {
  const stem = ref.split('/')[1]?.split('@')[0] ?? 'score';
  let id = stem;
  for (let n = 2; items.some((item) => item.id === id); n++) id = stem + '-' + String(n);
  const params =
    ref === judgeRef
      ? { provider_id: '', criteria: [{ description: '', weight: 1 }] }
      : defaultsOf(schema ?? {});
  return { id, use: ref, weight: 1, params };
}

export function custom(ref: string) {
  return /^(org|hub)\//.test(ref);
}

export const criteria = z
  .array(z.object({ description: z.string().trim().min(1), weight: z.number().positive() }))
  .min(1);

export function jsonInput(raw: string, label: string): JsonValue {
  try {
    return z.json().parse(JSON.parse(raw));
  } catch {
    throw new Error('Enter valid JSON for ' + label + '.');
  }
}

/** Map editable fields to the server's open JSON policy and test case contracts. */
export function payload(
  draft: Draft,
  catalog: CatalogItem[],
): Schemas['RewardVersionCreateRequest'] {
  const items = draft.policy.spec.components;
  if (!items.length) throw new Error('Add at least one component.');
  for (const item of items) {
    if (!Number.isFinite(item.weight))
      throw new Error('Enter a finite weight for ' + item.id + '.');
    if (item.use === judgeRef) {
      if (!item.params?.provider_id || !criteria.safeParse(item.params.criteria).success)
        throw new Error('Choose a provider and describe each criterion with a positive weight.');
    } else if (custom(item.use)) {
      if (!/^((org|hub)\/[a-z0-9][a-z0-9._-]*@[0-9]+)$/.test(item.use) || !draft.code.trim())
        throw new Error('Enter the Python component reference and its code artifact ID.');
    } else {
      const entry = catalog.find((c) => c.ref === item.use && c.listed);
      if (!entry) throw new Error('Choose an installed component instead of ' + item.use + '.');
      const errors = validateValue(entry.param_schema, item.params ?? {});
      for (const [field, message] of errors)
        throw new Error('Check ' + item.id + ' ' + field + '. ' + message);
    }
  }
  const test_cases = draft.cases.map(({ name, sample, reference, expected }) => {
    const result = jsonInput(expected, 'the expected score');
    return {
      name,
      sample: { ...sample, reference: jsonInput(reference, 'the reference answer') },
      expect: typeof result === 'number' || result === null ? { total: result } : result,
    };
  });
  return {
    policy: draft.policy,
    notes: draft.notes,
    test_cases,
    code_artifact_id: draft.code.trim() || undefined,
  } as unknown as Schemas['RewardVersionCreateRequest'];
}

export const sampleRow = z.object({
  i: z.number().int().nonnegative(),
  completion: z.string().optional(),
  total: z.number().nullable(),
  resolution: z.string(),
  components: z.record(z.string(), z.number().nullable()),
  flags: z.array(z.string()).default([]),
});
export type Score = z.infer<typeof sampleRow>;

/** Only raw weighted sums can be reweighted exactly without another sandbox job. */
export function reweight(saved: Draft, draft: Draft, rows: Score[]): Score[] | null {
  const spec = saved.policy.spec;
  const rules = (d: Draft) =>
    JSON.stringify(d.policy.spec.components.map((item) => ({ ...item, weight: 0 })));
  const items = draft.policy.spec.components;
  if (
    rules(saved) !== rules(draft) ||
    draft.code !== saved.code ||
    items.some((c) => !Number.isFinite(c.weight))
  )
    return null;
  if (items.every((item, i) => item.weight === spec.components[i]?.weight)) return rows;
  if (
    object(spec.aggregation).method !== 'weighted_sum' ||
    spec.clipping ||
    spec.shaping ||
    spec.gates ||
    Object.values(object(spec.normalization)).some((rule) => rule !== 'none') ||
    items.some((c) => c.when)
  )
    return null;
  const scores: Score[] = [];
  for (const row of rows) {
    if (row.total === null) {
      scores.push(row);
      continue;
    }
    if (row.resolution !== 'SCORED' || row.flags.includes('gated')) return null;
    let total = 0;
    for (const c of items) {
      const value = row.components[c.id];
      if (typeof value !== 'number') return null;
      total += value * c.weight;
    }
    if (!Number.isFinite(total)) return null;
    scores.push({ ...row, total });
  }
  return scores;
}
