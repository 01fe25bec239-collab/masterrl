import { RewardModel } from './rm/RewardModel';
import { describe, it, expect, vi } from 'vitest';
import type { Schemas } from '../../app/session';
import {
  addComponent,
  editPolicy,
  mathRef,
  payload,
  reweight,
  judgeRef,
  type Score,
  type CatalogItem,
} from './model';
import { widgetFor, widgets } from './components.registry';
import { distribution, readRows } from './preview';
import { Builtin, Python, Rubric } from './Widgets';

const api = { POST: vi.fn(), stream: vi.fn() };
vi.mock('../../app/session', () => ({ mrl: () => api }));
const math = {
  listed: true,
  ref: mathRef,
  param_schema: {
    type: 'object',
    properties: { tolerance: { type: 'number', minimum: 0, default: 0 } },
  },
} as unknown as CatalogItem;

function example() {
  const draft = editPolicy('sums');
  draft.policy.spec.components.push(addComponent([], mathRef, math.param_schema));
  return draft;
}

describe('reward policies', () => {
  it.each([
    { approx: 1, tol: 0.05 },
    { min: 0, max: 1 },
  ])('preserves an object total %o on a weight edit', (total) => {
    const draft = example();
    const expected = { total };
    draft.cases = draft.cases.map((c) => ({ ...c, expected: JSON.stringify(expected) }));
    const version = payload(draft, [math]) as unknown as Schemas['RewardVersion'];
    const reopened = editPolicy('sums', version);
    reopened.policy.spec.components = reopened.policy.spec.components.map((c) => ({
      ...c,
      weight: 2,
    }));
    expect(payload(reopened, [math]).test_cases?.[0]?.expect).toEqual(expected);
  });
  it('round trips component settings, weight, code, cases and unknown policy rules', () => {
    const draft = example();
    const item = addComponent(draft.policy.spec.components, mathRef);
    expect(item.id).toBe('math.verify-2');
    draft.policy.spec.components.push({ ...item, weight: -0.4, params: { tolerance: 0.2 } });
    draft.policy.spec.clipping = { min: 0, max: 5 };
    draft.cases.push({
      name: 'Wrong',
      sample: { prompt: '1 + 1', completion: '3' },
      reference: '"2"',
      expected: '{"components":{"math.verify":0}}',
    });
    draft.code = 'art_python';
    draft.notes = 'Trial';
    const body = payload(draft, [math]);
    expect(body.test_cases?.[0]).toMatchObject({
      sample: { reference: '5' },
      expect: { total: 1 },
    });
    const version = {
      ...body,
      code: { artifact_id: draft.code },
    } as unknown as Schemas['RewardVersion'];
    expect(payload(editPolicy('sums', version), [math])).toEqual(body);
  });

  it('rejects invalid settings, missing Python bundles, non-finite weights and malformed expectations', () => {
    const d = example();
    const item = d.policy.spec.components[0];
    if (!item) throw new Error('Missing component');
    expect(item.params).toEqual({ tolerance: 0 });
    item.params = { tolerance: -1 };
    expect(() => payload(d, [math])).toThrow(/tolerance/);
    item.use = 'org/check@1';
    expect(() => payload(d, [math])).toThrow(/code artifact/);
    item.weight = NaN;
    expect(() => payload(d, [math])).toThrow(/weight/);
    d.code = 'art_bundle';
    item.weight = 1;
    d.cases = d.cases.map((c) => ({ ...c, expected: 'invalid' }));
    expect(() => payload(d, [math])).toThrow(/expected score/);
  });

  it('maps references to editors and explanations, including sandboxed code and judge weights', () => {
    expect(widgetFor(mathRef).explain()).toContain('+1');
    expect(widgetFor('builtin/code.unit_tests@1').editor).toBe(Builtin);
    expect(widgetFor('org/check@1').editor).toBe(Python);
    expect(widgetFor(judgeRef).editor).toBe(Rubric);
    expect(Object.keys(widgets).filter((k) => k.startsWith('builtin/'))).toHaveLength(15);
    expect(widgetFor('builtin/learned_rm@1').editor).toBe(RewardModel);
    const d = example();
    const judge = addComponent([], judgeRef);
    d.policy.spec.components.push(judge);
    expect(() => payload(d, [math])).toThrow(/provider/);
    judge.params = { provider_id: 'prv_a', criteria: [{ description: 'Clear', weight: 0 }] };
    expect(() => payload(d, [math])).toThrow(/positive/);
  });

  it('reweights rows without turning masked answers into zeroes or reusing changed rules', () => {
    const saved = example(),
      draft = example();
    const scored: Score = {
      i: 0,
      total: 1,
      resolution: 'SCORED',
      components: { 'math.verify': 1 },
      flags: [],
    };
    const rows = [scored, { ...scored, total: null, resolution: 'MASKED' }];
    draft.policy.spec.components = draft.policy.spec.components.map((c) => ({ ...c, weight: -2 }));
    expect(reweight(saved, draft, rows)?.map((r) => r.total)).toEqual([-2, null]);
    expect(reweight(saved, draft, [{ ...scored, components: {} }])).toBeNull();
    expect(reweight(saved, draft, [{ ...scored, flags: ['gated'] }])).toBeNull();
    draft.policy.spec.components = draft.policy.spec.components.map((c) => ({
      ...c,
      params: { tolerance: 2 },
    }));
    expect(reweight(saved, draft, rows)).toBeNull();
    expect(distribution([1, 1])).toEqual([{ start: 1, end: 1, count: 2 }]);
  });

  it('rejects foreign and malformed transfer paths before sending an authenticated request', async () => {
    for (const url of [
      'https://example.com/api/v1/transfer/token',
      '/api/v1/transfer/../auth',
      '/api/v1/transfer/v1.a.b?x=y',
    ]) {
      api.POST.mockResolvedValue({ url, method: 'GET', presigned: false, headers: {} });
      await expect(readRows('art_one', new AbortController().signal)).rejects.toThrow(/ticket/);
    }
    expect(api.stream).not.toHaveBeenCalled();
  });
});
