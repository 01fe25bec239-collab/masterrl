import { expect, it } from 'vitest';
import { layout } from './Graph';
it('keeps converging branches in order and returns isolated nodes', () => {
  const nodes = ['a', 'b', 'c', 'd'].map((id) => ({ id, redacted: false }));
  const edges = [
    { from: 'a', to: 'b' },
    { from: 'a', to: 'c' },
    { from: 'b', to: 'c' },
  ].map((e) => ({ ...e, relation: 'derived_from' as const }));
  const pos = layout({ nodes, edges, root: 'c', truncated: false });
  expect(pos.get('c')?.x).toBeGreaterThan(pos.get('b')?.x ?? 0);
  expect(pos.get('d')?.x).toEqual(pos.get('a')?.x);
});
