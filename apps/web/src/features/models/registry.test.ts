import { expect, it } from 'vitest';
import { mayApprove } from './VersionPage';
import { recordHref } from './registry-ui';
it('limits approval to the current scope and handles a signed-out window', () => {
  const role = { org: 'org_a', role: 'maintainer', scope_id: 'prj_b', scope_kind: 'project' };
  const me = { principal_kind: 'user', roles: [role], sign_in: 'active' as const };
  expect(mayApprove(me, ['prj_a'])).toBe(false);
  expect(mayApprove(me, ['prj_b'])).toBe(true);
  expect(mayApprove(undefined, [])).toBe(false);
});
it('keeps resource identifiers within one route segment', () => {
  expect(recordHref('models', '../other')).toBe('#/models/..%2Fother');
});
it('replays an interrupted submission and gives a later submission a fresh key', async () => {
  const { submitOnce } = await import('./submission');
  const ids: string[] = [];
  const save = (headers: Record<string, string>) => {
    ids.push(headers['Idempotency-Key'] ?? '');
    return Promise.resolve('saved');
  };
  const body = { name: 'same', files: { a: '1', b: '2' } };
  const reordered = { files: { b: '2', a: '1' }, name: 'same' };
  await expect(
    submitOnce('import', body, async (h) => {
      await save(h);
      throw new Error('disconnected');
    }),
  ).rejects.toThrow();
  const receipt = await submitOnce('import', reordered, save);
  await submitOnce('import', body, save);
  expect(ids[0]).toBeTruthy();
  expect(ids).toEqual([ids[0], ids[0], ids[0]]);
  await receipt.acknowledge?.();
  await submitOnce('import', body, save);
  expect(ids[3]).not.toEqual(ids[0]);
});
