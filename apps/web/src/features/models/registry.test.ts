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
  await expect(
    submitOnce('import', 'same', async (h) => {
      await save(h);
      throw new Error('disconnected');
    }),
  ).rejects.toThrow();
  await submitOnce('import', 'same', save);
  await submitOnce('import', 'same', save);
  expect(ids[0]).toEqual(ids[1]);
  expect(ids[1]).not.toEqual(ids[2]);
});
