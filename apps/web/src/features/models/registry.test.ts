import { expect, it } from 'vitest';
import { recordHref } from './registry-ui';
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

it('reuses the accepted job until the user asks to queue another', async () => {
  const { submitOnce } = await import('./submission');
  const body = { transform_spec: { name: 'same' } };
  const send = (headers: Record<string, string>) => Promise.resolve(headers['Idempotency-Key']);
  const accepted = await submitOnce('transform preview', body, send, 'reuse');
  await accepted.acknowledge?.();
  const repeated = await submitOnce('transform preview', body, send, 'reuse');
  expect(repeated.value).toBe(accepted.value);
  const another = await submitOnce('transform preview', body, send, 'new');
  expect(another.value).not.toBe(accepted.value);
  expect((await submitOnce('transform preview', body, send, 'reuse')).value).toBe(another.value);
});
