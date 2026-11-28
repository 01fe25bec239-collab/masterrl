import { expect, it, vi } from 'vitest';
import { pendingOperation } from './pending-operation';

it('reuses an unconfirmed operation and replaces the ID after success', async () => {
  const send = vi
    .fn<(id: string) => Promise<void>>()
    .mockRejectedValueOnce(new Error('Connection lost'))
    .mockResolvedValue(undefined);
  await expect(pendingOperation('retry-test', send)).rejects.toThrow('Connection lost');
  await pendingOperation('retry-test', send);
  await pendingOperation('retry-test', send);
  expect(send.mock.calls[0]).toEqual(send.mock.calls[1]);
  expect(send.mock.calls[1]).not.toEqual(send.mock.calls[2]);
});
