import { expect, it, vi } from 'vitest';
import { pendingOperation } from './pending-operation';

it('reuses an unconfirmed operation and replaces the ID after success', async () => {
  const send = vi
    .fn<(id: string) => Promise<void>>()
    .mockRejectedValueOnce(new Error('Connection lost'))
    .mockResolvedValue(undefined);
  await expect(pendingOperation('retry-test', '', send)).rejects.toThrow('Connection lost');
  await pendingOperation('retry-test', '', send);
  await pendingOperation('retry-test', '', send);
  expect(send.mock.calls[0]).toEqual(send.mock.calls[1]);
  expect(send.mock.calls[1]).not.toEqual(send.mock.calls[2]);
});

it('gives a changed request a new ID, and the unchanged one keeps its own', async () => {
  const send = vi
    .fn<(id: string) => Promise<void>>()
    .mockRejectedValueOnce(new Error('Connection lost'))
    .mockRejectedValueOnce(new Error('Connection lost'))
    .mockResolvedValue(undefined);
  await expect(pendingOperation('snap-test', 'dark', send)).rejects.toThrow();
  await expect(pendingOperation('snap-test', 'light', send)).rejects.toThrow();
  await pendingOperation('snap-test', 'light', send);
  const [dark, light, lightAgain] = send.mock.calls.map((c) => c[0]);
  expect(light).not.toBe(dark);
  expect(lightAgain).toBe(light);
});

it('keeps only a hash of the snapshot on this computer', async () => {
  await pendingOperation('hash-test', '{"machines":["gpu-box.local"]}', () =>
    Promise.reject(new Error('lost')),
  ).catch(() => undefined);
  expect(localStorage.getItem('mrl.desktop.pending.hash-test')).not.toContain('gpu-box');
});
