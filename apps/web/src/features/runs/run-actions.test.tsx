import { ProblemError } from '@mrl/api-client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import type { Schemas } from '../../app/session';
import { RunActions } from './RunActions';

const post =
  vi.fn<
    (
      path: string,
      options: { path: { run: string }; headers?: Record<string, string>; body?: unknown },
    ) => Promise<unknown>
  >();
vi.mock('../../app/session', () => ({ getSession: () => ({ desktop: null }) }));
vi.mock('@mrl/api-client/generated/mrl-api-v1', () => ({
  createMrlClient: () => ({ POST: post }),
}));

const run = { id: 'run_training', state: 'RUNNING' } as Schemas['Run'];

function controls() {
  const client = new QueryClient();
  const view = (state: string) => (
    <QueryClientProvider client={client}>
      <RunActions run={{ ...run, state }} />
    </QueryClientProvider>
  );
  const { rerender } = render(view('RUNNING'));
  fireEvent.click(screen.getByRole('button', { name: 'Stop run' }));
  fireEvent.click(screen.getByRole('button', { name: 'Save first and stop' }));
  return (state: string) => {
    rerender(view(state));
  };
}

beforeEach(() => {
  localStorage.clear();
  post.mockReset();
});

it('retries the same fenced stop after the server has already stopped the run', async () => {
  const checkpoint = { checkpoint_id: 'ckpt_original' };
  post
    .mockResolvedValueOnce(checkpoint)
    .mockRejectedValueOnce(new TypeError('Connection lost'))
    .mockResolvedValueOnce(checkpoint)
    .mockResolvedValueOnce({ state: 'CANCELLED' });
  const update = controls();
  await screen.findByRole('alert');
  update('CANCELLED');
  fireEvent.click(screen.getByRole('button', { name: 'Retry save and stop' }));
  await waitFor(() => {
    expect(screen.queryByRole('dialog')).toBeNull();
  });
  expect(post).toHaveBeenCalledTimes(4);
  const [save, stop, replaySave, replayStop] = post.mock.calls;
  expect(save?.[0]).toBe('/api/v1/runs/{run}:checkpoint');
  expect(save?.[1].headers?.['Idempotency-Key']).toBeTruthy();
  expect(replaySave).toEqual(save);
  expect(stop).toEqual(['/api/v1/runs/{run}:cancel', { path: { run: run.id }, body: checkpoint }]);
  expect(replayStop).toEqual(stop);
});

it('keeps the prior checkpoint on retry and uses a fresh key after the core rejects it', async () => {
  const earlier = { checkpoint_id: 'ckpt_earlier' };
  const current = { checkpoint_id: 'ckpt_current' };
  post
    .mockRejectedValueOnce(new TypeError('Connection lost'))
    .mockResolvedValueOnce(earlier)
    .mockRejectedValueOnce(
      new ProblemError({
        type: 'about:blank',
        status: 409,
        title: 'Cannot stop the run',
        detail: 'Checkpoint belongs to an earlier attempt',
      }),
    )
    .mockResolvedValueOnce(current)
    .mockResolvedValueOnce({ state: 'CANCELLING' });
  const update = controls();
  await screen.findByRole('alert');
  update('PAUSED');
  update('RUNNING');
  fireEvent.click(screen.getByRole('button', { name: 'Retry save and stop' }));
  await screen.findByText('Checkpoint belongs to an earlier attempt');
  expect(post.mock.calls[1]).toEqual(post.mock.calls[0]);
  expect(post.mock.calls[2]?.[1].body).toEqual(earlier);
  fireEvent.click(screen.getByRole('button', { name: 'Save first and stop' }));
  await waitFor(() => {
    expect(screen.queryByRole('dialog')).toBeNull();
  });
  expect(post).toHaveBeenCalledTimes(5);
  const originalKey = post.mock.calls[0]?.[1].headers?.['Idempotency-Key'];
  const freshKey = post.mock.calls[3]?.[1].headers?.['Idempotency-Key'];
  expect(freshKey).toBeTruthy();
  expect(freshKey).not.toBe(originalKey);
  expect(post.mock.calls[4]?.[1].body).toEqual(current);
});
