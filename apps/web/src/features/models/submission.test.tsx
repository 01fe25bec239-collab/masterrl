import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, renderHook, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';
import { expect, it, vi } from 'vitest';
import { getPrefs, setPrefs } from '../../app/prefs';
import { useRegistrySubmission } from './submission';

it('keeps a late result replayable and stays in the project the user switched to', async () => {
  const scope = getPrefs().scope;
  const acknowledge = vi.fn(async () => {});
  const destination = vi.fn(() => '#/models/version');
  let resolve!: (result: { value: string; acknowledge: () => Promise<void> }) => void;
  const result = new Promise<{ value: string; acknowledge: () => Promise<void> }>((settle) => {
    resolve = settle;
  });
  const client = new QueryClient();
  const { result: mutation } = renderHook(() => useRegistrySubmission(() => result, destination), {
    wrapper: ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    ),
  });

  try {
    act(() => {
      mutation.current.mutate(undefined);
      setPrefs({ scope: { project: 'prj_other' } });
      resolve({ value: 'version', acknowledge });
    });
    await waitFor(() => {
      expect(mutation.current.data).toBe('version');
    });
    expect(destination).not.toHaveBeenCalled();
    expect(acknowledge).not.toHaveBeenCalled();
  } finally {
    setPrefs({ scope });
  }
});
