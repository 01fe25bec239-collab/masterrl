import { screen, waitFor, act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, it, expect } from 'vitest';
import { renderDesktop } from '../../app/session/test-render';
import { fakeCore } from '../../app/session/fake-core';
import { resetSession, setDesktopBridge } from '../../app/session';

afterEach(() => {
  resetSession();
  setDesktopBridge(undefined);
  sessionStorage.clear();
});
const path = (host: string) =>
  '/team/join/' +
  btoa(JSON.stringify({ address: 'https://' + host })).replaceAll('=', '') +
  '/' +
  's'.repeat(43);
it('restores the invite after onboarding', async () => {
  const { router } = await renderDesktop(path('one.test'), {
    core: fakeCore({ step: 'check', signIn: 'active' }),
  });
  await userEvent.click(await screen.findByRole('button', { name: 'Start using MasterRL' }));
  await waitFor(() => {
    expect(router.state.location.pathname).toBe(path('one.test'));
  });
  expect(await screen.findByText('https://one.test')).toBeDefined();
});
it('accepts the new invite on an already mounted join route', async () => {
  const { router } = await renderDesktop(path('one.test'), {
    core: fakeCore({ step: 'done', signIn: 'active' }),
  });
  expect(await screen.findByText('https://one.test')).toBeDefined();
  await act(() => router.navigate({ to: path('two.test') }));
  expect(await screen.findByText('https://two.test')).toBeDefined();
  expect(screen.queryByText('https://one.test')).toBeNull();
});
