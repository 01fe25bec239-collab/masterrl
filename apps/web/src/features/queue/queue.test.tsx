import { screen, within } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { afterEach, describe, expect, it } from 'vitest';
import { resetSession, setDesktopBridge } from '../../app/session';
import { fakeCore } from '../../app/session/fake-core';
import { axeViolations, renderDesktop } from '../../app/session/test-render';
import { API_URL } from '../../lib/api';
import { server } from '../../mocks/test-setup';

const url = (path: string) => `${API_URL}/api/v1${path}`;

afterEach(() => {
  setDesktopBridge(undefined);
  resetSession();
});

describe('queue', () => {
  it('lists waiting work in order with plain reasons and what to do', async () => {
    let asked: URL | undefined;
    server.use(
      http.get(url('/pools'), () => HttpResponse.json({ items: [{ id: 'pool_1', name: 'Home' }] })),
      http.get(url('/queue'), ({ request }) => {
        asked = new URL(request.url);
        return HttpResponse.json({
          pool_id: 'pool_1',
          total: 3,
          jobs: [
            {
              job_id: 'job_1',
              position: 1,
              priority: 0,
              project_id: 'prj_support_bot',
              queued_at: new Date(Date.now() - 120_000).toISOString(),
              reason: 'Waiting for a GPU with 8 GB free.',
              reason_code: null,
              run_id: 'run_first',
            },
            {
              job_id: 'job_2',
              position: 2,
              priority: 5,
              project_id: 'prj_support_bot',
              queued_at: new Date(Date.now() - 60_000).toISOString(),
              reason: 'Your team used its GPU hours for today.',
              reason_code: 'MRL-QUOTA-210',
              run_id: null,
            },
            {
              job_id: 'job_new',
              position: 3,
              priority: 0,
              project_id: 'prj_support_bot',
              queued_at: null,
              reason: null,
              reason_code: null,
              run_id: null,
            },
          ],
        });
      }),
    );
    const { container } = await renderDesktop('/queue', { core: fakeCore({ step: 'done' }) });
    const list = await screen.findByRole('list', { name: 'Waiting work' });
    const items = within(list).getAllByRole('listitem');
    expect(items).toHaveLength(3);
    expect(screen.getByText('Waiting for the scheduler.')).toBeDefined();
    expect(within(items[0] as HTMLElement).getByText('#1')).toBeDefined();
    expect(within(items[0] as HTMLElement).getByText('run_first')).toBeDefined();
    expect(
      within(items[0] as HTMLElement).getByText('Waiting for a GPU with 8 GB free.'),
    ).toBeDefined();
    expect(within(items[1] as HTMLElement).getByText(/priority 5/)).toBeDefined();
    expect(within(items[1] as HTMLElement).getByText(/MRL-QUOTA-210/)).toBeDefined();
    expect(asked?.searchParams.get('pool')).toBe('pool_1');
    expect(await axeViolations(container)).toEqual([]);
  });
  it('shows the empty queue before the first pool exists', async () => {
    server.use(http.get(url('/pools'), () => HttpResponse.json({ items: [] })));
    await renderDesktop('/queue', { core: fakeCore({ step: 'done' }) });
    expect(await screen.findByText('Nothing waiting')).toBeDefined();
  });
});
