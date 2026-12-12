import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, render, screen, within } from '@testing-library/react';
import type { StreamEvent } from '@mrl/ui';
import { describe, expect, it, vi } from 'vitest';
import { Logs, Metrics } from './RunTabs';

const get = vi.fn();
let receive: (event: StreamEvent) => void = () => undefined;
vi.mock('../../app/session', () => ({ mrl: () => ({ GET: get }) }));
vi.mock('@mrl/ui', async (original) => ({
  ...(await original<typeof import('@mrl/ui')>()),
  useEventStream: (_topic: string, handler: typeof receive) => {
    receive = handler;
    return { status: 'live' };
  },
}));

function rows(start: number, end: number) {
  return Array.from({ length: end - start + 1 }, (_, index) => ({
    id: index + start,
    stream: 'stdout',
    text: 'entry ' + String(index + start) + '\n',
    received_at: new Date(10_000).toISOString(),
  }));
}

describe('run logs', () => {
  it('fills every page after a resync without losing chunks when more than 100 arrive', async () => {
    let caughtUp = false;
    get.mockImplementation((_path: string, options: { query: { cursor?: string } }) => {
      switch (options.query.cursor) {
        case 'more':
          return { items: rows(3, 202), next_cursor: 'tail' };
        case 'tail':
          return { items: rows(203, 223), next_cursor: null };
        default:
          return { items: rows(1, 2), next_cursor: caughtUp ? 'more' : null };
      }
    });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <Logs runId="run_a" />
      </QueryClientProvider>,
    );
    const log = await screen.findByRole('region', { name: 'Run log' });
    expect(within(log).getByText('[stdout] entry 2', { exact: true })).toBeTruthy();
    caughtUp = true;
    act(() => {
      receive({ type: 'resync', id: undefined, data: '', json: {} });
    });
    await within(log).findByText('[stdout] entry 223', { exact: true });
    expect(log.querySelectorAll('span')).toHaveLength(223);
    expect(within(log).getByText('[stdout] entry 3', { exact: true })).toBeTruthy();
  });
});

describe('run metrics', () => {
  it('gets the actual latest point when the chart uses bucket averages', async () => {
    get.mockImplementation((path: string, options: { query?: { from_step?: string } }) => {
      if (path.endsWith('/metrics')) {
        return { series: [{ series_id: 1, name: 'train/loss', split: 'train' }] };
      }
      const point =
        options.query?.from_step === '1000'
          ? { x: 1001, value: 8, n: 1 }
          : { x: 1000, value: 5, n: 2 };
      return { series: [{ points: [point] }] };
    });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <Metrics runId="run_b" />
      </QueryClientProvider>,
    );
    expect(await screen.findByText('Latest value: 8.000 at step 1001')).toBeTruthy();
  });
});
