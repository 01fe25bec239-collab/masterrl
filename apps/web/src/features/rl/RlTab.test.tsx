import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import type { LiveMetricsStore } from '@mrl/ui';
import RlTab from './RlTab';

const get = vi.fn();
vi.mock('../../app/session', () => ({ mrl: () => ({ GET: get }) }));
vi.mock('../runs/live', () => ({ runKey: () => ['run'], useRunFeed: () => 'Live' }));
vi.mock('@mrl/ui', async (original) => ({
  ...(await original<typeof import('@mrl/ui')>()),
  TimeSeriesChart: ({
    store,
    title,
    xLabel,
  }: {
    store: LiveMetricsStore;
    title: string;
    xLabel: string;
  }) => (
    <div data-testid="chart" data-axis={xLabel}>
      {title} · capacity {store.capacity}
    </div>
  ),
}));

function openTab(count = 1, points = [{ x: 1000, value: 0.5, n: 1 }]) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const requests: string[][] = [];
  const series = Array.from({ length: count }, (_, i) => ({
    name: 'rl/reward/component/c' + String(i) + '/mean',
    series_id: i + 1,
    split: 'train',
  }));
  const row = {
    attempt_id: 'a',
    batch_id: 1,
    step: 1,
    policy_version: 1,
    sample_id: '1',
    reward_total: 1,
    reward_components: {},
    group_id: 'g1',
    prompt: 'First question',
    completion: 'One',
  };
  get.mockImplementation(
    (path: string, { query }: { query: { series: string; cursor?: string } }) => {
      if (path.endsWith('/metrics')) return { series };
      if (path.endsWith('/query')) {
        const ids = query.series.split(',');
        requests.push(ids);
        // Stop an unbounded implementation before it can allocate thousands of charts.
        if (requests.length > 2) throw new Error('Too many requests');
        return {
          run_id: 'r',
          series: ids.map((id) => ({
            ...series[Number(id) - 1],
            points,
          })),
        };
      }
      if (path.endsWith('/samples'))
        return query.cursor
          ? {
              items: [
                row,
                { ...row, group_id: 'g2', prompt: 'Second question', completion: 'Two' },
              ],
            }
          : { items: [row], next_cursor: 'next' };
      return { items: [] };
    },
  );
  render(
    <QueryClientProvider client={client}>
      <RlTab runId="r" />
    </QueryClientProvider>,
  );
  return { client, requests };
}

describe('RL snapshots', () => {
  it('only fetches the visible page of a large metric catalog', async () => {
    const { requests } = openTab(10000);
    await waitFor(() => {
      expect(requests).toHaveLength(1);
    });
    expect(requests[0]).toHaveLength(20);
    expect(await screen.findAllByTestId('chart')).toHaveLength(20);
    fireEvent.click(screen.getByRole('button', { name: 'Next measurements' }));
    await screen.findByText(/Component · c20 ·/);
    expect(requests[1]?.[0]).toBe('21');
    expect(screen.getAllByTestId('chart')).toHaveLength(20);
    expect(screen.getByRole('button', { name: 'Previous measurements' })).toBeDefined();
  });
  it('sizes the chart buffer to the returned snapshot', async () => {
    openTab();
    expect((await screen.findByTestId('chart')).textContent).toBe('Component · c0 · capacity 1');
  });
  it('labels sparse single points by bucket start even when the exact step is unknown', async () => {
    // Steps 0 and 1001 fall into width-two buckets starting at 0 and 1000.
    openTab(1, [
      { x: 0, value: 0, n: 1 },
      { x: 1000, value: 0.5, n: 1 },
    ]);
    expect((await screen.findByTestId('chart')).dataset.axis).toBe('Step at bucket start');
    expect(screen.getByText('train · Bucket starting at step 1000 · 0.5000')).toBeDefined();
  });
  it('labels a two-point average with its start and count', async () => {
    openTab(1, [{ x: 1000, value: 0.5, n: 2 }]);
    await screen.findByTestId('chart');
    expect(
      screen.getByText(/Average of 2 points · Bucket starting at step 1000 · 0.5000/),
    ).toBeDefined();
    expect(screen.queryByText('train · Step 1000 · 0.5000')).toBeNull();
  });
  it('keeps reused sample IDs in different groups and removes replays across pages and refreshes', async () => {
    const { client } = openTab();
    await screen.findByText('One');
    await client.invalidateQueries({ queryKey: ['run', 'metrics', 'rl', 'samples'] });
    expect(screen.getAllByText('One')).toHaveLength(1);
    expect(screen.getAllByText('Two')).toHaveLength(1);
  });
});
