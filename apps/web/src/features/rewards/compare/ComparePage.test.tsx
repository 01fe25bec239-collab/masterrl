import { QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { expect, it } from 'vitest';
import { setPrefs } from '../../../app/prefs';
import { axeViolations } from '../../../app/session/test-render';
import { createQueryClient } from '../../../lib/api';
import { server } from '../../../mocks/test-setup';
import { Compare, Rounds, readPairs } from './ComparePage';

it('keeps ties and rejects missing rows or invalid values', () => {
  const form = new FormData();
  for (const name of ['human', 'judge', 'verifier', 'rm']) form.set(name, '1\n0');
  expect(readPairs(form)[1]).toEqual({ id: '2', human: 0, judge: 0, rm: 0, verifier: 0 });
  form.set('rm', '0');
  expect(() => readPairs(form)).toThrow(/same/);
  form.set('rm', 'NaN\n0');
  expect(() => readPairs(form)).toThrow(/number/);
});

it('shows confidence intervals and accessible scatter plots alongside round history', async () => {
  server.use(
    http.post('*/projects/prj_lab/reward-agreement', () =>
      HttpResponse.json([
        {
          left: 'human',
          right: 'rm',
          agreement: 1,
          n: 2,
          lo: 1,
          hi: 1,
          spearman: null,
          scatter: [
            [1, 2],
            [0, 0],
          ],
        },
      ]),
    ),
    http.get('*/projects/prj_lab/feedback/rounds', () =>
      HttpResponse.json([{ run_id: 'run_a', checkpoint_id: 'ckpt_a', pairs: 2, task_id: 'fbt_a' }]),
    ),
  );
  setPrefs({ mode: 'advanced' });
  const { container, unmount } = render(
    <QueryClientProvider client={createQueryClient()}>
      <main>
        <h1>Reward agreement</h1>
        <Compare prj="prj_lab" />
        <Rounds prj="prj_lab" />
      </main>
    </QueryClientProvider>,
  );
  try {
    await screen.findByText(/Review 2 pairs/);
    for (const item of screen.getAllByRole('textbox').slice(0, 4))
      fireEvent.change(item, { target: { value: '1\n0' } });
    fireEvent.click(screen.getByRole('button', { name: 'Compare scores' }));
    await screen.findByText('100.0%');
    expect(screen.getByText('At least 3 pairs needed')).toBeTruthy();
    expect(screen.getByRole('img', { name: /human and reward model/ })).toBeTruthy();
    expect(await axeViolations(container)).toEqual([]);
  } finally {
    unmount();
    setPrefs({ mode: 'beginner' });
  }
});
