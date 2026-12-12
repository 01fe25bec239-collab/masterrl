import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { afterEach, expect, it } from 'vitest';
import { setPrefs } from '../../app/prefs';
import { resetSession, setDesktopBridge } from '../../app/session';
import { fakeCore } from '../../app/session/fake-core';
import { axeViolations, renderDesktop } from '../../app/session/test-render';
import { API_URL } from '../../lib/api';
import { server } from '../../mocks/test-setup';

const id = 'alr_01AAAAAAAAAAAAAAAAAAAAAAAA';
const run = 'run_01AAAAAAAAAAAAAAAAAAAAAAAA';
const child = 'run_01BBBBBBBBBBBBBBBBBBBBBBBB';
const url = (path: string) => `${API_URL}/api/v1${path}`;
const stall = {
  code: 'MRL-NODE-370',
  title: 'The training worker stopped answering.',
  details: {
    action: 'worker_stalled',
    message: 'The training worker stopped sending updates, so the agent stopped it.',
  },
};
const recovery = {
  code: 'MRL-NODE-371',
  title: 'Recovery held',
  details: {
    action: 'review_resume',
    message: 'Training has already tried to recover twice.',
    resume_checkpoint_id: 'ckpt_01AAAAAAAAAAAAAAAAAAAAAAAA',
  },
};

afterEach(() => {
  setDesktopBridge(undefined);
  resetSession();
  setPrefs({ mode: 'beginner' });
});

it('explains guard alerts from guidance and marks them as seen by keyboard', async () => {
  const user = userEvent.setup();
  let seen = false;
  server.use(
    http.get(url('/alerts'), () =>
      HttpResponse.json({
        items: [
          {
            id,
            scope_kind: 'run',
            scope_id: run,
            code: 'MRL-ENV-371',
            details: { action: 'checkpoint' },
            title: 'Raw agent message',
            state: seen ? 'ACKED' : 'OPEN',
            last_fired_at: '2026-12-04T08:30:00Z',
            fire_count: 1,
          },
        ],
      }),
    ),
    http.post(url(`/alerts/${id}:ack`), () => {
      seen = true;
      return HttpResponse.json({ id, state: 'ACKED' });
    }),
  );
  const { container } = await renderDesktop('/alerts', { core: fakeCore({ step: 'done' }) });
  expect(await screen.findByText('Training is using most of the computer’s memory.')).toBeTruthy();
  expect(
    screen.getByText('Close other memory-heavy apps or resume with smaller batches.'),
  ).toBeTruthy();
  expect(screen.getByRole('link', { name: 'Open run' }).getAttribute('href')).toMatch(/tab=safety/);
  const button = screen.getByRole('button', { name: 'Mark as seen' });
  button.focus();
  await user.keyboard('{Enter}');
  expect(await screen.findByText('Seen')).toBeTruthy();
  expect(await axeViolations(container)).toEqual([]);
});

it.each([
  { alert: stall, action: 'Training stopped.' },
  { alert: recovery, action: 'Review the run before restarting it.' },
])('shows $alert.code and its recorded action in the alert centre', async ({ alert, action }) => {
  server.use(
    http.get(url('/alerts'), () =>
      HttpResponse.json({
        items: [
          {
            ...alert,
            id,
            scope_kind: 'run',
            scope_id: run,
            state: 'OPEN',
            last_fired_at: '2026-12-04T08:33:00Z',
            fire_count: 1,
          },
        ],
      }),
    ),
  );
  await renderDesktop('/alerts', { core: fakeCore({ step: 'done' }) });
  expect(await screen.findByText(alert.details.message)).toBeTruthy();
  expect(screen.getByText(action)).toBeTruthy();
});

it('shows the safety timeline and makes missing readings explicit', async () => {
  setPrefs({ mode: 'advanced' });
  server.use(
    http.get(url(`/runs/${run}`), () =>
      HttpResponse.json({ id: run, name: 'Training run', state: 'RUNNING' }),
    ),
    http.get(url('/alerts'), ({ request }) => {
      expect(new URL(request.url).searchParams.get('run')).toBe(run);
      return HttpResponse.json({ items: [] });
    }),
    http.get(url(`/runs/${run}/safety-events`), () =>
      HttpResponse.json({
        items: [
          {
            id: '5',
            code: 'MRL-MODEL-370',
            title: 'Recovery started',
            at: '2026-12-04T08:34:00Z',
            details: { action: 'rollback', child_run_id: child },
          },
          { ...stall, id: '4', at: '2026-12-04T08:33:00Z' },
          { ...recovery, id: '3', at: '2026-12-04T08:32:00Z' },
          {
            id: '2',
            code: 'MRL-ENV-373',
            title: 'Heat warning',
            at: '2026-12-04T08:31:00Z',
            details: { action: 'thermal_warning', eta_seconds: 121 },
          },
          {
            id: '1',
            code: 'MRL-NODE-371',
            title: 'Recovery held',
            at: '2026-12-04T08:30:00Z',
            details: { action: 'review_resume' },
          },
        ],
      }),
    ),
    http.get(url(`/runs/${run}/safety`), () =>
      HttpResponse.json([
        {
          id: 'D-RH-01',
          title: 'Rewards are rising without better independent test results.',
          status: 'unavailable',
        },
      ]),
    ),
  );
  const { container } = await renderDesktop(`/runs/${run}?tab=safety`, {
    core: fakeCore({ step: 'done' }),
  });
  expect(await screen.findByText('Waiting for readings')).toBeTruthy();
  expect(await screen.findByText(recovery.details.message)).toBeTruthy();
  expect(screen.getAllByText('Review the run before restarting it.')).toHaveLength(2);
  expect(screen.getByText(stall.details.message)).toBeTruthy();
  expect(screen.getByText('Training stopped.')).toBeTruthy();
  expect(
    screen
      .getAllByRole('listitem')
      .map((item) => item.querySelector('h3')?.textContent)
      .filter(Boolean),
  ).toEqual(['Recovery started', stall.title, 'Recovery held', 'Heat warning', 'Recovery held']);
  expect(screen.getByRole('link', { name: 'Open recovery run' }).getAttribute('href')).toBe(
    '/runs/' + child,
  );
  expect(screen.getByText(/Estimated time remaining at this reading: 3 min/)).toBeTruthy();
  expect(screen.getByRole('heading', { name: 'Safety timeline' })).toBeTruthy();
  expect(await axeViolations(container)).toEqual([]);
});

it.each(['rollback', 'review_resume', 'hold', 'checkpoint_suspect'])(
  'offers only the recorded safety decision for %s',
  async (action) => {
    server.use(
      http.get(url('/alerts'), () =>
        HttpResponse.json({
          items: [
            {
              code: 'MRL-MODEL-370',
              title: 'Training loss is unstable.',
              id,
              scope_kind: 'run',
              scope_id: run,
              state: 'OPEN',
              last_fired_at: '2026-12-04T08:33:00Z',
              fire_count: 1,
              details: { ...recovery.details, action, child_run_id: child },
            },
          ],
        }),
      ),
    );
    await renderDesktop('/alerts', { core: fakeCore({ step: 'done' }) });
    await screen.findByText(recovery.details.message);
    if (action === 'rollback') {
      expect(screen.queryByText(/resume from an earlier committed checkpoint/i)).toBeNull();
    }
    const link = screen.queryByRole('link', { name: 'Open recovery run' });
    expect(link?.getAttribute('href')).toBe(action === 'rollback' ? '/runs/' + child : undefined);
    expect(!!screen.queryByRole('button', { name: 'Resume from saved checkpoint' })).toBe(
      action === 'review_resume',
    );
  },
);
