import { QueryClientProvider } from '@tanstack/react-query';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { afterEach, expect, it } from 'vitest';
import { setPrefs } from '../../app/prefs';
import { axeViolations } from '../../app/session/test-render';
import { API_URL, createQueryClient } from '../../lib/api';
import { server } from '../../mocks/test-setup';
import GuardianPanel from './GuardianPanel';

const machineId = 'node_01AAAAAAAAAAAAAAAAAAAAAAAA';
const url = `${API_URL}/api/v1/machines/${machineId}/guardian`;

afterEach(() => {
  setPrefs({ mode: 'beginner' });
});

it('edits recovery and battery limits with accessible labels', async () => {
  const user = userEvent.setup();
  setPrefs({ mode: 'advanced' });
  let saved: unknown;
  server.use(
    http.get(url, () =>
      HttpResponse.json({ memory_headroom: 0.08, auto_resume: true, battery_pause_percent: 15 }),
    ),
    http.put(url, async ({ request }) => {
      const body = (await request.json()) as {
        memory_headroom: number;
        auto_resume: boolean;
        battery_pause_percent: number;
      };
      saved = body;
      return HttpResponse.json(body);
    }),
  );
  const { container } = render(
    <QueryClientProvider client={createQueryClient()}>
      <GuardianPanel machineId={machineId} />
    </QueryClientProvider>,
  );
  await user.click(await screen.findByRole('checkbox', { name: /Resume automatically/ }));
  const battery = screen.getByRole('spinbutton', { name: 'Pause on battery at (%)' });
  await user.clear(battery);
  await user.type(battery, '20');
  await user.click(screen.getByRole('button', { name: 'Save settings' }));
  expect(await screen.findByText('Settings saved.')).toBeTruthy();
  expect(saved).toEqual({ memory_headroom: 0.08, auto_resume: false, battery_pause_percent: 20 });
  expect(await axeViolations(container)).toEqual([]);
});
