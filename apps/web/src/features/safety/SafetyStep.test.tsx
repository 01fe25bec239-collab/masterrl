import { QueryClientProvider } from '@tanstack/react-query';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { JsonObject } from '@mrl/ui';
import { http, HttpResponse } from 'msw';
import { useState } from 'react';
import { afterEach, expect, it, vi } from 'vitest';
import { resetSession, setDesktopBridge } from '../../app/session';
import { fakeCore } from '../../app/session/fake-core';
import { axeViolations, renderDesktop } from '../../app/session/test-render';
import { API_URL, createQueryClient } from '../../lib/api';
import { server } from '../../mocks/test-setup';
import SafetyStep from './SafetyStep';

afterEach(() => {
  setDesktopBridge(undefined);
  resetSession();
});

it.each(['beginner', 'advanced'] as const)(
  'edits run safety with accessible controls in %s mode',
  async (level) => {
    const shell = await renderDesktop('/', { core: fakeCore({ step: 'done' }) });
    shell.unmount();
    server.use(
      http.get(`${API_URL}/api/v1/safety/monitor-schema`, () =>
        HttpResponse.json({
          actions: ['default', 'alert', 'pause'],
          detectors: [
            {
              id: 'D-RH-02',
              title: 'Answer length',
              condition: 'Mean answer length rises by more than 50%.',
              inputs: [],
            },
          ],
        }),
      ),
    );
    const saved = vi.fn();
    function Step() {
      const [draft, setDraft] = useState<JsonObject>({ config: { keep: true } });
      return (
        <SafetyStep
          draft={draft}
          level={level}
          onChange={(next) => {
            setDraft(next);
            saved(next);
          }}
        />
      );
    }
    const user = userEvent.setup();
    const { container } = render(
      <QueryClientProvider client={createQueryClient()}>
        <Step />
      </QueryClientProvider>,
    );
    const battery = await screen.findByRole('spinbutton', { name: 'Pause on battery at (%)' });
    const recovery = screen.getByRole<HTMLInputElement>('checkbox', {
      name: /half the learning rate/,
    });
    expect(recovery.checked).toBe(false);
    await user.click(recovery);
    expect(saved).toHaveBeenLastCalledWith({
      config: {
        keep: true,
        safety: { rollback: { policy: 'auto_resume', mitigation: 'halve_learning_rate' } },
      },
    });
    await user.click(recovery);
    await user.type(battery, '25');
    await user.selectOptions(
      screen.getByRole('combobox', { name: 'When a training check finds a problem' }),
      'pause',
    );
    expect(saved).toHaveBeenLastCalledWith({
      config: {
        keep: true,
        safety: { rollback: { policy: 'hold' }, action: 'pause', battery_pause_percent: 25 },
      },
    });
    if (level === 'advanced') {
      await user.click(screen.getByText('Training checks'));
      await user.selectOptions(screen.getByRole('combobox', { name: /Answer length/ }), 'alert');
      expect(saved).toHaveBeenLastCalledWith({
        config: {
          keep: true,
          safety: {
            rollback: { policy: 'hold' },
            action: 'pause',
            battery_pause_percent: 25,
            detectors: { 'D-RH-02': 'alert' },
          },
        },
      });
    }
    expect(await axeViolations(container)).toEqual([]);
  },
);
