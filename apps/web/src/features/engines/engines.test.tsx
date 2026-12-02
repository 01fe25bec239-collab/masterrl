import { screen, within } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { afterEach, describe, expect, it } from 'vitest';
import { setPrefs } from '../../app/prefs';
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

describe('engines', () => {
  it('shows what can train on these machines and each engine’s checks', async () => {
    setPrefs({ mode: 'advanced' });
    server.use(
      http.get(url('/capabilities'), () =>
        HttpResponse.json({
          hardware: ['apple'],
          items: [
            {
              engine: 'mlx',
              version: '0.1.0',
              algorithm: 'sft',
              display_name: 'Fine-tuning (MLX)',
              maturity: 'beta',
              runnable: true,
              enabled_hardware: ['apple', 'nvidia'],
              precision: ['bf16'],
              update_strategies: ['lora'],
              problems: [],
            },
            {
              engine: 'trl',
              version: '0.2.0',
              algorithm: 'grpo',
              display_name: 'GRPO (TRL)',
              maturity: 'stable',
              runnable: false,
              enabled_hardware: [],
              precision: [],
              update_strategies: [],
              problems: [
                {
                  code: 'MRL-CAP-001',
                  message: 'Needs an NVIDIA GPU.',
                  hint: 'Add a machine with one.',
                  path: null,
                },
              ],
            },
          ],
        }),
      ),
      http.get(url('/engines'), () =>
        HttpResponse.json({
          items: [
            {
              name: 'trl',
              kind: 'engine',
              display_name: 'TRL',
              description: 'Hugging Face TRL.',
              versions: [
                {
                  version: '0.2.0',
                  status: 'ENABLED',
                  algorithms: ['sft', 'grpo'],
                  hardware: { cpu: 'ENABLED', nvidia: 'FAILED' },
                },
              ],
            },
          ],
        }),
      ),
    );
    const { container } = await renderDesktop('/engines', { core: fakeCore({ step: 'done' }) });
    const methods = await screen.findByRole('list', { name: 'Training methods' });
    expect(
      within(methods).getByText(/Probed on connected hardware: Apple silicon\. Compatibility/),
    ).toBeDefined();
    expect(
      within(methods).getByText(/Needs an NVIDIA GPU\. Add a machine with one\./),
    ).toBeDefined();
    expect(screen.getByText('Your machines: Apple silicon.')).toBeDefined();
    const engines = screen.getByRole('list', { name: 'Engines' });
    expect(
      within(engines).getByText(/0\.2\.0: Ready · CPU passed, NVIDIA GPU failed · sft, grpo/),
    ).toBeDefined();
    expect(await axeViolations(container)).toEqual([]);
  });
});
