import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import type { ReactNode } from 'react';
import type { JsonObject } from '@mrl/ui';
import { readDraft, writeDraft } from './draft';
import { MachineStep, MethodStep, SettingsStep } from './steps';
import { RunCheck, StartRun, TrainingDraft, useTrainingDraft } from './TrainingDraft';

const get = vi.fn();
const post = vi.fn();
vi.mock('../../app/session', () => ({ mrl: () => ({ GET: get, POST: post }) }));
vi.mock('../../../../../packages/ui/src/forms/monaco-host', () => ({
  default: ({ value, onChange }: { value: string; onChange: (text: string) => void }) => (
    <textarea
      aria-label="YAML"
      value={value}
      onChange={(e) => {
        onChange(e.target.value);
      }}
    />
  ),
}));

const initial = {
  base_model_version_id: 'mv_one',
  dataset_version_ids: ['dsv_one'],
  algorithm_id: 'sft',
  config: { common: { engine: 'trl@1' } },
};
const schema = {
  presets: [
    { id: 'all', title: 'All weights', patch: { common: { update: { strategy: 'full' } } } },
  ],
  config_schema: {
    type: 'object',
    properties: {
      common: {
        type: 'object',
        properties: {
          update: {
            type: 'object',
            default: { strategy: 'lora' },
            properties: {
              strategy: {
                type: 'string',
                title: 'Strategy',
                enum: ['full', 'lora', 'qlora'],
                default: 'lora',
              },
            },
          },
        },
      },
    },
  },
};
beforeEach(() => {
  get.mockReset().mockImplementation((path: string) => {
    if (path.endsWith('/schema')) return schema;
    if (path.endsWith('/machines'))
      return {
        items: [
          { id: 'a', hostname: 'Apple' },
          { id: 'b', hostname: 'Nvidia' },
        ],
      };
    return { items: [] };
  });
  post.mockReset();
});

function show(children: ReactNode, draft: JsonObject = initial) {
  writeDraft(localStorage, 'test', draft);
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const wrap = (step: ReactNode) => (
    <QueryClientProvider client={client}>
      <TrainingDraft project="test">{step}</TrainingDraft>
    </QueryClientProvider>
  );
  const { rerender } = render(wrap(children));
  return (step: ReactNode) => {
    rerender(wrap(step));
  };
}
function Fields() {
  const props = { ...useTrainingDraft(), level: 'beginner' as const };
  return (
    <>
      <MachineStep {...props} />
      <MethodStep {...props} />
      <SettingsStep {...props} />
    </>
  );
}

const click = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
const change = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
const success = { ok: true, issues: [], resolved_config: { common: { seed: 1 } } };

it.each([true, false])(
  'requires the latest check to succeed across steps (guided=%s)',
  async (guided) => {
    let fail!: (error: Error) => void;
    const pending = new Promise<never>((_, reject) => {
      fail = reject;
    });
    post.mockResolvedValueOnce(success).mockReturnValueOnce(pending).mockResolvedValueOnce(success);
    const view = show(<RunCheck />);
    await waitFor(() => {
      expect(
        screen.getByRole<HTMLButtonElement>('button', { name: 'Check settings' }).disabled,
      ).toBe(false);
    });
    click('Check settings');
    await screen.findByText('These settings can start.');
    click('Check settings');
    await screen.findByText(/Checking training/);
    expect(screen.queryByText('These settings can start.')).toBeNull();
    const review = <StartRun guided={guided} />;
    view(review);
    const disabled = () =>
      screen.getByRole<HTMLButtonElement>('button', { name: 'Start training' }).disabled;
    expect(disabled()).toBe(true);
    await act(async () => {
      fail(new Error('Recheck failed'));
      await pending.catch(() => undefined);
    });
    expect(disabled()).toBe(true);
    view(<RunCheck />);
    await screen.findByText('Recheck failed');
    click('Check settings');
    view(review);
    await waitFor(() => {
      expect(disabled()).toBe(false);
    });
  },
);

it.each([
  ['apple', 'a', 'b'],
  ['nvidia', 'b', 'a'],
])(
  'drops the hidden %s constraint when moving machines or switching to CPU',
  async (vendor, from, to) => {
    const trainer = {
      role: 'trainer',
      replicas: 1,
      gpu: { vendor },
      gpu_count: 1,
      node_ids: [from],
    };
    const other = { role: 'rollout', gpu: { vendor } };
    show(<Fields />, { ...initial, resources: { roles: [other, trainer] } });
    await screen.findByRole('option', { name: /Nvidia/ });
    change('Machine', to);
    const saved = () => readDraft(localStorage, 'test');
    expect(saved()).toMatchObject({
      resources: { roles: [other, { node_ids: [to], gpu_count: 1 }] },
    });
    expect(saved()).not.toHaveProperty('resources.roles.1.gpu.vendor');
  },
);

it('uses the schema, preset and YAML strategy in the picker and submitted settings', async () => {
  post.mockImplementation((_path: string, { body }: { body: JsonObject }) => ({
    ...success,
    resolved_config: body.config,
  }));
  show(
    <>
      <Fields />
      <RunCheck />
      <StartRun />
    </>,
  );
  await screen.findByLabelText('Preset');
  const strategy = () => screen.getByLabelText<HTMLSelectElement>('How to update the model').value;
  expect(strategy()).toBe('lora');
  click('Check settings');
  await screen.findByText('These settings can start.');
  expect(post.mock.calls[0]?.[1]).toMatchObject({
    body: { config: { common: { update_strategy: 'lora', update: { strategy: 'lora' } } } },
  });
  change('Preset', 'all');
  expect(strategy()).toBe('full');
  expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Start training' }).disabled).toBe(
    true,
  );
  click('Edit YAML');
  const editor = await screen.findByLabelText<HTMLTextAreaElement>('YAML');
  expect(editor.value).toContain('strategy: full');
  change('YAML', 'common:\n  update:\n    strategy: qlora');
  expect(strategy()).toBe('qlora');
  click('Check settings');
  await screen.findByText('These settings can start.');
  click('Start training');
  await waitFor(() => {
    expect(post).toHaveBeenCalledTimes(3);
  });
  for (const call of post.mock.calls.slice(1))
    expect(call[1]).toMatchObject({
      body: { config: { common: { update_strategy: 'qlora', update: { strategy: 'qlora' } } } },
    });
});

it('preserves legacy update_strategy in both editors and validation', async () => {
  show(
    <>
      <Fields />
      <RunCheck />
    </>,
    { ...initial, config: { common: { engine: 'trl@1', update_strategy: 'full' } } },
  );
  await screen.findByLabelText('Preset');
  expect(screen.getByLabelText<HTMLSelectElement>('How to update the model').value).toBe('full');
  click('Edit YAML');
  expect((await screen.findByLabelText<HTMLTextAreaElement>('YAML')).value).toContain(
    'strategy: full',
  );
  post.mockResolvedValueOnce(success);
  click('Check settings');
  await screen.findByText('These settings can start.');
  expect(post.mock.calls[0]?.[1]).toMatchObject({
    body: { config: { common: { update_strategy: 'full', update: { strategy: 'full' } } } },
  });
});

it.each([
  [1, 0],
  [0, 1],
])('clears stale hardware when changing GPU count from %i to %i', (before, after) => {
  show(<Fields />, {
    ...initial,
    resources: {
      roles: [
        {
          role: 'trainer',
          gpu_count: before,
          gpu: { vendor: 'apple', platform: 'apple_silicon', min_vram_bytes: 100 },
        },
      ],
    },
  });
  change('Number of graphics processors', String(after));
  const saved = readDraft(localStorage, 'test');
  expect(saved).toHaveProperty('resources.roles.0.gpu_count', after);
  expect(saved).toHaveProperty('resources.roles.0.gpu', {});
});

it('does not revive a pending check after editing and reverting settings', async () => {
  let finish!: (answer: typeof success) => void;
  const pending = new Promise<typeof success>((resolve) => {
    finish = resolve;
  });
  post.mockReturnValueOnce(pending);
  show(
    <>
      <Fields />
      <RunCheck />
      <StartRun />
    </>,
    { ...initial, config: { common: { engine: 'trl@1', update: { strategy: 'lora' } } } },
  );
  click('Check settings');
  await screen.findByText(/Checking training/);
  change('How to update the model', 'full');
  change('How to update the model', 'lora');
  await act(async () => {
    finish(success);
    await pending;
  });
  expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Start training' }).disabled).toBe(
    true,
  );
  expect(screen.queryByText('These settings can start.')).toBeNull();
});

it('keeps an implicit strategy blocked when its schema fails to load', async () => {
  get.mockRejectedValueOnce(new Error('Schema unavailable')).mockResolvedValueOnce(schema);
  show(<RunCheck />);
  await screen.findByText('Schema unavailable');
  const check = () => screen.getByRole<HTMLButtonElement>('button', { name: 'Check settings' });
  expect(check().disabled).toBe(true);
  click('Retry loading settings');
  await waitFor(() => {
    expect(check().disabled).toBe(false);
  });
});
