import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import { readDraft, writeDraft } from '../training/draft';
import GuidedPage from './GuidedPage';

const get = vi.fn();
const post = vi.fn();
vi.mock('../../app/session', () => ({ mrl: () => ({ GET: get, POST: post }) }));
vi.mock('../../app/scopes', () => ({
  useCurrentScope: () => ({ current: { project: { id: 'test' } } }),
}));
vi.mock('../models/UploadPanel', () => ({
  uploadFile: () => Promise.resolve('up_template'),
  UploadPanel: ({ onFiles }: { onFiles: (files: Record<string, string> | null) => void }) => (
    <>
      <button
        onClick={() => {
          onFiles({ 'file.jsonl': 'up_original' });
        }}
      >
        Upload
      </button>
      <button
        onClick={() => {
          onFiles(null);
        }}
      >
        Replace
      </button>
    </>
  ),
}));

function open(source: string, pickedModel = true) {
  writeDraft(localStorage, 'test', {
    guided: { source, goal: 'learn-basics' },
    dataset_version_ids: source === 'existing' ? ['dsv_one'] : [],
    ...(pickedModel ? { model: 'mdl_one', base_model_version_id: 'mv_adapter' } : {}),
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <GuidedPage />
    </QueryClientProvider>,
  );
  fireEvent.click(screen.getByRole('button', { name: /Just learn how fine-tuning works/ }));
  if (source === 'upload') fireEvent.click(screen.getByText('Upload'));
}
const findPlan = () =>
  screen.getByRole<HTMLButtonElement>('button', { name: 'Find a training plan' });
const prepare = () => fireEvent.click(screen.getByText('Prepare examples'));
const edit = (source: string) => {
  if (source === 'upload') fireEvent.click(screen.getByText('Replace'));
  else fireEvent.change(screen.getByRole('textbox'), { target: { value: 'new examples' } });
};
beforeEach(() => {
  get.mockReset().mockResolvedValue({ state: 'READY' });
  post.mockReset().mockResolvedValueOnce({ id: 'ds_one' }).mockResolvedValueOnce({ id: 'dsv_one' });
});

it.each(['template', 'upload'])(
  'invalidates accepted %s data when the input changes',
  async (source) => {
    open(source);
    prepare();
    fireEvent.click(await screen.findByText('Use these examples'));
    expect(findPlan().disabled).toBe(false);
    edit(source);
    expect(findPlan().disabled).toBe(true);
    expect(readDraft(localStorage, 'test')).toMatchObject({ dataset: '', dataset_version_ids: [] });
    expect(screen.queryByText('Your examples are ready.')).toBeNull();
    expect(screen.queryByText('Use these examples')).toBeNull();
  },
);

it.each(['template', 'upload'])(
  'discards a late %s preparation after the input changes',
  async (source) => {
    let finish!: (version: { id: string }) => void;
    const pending = new Promise((resolve) => {
      finish = resolve;
    });
    post.mockReset().mockResolvedValueOnce({ id: 'ds_one' }).mockReturnValueOnce(pending);
    open(source);
    prepare();
    await waitFor(() => {
      expect(post).toHaveBeenCalledTimes(2);
    });
    edit(source);
    await act(async () => {
      finish({ id: 'dsv_old' });
      await pending;
    });
    await waitFor(() => {
      expect(screen.queryByText('Checking your examples…')).toBeNull();
    });
    expect(get).not.toHaveBeenCalledWith('/api/v1/dataset-versions/{dsv}', expect.anything());
    expect(screen.queryByText('Use these examples')).toBeNull();
    expect(findPlan().disabled).toBe(true);
  },
);

it('recovers from an Advanced adapter after a failed plan and offers only ready full weights', async () => {
  get.mockImplementation((path: string) =>
    path.endsWith('/versions')
      ? {
          items: [
            { id: 'mv_adapter', state: 'READY', kind: 'adapter', seq: 1 },
            { id: 'mv_full', state: 'READY', kind: 'full_weights', seq: 2 },
            { id: 'mv_inference', state: 'READY', kind: 'inference_only', seq: 3 },
            { id: 'mv_invalid', state: 'INVALID', kind: 'full_weights', seq: 4 },
          ],
        }
      : { items: [] },
  );
  post
    .mockReset()
    .mockRejectedValueOnce(new Error('No ready model'))
    .mockResolvedValue({ plans: [] });
  open('existing');
  fireEvent.click(findPlan());
  await screen.findByText('No ready model');
  fireEvent.click(screen.getByText('Choose a starting model'));
  await screen.findByText('Version 2');
  const picker = screen.getByLabelText<HTMLSelectElement>('Model version');
  expect(Array.from(picker.options, (option) => option.value)).toEqual(['', 'mv_full']);
  fireEvent.change(picker, { target: { value: 'mv_full' } });
  await waitFor(() => {
    expect(post.mock.calls.at(-1)?.[1]).toMatchObject({
      body: { base_model_version_id: 'mv_full' },
    });
  });
});

it('waits for a version before finding plans for a newly selected model', async () => {
  get.mockImplementation((path: string, options: { path?: { mdl?: string } }) => {
    if (path.endsWith('/models'))
      return {
        items: [
          { id: 'mdl_one', name: 'First model' },
          { id: 'mdl_two', name: 'Second model' },
        ],
      };
    if (path.endsWith('/versions') && options.path?.mdl === 'mdl_two')
      return { items: [{ id: 'mv_two', state: 'READY', kind: 'full_weights', seq: 2 }] };
    return { items: [] };
  });
  post.mockReset().mockResolvedValue({
    plans: [{ title: 'Recommended plan', machine: 'Mac', verdict: 'fits' }],
  });
  open('existing');
  fireEvent.click(findPlan());
  await screen.findByText('Recommended plan');
  fireEvent.click(screen.getByText('Choose a starting model'));
  await screen.findByRole('option', { name: 'Second model' });
  fireEvent.change(screen.getByLabelText('Model'), { target: { value: 'mdl_two' } });
  await screen.findByRole('option', { name: 'Version 2' });
  expect(screen.queryByText('Recommended plan')).toBeNull();
  expect(post).toHaveBeenCalledTimes(1);
  fireEvent.change(screen.getByLabelText('Model version'), { target: { value: 'mv_two' } });
  await screen.findByText('Recommended plan');
  expect(post).toHaveBeenCalledTimes(2);
  expect(post.mock.calls.at(-1)?.[1]).toMatchObject({ body: { base_model_version_id: 'mv_two' } });
});

it('hides automatic fallback retries while waiting for a version', async () => {
  get.mockImplementation((path: string) =>
    path.endsWith('/models') ? { items: [{ id: 'mdl_one', name: 'First model' }] } : { items: [] },
  );
  post.mockReset().mockRejectedValue(new Error('Recommendation failed'));
  open('existing', false);
  fireEvent.click(findPlan());
  await screen.findByText('Recommendation failed');
  expect(screen.getByRole('button', { name: 'Check again' })).toBeTruthy();
  fireEvent.click(screen.getByText('Choose a starting model'));
  await screen.findByRole('option', { name: 'First model' });
  fireEvent.change(screen.getByLabelText('Model'), { target: { value: 'mdl_one' } });
  expect(screen.queryByRole('button', { name: 'Check again' })).toBeNull();
  expect(screen.queryByText('Recommendation failed')).toBeNull();
  expect(post).toHaveBeenCalledTimes(1);
});
