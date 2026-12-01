import { createMemoryHistory } from '@tanstack/react-router';
import { act, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { afterEach, describe, expect, it } from 'vitest';
import { App } from '../../App';
import { navRegistry } from '../../app/nav.registry';
import { setPrefs } from '../../app/prefs';
import { createAppRouter } from '../../app/router';
import { runTabs } from '../runs/run-tabs.registry';
import { resetSession, setDesktopBridge, startSession } from '../../app/session';
import { fakeCore } from '../../app/session/fake-core';
import { axeViolations, renderDesktop } from '../../app/session/test-render';
import { API_URL, createQueryClient } from '../../lib/api';
import { server } from '../../mocks/test-setup';
import { fakeEvals, MV, PRJ, TRAIN } from './fake-evals';

afterEach(() => {
  setDesktopBridge(undefined);
  resetSession();
});

async function open(path: string, fake = fakeEvals()) {
  server.use(...fake.handlers);
  const view = await renderDesktop(path, { core: fakeCore({ step: 'done' }), desktop: false });
  return { ...view, fake };
}

describe('Evaluation Lab', () => {
  it('lists evaluations with their main result and interval, and is axe clean', async () => {
    const { container } = await open('/evals');
    const table = await screen.findByRole('table', { name: 'Evaluations, newest first' });
    expect(within(table).getAllByText('domain-qa v1')).toHaveLength(2);
    expect(within(table).getByText('0.620 (95% interval 0.550 to 0.690)')).toBeDefined();
    expect(within(table).getByText('(1 warnings)')).toBeDefined();
    expect(await axeViolations(container)).toEqual([]);
  });

  it('makes a suite and starts an evaluation with a retry-safe key', async () => {
    const user = userEvent.setup();
    const { fake, container } = await open('/evals');
    await user.click(await screen.findByRole('tab', { name: 'Suites' }));
    const form = await screen.findByRole('form', { name: 'New suite' });
    await user.type(within(form).getByLabelText('Name'), 'support-qa');
    await user.type(
      within(form).getByLabelText('Test data (a dataset version or a benchmark version)'),
      'bmv_arith1',
    );
    expect(await within(form).findByText('Uses the saved metrics: exact_match.')).toBeDefined();
    await user.click(within(form).getByRole('button', { name: 'Save suite' }));
    expect(await within(form).findByText('Suite saved.')).toBeDefined();
    expect(fake.state.calls.find((c) => c.call === 'POST /eval-suites')?.body).toEqual({
      name: 'support-qa',
      spec: {
        tasks: [
          {
            id: 'main',
            provider: 'custom',
            benchmark_version_id: 'bmv_arith1',
            metrics: [{ name: 'exact_match' }],
          },
        ],
      },
    });
    const start = await screen.findByRole('form', { name: 'Evaluate with domain-qa' });
    await user.type(within(start).getByLabelText('Model version or checkpoint'), MV);
    await user.click(within(start).getByRole('button', { name: 'Evaluate' }));
    expect(await within(start).findByText('Open the evaluation')).toBeDefined();
    const call = fake.state.calls.find((c) => c.call === 'POST /evaluations');
    expect(call?.body).toEqual({
      suite_version_id: 'evsv_qa1',
      model_version_id: MV,
      baseline_evaluation_id: null,
      use_gpu: false,
    });
    expect(call?.headers['idempotency-key']).toMatch(/^[0-9a-f-]{36}$/);
    expect(await axeViolations(container)).toEqual([]);
  });

  it('shows results, contamination, the baseline comparison and each item', async () => {
    const user = userEvent.setup();
    const { container } = await open('/evals/evr_after');
    const matrix = await screen.findByRole('table', {
      name: 'Mean per task and metric, with its 95% interval in brackets.',
    });
    expect(within(matrix).getByText('0.620 (95% interval 0.550 to 0.690)')).toBeDefined();
    expect(within(matrix).getByText(/lower is better/)).toBeDefined();
    const warnings = screen.getByRole('list', { name: 'Warnings' });
    expect(within(warnings).getByText('Possible contamination:')).toBeDefined();
    expect(await screen.findByText('Better')).toBeDefined();
    expect(screen.getByText('0.210 (95% interval 0.120 to 0.300)')).toBeDefined();
    await user.click(screen.getByRole('button', { name: "Show each item's answer and scores" }));
    const items = await screen.findByRole('list', { name: 'Items' });
    expect(within(items).getAllByRole('listitem')).toHaveLength(50);
    await user.click(screen.getByRole('button', { name: 'Load more items' }));
    await waitFor(() => {
      expect(within(items).getAllByRole('listitem')).toHaveLength(60);
    });
    expect(await axeViolations(container)).toEqual([]);
  });

  it('explains sealed suites instead of showing their items', async () => {
    const user = userEvent.setup();
    await open('/evals/evr_after', fakeEvals({ sealedSamples: true }));
    await user.click(
      await screen.findByRole('button', { name: "Show each item's answer and scores" }),
    );
    expect(
      await screen.findByText(
        'This suite is sealed: only people who approve promotions see its items.',
      ),
    ).toBeDefined();
  });

  it("the run's Evaluations tab lists the run's evaluations", async () => {
    const fake = fakeEvals();
    fake.state.evaluations = fake.state.evaluations.map((e, i) =>
      i === 1 ? { ...e, run_id: 'run_other' } : e,
    );
    server.use(...fake.handlers);
    resetSession();
    await startSession(null);
    // The run page isn't built yet: mount the tab the way the registry does, on a test route.
    const tab = runTabs.find((t) => t.id === 'evaluations');
    if (!tab) throw new Error('the Evaluations run tab is not registered');
    expect(tab.label).toBe('Evaluations');
    const { default: Tab } = await tab.load();
    const router = createAppRouter(
      navRegistry,
      createMemoryHistory({ initialEntries: ['/run-tab'] }),
      [
        {
          path: '/run-tab',
          load: () => Promise.resolve({ default: () => <Tab runId="run_eval1" /> }),
        },
      ],
    );
    const { container } = render(<App router={router} queryClient={createQueryClient()} />);
    await act(() => router.load());
    const table = await screen.findByRole('table', { name: 'Evaluations, newest first' });
    expect(within(table).getAllByText('domain-qa v1')).toHaveLength(1);
    expect(await axeViolations(container)).toEqual([]);
  });
});

describe('benchmarks', () => {
  it('shows versions with contamination and why one is invalid', async () => {
    const { container } = await open('/benchmarks/bm_arith');
    expect(await screen.findByText('Version 2')).toBeDefined();
    const overlap = screen.getByRole('list', { name: 'Overlap with training data, version 1' });
    expect(within(overlap).getByText(TRAIN)).toBeDefined();
    expect(screen.getByText('Scoring scripts run only in the Linux sandbox.')).toBeDefined();
    expect(screen.getByText('Check run: exact_match scored 5 of 5.')).toBeDefined();
    expect(await axeViolations(container)).toEqual([]);
  });

  it('uploads folder files in the benchmark project and sends only the selected uploads', async () => {
    const user = userEvent.setup();
    const { fake, container } = await open('/benchmarks/bm_arith');
    setPrefs({ mode: 'advanced' });
    const sent: { filename: string; project_id: string }[] = [];
    server.use(
      http.post(`${API_URL}/api/v1/uploads`, async ({ request }) => {
        const body = (await request.json()) as { filename: string; project_id: string };
        sent.push(body);
        return HttpResponse.json({
          id: `upl_${body.filename}`,
          state: 'COMPLETED',
          part_size: 10000,
          part_count: 1,
          parts_received: [0],
        });
      }),
      http.post(`${API_URL}/api/v1/uploads/:up`, () => HttpResponse.json({})),
    );
    await user.click(await screen.findByRole('button', { name: 'New version' }));
    await user.click(screen.getByRole('radio', { name: 'A folder with benchmark.yaml' }));
    const input = container.querySelector<HTMLInputElement>('input[type="file"]');
    if (!input) throw new Error('The upload picker is missing.');
    await user.upload(input, [
      new File(['data: data.jsonl'], 'benchmark.yaml'),
      new File(['{"question":"Hello"}'], 'data.jsonl'),
      new File(['unused'], 'extra.txt'),
    ]);
    await waitFor(() => {
      expect(screen.getAllByText('Uploaded')).toHaveLength(3);
    });
    await user.click(screen.getByRole('button', { name: 'Next' }));
    await user.click(screen.getByRole('button', { name: 'Back' }));
    const extra = screen.getByText('extra.txt').closest('li');
    if (!extra) throw new Error('The file should stay visible when returning to the source step.');
    await user.click(within(extra).getByRole('button', { name: 'Remove from list' }));
    await user.click(screen.getByRole('button', { name: 'Next' }));
    await user.click(screen.getByRole('button', { name: 'Next' }));
    await user.click(screen.getByRole('button', { name: 'Import and check' }));
    await waitFor(() => {
      expect(
        fake.state.calls.find((c) => c.call === 'POST /benchmarks/versions')?.body,
      ).toMatchObject({
        source: { kind: 'folder', upload_ids: ['upl_benchmark.yaml', 'upl_data.jsonl'] },
      });
    });
    expect(sent).toHaveLength(3);
    expect(sent.every((r) => r.project_id === PRJ)).toBe(true);
  });

  it('adds a version from a pinned Hub commit with a 10-row mapping preview', async () => {
    const user = userEvent.setup();
    const { fake, container } = await open('/benchmarks/bm_arith');
    await user.click(await screen.findByRole('button', { name: 'New version' }));
    await user.type(screen.getByLabelText('Dataset'), 'org/arith');
    await user.type(screen.getByLabelText('Commit'), 'main');
    await user.click(screen.getByRole('button', { name: 'Next' }));
    expect(
      await screen.findByText(
        'Give the full 40-character commit, so the rows never change under you.',
      ),
    ).toBeDefined();
    await user.clear(screen.getByLabelText('Commit'));
    await user.type(screen.getByLabelText('Commit'), 'ab'.repeat(20));
    await user.click(screen.getByRole('button', { name: 'Next' }));
    await user.click(await screen.findByRole('button', { name: 'Preview 10 rows' }));
    const raw = await screen.findByRole('table', { name: 'The first rows as they are' });
    expect(within(raw).getAllByRole('row')).toHaveLength(11);
    await user.click(screen.getByRole('button', { name: 'Use it' }));
    expect(screen.getByLabelText<HTMLInputElement>('Prompt').value).toBe('question');
    expect(await axeViolations(container)).toEqual([]);
    await user.click(screen.getByRole('button', { name: 'Next' }));
    expect(screen.getByRole('checkbox', { name: 'A judge model' })).toHaveProperty(
      'disabled',
      true,
    );
    await user.click(screen.getByRole('button', { name: 'Import and check' }));
    await waitFor(() => {
      expect(fake.state.calls.find((c) => c.call === 'POST /benchmarks/versions')?.body).toEqual({
        source: { kind: 'hf', repo: 'org/arith', revision: 'ab'.repeat(20), split: null },
        mapping: { input: 'question', reference: 'answer' },
        scoring: { metrics: [{ name: 'exact_match' }] },
      });
    });
    expect(fake.state.calls.find((c) => c.call === 'POST /benchmark-previews')?.body).toEqual({
      source: { kind: 'hf', repo: 'org/arith', revision: 'ab'.repeat(20), split: null },
    });
  });
});

describe('promotion', () => {
  it('asks for promotion; a blocked request shows each gate', async () => {
    const user = userEvent.setup();
    const { container } = await open(`/model-versions/${MV}`, fakeEvals({ evaluations: [] }));
    await user.click(await screen.findByRole('button', { name: 'Ask for promotion' }));
    expect(await screen.findByText('1 of 1 gates are not met.')).toBeDefined();
    expect(
      screen.getByText('This model version has no finished evaluation on the suite yet.'),
    ).toBeDefined();
    expect(await axeViolations(container)).toEqual([]);
  });

  it('refuses self-approval with a plain reason, and someone else approves', async () => {
    const user = userEvent.setup();
    const fake = fakeEvals({
      approveRefusal: {
        status: 403,
        code: 'MRL-PERM-321',
        detail: 'You asked for this promotion, so someone else approves it.',
      },
    });
    await open(`/model-versions/${MV}`, fake);
    await user.click(await screen.findByRole('button', { name: 'Ask for promotion' }));
    expect(await screen.findByText('Candidate (waiting for approval)')).toBeDefined();
    await user.click(screen.getByRole('button', { name: 'Approve' }));
    expect(
      await screen.findByText('You asked for this promotion, so someone else approves it.'),
    ).toBeDefined();
    fake.state.approveRefusal = undefined;
    await user.click(screen.getByRole('button', { name: 'Approve' }));
    expect(await screen.findByText('Approved by usr_kim')).toBeDefined();
    // The stage and the request both read Approved now.
    await waitFor(() => {
      expect(screen.getAllByText('Approved')).toHaveLength(2);
    });
  });

  it('saves the project policy (Advanced)', async () => {
    const user = userEvent.setup();
    setPrefs({ mode: 'advanced' });
    const { fake, container } = await open('/evals');
    await user.click(await screen.findByRole('tab', { name: 'Promotion policy' }));
    const form = await screen.findByRole('form', { name: 'Promotion policy' });
    await waitFor(() => {
      expect(within(form).getByRole('option', { name: 'domain-qa' })).toBeDefined();
    });
    await user.selectOptions(within(form).getByLabelText('Suite'), 'evs_qa');
    await user.type(within(form).getByLabelText('Task'), 'qa');
    await user.type(within(form).getByLabelText('At least (optional)'), '0.6');
    await user.click(within(form).getByRole('button', { name: 'Save policy' }));
    expect(await within(form).findByText('Policy saved.')).toBeDefined();
    expect(fake.state.calls.find((c) => c.call === 'PUT /promotion-policy')?.body).toEqual({
      approvals: 1,
      gates: [{ suite_id: 'evs_qa', task: 'qa', min_value: 0.6 }],
    });
    expect(await axeViolations(container)).toEqual([]);
  });
});
