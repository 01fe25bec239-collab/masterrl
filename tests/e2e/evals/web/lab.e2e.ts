// The Evaluation Lab end to end in a real browser window: the web app from its dev server,
// the core's API answered here (route by route, with state), axe on every page.
//
// Flow: the lab lists evaluations → an evaluation's results, contamination warning, baseline
// comparison and items → a benchmark's versions and a new version with the 10-row preview →
// the promotion view: a request, self-approval refused, someone else approves.
import { createRequire } from 'node:module';
import path from 'node:path';
import { _electron, expect, test, type Page } from '../../../../apps/desktop/e2e/pw';

const root = path.join(import.meta.dirname, '../../../..');
const desktop = path.join(root, 'apps/desktop');
const axeSource = createRequire(path.join(root, 'apps/web/package.json')).resolve(
  'axe-core/axe.min.js',
);
const WEB = 'http://127.0.0.1:5199';
const API = 'http://127.0.0.1:7899';
const MV = 'mv_01JD8X3F4G5H6J7K8M9N0PQRST';
const TRAIN = 'dsv_01JD8X3F4G5H6J7K8M9N0PQRTR';

type Json = Record<string, unknown>;

const result = (metric: string, value: number, lo: number, hi: number, primary = false) => ({
  task: 'qa',
  metric,
  value,
  ci_lo: lo,
  ci_hi: hi,
  n: 50,
  primary,
  higher_is_better: metric !== 'loss',
});

const evaluation = (id: string, over: Json = {}) => ({
  id,
  project_id: 'prj_support',
  suite_id: 'evs_qa',
  suite_name: 'domain-qa',
  suite_seq: 1,
  suite_version_id: 'evsv_qa1',
  run_id: 'run_eval1',
  job_id: 'job_eval1',
  job_state: 'COMPLETED',
  subject: { kind: 'model_version', model_version_id: MV },
  state: 'READY',
  sealed: false,
  results: [result('exact_match', 0.62, 0.55, 0.69, true)],
  warnings: [],
  created_by: 'usr_sam',
  created_at: '2026-11-30T10:00:00Z',
  ...over,
});

/** The core's answers, with the state a person's clicks change. */
function core() {
  const state = {
    stage: 'EXPERIMENTAL',
    promotions: [] as Json[],
    approvals: 0,
    calls: [] as string[],
    started: null as Json | null,
    benchmarkSpec: null as Json | null,
  };
  const evaluations = [
    evaluation('evr_after', {
      baseline_evaluation_id: 'evr_before',
      warnings: [
        {
          code: 'contaminated_eval',
          message: '12 items (24.0%) of benchmark bmv_arith1 also appear in the training data.',
        },
      ],
    }),
    evaluation('evr_before', { results: [result('exact_match', 0.41, 0.34, 0.48, true)] }),
  ];
  const benchmark = {
    id: 'bm_arith',
    project_id: 'prj_support',
    name: 'arith',
    description: 'Sums',
    reuse_count: 0,
    created_by: 'usr_sam',
    created_at: '2026-11-30T09:00:00Z',
    versions: [
      {
        id: 'bmv_arith1',
        benchmark_id: 'bm_arith',
        seq: 1,
        state: 'READY',
        spec: {},
        spec_sha256: 'ef'.repeat(32),
        has_script: true,
        row_count: 50,
        dry_run: { metrics: [{ metric: 'script', scored: 5 }] },
        contamination: [
          { training_dataset_version_id: TRAIN, overlapping_rows: 12, overlap_ratio: 0.24 },
        ],
        created_by: 'usr_sam',
        created_at: '2026-11-30T09:00:00Z',
      },
    ],
  };
  const answer = (method: string, p: string, body: Json | null): [number, unknown] => {
    state.calls.push(`${method} ${p}`);
    const page = (items: unknown[]) => [200, { items, next_cursor: null }] as [number, unknown];
    if (p === '/api/v1/me/scopes')
      return [
        200,
        {
          orgs: [
            {
              id: 'org_lab',
              name: 'Lab',
              workspaces: [
                { id: 'ws_main', name: 'Main', projects: [{ id: 'prj_support', name: 'Support' }] },
              ],
            },
          ],
        },
      ];
    if (p.endsWith('/evaluations') && method === 'GET') return page(evaluations);
    if (p.endsWith('/evaluations') && method === 'POST') {
      state.started = body;
      return [201, evaluation('evr_started', { state: 'PENDING' })];
    }
    if (p.endsWith('/eval-suites'))
      return page([
        { id: 'evs_qa', name: 'domain-qa', reuse_count: 0, versions: [{ id: 'evsv_qa1', seq: 1 }] },
      ]);
    if (p.startsWith('/api/v1/evaluations/') && p.endsWith('/samples'))
      return page(
        Array.from({ length: 5 }, (_, i) => ({
          task: 'qa',
          sample_id: `s${String(i)}`,
          position: i,
          input: `Question ${String(i)}?`,
          reference: 'yes',
          prediction: 'yes',
          scores: { exact_match: 1 },
        })),
      );
    if (p.startsWith('/api/v1/evaluations/'))
      return [200, evaluations.find((e) => p.endsWith(e.id)) ?? evaluations[0]];
    if (p === '/api/v1/evaluations:compare')
      return [
        200,
        {
          candidate_evaluation_id: 'evr_after',
          baseline_evaluation_id: 'evr_before',
          suite_version_id: 'evsv_qa1',
          rows: [
            {
              task: 'qa',
              metric: 'exact_match',
              primary: true,
              higher_is_better: true,
              candidate: 0.62,
              baseline: 0.41,
              delta: 0.21,
              delta_ci_lo: 0.12,
              delta_ci_hi: 0.3,
              n_paired: 50,
              unpaired_candidate: 0,
              unpaired_baseline: 0,
              verdict: 'better',
              reason: 'The 95% interval of the change is above zero.',
            },
          ],
        },
      ];
    if (p === '/api/v1/benchmarks/bm_arith') return [200, benchmark];
    if (p.endsWith('/benchmark-previews')) return [202, { id: 'job_preview', state: 'QUEUED' }];
    if (p.startsWith('/api/v1/benchmark-previews/'))
      return [
        200,
        {
          id: 'job_preview',
          state: 'COMPLETED',
          report: {
            passed: true,
            columns: ['question', 'answer'],
            rows: Array.from({ length: 10 }, (_, i) => ({
              question: `${String(i)}+${String(i)}?`,
              answer: String(2 * i),
            })),
            suggested: { input: 'question', reference: 'answer' },
            mapped: [],
          },
        },
      ];
    if (p === '/api/v1/uploads' && method === 'POST') {
      expect(body).toMatchObject({ filename: 'score.py', project_id: 'prj_support' });
      return [201, { id: 'up_script', state: 'OPEN', part_size: 2097152, parts_received: [] }];
    }
    if (p === '/api/v1/uploads/up_script/parts/0') return [200, { part: 0, sha256: 'aa' }];
    if (p === '/api/v1/uploads/up_script:complete')
      return [200, { id: 'up_script', state: 'COMPLETED' }];
    if (p === '/api/v1/benchmarks/bm_arith/versions') {
      state.benchmarkSpec = body;
      benchmark.versions.unshift({
        ...benchmark.versions[0]!,
        id: 'bmv_arith2',
        seq: 2,
        state: 'IMPORTING',
        contamination: [],
      });
      return [201, benchmark.versions[0]];
    }
    if (p === `/api/v1/model-versions/${MV}`)
      return [
        200,
        {
          id: MV,
          model_id: 'mdl_qa',
          seq: 3,
          stage: state.stage,
          state: 'READY',
          license: { acknowledged: true },
          scope: { project_id: 'prj_support' },
        },
      ];
    if (p === `/api/v1/model-versions/${MV}/source-docs`) return [200, {}];
    if (p.endsWith('/promotions')) return page(state.promotions);
    if (p.endsWith(':request-promotion')) {
      const promotion = {
        id: 'prm_1',
        project_id: 'prj_support',
        model_version_id: MV,
        state: 'REQUESTED',
        gates: [
          {
            suite_id: 'evs_qa',
            task: 'qa',
            metric: 'exact_match',
            evaluation_id: 'evr_after',
            value: 0.62,
            ci: [0.55, 0.69],
            independent: true,
            passed: true,
            reason: 'Met.',
          },
        ],
        approvals_needed: 1,
        approvals: [] as Json[],
        note: String(body?.note ?? ''),
        requested_by: 'usr_sam',
        requested_at: '2026-11-30T11:00:00Z',
      };
      state.promotions = [promotion];
      state.stage = 'CANDIDATE';
      return [201, promotion];
    }
    if (p === '/api/v1/promotions/prm_1:approve') {
      state.approvals += 1;
      // The first approval is the requester's own (Team mode).
      if (state.approvals === 1)
        return [
          403,
          {
            type: 'about:blank',
            title: 'Someone else approves.',
            status: 403,
            code: 'MRL-PERM-321',
            detail: 'You asked for this promotion, so someone else approves it.',
          },
        ];
      const p0 = state.promotions[0] as Json & { approvals: Json[] };
      p0.state = 'APPROVED';
      p0.approvals.push({
        approver: 'usr_kim',
        decision: 'APPROVE',
        comment: '',
        created_at: '2026-11-30T12:00:00Z',
      });
      state.stage = 'APPROVED';
      return [200, p0];
    }
    return [
      404,
      { type: 'about:blank', title: 'No such route', status: 404, code: 'MRL-NOTFOUND-001' },
    ];
  };
  return { state, answer };
}

async function axe(page: Page): Promise<string[]> {
  await page.addScriptTag({ path: axeSource });
  return page.evaluate(async () => {
    const run = (
      window as unknown as {
        axe: {
          run: (
            n: Element,
          ) => Promise<{ violations: { id: string; nodes: { target: string[] }[] }[] }>;
        };
      }
    ).axe;
    const r = await run.run(document.body);
    return r.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(' ')).join(', ')}`);
  });
}

test('evaluation lab flow', async () => {
  // Run as an app even when this shell runs inside an Electron app (which sets it).
  const env = Object.fromEntries(
    Object.entries(process.env).filter(
      (e): e is [string, string] => e[1] !== undefined && e[0] !== 'ELECTRON_RUN_AS_NODE',
    ),
  );
  const app = await _electron.launch({
    args: [path.join(import.meta.dirname, 'window.cjs')],
    cwd: desktop,
    env,
  });
  try {
    const page = await app.firstWindow();
    const api = core();
    const cors = {
      'access-control-allow-origin': WEB,
      'access-control-allow-headers':
        'authorization, content-type, idempotency-key, accept, x-csrf-token',
      'access-control-allow-methods': 'GET, POST, PUT, DELETE, PATCH',
    };
    await page.route(`${API}/**`, async (route) => {
      const req = route.request();
      if (req.method() === 'OPTIONS') {
        await route.fulfill({ status: 204, headers: cors });
        return;
      }
      const u = new URL(req.url());
      const body =
        req.method() !== 'PUT' && req.postData()
          ? (JSON.parse(req.postData() ?? '{}') as Json)
          : null;
      const [status, json] = api.answer(req.method(), decodeURIComponent(u.pathname), body);
      await route.fulfill({
        status,
        headers: {
          ...cors,
          'content-type': status >= 400 ? 'application/problem+json' : 'application/json',
        },
        body: JSON.stringify(json),
      });
    });

    // The lab: evaluations with their main result.
    await page.goto(`${WEB}/#/evals`);
    await expect(page.getByRole('heading', { name: 'Evaluation Lab' })).toBeVisible();
    const table = page.getByRole('table', { name: 'Evaluations, newest first' });
    await expect(table.getByText('0.620 (95% interval 0.550 to 0.690)')).toBeAttached();
    expect(await axe(page)).toEqual([]);

    // One evaluation: results, contamination, comparison and items.
    await table.getByRole('link', { name: 'domain-qa v1' }).first().click();
    await expect(page.getByText('Possible contamination:')).toBeVisible();
    await expect(page.getByText('Better', { exact: true })).toBeVisible();
    await page.getByRole('button', { name: "Show each item's answer and scores" }).click();
    await expect(page.getByRole('list', { name: 'Items' }).getByRole('listitem')).toHaveCount(5);
    expect(await axe(page)).toEqual([]);

    await page.goto(`${WEB}/#/evals`);
    await page.getByRole('tab', { name: 'Suites' }).click();
    const form = page.getByRole('form', { name: 'Evaluate with domain-qa' });
    await form.getByRole('textbox', { name: 'Model version or checkpoint', exact: true }).fill(MV);
    const baseline = 'ckpt_01JD8X3F4G5H6J7K8M9N0PQRTP';
    await form
      .getByRole('textbox', { name: 'Baseline evaluation or subject (optional)' })
      .fill(baseline);
    await form.getByRole('button', { name: 'Evaluate', exact: true }).click();
    await expect(form.getByRole('link', { name: 'Open the evaluation' })).toBeVisible();
    expect(api.state.started).toEqual({
      suite_version_id: 'evsv_qa1',
      model_version_id: MV,
      baseline_checkpoint_id: baseline,
      use_gpu: false,
    });

    // A benchmark: contamination on its version, and a new version with the preview.
    await page.goto(`${WEB}/#/benchmarks/bm_arith`);
    await expect(
      page.getByRole('list', { name: 'Overlap with training data, version 1' }),
    ).toBeVisible();
    expect(await axe(page)).toEqual([]);
    await page.getByRole('button', { name: 'New version' }).click();
    await page.getByRole('textbox', { name: 'Dataset' }).fill('org/arith');
    await page.getByRole('textbox', { name: 'Commit' }).fill('ab'.repeat(20));
    await page.getByRole('button', { name: 'Next' }).click();
    await page.getByRole('button', { name: 'Preview 10 rows' }).click();
    await expect(
      page.getByRole('table', { name: 'The first rows as they are' }).getByRole('row'),
    ).toHaveCount(11);
    await page.getByRole('button', { name: 'Use it' }).click();
    expect(await axe(page)).toEqual([]);
    await page.getByRole('button', { name: 'Next' }).click();
    await page.getByRole('checkbox', { name: /Your own scoring script/ }).check();
    const chooser = page.waitForEvent('filechooser');
    await page.getByRole('button', { name: 'Upload score.py' }).click();
    await (
      await chooser
    ).setFiles({
      name: 'score.py',
      mimeType: 'text/x-python',
      buffer: Buffer.from('def score(prediction, reference, item): return 1.0'),
    });
    await expect(page.getByText('Uploaded', { exact: true })).toBeVisible();
    await page.getByRole('button', { name: 'Import and check' }).click();
    await expect(page.getByText('Version 2')).toBeVisible();
    expect(api.state.benchmarkSpec).toMatchObject({ scoring: { script_upload_id: 'up_script' } });

    // Promotion: ask, the requester can't approve, someone else does.
    await page.goto(`${WEB}/#/model-versions/${MV}`);
    await page.getByRole('button', { name: 'Ask for promotion' }).click();
    await expect(page.getByText('Candidate (waiting for approval)')).toBeVisible();
    await page.getByRole('button', { name: 'Approve' }).click();
    await expect(
      page.getByText('You asked for this promotion, so someone else approves it.'),
    ).toBeVisible();
    expect(await axe(page)).toEqual([]);
    await page.getByRole('button', { name: 'Approve' }).click();
    await expect(page.getByText('Approved by usr_kim')).toBeVisible();
    expect(api.state.calls).toContain('POST /api/v1/benchmarks/bm_arith/versions');
  } finally {
    await app.close();
  }
});
