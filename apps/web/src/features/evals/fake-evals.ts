// Test helper: the Evaluation Lab's core endpoints in MSW, with state in memory. Tests only.
import { http, HttpResponse } from 'msw';
import { API_URL } from '../../lib/api';
import type { Schemas } from '../../app/session';

const url = (path: string) => `${API_URL}/api/v1${path}`;

const problem = (status: number, code: string, detail: string, errors?: unknown[]) =>
  HttpResponse.json(
    { type: 'about:blank', title: detail, status, code, detail, errors },
    { status, headers: { 'Content-Type': 'application/problem+json' } },
  );

export const PRJ = 'prj_support_bot';
export const MV = 'mv_01JD8X3F4G5H6J7K8M9N0PQRST';
export const TRAIN = 'dsv_01JD8X3F4G5H6J7K8M9N0PQRTR';

const result = (
  metric: string,
  value: number,
  lo: number,
  hi: number,
  primary = false,
): Schemas['EvaluationResult'] => ({
  task: 'qa',
  metric,
  value,
  ci_lo: lo,
  ci_hi: hi,
  n: 50,
  primary,
  higher_is_better: metric !== 'loss',
});

function evaluation(id: string, over: Partial<Schemas['Evaluation']> = {}): Schemas['Evaluation'] {
  return {
    id,
    project_id: PRJ,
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
    results: [result('exact_match', 0.62, 0.55, 0.69, true), result('loss', 1.9, 1.8, 2.0)],
    warnings: [],
    created_by: 'usr_sam',
    created_at: '2026-11-30T10:00:00Z',
    finished_at: '2026-11-30T10:05:00Z',
    ...over,
  };
}

/** What the fake holds; tests change it before or during a test. */
export interface FakeEvalsState {
  suites: Schemas['EvalSuite'][];
  evaluations: Schemas['Evaluation'][];
  samples: Schemas['EvaluationSample'][];
  sealedSamples: boolean;
  benchmarks: Schemas['Benchmark'][];
  preview: Schemas['BenchmarkPreview'];
  policy: Schemas['PromotionPolicy'];
  promotions: Schemas['Promotion'][];
  stage: string;
  /** Approving answers this problem instead (like Team-mode self-approval). */
  approveRefusal?: { status: number; code: string; detail: string };
  calls: { call: string; body: unknown; headers: Record<string, string> }[];
}

export function fakeEvals(initial: Partial<FakeEvalsState> = {}) {
  const s: FakeEvalsState = {
    suites: [
      {
        id: 'evs_qa',
        project_id: PRJ,
        name: 'domain-qa',
        description: '',
        sealed: false,
        archived: false,
        reuse_count: 2,
        contamination: [],
        created_by: 'usr_sam',
        created_at: '2026-11-30T09:00:00Z',
        versions: [
          {
            id: 'evsv_qa1',
            suite_id: 'evs_qa',
            seq: 1,
            spec: {},
            spec_sha256: 'ab'.repeat(32),
            dataset_version_ids: [],
            created_by: 'usr_sam',
            created_at: '2026-11-30T09:00:00Z',
          },
        ],
      },
    ],
    evaluations: [
      evaluation('evr_after', {
        baseline_evaluation_id: 'evr_before',
        warnings: [
          {
            code: 'contaminated_eval',
            message: '12 items (24.0%) of benchmark bmv_x also appear in the training data.',
          } as unknown as Record<string, never>,
        ],
      }),
      evaluation('evr_before', {
        results: [result('exact_match', 0.41, 0.34, 0.48, true)],
      }),
    ],
    samples: Array.from({ length: 60 }, (_, i) => ({
      task: 'qa',
      sample_id: `s${String(i)}`,
      position: i,
      input: `Question ${String(i)}?`,
      reference: 'yes',
      prediction: i % 2 ? 'yes' : 'no',
      scores: { exact_match: i % 2 } as unknown as Record<string, never>,
    })),
    sealedSamples: false,
    benchmarks: [
      {
        id: 'bm_arith',
        project_id: PRJ,
        name: 'arith',
        description: 'Sums',
        reuse_count: 0,
        created_by: 'usr_sam',
        created_at: '2026-11-30T09:00:00Z',
        versions: [
          {
            id: 'bmv_arith2',
            benchmark_id: 'bm_arith',
            seq: 2,
            state: 'INVALID',
            state_reason: {
              code: 'MRL-CAP-320',
              message: 'Scoring scripts run only in the Linux sandbox.',
            } as unknown as Record<string, never>,
            spec: {},
            spec_sha256: 'cd'.repeat(32),
            has_script: true,
            contamination: [],
            created_by: 'usr_sam',
            created_at: '2026-11-30T09:30:00Z',
          },
          {
            id: 'bmv_arith1',
            benchmark_id: 'bm_arith',
            seq: 1,
            state: 'READY',
            spec: {},
            resolved: { output: 'generate', scoring: { metrics: [{ name: 'exact_match' }] } },
            spec_sha256: 'ef'.repeat(32),
            has_script: false,
            row_count: 50,
            dry_run: { metrics: [{ metric: 'exact_match', scored: 5 }] } as unknown as Record<
              string,
              never
            >,
            contamination: [
              { training_dataset_version_id: TRAIN, overlapping_rows: 12, overlap_ratio: 0.24 },
            ],
            created_by: 'usr_sam',
            created_at: '2026-11-30T09:00:00Z',
            ready_at: '2026-11-30T09:02:00Z',
          },
        ],
      },
    ],
    preview: { id: 'job_preview', state: 'QUEUED' },
    policy: { policy: null },
    promotions: [],
    stage: 'EXPERIMENTAL',
    calls: [],
    ...initial,
  };
  const record = async (request: Request, call: string) => {
    const text = await request.text();
    s.calls.push({
      call,
      body: text ? (JSON.parse(text) as unknown) : null,
      headers: Object.fromEntries(request.headers.entries()),
    });
  };
  const page = (items: unknown[]) => HttpResponse.json({ items, next_cursor: null });

  const handlers = [
    http.get(url('/projects/:prj/eval-suites'), () => page(s.suites)),
    http.post(url('/projects/:prj/eval-suites'), async ({ request }) => {
      await record(request, 'POST /eval-suites');
      const body = s.calls.at(-1)?.body as { name: string };
      if (s.suites.some((x) => x.name === body.name))
        return problem(409, 'MRL-CONFLICT-320', 'A suite of this project already has this name.');
      const made = {
        ...structuredClone(s.suites[0]),
        id: 'evs_new',
        name: body.name,
      } as Schemas['EvalSuite'];
      s.suites.push(made);
      return HttpResponse.json(made, { status: 201 });
    }),
    http.get(url('/projects/:prj/evaluations'), ({ request }) => {
      const run = new URL(request.url).searchParams.get('run');
      return page(run ? s.evaluations.filter((e) => e.run_id === run) : s.evaluations);
    }),
    http.post(url('/projects/:prj/evaluations'), async ({ request }) => {
      await record(request, 'POST /evaluations');
      const made = evaluation('evr_new', { state: 'PENDING', results: [] });
      s.evaluations.unshift(made);
      return HttpResponse.json(made, { status: 201 });
    }),
    http.get(url('/evaluations/:evr'), ({ params }) => {
      const e = s.evaluations.find((x) => x.id === params.evr);
      return e ? HttpResponse.json(e) : problem(404, 'MRL-NOTFOUND-001', 'No such evaluation.');
    }),
    http.get(url('/evaluations/:evr/samples'), ({ request }) => {
      if (s.sealedSamples)
        return problem(403, 'MRL-PERM-320', 'This suite is sealed: its items are hidden.');
      const q = new URL(request.url).searchParams;
      const start = Number(q.get('cursor') ?? '0');
      const limit = Number(q.get('limit') ?? '50');
      const items = s.samples.slice(start, start + limit);
      const next = start + limit < s.samples.length ? String(start + limit) : null;
      return HttpResponse.json({ items, next_cursor: next });
    }),
    http.post(url('/evaluations:compare'), () =>
      HttpResponse.json({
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
      }),
    ),
    http.get(url('/projects/:prj/benchmarks'), () => page(s.benchmarks)),
    http.post(url('/projects/:prj/benchmarks'), async ({ request }) => {
      await record(request, 'POST /benchmarks');
      const made = {
        ...structuredClone(s.benchmarks[0]),
        id: 'bm_new',
        versions: [],
      } as Schemas['Benchmark'];
      s.benchmarks.push(made);
      return HttpResponse.json(made, { status: 201 });
    }),
    http.get(url('/benchmarks/:bm'), ({ params }) => {
      const b = s.benchmarks.find((x) => x.id === params.bm);
      return b ? HttpResponse.json(b) : problem(404, 'MRL-NOTFOUND-001', 'No such benchmark.');
    }),
    http.get(url('/benchmark-versions/:bmv'), ({ params }) => {
      const version = s.benchmarks.flatMap((b) => b.versions).find((v) => v.id === params.bmv);
      return version
        ? HttpResponse.json(version)
        : problem(404, 'MRL-NOTFOUND-001', 'No such benchmark version.');
    }),
    http.post(url('/benchmarks/:bm/versions'), async ({ request }) => {
      await record(request, 'POST /benchmarks/versions');
      const b = s.benchmarks[0];
      const v = {
        ...structuredClone(b?.versions[1]),
        id: 'bmv_arith3',
        seq: 3,
        state: 'IMPORTING',
      };
      b?.versions.unshift(v as Schemas['BenchmarkVersion']);
      return HttpResponse.json(v, { status: 201 });
    }),
    http.post(url('/projects/:prj/benchmark-previews'), async ({ request }) => {
      await record(request, 'POST /benchmark-previews');
      return HttpResponse.json(s.preview, { status: 202 });
    }),
    http.get(url('/benchmark-previews/:job'), () => {
      // The job finishes on the first poll.
      s.preview = {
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
          mapped: Array.from({ length: 10 }, (_, i) => ({
            row: i + 1,
            record: { input: `${String(i)}+${String(i)}?` },
          })),
        } as unknown as Record<string, never>,
      };
      return HttpResponse.json(s.preview);
    }),
    http.get(url('/projects/:prj/promotion-policy'), () => HttpResponse.json(s.policy)),
    http.put(url('/projects/:prj/promotion-policy'), async ({ request }) => {
      await record(request, 'PUT /promotion-policy');
      s.policy = {
        policy: s.calls.at(-1)?.body as Schemas['PromotionPolicySpec'],
        updated_by: 'usr_sam',
      };
      return HttpResponse.json(s.policy);
    }),
    http.get(url('/model-versions/:mv'), ({ params }) =>
      HttpResponse.json({
        id: params.mv,
        model_id: 'mdl_qa',
        seq: 3,
        stage: s.stage,
        state: 'READY',
        license: { acknowledged: true },
        scope: { project_id: PRJ },
      }),
    ),
    http.get(url('/model-versions/:mv/source-docs'), () => HttpResponse.json({})),
    http.post(url('/model-versions/:action'), async ({ request, params }) => {
      if (!String(params.action).endsWith(':request-promotion'))
        return problem(404, 'MRL-NOTFOUND-001', 'No endpoint has this path.');
      await record(request, 'POST :request-promotion');
      const blocked = s.evaluations.length === 0;
      const p: Schemas['Promotion'] = {
        id: 'prm_1',
        project_id: PRJ,
        model_version_id: MV,
        state: blocked ? 'BLOCKED' : 'REQUESTED',
        reason: blocked ? '1 of 1 gates are not met.' : null,
        gates: [
          {
            suite_id: 'evs_qa',
            task: 'qa',
            metric: 'exact_match',
            evaluation_id: blocked ? null : 'evr_after',
            value: blocked ? null : 0.62,
            ci: blocked ? null : [0.55, 0.69],
            independent: true,
            passed: !blocked,
            reason: blocked
              ? 'This model version has no finished evaluation on the suite yet.'
              : 'Met.',
          },
        ],
        approvals_needed: 1,
        approvals: [],
        note: '',
        requested_by: 'usr_sam',
        requested_at: '2026-11-30T11:00:00Z',
      };
      s.promotions.unshift(p);
      if (!blocked) s.stage = 'CANDIDATE';
      return HttpResponse.json(p, { status: 201 });
    }),
    http.get(url('/projects/:prj/promotions'), () => page(s.promotions)),
    http.post(url('/promotions/:action'), async ({ request, params }) => {
      await record(request, `POST /promotions/${String(params.action)}`);
      if (s.approveRefusal && String(params.action).endsWith(':approve')) {
        const r = s.approveRefusal;
        return problem(r.status, r.code, r.detail);
      }
      const p = s.promotions[0];
      if (!p) return problem(404, 'MRL-NOTFOUND-001', 'No such promotion.');
      const approve = String(params.action).endsWith(':approve');
      p.state = approve ? 'APPROVED' : 'REJECTED';
      p.approvals.push({
        approver: 'usr_kim',
        decision: approve ? 'APPROVE' : 'REJECT',
        comment: '',
        created_at: '2026-11-30T12:00:00Z',
      });
      if (approve) s.stage = 'APPROVED';
      return HttpResponse.json(p);
    }),
  ];
  return { state: s, handlers };
}
