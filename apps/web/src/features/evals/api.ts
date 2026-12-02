// Evaluation Lab data: queries and mutations over the generated core client.
import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { mrl, type Schemas } from '../../app/session';
import { useCurrentScope } from '../../app/scopes';

export type Suite = Schemas['EvalSuite'];
export type Evaluation = Schemas['Evaluation'];
export type Result = Schemas['EvaluationResult'];
export type Sample = Schemas['EvaluationSample'];
export type Comparison = Schemas['EvaluationComparison'];

/** The current project's id, once the scope tree has loaded. */
export function useProjectId(): string | undefined {
  return useCurrentScope().current.project?.id;
}

export const keys = {
  suites: (prj: string) => ['evals', prj, 'suites'] as const,
  evaluations: (prj: string, filter: Record<string, string | undefined>) =>
    ['evals', prj, 'evaluations', filter] as const,
  evaluation: (evr: string) => ['evals', 'evaluation', evr] as const,
  samples: (evr: string, task?: string) => ['evals', 'samples', evr, task ?? ''] as const,
  compare: (a: string, b: string) => ['evals', 'compare', a, b] as const,
};

export function useSuites(prj: string | undefined) {
  return useInfiniteQuery({
    queryKey: keys.suites(prj ?? ''),
    enabled: Boolean(prj),
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam }) =>
      mrl().GET('/api/v1/projects/{prj}/eval-suites', {
        path: { prj: prj ?? '' },
        query: { limit: '100', cursor: pageParam },
      }),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
  });
}

export function useEvaluations(
  prj: string | undefined,
  filter: { suite?: string; model_version?: string; run?: string } = {},
) {
  return useInfiniteQuery({
    queryKey: keys.evaluations(prj ?? '', filter),
    enabled: Boolean(prj),
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam }) =>
      mrl().GET('/api/v1/projects/{prj}/evaluations', {
        path: { prj: prj ?? '' },
        query: { ...filter, limit: '50', cursor: pageParam },
      }),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
    // Running evaluations change state; check again while any is still working.
    refetchInterval: (q) =>
      q.state.data?.pages.some((p) =>
        p.items.some((e) => e.state === 'PENDING' || e.state === 'SCORING'),
      )
        ? 10_000
        : false,
  });
}

export function useEvaluation(evr: string | undefined) {
  return useQuery({
    queryKey: keys.evaluation(evr ?? ''),
    enabled: Boolean(evr),
    queryFn: () => mrl().GET('/api/v1/evaluations/{evr}', { path: { evr: evr ?? '' } }),
    refetchInterval: (q) =>
      q.state.data && ['PENDING', 'SCORING'].includes(q.state.data.state) ? 10_000 : false,
  });
}

export function useSamples(evr: string, task: string | undefined, enabled: boolean) {
  return useInfiniteQuery({
    queryKey: keys.samples(evr, task),
    enabled,
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam }) =>
      mrl().GET('/api/v1/evaluations/{evr}/samples', {
        path: { evr },
        query: { task, limit: '50', cursor: pageParam },
      }),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
  });
}

export function useComparison(candidate: string, baseline: string | null | undefined) {
  return useQuery({
    queryKey: keys.compare(candidate, baseline ?? ''),
    enabled: Boolean(baseline),
    retry: false,
    queryFn: () =>
      mrl().POST('/api/v1/evaluations:compare', {
        body: { candidate_evaluation_id: candidate, baseline_evaluation_id: baseline ?? '' },
      }),
  });
}

export function useCreateSuite(prj: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: Schemas['EvalSuiteCreateRequest']) =>
      mrl().POST('/api/v1/projects/{prj}/eval-suites', { path: { prj }, body }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['evals', prj, 'suites'] }),
  });
}

export function useStartEvaluation(prj: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ body, key }: { body: Schemas['EvaluationCreateRequest']; key: string }) =>
      mrl().POST('/api/v1/projects/{prj}/evaluations', {
        path: { prj },
        body,
        headers: { 'Idempotency-Key': key },
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['evals', prj, 'evaluations'] }),
  });
}

/** The primary result of an evaluation, for lists. */
export function primaryResult(e: Evaluation): Result | undefined {
  return e.results.find((r) => r.primary) ?? e.results[0];
}

/** `0.667 (95% interval 0.333 to 1.000)`. */
export function formatInterval(value: number, lo: number, hi: number): string {
  return `${value.toFixed(3)} (95% interval ${lo.toFixed(3)} to ${hi.toFixed(3)})`;
}

/** Warnings with a plain message (contamination, scoring failures, …). */
export interface Warning {
  code: string;
  message: string;
}

export function warningsOf(e: Evaluation): Warning[] {
  return e.warnings.map((w) => {
    const v = w as unknown as Record<string, unknown>;
    return {
      code: typeof v.code === 'string' ? v.code : 'warning',
      message: typeof v.message === 'string' ? v.message : 'See the details.',
    };
  });
}

/** Words for an evaluation's state. */
export const stateWords: Record<string, string> = {
  PENDING: 'Running',
  SCORING: 'Scoring answers',
  READY: 'Done',
  FAILED: 'Failed',
};
