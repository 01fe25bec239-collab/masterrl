// Benchmarks data over the generated core client.
import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { mrl, type Schemas } from '../../app/session';

export type Benchmark = Schemas['Benchmark'];
export type BenchmarkVersion = Schemas['BenchmarkVersion'];
export type BenchmarkSpec = Schemas['BenchmarkSpec'];
export type Preview = Schemas['BenchmarkPreview'];

export function useBenchmarks(prj: string) {
  return useInfiniteQuery({
    queryKey: ['benchmarks', prj],
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam }) =>
      mrl().GET('/api/v1/projects/{prj}/benchmarks', {
        path: { prj },
        query: { limit: '100', cursor: pageParam },
      }),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
  });
}

export function useBenchmark(bm: string | undefined) {
  return useQuery({
    queryKey: ['benchmark', bm ?? ''],
    enabled: Boolean(bm),
    queryFn: () => mrl().GET('/api/v1/benchmarks/{bm}', { path: { bm: bm ?? '' } }),
    // Versions being imported or checked change by themselves.
    refetchInterval: (q) =>
      q.state.data?.versions.some((v) => v.state === 'IMPORTING' || v.state === 'CHECKING')
        ? 5_000
        : false,
  });
}

export function useBenchmarkVersion(id: string | undefined) {
  return useQuery({
    queryKey: ['benchmark-version', id],
    enabled: Boolean(id),
    queryFn: () => mrl().GET('/api/v1/benchmark-versions/{bmv}', { path: { bmv: id ?? '' } }),
  });
}

export function useCreateBenchmark(prj: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: Schemas['BenchmarkCreateRequest']) =>
      mrl().POST('/api/v1/projects/{prj}/benchmarks', { path: { prj }, body }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['benchmarks', prj] }),
  });
}

export function useCreateVersion(bm: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: BenchmarkSpec) =>
      mrl().POST('/api/v1/benchmarks/{bm}/versions', { path: { bm }, body }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['benchmark', bm] }),
  });
}

export function useStartPreview(prj: string) {
  return useMutation({
    mutationFn: (body: Schemas['BenchmarkPreviewRequest']) =>
      mrl().POST('/api/v1/projects/{prj}/benchmark-previews', { path: { prj }, body }),
  });
}

/** Polls a preview until its job ended. */
export function usePreview(job: string | undefined) {
  return useQuery({
    queryKey: ['benchmark-preview', job ?? ''],
    enabled: Boolean(job),
    queryFn: () => mrl().GET('/api/v1/benchmark-previews/{job}', { path: { job: job ?? '' } }),
    refetchInterval: (q) =>
      q.state.data && ['COMPLETED', 'FAILED', 'CANCELLED', 'REJECTED'].includes(q.state.data.state)
        ? false
        : 2_000,
  });
}

/** What a preview report holds (`mrl-benchmark-report/1`, preview mode). */
export interface PreviewReport {
  passed?: boolean;
  message?: string;
  columns?: string[];
  rows?: Record<string, unknown>[];
  suggested?: Record<string, string>;
  /** With a mapping: each of the first rows as an `eval.v1` item, or why it can't be. */
  mapped?: { row: number; record?: Record<string, unknown>; problem?: string }[];
}

export function previewReport(p: Preview | undefined): PreviewReport | null {
  return (p?.report as PreviewReport | null | undefined) ?? null;
}
