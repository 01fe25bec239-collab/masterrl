import type { ComponentType } from 'react';

/** A page without its own nav entry, like a detail page. */
export interface PageRoute {
  /** Route path with params, e.g. `/machines/$machineId` (read them with `useParams({ strict: false })`). */
  path: `/${string}`;
  /** The page, code-split. */
  load: () => Promise<{ default: ComponentType }>;
}

/**
 * One entry per page (append-only, README §3.3). Example:
 *   { path: '/machines/$machineId', load: () => import('../features/machines/MachinePage') },
 */
export const pageRoutes: readonly PageRoute[] = [
  // <mrl:entries P31> P31 entries go right below this line.
  // <mrl:entries P32> P32 entries go right below this line.
  { path: '/evals/$evaluationId', load: () => import('../features/evals/EvaluationPage') },
  { path: '/benchmarks/$benchmarkId', load: () => import('../features/benchmarks/BenchmarkPage') },
  // <mrl:entries P33> P33 entries go right below this line.
  { path: '/machines/$machineId', load: () => import('../features/machines/MachinePage') },
  // <mrl:entries P34> P34 entries go right below this line.
  { path: '/lineage/$id', load: () => import('../features/lineage/LineagePage') },
  { path: '/dataset-versions/$id', load: () => import('../features/datasets/VersionPage') },
  { path: '/datasets/$id', load: () => import('../features/datasets/DatasetPage') },
  { path: '/model-versions/$id', load: () => import('../features/models/VersionPage') },
  { path: '/models/$id', load: () => import('../features/models/ModelPage') },
  // <mrl:entries P35> P35 entries go right below this line.
  // <mrl:entries P36> P36 entries go right below this line.
  { path: '/runs/new', load: () => import('../routes/runs/new') },
  { path: '/runs/compare', load: () => import('../features/compare/ComparePage') },
  // <mrl:entries P37> P37 entries go right below this line.
  // <mrl:entries P38> P38 entries go right below this line.
  // <mrl:entries P39> P39 entries go right below this line.
  { path: '/feedback/$id', load: () => import('../features/feedback/FeedbackTaskPage') },
  // <mrl:entries P40> P40 entries go right below this line.
  // <mrl:entries P41> P41 entries go right below this line.
  { path: '/rewards/$id', load: () => import('../routes/rewards/policy') },
  // <mrl:entries P42> P42 entries go right below this line.
  // <mrl:entries P43> P43 entries go right below this line.
  { path: '/team/join/$payload/$signature', load: () => import('../features/team/TeamPage') },
  // <mrl:entries P44> P44 entries go right below this line.
  // <mrl:entries P45> P45 entries go right below this line.
  { path: '/playground/$runId', load: () => import('../features/playground/PlaygroundPage') },
  // <mrl:entries P46> P46 entries go right below this line.
  // <mrl:entries P47> P47 entries go right below this line.
  // <mrl:entries P48> P48 entries go right below this line.
  // <mrl:entries P49> P49 entries go right below this line.
  { path: '/weight-lab/$id', load: () => import('../features/weightlab/WeightLab') },
  // <mrl:entries P50> P50 entries go right below this line.
];
