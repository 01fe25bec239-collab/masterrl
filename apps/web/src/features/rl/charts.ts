import { z } from 'zod';
import type { Schemas } from '../../app/session';

const labels = new Map([
  ['rl/reward/mean', 'Mean reward'],
  ['rl/reward/normalized_mean', 'Normalized reward'],
  ['rl/reward/frac_zero_std_groups', 'Groups with identical scores'],
  ['rl/reward/failure_rate', 'Failed rewards'],
  ['rl/kl_ref', 'KL divergence'],
  ['rl/entropy', 'Entropy'],
  ['rl/clip_fraction', 'Clip fraction'],
  ['rl/completion/reward_length_spearman', 'Reward and length correlation'],
  ['reward/mean', 'Mean batch reward'],
  ['reward/min', 'Minimum reward'],
  ['reward/max', 'Maximum reward'],
  ['reward/std', 'Reward spread'],
  ['reward/zero_variance_frac', 'Groups with identical batch scores'],
]);

/** The trainer reports by step and the reward service by generation batch. */
export function metricLabel(name: string) {
  const component =
    /^rl\/reward\/component\/(.+)\/mean$/.exec(name) ?? /^reward\/component\/(.+)$/.exec(name);
  return component ? 'Component · ' + String(component[1]) : labels.get(name);
}

type Point = Pick<Schemas['MetricPointView'], 'x' | 'value' | 'n'>;
export function chartPoints(points: Point[]) {
  const values = new Map<number, Point>();
  for (const p of points) if (Number.isFinite(p.x) && Number.isFinite(p.value)) values.set(p.x, p);
  return [...values.values()].sort((a, b) => a.x - b.x);
}

function groupKey(s: Schemas['SampleView']) {
  return JSON.stringify([s.attempt_id, s.step, s.policy_version, s.group_id, s.prompt]);
}

/** Sample IDs can repeat in other prompts of the same batch. */
export function sampleKey(s: Schemas['SampleView']) {
  return JSON.stringify([groupKey(s), s.batch_id, s.sample_id]);
}

/** A retry can reuse a group or sample ID. Keep attempts, steps and policies distinct. */
export function groupSamples(samples: Schemas['SampleView'][]) {
  const groups = new Map<string, Map<string, Schemas['SampleView']>>();
  for (const sample of samples) {
    const key = groupKey(sample);
    const group = groups.get(key) ?? new Map<string, Schemas['SampleView']>();
    group.set(sampleKey(sample), sample);
    groups.set(key, group);
  }
  return [...groups]
    .map(([key, group]) => ({ key, rows: [...group.values()] }))
    .sort((a, b) => (b.rows[0]?.step ?? 0) - (a.rows[0]?.step ?? 0));
}

const base = z.object({ trainer_step: z.number() });
export const versionSummary = base.extend({
  policy_version: z.number(),
  state: z.string(),
  acked_workers: z.number(),
  abort_reason: z.string().optional(),
});
export const batchSummary = base.extend({
  batch_no: z.number(),
  policy_version_min: z.number(),
  policy_version_max: z.number(),
  n_prompts: z.number(),
  n_samples: z.number(),
  truncated_frac: z.number(),
});
