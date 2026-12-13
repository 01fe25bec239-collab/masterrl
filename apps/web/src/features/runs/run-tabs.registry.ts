import type { ComponentType } from 'react';
import type { Level } from '@mrl/ui';

export interface RunTabProps {
  runId: string;
}

/** A tab on the run detail page (Doc 10 §4.11: Overview, Metrics, Logs, Checkpoints…). */
export interface RunTab {
  /** Stable kebab-case id; also the `?tab=` value. */
  id: string;
  label: string;
  /** Tabs are shown in ascending order. */
  order: number;
  /** `advanced` hides the tab in Beginner mode. */
  level?: Level;
  load: () => Promise<{ default: ComponentType<RunTabProps> }>;
}

/**
 * One entry per feature (append-only, README §3.3). Example:
 *   { id: 'logs', label: 'Logs', order: 30, load: () => import('./tabs/LogsTab') },
 */
export const runTabs: readonly RunTab[] = [
  // <mrl:entries P31> P31 entries go right below this line.
  // <mrl:entries P32> P32 entries go right below this line.
  {
    id: 'evaluations',
    label: 'Evaluations',
    order: 60,
    load: () => import('../evals/RunEvaluationsTab'),
  },
  // <mrl:entries P33> P33 entries go right below this line.
  // <mrl:entries P34> P34 entries go right below this line.
  { id: 'lineage', label: 'Lineage', order: 80, load: () => import('../lineage/RunLineage') },
  // <mrl:entries P35> P35 entries go right below this line.
  // <mrl:entries P36> P36 entries go right below this line.
  {
    id: 'overview',
    label: 'Overview',
    order: 10,
    load: () => import('./RunTabs').then((module) => ({ default: module.Overview })),
  },
  {
    id: 'metrics',
    label: 'Metrics',
    order: 20,
    load: () => import('./RunTabs').then((module) => ({ default: module.Metrics })),
  },
  {
    id: 'samples',
    label: 'Samples',
    order: 30,
    load: () => import('./RunTabs').then((module) => ({ default: module.Samples })),
  },
  {
    id: 'logs',
    label: 'Logs',
    order: 40,
    load: () => import('./RunTabs').then((module) => ({ default: module.Logs })),
  },
  {
    id: 'checkpoints',
    label: 'Checkpoints',
    order: 50,
    load: () => import('./RunTabs').then((module) => ({ default: module.Checkpoints })),
  },
  {
    id: 'timeline',
    label: 'Timeline',
    order: 65,
    load: () => import('./RunTabs').then((module) => ({ default: module.Timeline })),
  },
  {
    id: 'config',
    label: 'Config',
    order: 70,
    load: () => import('./RunTabs').then((module) => ({ default: module.Config })),
  },
  {
    id: 'resources',
    label: 'Resources',
    order: 75,
    load: () => import('./RunTabs').then((module) => ({ default: module.Resources })),
  },
  // <mrl:entries P37> P37 entries go right below this line.
  { id: 'safety', label: 'Safety', order: 90, load: () => import('../safety/SafetyTab') },
  // <mrl:entries P38> P38 entries go right below this line.
  // <mrl:entries P39> P39 entries go right below this line.
  // <mrl:entries P40> P40 entries go right below this line.
  // <mrl:entries P41> P41 entries go right below this line.
  { id: 'rl', label: 'RL', order: 25, load: () => import('../rl/RlTab') },
  // <mrl:entries P42> P42 entries go right below this line.
  // <mrl:entries P43> P43 entries go right below this line.
  // <mrl:entries P44> P44 entries go right below this line.
  // <mrl:entries P45> P45 entries go right below this line.
  // <mrl:entries P46> P46 entries go right below this line.
  // <mrl:entries P47> P47 entries go right below this line.
  // <mrl:entries P48> P48 entries go right below this line.
  // <mrl:entries P49> P49 entries go right below this line.
  // <mrl:entries P50> P50 entries go right below this line.
];
