import type { ComponentType } from 'react';
import type { IconName, Level } from '@mrl/ui';

/** A page in the left nav. Its route, nav item, palette command and home card come from here. */
export interface NavEntry {
  /** Stable kebab-case id, e.g. `datasets`. */
  id: string;
  /** Plain words, e.g. "Datasets". */
  label: string;
  /** Route path, e.g. `/datasets`. */
  path: `/${string}`;
  icon: IconName;
  /** `project` pages sit under the project; `workspace` pages under the workspace heading. */
  section: 'project' | 'workspace';
  /** `advanced` hides the entry in Beginner mode. */
  level?: Level;
  /** Extra words the command palette should match. */
  keywords?: string[];
  /** The page, code-split. */
  load: () => Promise<{ default: ComponentType }>;
  /** Optional summary card on the home dashboard. */
  homeCard?: () => Promise<{ default: ComponentType }>;
}

/**
 * One entry per feature (append-only, README §3.3). Example:
 *   { id: 'datasets', label: 'Datasets', path: '/datasets', icon: 'file', section: 'project',
 *     load: () => import('../features/datasets/DatasetsPage') },
 */
export const navRegistry: readonly NavEntry[] = [
  // P30: your profile, sign-in and command-line tokens.
  {
    id: 'account',
    label: 'Account',
    path: '/account',
    icon: 'shield',
    section: 'workspace',
    keywords: ['profile', 'sign in', 'sign out', 'token', 'cli'],
    load: () => import('../features/account/AccountPage'),
  },
  // <mrl:entries P32> P32 entries go right below this line.
  // P32: the Evaluation Lab (suites, benchmarks, evaluations, promotion policy).
  {
    id: 'evals',
    label: 'Evaluation Lab',
    path: '/evals',
    icon: 'beaker',
    section: 'project',
    keywords: ['evaluate', 'benchmark', 'suite', 'test', 'promotion', 'compare'],
    load: () => import('../features/evals/EvalLabPage'),
  },
  // <mrl:entries P33> P33 entries go right below this line.
  {
    id: 'machines',
    label: 'Machines',
    path: '/machines',
    icon: 'grid',
    section: 'workspace',
    keywords: ['computer', 'gpu', 'ssh', 'add machine', 'doctor', 'link doctor', 'agent'],
    load: () => import('../features/machines/MachinesPage'),
  },
  {
    id: 'queue',
    label: 'Queue',
    path: '/queue',
    icon: 'list',
    section: 'workspace',
    keywords: ['waiting', 'jobs', 'position'],
    load: () => import('../features/queue/QueuePage'),
  },
  {
    id: 'engines',
    label: 'Engines',
    path: '/engines',
    icon: 'beaker',
    section: 'workspace',
    level: 'advanced',
    keywords: ['capabilities', 'methods', 'trl', 'mlx'],
    load: () => import('../features/engines/EnginesPage'),
  },
  // <mrl:entries P34> P34 entries go right below this line.
  {
    id: 'lineage',
    label: 'Lineage',
    path: '/lineage',
    icon: 'list',
    section: 'project',
    load: () => import('../features/lineage/LineagePage'),
  },
  {
    id: 'datasets',
    label: 'Dataset Studio',
    path: '/datasets',
    icon: 'file',
    section: 'project',
    load: () => import('../features/datasets/DatasetsPage'),
  },
  {
    id: 'models',
    label: 'Model Registry',
    path: '/models',
    icon: 'archive',
    section: 'project',
    load: () => import('../features/models/ModelsPage'),
  },
  // <mrl:entries P36> P36 entries go right below this line.
  {
    id: 'guided',
    label: 'Guided training',
    path: '/guided',
    icon: 'play',
    section: 'project',
    load: () => import('../routes/guided'),
  },
  {
    id: 'runs',
    label: 'Training runs',
    path: '/runs',
    icon: 'chart',
    section: 'project',
    load: () => import('../features/runs/RunsPage'),
  },
  {
    id: 'checkpoints',
    label: 'Checkpoints',
    path: '/checkpoints',
    icon: 'archive',
    section: 'project',
    load: () => import('../features/checkpoints/CheckpointsPage'),
  },
  // <mrl:entries P37> P37 entries go right below this line.
  {
    id: 'alerts',
    label: 'Alerts',
    path: '/alerts',
    icon: 'alert',
    section: 'workspace',
    load: () => import('../features/alerts/AlertsPage'),
  },
  // <mrl:entries P38> P38 entries go right below this line.
  // <mrl:entries P39> P39 entries go right below this line.
  {
    id: 'feedback',
    label: 'Feedback',
    path: '/feedback',
    icon: 'list',
    section: 'project',
    load: () => import('../features/feedback/FeedbackPage'),
  },
  // <mrl:entries P40> P40 entries go right below this line.
  // <mrl:entries P41> P41 entries go right below this line.
  {
    id: 'rewards',
    label: 'Reward Studio',
    path: '/rewards',
    icon: 'beaker',
    section: 'project',
    keywords: ['scoring', 'verifier', 'GRPO', 'judge'],
    load: () => import('../routes/rewards'),
  },
  // <mrl:entries P42> P42 entries go right below this line.
  // <mrl:entries P43> P43 entries go right below this line.
  {
    id: 'team',
    label: 'Team',
    path: '/team',
    icon: 'grid',
    section: 'workspace',
    keywords: ['members', 'invites', 'usage', 'GPU sharing'],
    load: () => import('../features/team/TeamPage'),
  },
  // <mrl:entries P44> P44 entries go right below this line.
  // <mrl:entries P45> P45 entries go right below this line.
  {
    id: 'playground',
    label: 'Playground',
    path: '/playground',
    icon: 'play',
    section: 'project',
    keywords: ['chat', 'compare', 'serve'],
    load: () => import('../features/playground/PlaygroundPage'),
  },
  // <mrl:entries P46> P46 entries go right below this line.
  {
    id: 'reward-agreement',
    label: 'Reward agreement',
    path: '/reward-agreement',
    icon: 'beaker',
    section: 'project',
    keywords: ['feedback rounds', 'judge', 'reward model'],
    load: () => import('../features/rewards/compare/ComparePage'),
  },
  // <mrl:entries P47> P47 entries go right below this line.
  // <mrl:entries P48> P48 entries go right below this line.
  // <mrl:entries P49> P49 entries go right below this line.
  // <mrl:entries P50> P50 entries go right below this line.
];
