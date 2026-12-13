import type { ComponentType } from 'react';
import type { Level } from '@mrl/ui';

/** A section on the Engines page, below the engines and what they can do. */
export interface EnginesSlot {
  /** Stable kebab-case id. */
  id: string;
  title: string;
  /** Sections are shown in ascending order. */
  order: number;
  /** `advanced` hides the section in Beginner mode. */
  level?: Level;
  load: () => Promise<{ default: ComponentType }>;
}

/**
 * One entry per feature (append-only, README §3.3). Example:
 *   { id: 'install', title: 'Add an engine', order: 10, load: () => import('./slots/Install') },
 */
export const enginesSlots: readonly EnginesSlot[] = [
  // <mrl:entries P47> P47 entries go right below this line.
  {
    id: 'install',
    title: 'Add an engine',
    order: 20,
    level: 'advanced',
    load: () => import('./install/Install'),
  },
  { id: 'matrix', title: 'Hardware support', order: 10, load: () => import('./install/Matrix') },
];
