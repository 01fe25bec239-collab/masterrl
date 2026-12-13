import type { ComponentType } from 'react';
import type { Level } from '@mrl/ui';

export interface MachinePanelProps {
  /** `node_…` id. */
  machineId: string;
}

/** A panel on the machine (compute node) detail page: GPUs, health, enrollment… */
export interface MachinePanel {
  /** Stable kebab-case id. */
  id: string;
  title: string;
  /** Panels are shown in ascending order. */
  order: number;
  /** `advanced` hides the panel in Beginner mode. */
  level?: Level;
  load: () => Promise<{ default: ComponentType<MachinePanelProps> }>;
}

/**
 * One entry per feature (append-only, README §3.3). Example:
 *   { id: 'gpus', title: 'GPUs', order: 10, load: () => import('./panels/GpusPanel') },
 */
export const machinePanels: readonly MachinePanel[] = [
  // P33: live use, running work, the Environment and Link Doctors, WSL2 networking.
  { id: 'live', title: 'Live use', order: 10, load: () => import('./panels/LivePanel') },
  {
    id: 'attempts',
    title: 'Running work',
    order: 20,
    load: () => import('./panels/AttemptsPanel'),
  },
  {
    id: 'doctor',
    title: 'Environment Doctor',
    order: 30,
    load: () => import('./panels/DoctorPanel'),
  },
  { id: 'link', title: 'Link Doctor', order: 40, load: () => import('./panels/LinkChecksPanel') },
  {
    id: 'wsl',
    title: 'WSL2 networking',
    order: 50,
    level: 'advanced',
    load: () => import('./panels/WslPanel'),
  },
  // <mrl:entries P37> P37 entries go right below this line.
  { id: 'guardian', title: 'Guardian', order: 60, load: () => import('../guardian/GuardianPanel') },
  // <mrl:entries P40> P40 entries go right below this line.
  // <mrl:entries P44> P44 entries go right below this line.
  // <mrl:entries P45> P45 entries go right below this line.
  // <mrl:entries P47> P47 entries go right below this line.
  // <mrl:entries P48> P48 entries go right below this line.
];
