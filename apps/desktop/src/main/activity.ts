import type { CoreClient } from './core/client';

/** A job on or getting a machine (`GET /desktop/activity` → `running`). */
export interface RunningJob {
  job_id: string;
  run_id?: string | null;
  name: string;
  state: string;
}

/** A job that finished, failed, was cancelled or paused. */
export interface JobChange extends RunningJob {
  state_version: number;
  at: string;
}

interface Activity {
  cursor: string;
  training_active: boolean;
  running: RunningJob[];
  changes: JobChange[];
}

export interface ActivityOptions {
  core: CoreClient;
  everyMs?: number;
  /** The jobs to show in the tray. */
  onRunning: (jobs: RunningJob[]) => void;
  /** A change to tell the person about (each `(job, state_version)` once). */
  onChange: (change: JobChange) => void;
  /** Training on this core started or stopped. */
  onTraining: (active: boolean) => void;
}

/** How many shown changes are remembered (enough for the core's overlap window). */
const REMEMBER = 500;

/**
 * Polls the core's activity while it is ready. The first answer only marks recent changes as
 * seen; later ones report each change once, even when the core repeats it (overlap window,
 * replays after a reconnect).
 */
export class ActivityMonitor {
  private cursor: string | undefined;
  private seen = new Set<string>();
  private approvals = new Set<string>();
  private checkingApprovals = false;
  private primed = false;
  private timer: NodeJS.Timeout | null = null;
  private busy = false;
  private training = false;
  private generation = 0;

  constructor(private readonly o: ActivityOptions) {}

  start(): void {
    if (this.timer) return;
    const poll = () => {
      void this.tick();
      if (!this.checkingApprovals) {
        this.checkingApprovals = true;
        void this.pollApprovals().finally(() => {
          this.checkingApprovals = false;
        });
      }
    };
    poll();
    this.timer = setInterval(poll, this.o.everyMs ?? 5000);
  }

  /** Retain the last known training state while the core reconnects. */
  stop({ reconnecting = false } = {}): void {
    this.generation++;
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    if (!reconnecting) this.setTraining(false);
    this.o.onRunning([]);
  }

  private setTraining(active: boolean): void {
    if (active === this.training) return;
    this.training = active;
    this.o.onTraining(active);
  }

  /** Poll open alerts independently, including when no renderer is mounted. */
  async pollApprovals(): Promise<void> {
    const generation = this.generation;
    type Alert = { id: string; code: string; state: string; fired_at: string };
    let path: `/api/${string}` | '' = '/api/v1/alerts?state=OPEN&scope_kind=system&limit=200';
    const open = new Set<string>();
    const load = (url: `/api/${string}`) =>
      this.o.core.call<{ items: Alert[]; next_cursor?: string }>('GET', url);
    while (path) {
      const page: Awaited<ReturnType<typeof load>> = await load(path);
      if (generation !== this.generation || !page.ok) return;
      for (const alert of page.value.items) {
        if (alert.code !== 'experiment.approval' || alert.state !== 'OPEN') continue;
        open.add(alert.id);
        if (this.approvals.has(alert.id)) continue;
        this.approvals.add(alert.id);
        this.o.onChange({
          job_id: alert.id,
          state_version: 1,
          name: 'Weight Lab',
          state: 'APPROVAL',
          at: alert.fired_at,
        });
      }
      const next: string | undefined = page.value.next_cursor;
      path = next
        ? `/api/v1/alerts?state=OPEN&scope_kind=system&limit=200&cursor=${encodeURIComponent(next)}`
        : '';
    }
    this.approvals = open;
  }

  /** One poll. Public for tests. */
  async tick(): Promise<void> {
    if (this.busy) return;
    this.busy = true;
    const generation = this.generation;
    try {
      const q = this.cursor ? `?since=${encodeURIComponent(this.cursor)}` : '';
      const r = await this.o.core.call<Activity>('GET', `/api/v1/desktop/activity${q}`);
      if (generation !== this.generation) return;
      if (!r.ok) {
        // A cursor the core can't read (from an older version): start over from now.
        if (r.failure.code === 'MRL-VAL-005') this.cursor = undefined;
        return;
      }
      const a = r.value;
      this.cursor = a.cursor;
      this.setTraining(a.training_active);
      this.o.onRunning(a.running);
      for (const c of a.changes) {
        const key = `${c.job_id}:${String(c.state_version)}`;
        if (this.seen.has(key)) continue;
        this.seen.add(key);
        if (this.primed) this.o.onChange(c);
      }
      while (this.seen.size > REMEMBER) {
        const oldest = this.seen.values().next().value;
        if (oldest === undefined) break;
        this.seen.delete(oldest);
      }
      this.primed = true;
    } finally {
      this.busy = false;
    }
  }
}

/** Notification text for a change, in plain words. */
export function describeChange(c: JobChange): { title: string; body: string } {
  switch (c.state) {
    case 'APPROVAL':
      return { title: 'Weight Lab', body: 'An experiment needs your approval.' };
    case 'COMPLETED':
      return { title: 'Training finished', body: `${c.name} finished.` };
    case 'FAILED':
      return {
        title: 'Training stopped with an error',
        body: `${c.name} failed. Open MasterRL to see why.`,
      };
    case 'PAUSED':
      return { title: 'Training paused', body: `${c.name} is paused.` };
    default:
      return { title: 'Training cancelled', body: `${c.name} was cancelled.` };
  }
}
