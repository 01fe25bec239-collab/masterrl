import { mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { readdir, readFile, rm, stat } from 'node:fs/promises';
import path from 'node:path';
import type { CrashReports } from './reports';

/** How far a file's time may lag `Date.now()`. */
const CLOCK_SLACK_MS = 2000;

/** The part of Electron's `crashReporter` this uses. */
export interface NativeCrashReporter {
  start(options: {
    uploadToServer: boolean;
    compress: boolean;
    ignoreSystemCrashHandler: boolean;
  }): void;
}

/** Minidump files under the crash dumps folder (Crashpad's `completed/`, `pending/`, …). */
async function dumps(dir: string, depth = 2): Promise<string[]> {
  let entries: import('node:fs').Dirent[];
  try {
    entries = await readdir(dir, { withFileTypes: true });
  } catch {
    return [];
  }
  const out: string[] = [];
  for (const e of entries) {
    const full = path.join(dir, e.name);
    if (e.isDirectory() && depth > 0) out.push(...(await dumps(full, depth - 1)));
    else if (e.isFile() && e.name.endsWith('.dmp')) out.push(full);
  }
  return out;
}

/**
 * Native crashes of the app's main process (a crash in Electron or Node itself, where no
 * JavaScript runs any more). Chromium's crash reporter writes a minidump locally and never
 * uploads it; a marker file says the app is running and is removed on a normal quit. On the
 * next start, a marker left behind together with a new minidump becomes a crash report like
 * the others: program, version, OS, time and a fixed message. The minidumps hold raw memory
 * (which can include prompts, paths or keys), so they are deleted, never listed or shared.
 */
export class NativeCrashes {
  private readonly marker: string;

  constructor(
    /** Electron's crash dumps folder (`app.getPath('crashDumps')`). */
    private readonly dumpDir: string,
    /** A folder of the app's own (its user data). */
    stateDir: string,
  ) {
    this.marker = path.join(stateDir, 'desktop-running.json');
  }

  /**
   * Starts the local-only crash reporter. Call before the app is ready. Crashes are not
   * handed to the system's crash reporter either (it may send them on, e.g. to Apple).
   */
  startReporter(reporter: NativeCrashReporter): void {
    reporter.start({ uploadToServer: false, compress: true, ignoreSystemCrashHandler: true });
  }

  /**
   * Reports a native crash of the previous run, if there was one, and deletes the minidumps.
   * Then marks this run as running. Returns the new report's id.
   */
  async collect(reports: CrashReports, version: string): Promise<string | null> {
    let startedAt: number | null = null;
    try {
      const m = JSON.parse(await readFile(this.marker, 'utf8')) as { startedAt?: unknown };
      if (typeof m.startedAt === 'number') startedAt = m.startedAt;
    } catch {
      // No marker: the previous run quit normally (or this is the first run).
    }
    let newest = 0;
    for (const file of await dumps(this.dumpDir)) {
      try {
        const at = (await stat(file)).mtimeMs;
        // File times can lag the clock a little (coarse kernel clocks); older minidumps were
        // deleted by the previous start anyway.
        if (startedAt !== null && at >= startedAt - CLOCK_SLACK_MS) newest = Math.max(newest, at);
      } catch {
        // gone meanwhile
      }
      await rm(file, { force: true });
    }
    let id: string | null = null;
    if (newest > 0) {
      id = await reports.write('desktop', {
        version,
        time: new Date(newest).toISOString(),
        message: 'The desktop app stopped unexpectedly.',
      });
    }
    this.markRunning();
    return id;
  }

  private markRunning(): void {
    mkdirSync(path.dirname(this.marker), { recursive: true, mode: 0o700 });
    writeFileSync(this.marker, JSON.stringify({ startedAt: Date.now() }), { mode: 0o600 });
  }

  /** A normal quit: nothing to report next time. */
  quitNormally(): void {
    rmSync(this.marker, { force: true });
  }
}
