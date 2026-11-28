import { mkdir, readdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import * as z from 'zod/mini';
import type { CrashSummary } from '../ipc.registry';

/** Format tag shared with the core's and agent's reports. */
export const SCHEMA = 'mrl-crash/v1';
/** Where crash reports become GitHub issues (opened for the person to review and send). */
export const ISSUES_URL = 'https://github.com/01fe25bec239-collab/masterrl/issues/new';
/** Reports kept per program. */
export const KEEP = 20;

const reportSchema = z.object({
  schema: z.literal(SCHEMA),
  program: z.string().check(z.maxLength(40)),
  version: z.string().check(z.maxLength(64)),
  commit: z.optional(z.string().check(z.maxLength(64))),
  os: z.string().check(z.maxLength(32)),
  arch: z.string().check(z.maxLength(32)),
  time: z.string().check(z.maxLength(40)),
  thread: z.optional(z.string()),
  message: z.string(),
  location: z.optional(z.string()),
  frames: z.optional(z.array(z.string())),
});
export type CrashReport = z.output<typeof reportSchema>;

const ID = /^[a-z][a-z0-9-]{0,40}-\d{1,16}-\d{1,10}$/;

/** Same default state directory as the agent's crash hook. */
export function agentCrashFolder(
  platform = process.platform,
  env: NodeJS.ProcessEnv = process.env,
): string | undefined {
  if (env.MRL_CRASH_DIR) return env.MRL_CRASH_DIR;
  if (platform === 'win32') {
    return env.LOCALAPPDATA && path.win32.join(env.LOCALAPPDATA, 'MasterRL', 'crash-reports');
  }
  if (platform === 'darwin') {
    return (
      env.HOME && path.posix.join(env.HOME, 'Library/Application Support/MasterRL/crash-reports')
    );
  }
  const state = env.XDG_STATE_HOME || (env.HOME && path.posix.join(env.HOME, '.local/state'));
  return state && path.posix.join(state, 'masterrl', 'crash-reports');
}

/** Reduce old and new reports to fields whose values come from the program. */
function scrub(r: CrashReport): CrashReport {
  const program = ['desktop', 'mrl-server', 'mrl-agent'].includes(r.program)
    ? r.program
    : 'unknown';
  return {
    schema: SCHEMA,
    program,
    version: /^\d+\.\d+\.\d+([+-][a-z0-9.-]+)?$/i.test(r.version) ? r.version : 'unknown',
    commit: r.commit && /^[a-f0-9]{7,40}$/i.test(r.commit) ? r.commit : undefined,
    os: ['darwin', 'macos', 'linux', 'windows'].includes(r.os) ? r.os : 'unknown',
    arch: ['x64', 'arm64', 'x86_64', 'aarch64', 'x86'].includes(r.arch) ? r.arch : 'unknown',
    time: /^\d{4}-\d{2}-\d{2}T[0-9:.]+Z$/.test(r.time) ? r.time : 'unknown',
    message:
      program === 'desktop' ? 'The desktop app stopped unexpectedly.' : 'A Rust process panicked.',
    location: r.location && /^[a-z0-9_-]+\.rs:\d+$/i.test(r.location) ? r.location : undefined,
  };
}

/**
 * The crash reports on this computer: the app's own folder (where the app's and the core's
 * reports go) and the agent's default folder. Nothing here is ever uploaded.
 */
export class CrashReports {
  constructor(
    /** The app's folder, first; reports are written here. */
    private readonly folders: readonly string[],
  ) {}

  /** Where the app (and the core it starts) writes reports. */
  get folder(): string {
    return this.folders[0] ?? '';
  }

  private async find(id: string): Promise<string | null> {
    if (!ID.test(id)) return null;
    for (const dir of this.folders) {
      const file = path.join(dir, `${id}.json`);
      try {
        await readFile(file, { flag: 'r' });
        return file;
      } catch {
        // not in this folder
      }
    }
    return null;
  }

  private async load(file: string): Promise<CrashReport | null> {
    try {
      const raw = await readFile(file, 'utf8');
      if (raw.length > 512_000) return null;
      const r = reportSchema.safeParse(JSON.parse(raw));
      return r.success ? scrub(r.data) : null;
    } catch {
      return null;
    }
  }

  /** Newest first. Files that aren't reports are skipped. */
  async list(): Promise<CrashSummary[]> {
    const out: (CrashSummary & { at: number })[] = [];
    const seen = new Set<string>();
    for (const dir of this.folders) {
      let names: string[] = [];
      try {
        names = await readdir(dir);
      } catch {
        continue;
      }
      for (const name of names) {
        const id = name.replace(/\.json$/, '');
        if (!name.endsWith('.json') || !ID.test(id) || seen.has(id)) continue;
        const r = await this.load(path.join(dir, name));
        if (!r) continue;
        seen.add(id);
        const at = Date.parse(r.time);
        out.push({ id, program: r.program, time: r.time, message: r.message, at });
      }
    }
    out.sort((a, b) => b.at - a.at || b.id.localeCompare(a.id));
    return out.map((s) => ({ id: s.id, program: s.program, time: s.time, message: s.message }));
  }

  /** The report as text to copy or share. */
  async read(id: string): Promise<string> {
    const file = await this.find(id);
    const r = file ? await this.load(file) : null;
    if (!r) throw new Error('This crash report is gone. Refresh the list.');
    return JSON.stringify(r, null, 2);
  }

  async delete(id: string): Promise<boolean> {
    const file = await this.find(id);
    if (!file) return false;
    await rm(file, { force: true });
    return true;
  }

  /** The issue form receives only the report reviewed in the desktop app. */
  async issueUrl(id: string): Promise<string> {
    const url = new URL(ISSUES_URL);
    url.searchParams.set('title', 'MasterRL crash report');
    url.searchParams.set(
      'body',
      `What were you doing when it happened?\n\n\`\`\`json\n${await this.read(id)}\n\`\`\``,
    );
    return url.href;
  }

  /** Writes a report of the app itself (main process or a window), redacted. */
  async write(
    program: string,
    fields: Pick<CrashReport, 'version' | 'message'> & Partial<CrashReport>,
  ): Promise<string> {
    const report: CrashReport = scrub({
      schema: SCHEMA,
      program,
      os: process.platform === 'win32' ? 'windows' : process.platform,
      arch: process.arch,
      time: new Date().toISOString(),
      ...fields,
    });
    await mkdir(this.folder, { recursive: true, mode: 0o700 });
    const id = `${program}-${String(Date.now()).padStart(13, '0')}-${String(process.pid)}`;
    const file = path.join(this.folder, `${id}.json`);
    const partial = path.join(this.folder, `.${id}.json.partial`);
    await writeFile(partial, JSON.stringify(report), { mode: 0o600 });
    await rename(partial, file);
    const mine = (await readdir(this.folder))
      .filter((n) => n.startsWith(`${program}-`) && n.endsWith('.json'))
      .sort();
    for (const old of mine.slice(0, Math.max(0, mine.length - KEEP))) {
      await rm(path.join(this.folder, old), { force: true });
    }
    return id;
  }
}
