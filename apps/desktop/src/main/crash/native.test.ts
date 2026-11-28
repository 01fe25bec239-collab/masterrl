import { mkdtemp, mkdir, readdir, rm, utimes, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { NativeCrashes } from './native';
import { CrashReports } from './reports';

let dir: string;
beforeEach(async () => {
  dir = await mkdtemp(path.join(os.tmpdir(), 'mrl-native-'));
});
afterEach(async () => {
  await rm(dir, { recursive: true, force: true });
});

/** A minidump as Crashpad leaves it: raw memory, here with a prompt, a path and a key. */
async function dump(name: string): Promise<string> {
  const folder = path.join(dir, 'Crashpad', 'completed');
  await mkdir(folder, { recursive: true });
  const file = path.join(folder, name);
  await writeFile(file, 'MDMP\0prompt: my secret plan /Users/ada/keys sk-abcdefabcdefabcdef');
  return file;
}

function setup() {
  const reports = new CrashReports([path.join(dir, 'crash-reports')]);
  const native = new NativeCrashes(path.join(dir, 'Crashpad'), dir);
  return { reports, native };
}

describe('native crashes', () => {
  it('starts the crash reporter without uploads', () => {
    const start = vi.fn();
    setup().native.startReporter({ start });
    expect(start).toHaveBeenCalledWith({
      uploadToServer: false,
      compress: true,
      ignoreSystemCrashHandler: true,
    });
  });

  it('turns a crash of the last run into a report and deletes the minidump', async () => {
    const { reports, native } = setup();
    expect(await native.collect(reports, '1.2.3')).toBeNull();
    // Written within the first moments, with a file time just before the recorded start.
    const file = await dump('a.dmp');
    const early = new Date(Date.now() - 500);
    await utimes(file, early, early);
    // The process died: the next start finds its marker and the new minidump.
    const id = await native.collect(reports, '1.2.3');
    expect(id).toMatch(/^desktop-\d+-\d+$/);
    const list = await reports.list();
    expect(list.map((r) => [r.id, r.program, r.message])).toEqual([
      [id, 'desktop', 'The desktop app stopped unexpectedly.'],
    ]);
    const text = await reports.read(id ?? '');
    for (const leak of ['MDMP', 'secret', '/Users', 'sk-', 'prompt', dir]) {
      expect(text).not.toContain(leak);
    }
    expect(await readdir(path.join(dir, 'Crashpad', 'completed'))).toEqual([]);
  });

  it('reports nothing after a normal quit, and drops old minidumps', async () => {
    const { reports, native } = setup();
    await native.collect(reports, '1.2.3');
    native.quitNormally();
    // A helper process crashed earlier (already reported when it happened).
    await dump('helper.dmp');
    expect(await native.collect(reports, '1.2.3')).toBeNull();
    expect(await reports.list()).toEqual([]);
    expect(await readdir(path.join(dir, 'Crashpad', 'completed'))).toEqual([]);
  });
});
