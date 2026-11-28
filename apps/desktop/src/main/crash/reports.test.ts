import { mkdtempSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { agentCrashFolder, CrashReports, ISSUES_URL, KEEP } from './reports';

const report = (over: Record<string, unknown> = {}) =>
  JSON.stringify({
    schema: 'mrl-crash/v1',
    program: 'mrl-server',
    version: '0.1.0',
    os: 'macos',
    arch: 'aarch64',
    time: '2026-11-27T10:00:00Z',
    message: 'boom',
    frames: ['mrl_server::run'],
    ...over,
  });

describe('crash reports', () => {
  const setup = () => {
    const own = mkdtempSync(path.join(tmpdir(), 'mrl-crash-'));
    const agent = mkdtempSync(path.join(tmpdir(), 'mrl-crash-agent-'));
    return { own, agent, reports: new CrashReports([own, agent]) };
  };

  it('lists reports of every program newest first, skipping other files', async () => {
    const { own, agent, reports } = setup();
    writeFileSync(path.join(own, 'mrl-server-0000000000001-1.json'), report());
    writeFileSync(
      path.join(agent, 'mrl-agent-0000000000002-2.json'),
      report({ program: 'mrl-agent', time: '2026-11-27T11:00:00Z' }),
    );
    writeFileSync(path.join(own, 'notes.json'), '{}');
    writeFileSync(path.join(own, 'mrl-server-0000000000003-3.json'), '{"schema":"other"}');
    const list = await reports.list();
    expect(list.map((r) => r.id)).toEqual([
      'mrl-agent-0000000000002-2',
      'mrl-server-0000000000001-1',
    ]);
  });

  it('redacts a report again when reading it, whoever wrote it', async () => {
    const { own, reports } = setup();
    writeFileSync(
      path.join(own, 'mrl-server-0000000000001-1.json'),
      report({
        message: 'failed to parse prompt Please summarize the private memo',
        frames: ['at /home/ada'],
      }),
    );
    const text = await reports.read('mrl-server-0000000000001-1');
    expect(text).not.toMatch(/ada|private memo/);
    expect(text).toContain('A Rust process panicked.');
  });

  it.each(['../../etc/passwd', 'mrl-server-1-1/../x', 'MRL-1-1'])(
    'refuses ids that are not report names (%s)',
    async (id) => {
      const { reports } = setup();
      await expect(reports.read(id)).rejects.toThrow(/gone/);
      expect(await reports.delete(id)).toBe(false);
    },
  );

  it('writes its own reports privately, keeps the newest and deletes on request', async () => {
    const { own, reports } = setup();
    let last = '';
    for (let i = 0; i < KEEP + 2; i++) {
      last = await reports.write('desktop', { version: '1.0.0', message: `n ${String(i)}` });
      await new Promise((r) => setTimeout(r, 2));
    }
    const files = readdirSync(own).filter((n) => n.startsWith('desktop-'));
    expect(files).toHaveLength(KEEP);
    if (process.platform !== 'win32') {
      expect(statSync(path.join(own, `${last}.json`)).mode & 0o077).toBe(0);
    }
    expect(await reports.delete(last)).toBe(true);
    expect((await reports.list()).some((r) => r.id === last)).toBe(false);
  });

  it('uses the agent state directory', () => {
    expect(agentCrashFolder('linux', { HOME: '/home/ada' })).toBe(
      '/home/ada/.local/state/masterrl/crash-reports',
    );
    expect(agentCrashFolder('win32', { LOCALAPPDATA: 'C:\\Ada' })).toBe(
      'C:\\Ada\\MasterRL\\crash-reports',
    );
  });
  it('prefills the issue with only the safe report', async () => {
    const { own, reports } = setup();
    const id = 'mrl-server-0000000000001-1';
    writeFileSync(path.join(own, `${id}.json`), report({ message: 'private memo' }));
    const url = new URL(await reports.issueUrl(id));
    expect(url.origin + url.pathname).toBe(ISSUES_URL);
    expect(url.searchParams.get('body')).toContain('A Rust process panicked.');
    expect(url.href).not.toContain('private');
  });
});
