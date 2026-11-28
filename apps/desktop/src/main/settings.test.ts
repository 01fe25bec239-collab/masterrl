import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { expect, it } from 'vitest';
import { SettingsStore } from './settings';

it('keeps the committed settings and recovers after a failed write', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'mrl-settings-'));
  const file = path.join(dir, 'settings.json');
  try {
    const store = new SettingsStore(file);
    await mkdir(file);
    await expect(store.set({ closeToTray: false })).rejects.toThrow();
    expect(store.get().closeToTray).toBe(true);
    await rm(file, { recursive: true });
    await expect(store.set({ checkForUpdates: false })).resolves.toEqual({
      closeToTray: true,
      checkForUpdates: false,
    });
    expect(await new SettingsStore(file).load()).toEqual(store.get());
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
