import { protectImage } from './appimage.js';
import { stableChannel } from './channel.js';
import { linkMlx } from './mlx.js';
import { agentConfigPath } from '../src/main/core/agent-config';
import { app, dialog, shell } from 'electron';
import { spawn } from 'node:child_process';
import { existsSync, writeFileSync } from 'node:fs';
import { safeTail } from './smoke-logs.js';
import { join, dirname } from 'node:path';
import { Updates as DesktopUpdates } from '../src/main/updates';
import { CoreSupervisor as DesktopSupervisor } from '../src/main/core/supervisor';
import { installedImage, remember, recover } from './recovery.js';

const manual =
  process.platform === 'darwin' && !existsSync(join(process.resourcesPath, 'legal', 'signed-mac'));
const downloads = 'https://github.com/01fe25bec239-collab/masterrl/releases/latest';

export class Updates extends DesktopUpdates {
  constructor(options) {
    super({
      ...options,
      updater: async () => {
        const updater = await options.updater();
        if (!process.env.MRL_UPDATE_FEED_URL) stableChannel(updater);
        if (process.platform === 'linux' && process.env.APPIMAGE) {
          const image = installedImage(join(app.getPath('userData'), 'core'), process.env.APPIMAGE);
          protectImage(updater, image, (execPath) => {
            // The local smoke launches the updated image under Playwright itself.
            if (!process.env.MRL_UPDATE_FEED_URL) app.relaunch({ execPath, args: [] });
          });
        }
        // The combined release feed describes complete installers only.
        updater.disableDifferentialDownload = true;
        return updater;
      },
    });
  }

  status() {
    const status = super.status();
    if (!manual || status.phase !== 'available') return status;
    return {
      phase: 'error',
      version: status.version,
      detail:
        'Download the new version from GitHub Releases. This unsigned Mac app cannot install updates automatically.',
    };
  }

  async check() {
    const result = await super.check();
    if (manual && result.phase === 'available') {
      const { response } = await dialog.showMessageBox({
        message: 'Download the new version of MasterRL',
        detail: 'This Mac app is unsigned. Back up your data before replacing it.',
        buttons: ['Open GitHub Releases', 'Cancel'],
        cancelId: 1,
        defaultId: 1,
      });
      if (response === 0) await shell.openExternal(downloads);
    }
    return this.status();
  }

  async install() {
    if (manual) return this.status();
    return super.install();
  }
}

export class CoreSupervisor extends DesktopSupervisor {
  constructor(options) {
    const dir = join(app.getPath('userData'), 'core');
    const version = app.getVersion();
    const bin = join(process.resourcesPath, 'bin');
    const original = join(bin, process.platform === 'win32' ? 'mrl-server.exe' : 'mrl-server');
    const image = process.platform === 'linux' && process.env.APPIMAGE;
    const desktop = image || process.execPath;
    const root =
      image ||
      (process.platform === 'darwin' ? join(process.resourcesPath, '../..') : dirname(desktop));
    const rollback = (tail) => {
      try {
        const previous = recover(dir, version, desktop, tail);
        if (previous === desktop) return;
        app.relaunch({ execPath: previous, args: [] });
      } catch (error) {
        dialog.showErrorBox('The database update failed', error.message);
      }
      app.exit(1);
    };
    super({
      ...options,
      launch: async () => {
        rollback();
        const launch = await options.launch();
        if (process.platform === 'darwin' && process.arch === 'arm64') {
          try {
            linkMlx(bin, agentConfigPath());
          } catch {
            console.warn(
              'Could not connect the MLX runtime. Check the agent settings and permissions.',
            );
          }
        }
        return {
          ...launch,
          program: original,
          env: {
            ...launch.env,
            MRL_PGBUNDLE__BIN_DIR: join(bin, 'postgres', 'bin'),
            MRL_MACHINES__AGENT_BUILDS: bin,
            MRL_TEAM__BUILDS: bin,
          },
        };
      },
      spawn: (file, args, opts) => {
        const child = spawn(file, args, opts);
        if (file === original) {
          let tail = '';
          child.stderr.setEncoding('utf8');
          child.stderr.on('data', (data) => {
            tail = (tail + data).slice(-16384);
          });
          child.once('close', (code) => {
            // The supervisor exposes only the error code. Keep the detail in the disposable smoke profile.
            if (code && process.env.MRL_SMOKE_LOGS === '1') {
              try {
                writeFileSync(join(app.getPath('userData'), 'core.log'), safeTail(tail), {
                  mode: 0o600,
                });
              } catch {
                console.warn('Could not save the smoke test core log.');
              }
            }
            if (code === 1) rollback(tail);
          });
        }
        return child;
      },
      onReady: (ep) => {
        options.onReady?.(ep);
        remember(dir, version, desktop, root);
      },
    });
  }
}
