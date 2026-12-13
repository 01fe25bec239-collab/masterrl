import { test } from 'vitest';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, readFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createHash } from 'node:crypto';
import { AppImageUpdater } from 'electron-updater/out/AppImageUpdater.js';
import { protectImage } from './appimage.js';

test('the installed image always survives a failed move or a bad download', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'mrl-image-'));
  t.onTestFinished(() => rmSync(root, { recursive: true, force: true }));
  const image = join(root, 'installed.AppImage');
  const download = join(root, 'candidate.AppImage');
  const hash = createHash('sha512').update('new').digest('base64');
  const updater = {
    installerPath: download,
    downloadedUpdateHelper: { downloadedFileInfo: { sha512: hash } },
    doInstall: AppImageUpdater.prototype.doInstall,
  };
  const old = process.env.APPIMAGE;
  t.onTestFinished(() => {
    if (old === undefined) delete process.env.APPIMAGE;
    else process.env.APPIMAGE = old;
  });
  process.env.APPIMAGE = image;
  let relaunch;
  protectImage(updater, image, (path) => (relaunch = path));
  writeFileSync(image, 'old');
  for (const value of [null, 'incomplete']) {
    if (value) writeFileSync(download, value);
    assert.throws(() => updater.doInstall({ isForceRunAfter: true }));
    assert.equal(readFileSync(image, 'utf8'), 'old');
    assert.equal(relaunch, undefined);
  }
  writeFileSync(download, 'new');
  assert.equal(updater.doInstall({ isForceRunAfter: true }), true);
  assert.equal(readFileSync(image, 'utf8'), 'new');
  assert.equal(readFileSync(image + '.previous', 'utf8'), 'old');
  assert.equal(relaunch, image);
});
