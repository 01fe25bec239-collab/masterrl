import { createHash, randomUUID } from 'node:crypto';
import {
  openSync,
  readSync,
  closeSync,
  copyFileSync,
  renameSync,
  fsyncSync,
  chmodSync,
  rmSync,
  constants,
} from 'node:fs';
import { isAbsolute } from 'node:path';

export function hashFile(path, hash = createHash('sha512')) {
  const fd = openSync(path, 'r');
  try {
    const chunk = Buffer.allocUnsafe(1024 * 1024);
    for (;;) {
      const n = readSync(fd, chunk);
      if (!n) return hash;
      hash.update(chunk.subarray(0, n));
    }
  } finally {
    closeSync(fd);
  }
}

// BaseUpdater still owns download, readiness and quit. Only replace its destructive move.
export function protectImage(updater, image, relaunch) {
  if (!isAbsolute(image)) throw Error('Open the installed AppImage from its full path.');
  updater.doInstall = ({ isForceRunAfter }) => {
    const stage = image + '.' + randomUUID();
    const previous = stage + '.previous';
    try {
      const expected = updater.downloadedUpdateHelper.downloadedFileInfo.sha512;
      copyFileSync(updater.installerPath, stage, constants.COPYFILE_EXCL);
      if (!expected || hashFile(stage).digest('base64') !== expected)
        throw Error('The update checksum did not match. Download the update again.');
      chmodSync(stage, 0o755);
      const fd = openSync(stage, 'r');
      try {
        fsyncSync(fd);
      } finally {
        closeSync(fd);
      }
      copyFileSync(image, previous, constants.COPYFILE_EXCL);
      renameSync(previous, image + '.previous');
      renameSync(stage, image);
    } finally {
      rmSync(stage, { force: true });
      rmSync(previous, { force: true });
    }
    if (isForceRunAfter) relaunch(image);
    return true;
  };
}
