import { copyFileSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join, basename } from 'node:path';
import { createHash, randomUUID } from 'node:crypto';

function save(dir, info) {
  const temp = join(dir, randomUUID());
  writeFileSync(temp, JSON.stringify(info), { mode: 0o600, flush: true });
  renameSync(temp, join(dir, 'last-good.json'));
}

function read(dir) {
  try {
    return JSON.parse(readFileSync(join(dir, 'last-good.json'), 'utf8'));
  } catch {
    return null;
  }
}

const digest = (file) => createHash('sha256').update(readFileSync(file)).digest('hex');

// Keep only the last healthy core. A partial copy can never be selected.
export function remember(dir, version, original) {
  const target = join(dir, basename(original));
  const old = read(dir);
  if (old?.version === version && !old.failed) return;
  try {
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    const temp = join(dir, randomUUID());
    copyFileSync(original, temp);
    const hash = digest(temp);
    renameSync(temp, target);
    save(dir, { version, hash });
  } catch {
    console.warn('MasterRL could not save a recovery copy. Check free space before updating.');
  }
}

// P11 emits the recovery confirmation only after pg_restore succeeds. A crash, an unrelated
// startup failure or a failed restore must never trigger a downgrade.
export function recover(dir, version, original, stderr) {
  const old = read(dir);
  if (!old || old.version === version) return original;
  const confirmed =
    stderr?.includes('MRL-INTERNAL-111') &&
    /; the database was put back from the backup [^\r\n]+\.dump(?:\r?\n|$)/.test(stderr);
  if (old.failed !== version && !confirmed) return original;
  const target = join(dir, basename(original));
  try {
    if (digest(target) !== old.hash) return original;
    if (old.failed !== version) save(dir, { ...old, failed: version });
    return target;
  } catch {
    return original;
  }
}
