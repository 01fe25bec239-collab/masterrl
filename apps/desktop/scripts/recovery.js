import {
  cpSync,
  mkdirSync,
  readFileSync,
  renameSync,
  writeFileSync,
  lstatSync,
  readdirSync,
  readlinkSync,
  rmSync,
  existsSync,
} from 'node:fs';
import { join, relative, basename, sep } from 'node:path';
import { createHash, randomUUID } from 'node:crypto';
import { hashFile } from './appimage.js';

function save(dir, info, name = 'last-good.json') {
  const temp = join(dir, randomUUID());
  writeFileSync(temp, JSON.stringify(info), { mode: 0o600, flush: true });
  renameSync(temp, join(dir, name));
}
function read(dir) {
  try {
    return JSON.parse(readFileSync(join(dir, 'last-good.json'), 'utf8'));
  } catch {
    return null;
  }
}

function digest(root) {
  const hash = createHash('sha256');
  function visit(file) {
    const stat = lstatSync(file);
    hash.update(JSON.stringify([relative(root, file), stat.mode]));
    if (stat.isDirectory()) for (const name of readdirSync(file).sort()) visit(join(file, name));
    else if (stat.isSymbolicLink()) hash.update(JSON.stringify(readlinkSync(file)));
    else hashFile(file, hash.update(String(stat.size) + '\n'));
  }
  visit(root);
  return hash.digest('hex');
}

// Copy app.asar as a single file. Electron otherwise treats it as a virtual directory.
function physicalFiles(action) {
  const before = process.noAsar;
  process.noAsar = true;
  try {
    return action();
  } finally {
    process.noAsar = before;
  }
}

export function remember(dir, version, program, root) {
  const old = read(dir);
  const readyAt = Date.now();
  const release = 'release-' + randomUUID();
  const folder = join(dir, release);
  try {
    if (old?.version === version && old.release) return save(dir, { ...old, readyAt });
    // The database now needs this version. Invalidate the old copy even if the disk is full.
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    rmSync(join(dir, 'last-good.json'), { force: true });
    save(dir, { version });
    if (/^release-[0-9a-f-]{36}$/.test(old?.release))
      rmSync(join(dir, old.release), { recursive: true, force: true });
    mkdirSync(folder, { mode: 0o700 });
    const copy = join(folder, basename(root));
    physicalFiles(() => {
      cpSync(root, copy, { recursive: true, verbatimSymlinks: true });
      const entry = join(basename(root), relative(root, program));
      const hash = digest(copy);
      if (hash !== digest(root)) throw Error();
      save(dir, { version, release, entry, hash, readyAt });
    });
  } catch {
    rmSync(folder, { recursive: true, force: true });
    console.warn('MasterRL could not save a recovery copy. Check free space before updating.');
    return;
  }
  rmSync(join(dir, 'failed.json'), { force: true });
}

// A recovered AppImage runs from the saved release. Updates still belong at the installed path.
export function installedImage(dir, image) {
  const old = read(dir);
  if (old?.release && image === join(dir, old.release, old.entry)) {
    if (!old.installed || old.installed === image)
      throw Error('Reopen the installed AppImage before updating.');
    return old.installed;
  }
  return image;
}

// Persist the failure separately so a missing or damaged copy cannot cause an update loop.
export function recover(dir, version, original, stderr) {
  const confirmed =
    stderr?.includes('MRL-INTERNAL-111') &&
    /; the database was put back from the backup [^\r\n]+\.dump(?:\r?\n|$)/.test(stderr);
  try {
    const marker = join(dir, 'failed.json');
    if (confirmed) {
      mkdirSync(dir, { recursive: true, mode: 0o700 });
      save(dir, version, 'failed.json');
    }
    if (!existsSync(marker) || JSON.parse(readFileSync(marker, 'utf8')) !== version)
      return original;
    const old = read(dir);
    if (!old?.release || old.version === version) throw Error();
    const folder = join(dir, old.release);
    const copy = join(folder, old.entry.split(sep)[0]);
    const program = join(folder, old.entry);
    if (!existsSync(program) || physicalFiles(() => digest(copy)) !== old.hash) throw Error();
    if (old.failed !== version || old.installed !== original)
      save(dir, { ...old, failed: version, installed: original });
    return program;
  } catch {
    throw Error(
      'The previous app is missing or damaged. Reinstall the previous version before opening your data. Keep your backups.',
    );
  }
}
