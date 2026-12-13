import { createHash } from 'node:crypto';
import { readFileSync, mkdirSync, readlinkSync, symlinkSync, renameSync } from 'node:fs';
import { join, isAbsolute } from 'node:path';
import { homedir } from 'node:os';
import { parse } from 'smol-toml';

export function linkMlx(bin, config) {
  const project = join(bin, 'python/adapters/mrl-adapter-mlx');
  const hash = createHash('sha256')
    .update(readFileSync(join(project, 'uv.lock')))
    .digest('hex');
  let state = join(homedir(), 'Library/Application Support/MasterRL/agent');
  try {
    const custom = parse(readFileSync(config, 'utf8')).state_dir;
    if (custom && isAbsolute(custom)) state = custom;
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  const runtimes = join(state, 'runtimes');
  mkdirSync(runtimes, { recursive: true, mode: 0o700 });
  const target = join(runtimes, 'uv-sha256-' + hash);
  try {
    const previous = readlinkSync(target);
    if (
      previous === project ||
      !previous.endsWith('/Contents/Resources/bin/python/adapters/mrl-adapter-mlx')
    )
      return;
    const tmp = target + '.' + process.pid;
    symlinkSync(project, tmp);
    renameSync(tmp, target);
  } catch (error) {
    if (error.code === 'ENOENT') symlinkSync(project, target);
    else if (error.code !== 'EINVAL') throw error;
  }
}
