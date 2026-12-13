import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { solo } from '../backup/core.mjs';

// The core's Cargo version may stay fixed across desktop releases.
function parts(version) {
  const m = /^(\d+)\.(\d+)\.(\d+)(?:-rc\.(\d+))?$/.exec(version);
  if (!m) throw Error('Expected a desktop release or release candidate version.');
  return [Number(m[1]), Number(m[2]), Number(m[3]), Number(m[4] ?? Infinity)];
}

function newer(version, previous) {
  const a = parts(version),
    b = parts(previous);
  const i = a.findIndex((n, i) => n !== b[i]);
  return i !== -1 && a[i] > b[i];
}

// Capture only IDs. Reconnect with the new API port after the installer restarts the core.
export async function verify(call, phase, file, metadata) {
  if (!file || !['before', 'after'].includes(phase))
    throw Error('Use before or after and a receipt path.');
  if (!metadata && !process.env.MRL_SECRET_FILE)
    throw Error('Set MRL_SECRET_FILE to the desktop launch-secret file.');
  const { version, failed } = JSON.parse(
    readFileSync(metadata ?? join(dirname(process.env.MRL_SECRET_FILE), 'last-good.json'), 'utf8'),
  );
  if (failed) throw Error('The desktop is in recovery. Reinstall the previous version.');
  parts(version);
  const state = await call('desktop/state');
  const jobs = (await call('desktop/activity')).running.filter((j) => j.state === 'RUNNING');
  if (phase === 'before') {
    if (!jobs.length) throw Error('Start a long training job first.');
    const prepared = await call('desktop/update/prepare', 'POST', undefined, 900000);
    if (
      !prepared.ready ||
      !prepared.backup ||
      !jobs.every((j) =>
        prepared.checkpoints.some(
          (c) => c.job_id === j.job_id && c.outcome === 'committed' && c.checkpoint_id,
        ),
      )
    )
      throw Error('Stop here. Check the backup and emergency checkpoints before upgrading.');
    writeFileSync(
      file,
      JSON.stringify({
        backup: prepared.backup,
        version,
        dataDir: state.data_dir,
        checkpoints: prepared.checkpoints.map((c) => c.checkpoint_id),
        jobs: jobs.map((j) => j.job_id),
      }),
      { flag: 'wx', mode: 0o600 },
    );
    console.log('Saved the upgrade receipt. Install the candidate and run after.');
  } else {
    const old = JSON.parse(readFileSync(file, 'utf8'));
    if (!newer(version, old.version))
      throw Error('Install a newer desktop version before checking the upgrade.');
    const backups = await call('desktop/backups');
    if (
      !state.data_dir ||
      state.data_dir !== old.dataDir ||
      !old.jobs?.length ||
      !old.jobs.every((id) => jobs.some((j) => j.job_id === id)) ||
      !backups.items.some((b) => b.name === old.backup)
    )
      throw Error('The original jobs or safety backup are missing. Check the run history.');
    console.log('Running jobs and backup preserved.', old.version, '→', version);
  }
}
if (import.meta.main) await verify(solo(), process.argv[2], process.argv[3]);
