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
  const { version, failed, readyAt } = JSON.parse(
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
    const checkpoints = [];
    for (const job of jobs) {
      const id = prepared.checkpoints.find(
        (c) => c.job_id === job.job_id && c.outcome === 'committed',
      ).checkpoint_id;
      const saved = await call('checkpoints/' + encodeURIComponent(id));
      if (
        !job.run_id ||
        saved.run_id !== job.run_id ||
        saved.id !== id ||
        saved.state !== 'COMMITTED' ||
        !Number.isSafeInteger(saved.step)
      )
        throw Error('Check the committed checkpoint before upgrading.');
      checkpoints.push({ job: job.job_id, run: job.run_id, id, step: saved.step });
    }
    writeFileSync(
      file,
      JSON.stringify({
        backup: prepared.backup,
        version,
        dataDir: state.data_dir,
        checkpoints,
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
      !old.checkpoints?.length ||
      !old.checkpoints.every((c) => jobs.some((j) => j.job_id === c.job && j.run_id === c.run)) ||
      !backups.items.some((b) => b.name === old.backup)
    )
      throw Error('The original jobs or safety backup are missing. Check the run history.');
    for (const c of old.checkpoints) {
      const saved = await call('checkpoints/' + encodeURIComponent(c.id));
      if (
        saved.id !== c.id ||
        saved.run_id !== c.run ||
        saved.state !== 'COMMITTED' ||
        saved.step !== c.step
      )
        throw Error('The saved checkpoint changed. Check the run history.');
      const run = await call('runs/' + encodeURIComponent(c.run));
      const latest = run.latest_committed_checkpoint_id;
      const next = latest && (await call('checkpoints/' + encodeURIComponent(latest)));
      if (
        !next ||
        next.id !== latest ||
        next.run_id !== c.run ||
        next.state !== 'COMMITTED' ||
        !Number.isSafeInteger(next.step) ||
        next.step <= c.step ||
        !Number.isSafeInteger(readyAt) ||
        !(Date.parse(next.created_at) > readyAt) ||
        !(Date.parse(next.committed_at) > readyAt)
      )
        throw Error(
          'No later training progress yet. Wait for a checkpoint created and committed after startup and try again.',
        );
    }
    console.log('Running jobs and backup preserved.', old.version, '→', version);
  }
}
if (import.meta.main) await verify(solo(), process.argv[2], process.argv[3]);
