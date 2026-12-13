import { readFileSync, writeFileSync } from 'node:fs';
import { solo } from '../backup/core.mjs';

// Capture only IDs. Reconnect with the new API port after the installer restarts the core.
export async function verify(call, phase, file) {
  if (!file || !['before', 'after'].includes(phase))
    throw Error('Use before or after and a receipt path.');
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
        version: state.version,
        jobs: jobs.map((j) => j.job_id),
      }),
      { flag: 'wx', mode: 0o600 },
    );
    console.log('Saved the upgrade receipt. Install the candidate and run after.');
  } else {
    const old = JSON.parse(readFileSync(file, 'utf8'));
    const backups = await call('desktop/backups');
    if (
      !old.jobs?.length ||
      !old.jobs.every((id) => jobs.some((j) => j.job_id === id)) ||
      !backups.items.some((b) => b.name === old.backup)
    )
      throw Error('The original jobs or safety backup are missing. Check the run history.');
    console.log('Running jobs and backup preserved.', old.version, '→', state.version);
  }
}
if (import.meta.main) await verify(solo(), process.argv[2], process.argv[3]);
