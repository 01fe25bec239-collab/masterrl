import { openSync, closeSync, writeSync, fsyncSync } from 'node:fs';
import { setTimeout as wait } from 'node:timers/promises';
import { performance } from 'node:perf_hooks';
import { solo } from '../backup/core.mjs';

export async function soak(call, output, seconds = 604800, interval = 60, requireJob = false) {
  if (!output || ![seconds, interval].every((n) => Number.isSafeInteger(n) && n > 0 && n <= 604800))
    throw Error(
      'Use a new evidence file, duration and interval in whole seconds (up to seven days).',
    );
  const fd = openSync(output, 'wx', 0o600);
  let failed = 0,
    count = 0;
  const start = performance.now();
  const slots = Math.ceil(seconds / interval);
  const record = (sample) => {
    writeSync(fd, JSON.stringify(sample) + '\n');
    fsyncSync(fd);
    count++;
  };
  try {
    while (count < slots) {
      const t = performance.now();
      if (t >= start + Math.min(seconds, (count + 1) * interval) * 1000) {
        failed++;
        record({ at: new Date().toISOString(), failed: true, missed: true, slot: count });
        continue;
      }
      const sample = { at: new Date().toISOString() };
      try {
        const state = await call('desktop/state');
        const activity = await call('desktop/activity');
        if (!state.bundled_database || !Array.isArray(activity.running)) throw Error();
        sample.running = activity.running.filter((job) => job.state === 'RUNNING').length;
        if (requireJob && !sample.running) throw Error();
        sample.version = state.version;
      } catch {
        sample.failed = true;
        failed++;
      }
      sample.ms = Math.round(performance.now() - t);
      record(sample);
      await wait(
        Math.max(
          0,
          Math.min(start + seconds * 1000, start + count * interval * 1000) - performance.now(),
        ),
      );
    }
  } finally {
    closeSync(fd);
  }
  if (failed) throw Error('Missing or failed samples. Inspect the evidence file.');
  return count;
}
if (import.meta.main) {
  const [file, ...values] = process.argv.slice(2);
  const requireJob = values.at(-1) === '--require-job';
  if (requireJob) values.pop();
  if (values.length > 2) throw Error('Use FILE [SECONDS [INTERVAL]] [--require-job].');
  const [duration, interval] = values.map(Number);
  console.log(await soak(solo(), file, duration, interval, requireJob), 'successful samples');
}
