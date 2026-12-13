import { openSync, closeSync, writeSync, fsyncSync } from 'node:fs';
import { setTimeout as wait } from 'node:timers/promises';
import { performance } from 'node:perf_hooks';
import { solo } from '../backup/core.mjs';

export async function soak(call, output, seconds = 604800, interval = 60) {
  if (!output || ![seconds, interval].every((n) => Number.isSafeInteger(n) && n > 0 && n <= 604800))
    throw Error(
      'Use a new evidence file, duration and interval in whole seconds (up to seven days).',
    );
  const fd = openSync(output, 'wx', 0o600);
  let failed = 0,
    count = 0;
  const start = performance.now();
  try {
    do {
      const t = performance.now();
      const sample = { at: new Date().toISOString() };
      try {
        const state = await call('desktop/state');
        const activity = await call('desktop/activity');
        if (!state.bundled_database || !Array.isArray(activity.running)) throw Error();
        sample.running = activity.running.length;
        sample.version = state.version;
      } catch {
        sample.failed = true;
        failed++;
      }
      sample.ms = Math.round(performance.now() - t);
      writeSync(fd, JSON.stringify(sample) + '\n');
      fsyncSync(fd);
      count++;
      await wait(
        Math.max(0, Math.min(start + seconds * 1000, t + interval * 1000) - performance.now()),
      );
    } while (performance.now() - start < seconds * 1000 - 1);
  } finally {
    closeSync(fd);
  }
  if (failed || count < Math.floor(seconds / interval))
    throw Error('Missing or failed samples. Inspect the evidence file.');
  return count;
}
if (import.meta.main) {
  const [file, ...values] = process.argv.slice(2);
  console.log(await soak(solo(), file, ...values.map(Number)), 'successful samples');
}
