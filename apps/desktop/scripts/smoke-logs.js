import { readFileSync } from 'node:fs';
import { join } from 'node:path';

// Keep only complete lines from the bounded stderr buffers and omit sensitive lines.
export function safeTail(text) {
  const lines = text.slice(-16384).split(/\r?\n/);
  if (text.length >= 16384) lines.shift();
  return lines
    .filter(Boolean)
    .slice(-20)
    .map((line) =>
      /password|secret|token|authorization|cookie|credential|:\/\/|[\w-]{40,}/i.test(line)
        ? '[private line omitted]'
        : line.slice(0, 1500),
    )
    .join('\n');
}

export function smokeLogs(home, status, desktop) {
  const logs = [
    'Core status: ' +
      safeTail(JSON.stringify({ phase: status?.phase ?? 'unavailable', reason: status?.reason })),
    'Desktop stderr:\n' + safeTail(desktop),
  ];
  for (const file of [
    'app/core.log',
    'app/core/core.log',
    'core.log',
    'app/logs/desktop.log',
    'pg/pgbundle.log',
    'pg/initdb.log',
    'pg/postgres.log.1',
    'pg/postgres.log',
  ]) {
    try {
      logs.push(file + ':\n' + safeTail(readFileSync(join(home, file), 'utf8')));
    } catch (error) {
      if (error.code !== 'ENOENT') logs.push(file + ': ' + error.code);
    }
  }
  return logs.join('\n');
}
