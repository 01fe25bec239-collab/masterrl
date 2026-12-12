import { z } from 'zod';
import { binValues } from '@mrl/ui';
import { mrl } from '../../app/session';
import { sampleRow } from './model';

const ticketSchema = z.object({
  method: z.literal('GET'),
  url: z.string(),
  presigned: z.boolean(),
  headers: z.record(z.string(), z.string()),
});
const limit = 32 * 1024 * 1024;

/** Never forward a core token to a signed storage URL. */
export async function readRows(art: string, signal: AbortSignal) {
  const ticket = ticketSchema.parse(
    await mrl().POST('/api/v1/artifacts/{art}:download', {
      path: { art },
      body: { path: 'rows.jsonl' },
      signal,
    }),
  );
  let response: Response;
  if (ticket.presigned) {
    const url = new URL(ticket.url);
    if (
      (url.protocol !== 'https:' &&
        !(url.protocol === 'http:' && ['127.0.0.1', 'localhost'].includes(url.hostname))) ||
      url.username ||
      url.password ||
      !ticket.headers['if-match']
    )
      throw new Error('The sample download address is invalid.');
    response = await fetch(url, {
      headers: { 'If-Match': ticket.headers['if-match'] },
      credentials: 'omit',
      redirect: 'error',
      referrerPolicy: 'no-referrer',
      signal,
    });
  } else {
    const match = /^\/api\/v1\/transfer\/(v1\.[\w-]+\.[\w-]+)$/.exec(ticket.url);
    if (!match) throw new Error('The sample download ticket is invalid.');
    response = await mrl().stream(`/api/v1/transfer/${match[1]}`, { signal });
  }
  if (!response.ok || !response.body) throw new Error('Could not read the preview answers.');
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let bytes = 0,
    raw = '';
  for (;;) {
    const part = await reader.read();
    if (part.done) break;
    bytes += part.value.byteLength;
    if (bytes > limit) {
      await reader.cancel();
      throw new Error('This preview exceeds 32 MiB. Choose fewer samples.');
    }
    raw += decoder.decode(part.value, { stream: true });
  }
  raw += decoder.decode();
  try {
    const lines = raw.trim().split('\n');
    if (lines.length > 10000) throw new Error();
    return lines.map((line) => sampleRow.parse(JSON.parse(line)));
  } catch {
    throw new Error('The preview file is incomplete or invalid. Run a smaller preview.');
  }
}

/** Show a single exact bin for constant scores. Avoid overflowing a numeric range. */
export function distribution(values: number[]) {
  const finite = values.filter(Number.isFinite);
  const distinct = [...new Set(finite)].sort((a, b) => a - b);
  const min = distinct[0],
    max = distinct.at(-1);
  if (min === undefined || max === undefined) return [];
  if (min === max) return [{ start: min, end: min, count: finite.length }];
  if (!Number.isFinite(max - min) || !((max - min) / 12)) return [];
  return binValues(finite, 12);
}
