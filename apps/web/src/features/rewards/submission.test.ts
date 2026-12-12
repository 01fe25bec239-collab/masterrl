import { ProblemError } from '@mrl/api-client';
import { expect, it } from 'vitest';
import { submitReward } from './submission';

it.each([
  { status: 401 },
  { status: 403 },
  { status: 409 },
  { status: 409, code: 'MRL-IDEM-001' },
  { status: 409, code: 'UNKNOWN' },
])('replays a committed preview after a lost reply and $status $code', async (problem) => {
  const jobs = new Map<string, number>();
  const submit = (attempt: 'lost' | 'refused' | 'replay') =>
    submitReward('reward check:rwdv_1', { kind: 'preview' }, (headers) => {
      if (attempt === 'refused')
        throw new ProblemError({ type: 'about:blank', title: 'Retry later', ...problem });
      const key = headers['Idempotency-Key'] ?? '';
      if (!jobs.has(key)) jobs.set(key, jobs.size + 1);
      if (attempt === 'lost') throw new TypeError('Lost reply');
      return Promise.resolve(jobs.get(key));
    });
  await expect(submit('lost')).rejects.toThrow('Lost reply');
  await expect(submit('refused')).rejects.toThrow('Retry later');
  expect((await submit('replay')).value).toBe(1);
  expect(jobs.size).toBe(1);
});
