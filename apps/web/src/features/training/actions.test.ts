import { ProblemError } from '@mrl/api-client';
import { beforeEach, expect, it } from 'vitest';
import { submitTrainingAction } from './actions';

beforeEach(() => {
  localStorage.clear();
});

const problem = (status: number, code?: string) =>
  new ProblemError({ type: 'about:blank', title: 'Refused', status, code });

it.each([
  { status: 401, code: 'MRL-AUTH-001' },
  { status: 409, code: 'MRL-IDEM-001' },
  { status: 429, code: 'RATE_LIMITED' },
  { status: 503, code: 'MRL-INTERNAL' },
])('keeps the key after a lost reply and a $status answer', async ({ status, code }) => {
  const runs = new Map<string, number>();
  const submit = (attempt: 'lost' | 'refused' | 'replay') =>
    submitTrainingAction('training control:run_1:checkpoint', (headers) => {
      if (attempt === 'refused') throw problem(status, code);
      const key = headers['Idempotency-Key'] ?? '';
      if (!runs.has(key)) runs.set(key, runs.size + 1);
      if (attempt === 'lost') throw new TypeError('Lost reply');
      return Promise.resolve(runs.get(key));
    });
  await expect(submit('lost')).rejects.toThrow('Lost reply');
  await expect(submit('refused')).rejects.toThrow('Refused');
  expect((await submit('replay')).value).toBe(1);
  expect(runs.size).toBe(1);
});

it.each([
  { status: 403, code: 'MRL-PERM-001' },
  { status: 404, code: 'MRL-RES-001' },
  { status: 409, code: 'MRL-STATE-310' },
  { status: 422, code: 'MRL-IDEM-002' },
])('uses a fresh key after a stored $status refusal', async ({ status, code }) => {
  // The core keeps this answer under the key and replays it: the old key could never succeed.
  let refused: string | undefined;
  const submit = () =>
    submitTrainingAction('training control:run_2:checkpoint', (headers) => {
      const key = headers['Idempotency-Key'];
      refused ??= key;
      if (key === refused) throw problem(status, code);
      return Promise.resolve('saved');
    });
  await expect(submit()).rejects.toMatchObject({ code });
  await expect(submit()).resolves.toMatchObject({ value: 'saved' });
});
