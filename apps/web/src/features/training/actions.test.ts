import { ProblemError } from '@mrl/api-client';
import { http, HttpResponse } from 'msw';
import { afterEach, expect, it, vi } from 'vitest';
import { resetSession, startSession } from '../../app/session';
import { fakeBridge } from '../../app/session/fake-bridge';
import { server } from '../../mocks/test-setup';
import { submitTrainingAction } from './actions';

afterEach(resetSession);

it.each([
  { status: 401 },
  { status: 403 },
  { status: 404, code: 'MRL-RES-001' },
  { status: 409, code: 'MRL-STATE-310' },
  { status: 409, code: 'MRL-IDEM-001' },
  { status: 429 },
  { status: 503 },
])('keeps the key after a lost reply and a fresh $status $code', async (problem) => {
  const runs = new Map<string, number>();
  const submit = (attempt: 'lost' | 'refused' | 'replay') =>
    submitTrainingAction('training control:run_1:pause', (headers) => {
      if (attempt === 'refused')
        throw new ProblemError({ type: 'about:blank', title: 'Refused', ...problem });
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

it.each([400, 422])('frees the key after an invalid %s request', async (status) => {
  let refused: string | undefined;
  const submit = () =>
    submitTrainingAction('training control:run_2:resume', (headers) => {
      const key = headers['Idempotency-Key'];
      refused ??= key;
      if (key === refused)
        throw new ProblemError({ type: 'about:blank', title: 'Invalid', status });
      return Promise.resolve('accepted');
    });
  await expect(submit()).rejects.toMatchObject({ status });
  await expect(submit()).resolves.toMatchObject({ value: 'accepted' });
});

it.each([
  { status: 401, code: 'MRL-AUTH-001' },
  { status: 409, code: 'MRL-STATE-310' },
])('frees the key once the desktop proxy replays a $status refusal', async ({ status, code }) => {
  const { bridge } = fakeBridge();
  const proxyOrigin = 'http://127.0.0.1:7888';
  vi.mocked(bridge.core.connection).mockResolvedValue({ proxyOrigin, token: 'renderer-test' });
  await startSession(bridge);
  const keys: (string | null)[] = [];
  server.use(
    http.post(proxyOrigin + '/api/v1/runs/run_lab:pause', ({ request }) => {
      expect(request.headers.get('Authorization')).toBe('Bearer renderer-test');
      const key = request.headers.get('Idempotency-Key');
      keys.push(key);
      if (key !== keys[0]) return new HttpResponse(null, { status: 202 });
      // The first answer is fresh (key kept); the same key then replays it (key freed).
      return HttpResponse.json(
        { type: 'about:blank', title: 'Refused', status, code },
        { status, headers: { 'idempotent-replayed': String(keys.length > 1) } },
      );
    }),
  );
  const submit = () =>
    submitTrainingAction('training control:run_lab:pause', (headers, client) =>
      client.POST('/api/v1/runs/{run}:pause', { path: { run: 'run_lab' }, headers }),
    );
  await expect(submit()).rejects.toMatchObject({ code });
  await expect(submit()).rejects.toMatchObject({ code });
  await expect(submit()).resolves.toBeDefined();
  expect(keys[1]).toBe(keys[0]);
  expect(keys[2]).not.toBe(keys[0]);
});
