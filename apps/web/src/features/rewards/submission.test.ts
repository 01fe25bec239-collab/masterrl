import { ProblemError } from '@mrl/api-client';
import { http, HttpResponse } from 'msw';
import { afterEach, expect, it, vi } from 'vitest';
import { resetSession, startSession } from '../../app/session';
import { fakeBridge } from '../../app/session/fake-bridge';
import { server } from '../../mocks/test-setup';
import { submitReward } from './submission';

afterEach(resetSession);

it.each([
  { status: 401 },
  { status: 403 },
  { status: 404, code: 'MRL-RES-001' },
  { status: 409 },
  { status: 409, code: 'MRL-IDEM-001' },
  { status: 409, code: 'UNKNOWN' },
  { status: 429 },
  { status: 503 },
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

it.each(['MRL-CONFLICT-110', 'MRL-CONFLICT-170', 'MRL-STATE-170', 'MRL-RWD-147'])(
  'retries a confirmed %s conflict with a fresh key',
  async (code) => {
    let refused: string | undefined;
    const submit = () =>
      submitReward('reward check:rwdv_2', { mode: 'regression' }, (headers) => {
        const key = headers['Idempotency-Key'];
        refused ??= key;
        if (key === refused)
          throw new ProblemError({ type: 'about:blank', title: 'Conflict', status: 409, code });
        return Promise.resolve('accepted');
      });
    await expect(submit()).rejects.toMatchObject({ code });
    await expect(submit()).resolves.toMatchObject({ value: 'accepted' });
  },
);

it.each([
  { status: 401, code: 'MRL-AUTH-001' },
  { status: 403, code: 'MRL-PERM-001' },
  { status: 404, code: 'MRL-RES-001' },
  { status: 409, code: 'UNKNOWN' },
  { status: 429, code: 'RATE_LIMITED' },
])(
  'recovers after a cached $status refusal through the desktop proxy',
  async ({ status, code }) => {
    const { bridge } = fakeBridge();
    const proxyOrigin = 'http://127.0.0.1:7888';
    vi.mocked(bridge.core.connection).mockResolvedValue({ proxyOrigin, token: 'renderer-test' });
    await startSession(bridge);
    const keys: (string | null)[] = [];
    server.use(
      http.post(proxyOrigin + '/api/v1/projects/prj_lab/rewards', ({ request }) => {
        expect(request.headers.get('Authorization')).toBe('Bearer renderer-test');
        const key = request.headers.get('Idempotency-Key');
        keys.push(key);
        // Access returns after the first refusal, but the old key replays it.
        if (key !== keys[0]) return HttpResponse.json({ id: 'rwd_new' });
        return HttpResponse.json(
          { type: 'about:blank', title: 'Refused', status, code },
          { status, headers: { 'idempotent-replayed': String(keys.length > 1) } },
        );
      }),
    );
    const body = { name: 'math-check' };
    const submit = () =>
      submitReward('reward:prj_lab', body, (headers, client) =>
        client.POST('/api/v1/projects/{prj}/rewards', { path: { prj: 'prj_lab' }, headers, body }),
      );
    await expect(submit()).rejects.toMatchObject({ code });
    await expect(submit()).rejects.toMatchObject({ code });
    await expect(submit()).resolves.toMatchObject({ value: { id: 'rwd_new' } });
    expect(keys[0]).toBeTruthy();
    expect(keys[1]).toBe(keys[0]);
    expect(keys[2]).not.toBe(keys[0]);
  },
);
