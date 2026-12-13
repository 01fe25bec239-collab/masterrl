import { ProblemError } from '@mrl/api-client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { mrl, resetSession } from '../../app/session';
import { submitTrainingAction } from './actions';

beforeEach(() => {
  localStorage.clear();
});
afterEach(resetSession);

const problem = (status: number, code?: string) =>
  new ProblemError({ type: 'about:blank', title: 'Refused', status, code });

it.each([
  { status: 401, code: 'MRL-AUTH-001' },
  { status: 403, code: 'MRL-PERM-001' },
  { status: 404, code: 'MRL-RES-001' },
  { status: 409, code: 'MRL-IDEM-001' },
  { status: 409, code: undefined },
  { status: 429, code: 'RATE_LIMITED' },
  { status: 503, code: 'MRL-INTERNAL' },
])(
  'replays a committed action after a lost reply and a $status $code answer',
  async ({ status, code }) => {
    // Lost reply → the answer (e.g. access denied for a while) → access back: same key, one
    // checkpoint. 'stored' mode, so this goes through canRetryTrainingAction.
    const saves = new Map<string, number>();
    const submit = (attempt: 'lost' | 'refused' | 'replay') =>
      submitTrainingAction(
        'training control:run_1:checkpoint',
        (headers) => {
          if (attempt === 'refused') throw problem(status, code);
          const key = headers['Idempotency-Key'] ?? '';
          if (!saves.has(key)) saves.set(key, saves.size + 1);
          if (attempt === 'lost') throw new TypeError('Lost reply');
          return Promise.resolve(saves.get(key));
        },
        'stored',
      );
    await expect(submit('lost')).rejects.toThrow('Lost reply');
    await expect(submit('refused')).rejects.toThrow('Refused');
    expect((await submit('replay')).value).toBe(1);
    expect(saves.size).toBe(1);
  },
);

it.each([
  { status: 400, code: 'MRL-BAD-BODY' },
  { status: 409, code: 'MRL-STATE-310' },
  { status: 409, code: 'MRL-CONFLICT-230' },
  { status: 422, code: 'MRL-IDEM-002' },
])(
  'uses a fresh key after a stored run-control $status $code refusal',
  async ({ status, code }) => {
    // Pause and checkpoint keep this answer under the key and replay it: the old key never succeeds.
    let refused: string | undefined;
    const submit = () =>
      submitTrainingAction(
        'training control:run_2:checkpoint',
        (headers) => {
          const key = headers['Idempotency-Key'];
          refused ??= key;
          if (key === refused) throw problem(status, code);
          return Promise.resolve('saved');
        },
        'stored',
      );
    await expect(submit()).rejects.toMatchObject({ code });
    await expect(submit()).resolves.toMatchObject({ value: 'saved' });
  },
);

it.each([
  { status: 409, code: 'MRL-STATE-310' },
  { status: 422, code: 'MRL-IDEM-002' },
])(
  'keeps a branch/resume or promote key when a delayed $status $code refusal lands after another tab committed',
  async ({ status, code }) => {
    // Tab A's resume is refused (not stored) but its answer is late; tab B, same key, creates the
    // child and loses the reply. A's late refusal must not free the key, or the retry makes a second.
    const children = new Map<string, number>();
    const scope = 'training control:run_4:resume';
    let refuseA!: () => void;
    const tabA = submitTrainingAction(
      scope,
      () =>
        new Promise<number>((_, reject) => {
          refuseA = () => {
            reject(problem(status, code));
          };
        }),
    );
    await vi.waitFor(() => {
      expect(refuseA).toBeDefined();
    });
    const tabB = submitTrainingAction(scope, (headers) => {
      children.set(headers['Idempotency-Key'] ?? '', 1);
      return Promise.reject(new TypeError('Lost reply'));
    });
    await expect(tabB).rejects.toThrow('Lost reply');
    refuseA();
    await expect(tabA).rejects.toMatchObject({ code });
    const retry = await submitTrainingAction(scope, (headers) => {
      const key = headers['Idempotency-Key'] ?? '';
      if (!children.has(key)) children.set(key, children.size + 1);
      return Promise.resolve(children.get(key));
    });
    expect(retry.value).toBe(1);
    expect(children.size).toBe(1);
  },
);

it('keeps the key when a 409 body is cut off on the way', async () => {
  // Through the real client: an MRL-IDEM-001 answer whose body never arrives whole.
  const keys: (string | null)[] = [];
  const fetch = vi.spyOn(globalThis, 'fetch').mockImplementation((_input, init) => {
    keys.push(new Headers(init?.headers).get('Idempotency-Key'));
    if (keys.length > 1) return Promise.resolve(Response.json({ checkpoint_id: 'ckpt_3' }));
    let sent = false;
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (sent) {
          controller.error(new TypeError('Connection reset'));
          return;
        }
        sent = true;
        controller.enqueue(new TextEncoder().encode('{"type":"about:blank","sta'));
      },
    });
    return Promise.resolve(
      new Response(body, {
        status: 409,
        headers: { 'Content-Type': 'application/problem+json' },
      }),
    );
  });
  const submit = () =>
    submitTrainingAction(
      'training control:run_3:checkpoint',
      (headers) => mrl().POST('/api/v1/runs/{run}:checkpoint', { path: { run: 'run_3' }, headers }),
      'stored',
    );
  try {
    await expect(submit()).rejects.toMatchObject({ status: 409, code: undefined });
    await expect(submit()).resolves.toMatchObject({ value: { checkpoint_id: 'ckpt_3' } });
  } finally {
    fetch.mockRestore();
  }
  expect(keys[0]).toBeTruthy();
  expect(keys[1]).toBe(keys[0]);
});
