import { expect, it, vi } from 'vitest';
import { projectUploadTransport } from './uploads';

const client = vi.hoisted(() => ({
  POST: vi.fn(),
  putBytes: vi.fn(),
}));

vi.mock('../app/session/session', () => ({ mrl: () => client }));

it('opens a scoped upload, resumes stored parts and sends zero-based byte parts', async () => {
  client.POST.mockResolvedValueOnce({
    id: 'up_one',
    state: 'OPEN',
    part_size: 4,
    part_count: 2,
    parts_received: [0],
  });
  client.putBytes.mockResolvedValueOnce({ part: 1, sha256: 'verified' });
  const file = new File(['hello'], 'input.jsonl');
  const transport = projectUploadTransport('prj_one');
  const ticket = await transport.open({
    file,
    name: file.name,
    size: file.size,
    type: file.type,
    resumeKey: 'input',
  });
  expect(client.POST).toHaveBeenCalledWith('/api/v1/uploads', {
    body: {
      filename: 'input.jsonl',
      project_id: 'prj_one',
      size: 5,
      sha256: '2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824',
    },
    headers: {
      'Idempotency-Key': 'b7356c3a23fb485ecfdf5085992e54188fa2eca0d878d1032085f804ced93b71',
    },
  });
  expect(ticket.completedParts).toEqual([{ partNumber: 1, etag: '' }]);
  const body = file.slice(4);
  const signal = new AbortController().signal;
  expect(await transport.putPart(ticket, 2, body, signal)).toEqual({
    partNumber: 2,
    etag: 'verified',
  });
  expect(client.putBytes).toHaveBeenCalledWith('/api/v1/uploads/up_one/parts/1', body, signal);
  await transport.complete(ticket, []);
  expect(client.POST).toHaveBeenLastCalledWith('/api/v1/uploads/{up}:complete', {
    path: { up: 'up_one' },
  });
});
