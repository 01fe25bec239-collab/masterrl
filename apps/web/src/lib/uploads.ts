import { sha256 } from '@noble/hashes/sha256';
import { bytesToHex } from '@noble/hashes/utils';
import type { UploadTransport } from '@mrl/ui';
import { z } from 'zod';
import { mrl } from '../app/session/session';

const partReceipt = z.object({ part: z.number().int(), sha256: z.string() });

/** Transfers files to the core for use as finished upload IDs in project requests. */
export function projectUploadTransport(projectId: string): UploadTransport {
  return {
    async open({ file, name, size }) {
      const hash = sha256.create();
      // Keep memory bounded even when the user selects a large shard.
      const chunkSize = 2 * 1024 * 1024;
      for (let start = 0; start < size; start += chunkSize) {
        hash.update(new Uint8Array(await file.slice(start, start + chunkSize).arrayBuffer()));
      }
      const digest = bytesToHex(hash.digest());
      const body = { filename: name, size, sha256: digest, project_id: projectId };
      const key = bytesToHex(sha256(new TextEncoder().encode(JSON.stringify(body))));
      const open = (requestKey: string) =>
        mrl().POST('/api/v1/uploads', { body, headers: { 'Idempotency-Key': requestKey } });
      let ticket = await open(key);
      if (ticket.state === 'ABORTED' || ticket.state === 'EXPIRED') {
        ticket = await open(crypto.randomUUID());
      }
      const parts =
        ticket.state === 'COMPLETED'
          ? Array.from({ length: ticket.part_count }, (_, n) => n)
          : ticket.parts_received;
      return {
        uploadId: ticket.id,
        partSize: ticket.part_size,
        completedParts: parts.map((n) => ({ partNumber: n + 1, etag: '' })),
      };
    },
    async putPart(ticket, partNumber, body, signal) {
      const part = partNumber - 1;
      const receipt = partReceipt.parse(
        await mrl().putBytes(
          `/api/v1/uploads/${encodeURIComponent(ticket.uploadId)}/parts/${part}`,
          body,
          signal,
        ),
      );
      if (receipt.part !== part) throw new Error('The core returned a different upload part.');
      return { partNumber, etag: receipt.sha256 };
    },
    async complete(ticket) {
      await mrl().POST('/api/v1/uploads/{up}:complete', { path: { up: ticket.uploadId } });
    },
    async abort(ticket) {
      await mrl().POST('/api/v1/uploads/{up}:abort', { path: { up: ticket.uploadId } });
    },
  };
}
