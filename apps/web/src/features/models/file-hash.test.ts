import { expect, it } from 'vitest';
import { sha256File } from './file-hash';

it.each([0, 55, 56, 63, 64, 65, 2 * 1024 * 1024 + 57])(
  'matches Web Crypto with %i bytes',
  async (size) => {
    const data = Uint8Array.from({ length: size }, (_, index) => (index * 251) & 255);
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
    const expected = Array.from(digest, (byte) => byte.toString(16).padStart(2, '0')).join('');
    expect(await sha256File(new Blob([data]))).toBe(expected);
  },
);
