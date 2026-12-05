import { describe, expect, it } from 'vitest';
import { freshnessLabel } from './live';

describe('run freshness', () => {
  it('uses the data timestamp even on a connected stream', () => {
    const now = 120_000;
    expect(freshnessLabel(true, now, 0)).toBe('Waiting for live updates');
    expect(freshnessLabel(true, now, 60_000)).toBe('60 seconds old');
    expect(freshnessLabel(true, now, 118_000)).toBe('Live');
    expect(freshnessLabel(false, now, 118_000)).toBe('Disconnected');
  });
});
