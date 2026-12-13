import { render, screen } from '@testing-library/react';
import { expect, it } from 'vitest';
import Matrix, { evidence } from './Matrix';

it('shows the hardware and drops stale or missing proof', () => {
  render(<Matrix />);
  expect(screen.getAllByText('Estimated').length).toBeGreaterThan(0);
  const cell = {
    engine: 'test',
    version: '1',
    algorithm: 'ppo',
    hardware: 'cpu',
    label: 'Verified',
    run: 'https://github.com/01fe25bec239-collab/masterrl/actions/runs/1',
  };
  const expires = new Date(2000).toISOString();
  expect(evidence(cell, 1000)).toBeUndefined();
  expect(evidence({ ...cell, expires }, 1000)).toEqual(cell.run);
  expect(evidence({ ...cell, expires }, 2000)).toBeUndefined();
});
