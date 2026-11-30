import { render, screen } from '@testing-library/react';
import { expect, it } from 'vitest';
import { RecordViewer } from './Records';
import { transformSpec } from './Transform';
it('keeps markup inside untrusted messages as text', () => {
  const text = '<img src=x onerror=alert(1)>';
  render(<RecordViewer record={{ messages: [{ role: 'user', content: text }] }} />);
  expect(screen.getByText(text)).toBeTruthy();
  expect(document.querySelector('img')).toBeNull();
});
it('maps before splitting and permits split-only transforms', () => {
  expect(transformSpec('schema', { text: ' prompt ' }, 80).steps).toEqual([
    { op: 'map_columns', columns: { prompt: 'text' } },
    { op: 'split', train: 0.8, validation: 0.2, seed: 1 },
  ]);
  expect(transformSpec('schema', {}, 100).steps).toHaveLength(1);
});

it('keeps fields alongside and inside chat messages', () => {
  render(
    <RecordViewer
      record={{ messages: [{ role: 'assistant', content: 'Hello', weight: 0 }], language: 'en' }}
    />,
  );
  expect(screen.getByText('Hello')).toBeTruthy();
  expect(screen.getByText('weight')).toBeTruthy();
  expect(screen.getByText('language')).toBeTruthy();
});
