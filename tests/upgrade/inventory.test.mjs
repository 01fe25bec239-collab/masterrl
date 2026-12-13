import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
test('the Cargo inventory includes dependencies outside the build host', () => {
  const stage = readFileSync('apps/desktop/scripts/stage-release.js', 'utf8');
  assert.match(stage, /['"]metadata['"]/);
  assert.doesNotMatch(stage, /--filter-platform/);
});
