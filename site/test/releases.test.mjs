import { test } from 'node:test';
import assert from 'node:assert/strict';
import { downloads, github } from '../src/catalog.mjs';
test('only verified stable installers from this repository appear', () => {
  const asset = {
    name: 'MasterRL-1.0.0-win-x64.exe',
    digest: 'sha256:' + 'a'.repeat(64),
    browser_download_url: 'https://invalid.example/',
  };
  const release = { tag_name: 'v1.0.0', assets: [asset] };
  assert.equal(downloads(release)[0].href, github + '/releases/download/v1.0.0/' + asset.name);
  for (const change of [
    { draft: true },
    { prerelease: true },
    { tag_name: '../../evil' },
    { tag_name: 'v1.0.1' },
    { assets: [{ ...asset, digest: null }] },
  ])
    assert.deepEqual(downloads({ ...release, ...change }), []);
  assert.deepEqual(downloads(null), []);
});

import { readFileSync } from 'node:fs';
test('team install instructions put trust and TLS setup first', () => {
  const text = readFileSync('src/pages/guides.astro', 'utf8')
    .split('Share a team')[1]
    .split('</section>')[0];
  const before = text.split('Install a team core')[0];
  assert.match(before, /trusted cores/i);
  assert.match(before, /certificate and private key/i);
});
