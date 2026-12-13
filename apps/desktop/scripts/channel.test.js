import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GitHubProvider } from 'electron-updater/out/providers/GitHubProvider.js';
import { AppUpdater } from 'electron-updater/out/AppUpdater.js';
import { stableChannel } from './channel.js';

test('the GitHub channel offers stable to RC and rejects prerelease or downgrade', async () => {
  for (const currentVersion of ['1.0.0-rc.1', '1.0.0']) {
    const updater = {
      currentVersion,
      allowPrerelease: currentVersion.includes('-'),
      allowDowngrade: true,
      isUpdateSupported: () => true,
      isUserWithinRollout: () => true,
    };
    stableChannel(updater);
    const provider = new GitHubProvider({ owner: 'org', repo: 'app' }, updater, {
      platform: 'win32',
      executor: {
        request: async ({ path }) => {
          if (path.endsWith('.atom'))
            return (
              '<feed>' +
              ['v1.0.0', 'v1.0.0-rc.2']
                .map(
                  (tag) =>
                    '<entry><link href="/tag/' + tag + '"/><title>' + tag + '</title></entry>',
                )
                .join('') +
              '</feed>'
            );
          if (path.endsWith('/latest')) return '{"tag_name":"v1.0.0"}';
          return JSON.stringify({
            version: path.split('/').at(-2).slice(1),
            releaseNotes: 'verified',
          });
        },
      },
    });
    const release = await provider.getLatestVersion();
    assert.equal(release.version, '1.0.0');
    const available = (version) =>
      AppUpdater.prototype.isUpdateAvailable.call(updater, { version });
    assert.equal(await available(release.version), currentVersion.includes('-'));
    for (const v of ['0.9.0', '1.1.0-rc.1']) assert.equal(await available(v), false);
  }
});
