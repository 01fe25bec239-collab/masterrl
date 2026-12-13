import { readFileSync, existsSync } from 'node:fs';
import { parse } from 'yaml';
export const repo = '01fe25bec239-collab/masterrl';
export const github = 'https://github.com/' + repo;
export const catalog = JSON.parse(readFileSync('../guidance/build/catalog.json'));
const matrix = '../support-matrix.yaml';
export const fixture = !existsSync(matrix);
export const hardware = parse(
  readFileSync(fixture ? 'hardware.fixture.yaml' : matrix, 'utf8'),
).hardware;
if (
  !Array.isArray(hardware) ||
  !hardware.length ||
  !hardware.every((row) => row?.platform && row.training)
)
  throw Error('The hardware matrix needs a platform and training notes for every row.');

export function downloads(release) {
  if (!release || release.draft || release.prerelease) return [];
  const version = /^v?(\d+\.\d+\.\d+)$/.exec(release.tag_name)?.[1];
  if (!version) return [];
  const choices = {
    'win-x64.exe': 'Windows · x64',
    'mac-arm64.dmg': 'Mac · Apple Silicon',
    'mac-x64.dmg': 'Mac · Intel',
    'linux-x64.AppImage': 'Linux · AppImage',
    'linux-x64.deb': 'Linux · Debian',
    'linux-x64.rpm': 'Linux · RPM',
  };
  return Object.entries(choices).flatMap(([suffix, label]) => {
    const name = 'MasterRL-' + version + '-' + suffix;
    const asset = release.assets.find((a) => a.name === name);
    if (!asset || !/^sha256:[a-f0-9]{64}$/.test(asset.digest)) return [];
    return [
      {
        label,
        os: suffix.split('-')[0],
        name,
        hash: asset.digest.slice(7),
        href: github + '/releases/download/' + release.tag_name + '/' + name,
      },
    ];
  });
}
export async function latest() {
  if (process.env.MRL_SITE_OFFLINE === '1') return [];
  const response = await fetch('https://api.github.com/repos/' + repo + '/releases/latest', {
    headers: process.env.GITHUB_TOKEN
      ? { Authorization: 'Bearer ' + process.env.GITHUB_TOKEN }
      : {},
    signal: AbortSignal.timeout(15000),
    redirect: 'error',
  });
  if (response.status === 404) return [];
  if (!response.ok) throw Error('Could not verify the latest release: ' + response.status);
  return downloads(await response.json());
}
