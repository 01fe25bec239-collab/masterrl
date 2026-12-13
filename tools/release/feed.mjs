// Combine both Mac architectures in a single channel. JSON is valid YAML.
import { createHash } from 'node:crypto';
import { createReadStream, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

export async function feed(dir, percentage, channels) {
  if (!Number.isInteger(percentage) || percentage < 0 || percentage > 100)
    throw Error('Use a rollout from 0 to 100.');
  const assets = [],
    versions = new Set();
  for (const name of readdirSync(dir).sort()) {
    const m =
      /^MasterRL-(\d+\.\d+\.\d+(?:-rc\.\d+)?)-(linux|mac|win)-(arm64|x64)\.(AppImage|deb|rpm|exe|dmg|zip)$/.exec(
        name,
      );
    if (!m) continue;
    const file = join(dir, name),
      sha512 = createHash('sha512'),
      sha256 = createHash('sha256');
    for await (const chunk of createReadStream(file)) {
      sha512.update(chunk);
      sha256.update(chunk);
    }
    versions.add(m[1]);
    assets.push({
      os: m[2],
      arch: m[3],
      ext: m[4],
      sha256: sha256.digest('hex'),
      info: { url: name, sha512: sha512.digest('base64'), size: statSync(file).size },
    });
  }
  if (versions.size !== 1) throw Error('Expected exactly one release version.');
  const [version] = versions;
  for (const os of channels) {
    const targets = {
      linux: ['x64.AppImage', 'x64.deb', 'x64.rpm'],
      win: ['x64.exe'],
      mac: ['arm64.zip', 'x64.zip', 'arm64.dmg', 'x64.dmg'],
    }[os];
    const files = targets.map((target) => {
      const asset = assets.find((a) => a.os === os && a.arch + '.' + a.ext === target);
      if (!asset) throw Error('Missing ' + os + ' ' + target);
      return asset.info;
    });
    const suffix = os === 'win' ? '' : '-' + os;
    writeFileSync(
      join(dir, 'latest' + suffix + '.yml'),
      JSON.stringify(
        {
          version,
          files,
          path: files[0].url,
          sha512: files[0].sha512,
          releaseDate: new Date().toISOString(),
          stagingPercentage: percentage,
        },
        null,
        2,
      ) + '\n',
    );
  }
  writeFileSync(
    join(dir, 'SHA256SUMS'),
    assets.map((a) => a.sha256 + '  ' + a.info.url + '\n').join(''),
  );
  const sizes = assets.map((a) => a.info.url + ' ' + a.info.size + ' bytes').join('\n') + '\n';
  writeFileSync(join(dir, 'sizes.txt'), sizes);
  console.log(sizes);
}
if (import.meta.main) await feed(process.argv[2], Number(process.argv[3]), process.argv.slice(4));
