// Only installer builds use the release policy. Replace the two factories at the main entry,
// leaving all IPC, download, checkpoint, backup and supervisor behavior in the desktop shell.
import { build } from 'esbuild';
import path from 'node:path';

const smoke = process.argv.includes('--local-feed');
const entry = path.resolve('src/main/index.ts');
await build({
  entryPoints: [entry, 'src/preload/index.ts'],
  bundle: true,
  platform: 'node',
  format: 'cjs',
  target: 'node22',
  external: ['electron'],
  outbase: 'src',
  outdir: 'dist',
  outExtension: { '.js': '.cjs' },
  define: {
    'process.env.MRL_CORE_BIN': 'undefined',
    'process.env.MRL_UPDATE_FEED_URL': smoke ? 'process.env.MRL_SMOKE_FEED' : 'undefined',
  },
  plugins: [
    {
      name: 'release-policy',
      setup(builder) {
        builder.onResolve({ filter: /^\.\/(updates|core\/supervisor)$/ }, (args) => {
          if (args.importer === entry) return { path: path.resolve('scripts/policy.js') };
        });
      },
    },
  ],
});
