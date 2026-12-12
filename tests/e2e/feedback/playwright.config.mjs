import { fileURLToPath } from 'node:url';
import { defineConfig } from '../../../apps/desktop/node_modules/@playwright/test/index.mjs';

export default defineConfig({
  testDir: '.',
  testMatch: '*.spec.mjs',
  outputDir: '../../../apps/desktop/release/p39-results',
  use: { baseURL: 'http://127.0.0.1:5196', serviceWorkers: 'block' },
  webServer: {
    command: 'pnpm --filter web dev --host 127.0.0.1 --port 5196 --strictPort',
    cwd: fileURLToPath(new URL('../../../', import.meta.url)),
    url: 'http://127.0.0.1:5196',
    env: {
      VITE_MRL_MOCKS: 'off',
      VITE_MRL_API_TOKEN: 'browser-test',
      VITE_MRL_API_URL: 'http://127.0.0.1:7809',
    },
  },
});
