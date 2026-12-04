import { fileURLToPath } from 'node:url';
import { defineConfig } from '../../../../apps/desktop/node_modules/@playwright/test/index.mjs';

export default defineConfig({
  testDir: '.',
  outputDir: process.env.MRL_UI_TRAINING_OUTPUT ?? '../../../../apps/desktop/release/p36-results',
  testMatch: '*.spec.mjs',
  workers: 1,
  timeout: 600_000,
  use: {
    baseURL: 'http://127.0.0.1:5196',
    serviceWorkers: 'block',
    actionTimeout: 20_000,
    trace: 'retain-on-failure',
  },
  webServer: {
    command: 'pnpm --filter web dev --host 127.0.0.1 --port 5196 --strictPort',
    cwd: fileURLToPath(new URL('../../../../', import.meta.url)),
    url: 'http://127.0.0.1:5196',
    env: {
      VITE_MRL_MOCKS: 'off',
      VITE_MRL_API_TOKEN: 'training-browser',
      VITE_MRL_API_URL: process.env.MRL_UI_TRAINING_URL,
    },
  },
});
