// The Evaluation Lab in a browser window (Electron's Chromium), against the web dev server
// with the core's API answered by the test (lab.e2e.ts). Run from the repo root:
//   pnpm --filter desktop exec playwright test -c ../../tests/e2e/evals/web/playwright.config.ts
// The config imports nothing, so it loads from outside any package.
import path from 'node:path';

const root = path.join(import.meta.dirname, '../../../..');

export default {
  testDir: '.',
  testMatch: '*.e2e.ts',
  outputDir: path.join(root, 'apps/desktop/release/evals-e2e-results'),
  timeout: 90_000,
  workers: 1,
  reporter: process.env.CI ? [['github'], ['list']] : 'list',
  webServer: {
    command: 'pnpm --filter web exec vite --port 5199 --strictPort --host 127.0.0.1',
    cwd: root,
    url: 'http://127.0.0.1:5199/',
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
    env: {
      VITE_MRL_MOCKS: 'off',
      VITE_MRL_API_URL: 'http://127.0.0.1:7899',
      VITE_MRL_API_TOKEN: 'e2e-token',
    },
  },
};
