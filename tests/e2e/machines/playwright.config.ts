/**
 * The machines e2e suite: the desktop app (dev build, real core) adds a machine over SSH to a
 * containerized SSH server and shows its Doctor report. Run from apps/desktop:
 * `pnpm exec playwright test -c ../../tests/e2e/machines/playwright.config.ts`. A plain object:
 * this folder sits outside the package that has Playwright.
 */
export default {
  testDir: '.',
  testMatch: '*.e2e.ts',
  outputDir: '../../../apps/desktop/release/machines-e2e-results',
  workers: 1,
  fullyParallel: false,
  timeout: 600_000,
  expect: { timeout: 30_000 },
  reporter: process.env.CI ? [['github'], ['list']] : 'list',
};
