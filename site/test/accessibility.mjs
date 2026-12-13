import { preview } from 'astro';
import { launch } from 'chrome-launcher';
import lighthouse from 'lighthouse';
import { createRequire } from 'node:module';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';

const desktop = createRequire(new URL('../../apps/desktop/package.json', import.meta.url));
const web = createRequire(new URL('../../apps/web/package.json', import.meta.url));
const { chromium } = desktop('@playwright/test');
const server = await preview({ server: { host: '127.0.0.1', port: 0 } });
let chrome;
try {
  chrome = await launch({
    chromePath: chromium.executablePath(),
    logLevel: 'info', // Include chrome-err.log if the browser fails to start.
    chromeFlags: [
      '--headless',
      '--disable-dev-shm-usage',
      // Ubuntu CI restricts user namespaces for Playwright's Chromium.
      ...(process.platform === 'linux' && process.env.CI === 'true' ? ['--no-sandbox'] : []),
    ],
  });
  const base = 'http://127.0.0.1:' + server.port + '/masterrl/';
  const browser = await chromium.connectOverCDP('http://127.0.0.1:' + chrome.port);
  const page = await browser.newPage();
  const categories = ['performance', 'accessibility', 'best-practices', 'seo'];
  for (const path of ['', 'download/', 'guides/', 'terms/', 'privacy/', 'troubleshooting/']) {
    const url = base + path;
    assert.equal((await page.goto(url)).status(), 200);
    for (const link of await page.locator('a').evaluateAll((links) => links.map((a) => a.href))) {
      if (!link.startsWith(base)) {
        assert.ok(link.startsWith('https://github.com/'), link);
        continue;
      }
      const target = new URL(link).pathname.slice('/masterrl/'.length);
      assert.ok(
        existsSync('dist/' + target + (target.endsWith('/') || !target ? 'index.html' : '')),
        link,
      );
    }
    for (const width of [360, 1280]) {
      await page.setViewportSize({ width, height: 800 });
      assert.ok(
        await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
        'Overflow at ' + url,
      );
      await page.addScriptTag({ path: web.resolve('axe-core/axe.min.js') });
      const violations = await page.evaluate(async () =>
        (await window.axe.run()).violations.map((v) => [v.id, v.nodes[0].html]),
      );
      assert.deepEqual(violations, [], url + ' ' + JSON.stringify(violations));
    }
    console.log('axe passed:', url);
  }
  await page.close();
  for (const path of ['', 'download/', 'guides/', 'terms/', 'privacy/', 'troubleshooting/']) {
    const { lhr } = await lighthouse(base + path, {
      port: chrome.port,
      onlyCategories: categories,
      logLevel: 'error',
    });
    const scores = categories.map((name) => lhr.categories[name].score);
    console.log(base + path, scores);
    for (const score of scores) assert.ok(score >= 0.9, JSON.stringify(lhr.runtimeError));
  }
} finally {
  await chrome?.kill();
  await server.stop();
}
