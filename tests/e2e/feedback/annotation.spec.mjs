import { test, expect } from '../../../apps/desktop/node_modules/@playwright/test/index.mjs';

test('a keyboard reviewer labels 20 pairs, then skips with a timed, retryable reason', async ({
  page,
}) => {
  const task = {
    id: 'fbt_pairs',
    name: 'Pairs',
    project_id: 'prj_lab',
    state: 'OPEN',
    kind: 'pairwise',
    items: 21,
    complete: 0,
  };
  const submissions = [];
  let failed;
  await page.route('http://127.0.0.1:7809/api/v1/**', async (route) => {
    const req = route.request();
    const path = new URL(req.url()).pathname.slice('/api/v1'.length);
    const reply = (json, status = 200) => route.fulfill({ status, json });
    switch (path) {
      case '/auth/me':
        return reply({ principal_kind: 'user', roles: [], sign_in: 'not_configured' });
      case '/me/scopes':
        return reply({
          orgs: [
            {
              id: 'org_lab',
              name: 'Lab',
              workspaces: [
                { id: 'ws_lab', name: 'Lab', projects: [{ id: 'prj_lab', name: 'Lab' }] },
              ],
            },
          ],
        });
      case '/feedback/tasks/fbt_pairs':
        return reply(task);
      case '/feedback/tasks/fbt_pairs/agreement':
        return reply({ title: 'Denied', status: 403 }, 403);
      case '/feedback/tasks/fbt_pairs/next-item':
        return reply({
          id: `fbi_${submissions.length}`,
          lease_id: `lease-${submissions.length}`,
          task_id: task.id,
          kind: task.kind,
          prompt: `Question ${submissions.length}`,
          left: 'A',
          right: 'B',
          guidelines: 'Choose an answer.',
        });
      case `/feedback/items/fbi_${submissions.length}/records`: {
        const body = req.postDataJSON();
        if (body.skip_reason && !failed) {
          failed = body;
          return route.abort();
        }
        submissions.push(body);
        return reply({ id: `fbr_${submissions.length}`, skipped: !!body.skip_reason }, 201);
      }
      default:
        return reply({ title: 'Missing route', status: 404 }, 404);
    }
  });
  await page.goto('/#/feedback/fbt_pairs');
  await page.getByRole('button', { name: 'Get an item' }).press('Enter');
  for (let i = 0; i < 20; i++) {
    await expect(page.getByText(`Question ${i}`, { exact: true })).toBeVisible();
    await page.keyboard.press('Alt+ArrowLeft');
    await expect(page.getByText('Label saved.')).toBeVisible();
    await page.getByRole('button', { name: 'Next item' }).press('Enter');
  }
  await expect(page.getByText('Question 20')).toBeVisible();
  expect(
    submissions.every(
      (s, i) =>
        s.lease_id === `lease-${i}` &&
        s.value.choice === 'left' &&
        s.client_key &&
        Number.isInteger(s.time_ms),
    ),
  ).toBeTruthy();
  await expect(page.getByRole('timer')).toHaveText(/Elapsed time · [1-9]/);
  const skip = page.getByRole('button', { name: 'Skip item' });
  await expect(skip).toBeDisabled();
  await page.getByLabel('Reason for skipping').fill('Missing context');
  await skip.press('Enter');
  await page.getByRole('button', { name: 'Retry submission' }).press('Enter');
  await expect(page.getByText('Item skipped.')).toBeVisible();
  expect(submissions[20]).toEqual(failed);
  expect(failed.lease_id).toBe('lease-20');
  expect(failed.skip_reason).toBe('Missing context');
  expect(failed.time_ms).toBeGreaterThanOrEqual(1000);
});

test('a maintainer grants clearance and retries a gold item with the original key', async ({
  page,
}) => {
  const writes = [];
  await page.route('http://127.0.0.1:7809/api/v1/**', async (route) => {
    const req = route.request();
    const path = new URL(req.url()).pathname.slice('/api/v1'.length);
    const reply = (json, status = 200) => route.fulfill({ status, json });
    if (req.method() !== 'GET')
      writes.push({ path, body: req.postDataJSON(), key: req.headers()['idempotency-key'] });
    switch (path) {
      case '/auth/me':
        return reply({ principal_kind: 'local_owner', roles: [], sign_in: 'not_configured' });
      case '/me/scopes':
        return reply({
          orgs: [
            {
              id: 'org_lab',
              name: 'Lab',
              workspaces: [
                { id: 'ws_lab', name: 'Lab', projects: [{ id: 'prj_lab', name: 'Lab' }] },
              ],
            },
          ],
        });
      case '/feedback/tasks/fbt_pairs':
        return reply({
          id: 'fbt_pairs',
          name: 'Pairs',
          project_id: 'prj_lab',
          kind: 'pairwise',
          state: 'OPEN',
          items: 2,
          complete: 0,
        });
      case '/feedback/tasks/fbt_pairs/agreement':
        return reply({ annotators: [], disputed: ['fbi_split'], complete: 0 });
      case '/feedback/items/fbi_split':
        return reply({
          id: 'fbi_split',
          kind: 'pairwise',
          prompt: 'Review',
          left: 'A',
          right: 'B',
        });
      case '/feedback/items/fbi_split:resolve':
        return reply({ items: [] });
      case '/feedback/tasks/fbt_pairs/members/local-owner':
        return route.fulfill({ status: 204 });
      case '/feedback/tasks/fbt_pairs/items':
        if (writes.filter((w) => w.path === path).length === 1) return route.abort();
        return reply({ ids: ['fbi_gold'] }, 201);
      case '/feedback/tasks/fbt_pairs/guidelines':
        return reply({ guideline_version: 2 });
      default:
        return reply({ items: [] });
    }
  });
  await page.goto('/#/feedback/fbt_pairs');
  await page.getByText('Manage task', { exact: true }).click();
  await page.getByLabel('Queue member user ID').fill('local-owner');
  await page.getByLabel('Queue access (maintainers only)').selectOption('pii');
  await page.getByRole('button', { name: 'Update queue access' }).click();
  await expect(page.getByText('Queue access updated.')).toBeVisible();
  expect(writes[0].body).toEqual({ member: true, pii_allowed: true });
  await page.getByLabel('Prompt', { exact: true }).fill('Choose');
  await page.getByLabel('First answer', { exact: true }).fill('A');
  await page.getByLabel('Second answer', { exact: true }).fill('B');
  await page.getByLabel('Contains restricted personal data').check();
  await page.getByLabel('Gold answer').selectOption('b');
  const add = page.getByRole('button', { name: 'Add item' });
  await add.click();
  await expect(page.getByRole('alert')).toBeVisible();
  await add.click();
  await expect(page.getByText('Item added.')).toBeVisible();
  expect(writes[1]).toEqual(writes[2]);
  expect(writes[1].body.items[0]).toMatchObject({
    gold: { choice: 'b' },
    origin: { sensitivity: 'restricted-pii' },
  });
  await page.getByLabel('Guidelines', { exact: true }).fill('New rules');
  await page.getByRole('button', { name: 'Save new guideline version' }).click();
  await expect(page.getByText('Guidelines saved.')).toBeVisible();
  await page.getByRole('button', { name: 'Discard item' }).click();
  await expect.poll(() => writes.length).toBe(5);
  expect(writes.slice(1).every((w) => w.key)).toBeTruthy();
});

test('a stale tab keeps its lease on retry and clears its draft on reassignment', async ({
  page,
}) => {
  const task = {
    id: 'fbt_tabs',
    name: 'Tabs',
    project_id: 'prj_lab',
    state: 'OPEN',
    kind: 'correction',
    items: 1,
    complete: 0,
  };
  const submissions = [];
  let lease = 'first';
  await page.route('http://127.0.0.1:7809/api/v1/**', async (route) => {
    const req = route.request();
    const reply = (json, status = 200) => route.fulfill({ status, json });
    switch (new URL(req.url()).pathname.slice('/api/v1'.length)) {
      case '/auth/me':
        return reply({ principal_kind: 'user', roles: [], sign_in: 'not_configured' });
      case '/me/scopes':
        return reply({
          orgs: [
            {
              id: 'org_lab',
              name: 'Lab',
              workspaces: [
                { id: 'ws_lab', name: 'Lab', projects: [{ id: 'prj_lab', name: 'Lab' }] },
              ],
            },
          ],
        });
      case '/feedback/tasks/fbt_tabs':
        return reply(task);
      case '/feedback/tasks/fbt_tabs/agreement':
        return reply({ title: 'Denied', status: 403 }, 403);
      case '/feedback/tasks/fbt_tabs/next-item':
        return reply({
          id: 'fbi_same',
          task_id: task.id,
          kind: task.kind,
          prompt: 'Question',
          response: 'A',
          lease_id: lease,
          guidelines: `Rules for ${lease}`,
        });
      case '/feedback/items/fbi_same/records': {
        const body = req.postDataJSON();
        submissions.push(body);
        if (body.lease_id !== lease) return reply({ title: 'Expired', status: 409 }, 409);
        return reply({ id: 'fbr_answer', skipped: false }, 201);
      }
      default:
        return reply({ title: 'Missing route', status: 404 }, 404);
    }
  });
  await page.goto('/#/feedback/fbt_tabs');
  await page.getByRole('button', { name: 'Get an item' }).click();
  const correction = page.getByLabel('Corrected answer');
  const reason = page.getByLabel('Reason for skipping');
  const submit = page.getByRole('button', { name: 'Save correction' });
  await correction.fill('A draft');
  await reason.fill('Old reason');
  lease = 'replacement';
  await submit.click();
  await page.getByRole('button', { name: 'Retry submission' }).click();
  await expect.poll(() => submissions.length).toBe(2);
  expect(submissions[0].lease_id).toBe('first');
  expect(submissions[1]).toEqual(submissions[0]);
  await page.getByRole('button', { name: 'Next item' }).click();
  await expect(page.getByText('Rules for replacement')).toBeVisible();
  await expect(correction).toHaveValue('');
  await expect(reason).toHaveValue('');
  await expect(page.getByRole('button', { name: 'Retry submission' })).toHaveCount(0);
  await correction.fill('A new answer');
  await submit.click();
  await expect(page.getByText('Label saved.')).toBeVisible();
  expect(submissions[2]).toMatchObject({
    lease_id: 'replacement',
    value: { text: 'A new answer' },
  });
  expect(submissions[2].client_key).not.toBe(submissions[0].client_key);
});
