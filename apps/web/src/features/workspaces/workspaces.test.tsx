import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it } from 'vitest';
import { resetSession, setDesktopBridge } from '../../app/session';
import { fakeCore } from '../../app/session/fake-core';
import { renderDesktop, axeViolations } from '../../app/session/test-render';
import { workspaceSources } from './workspace-sources.registry';

afterEach(() => {
  setDesktopBridge(undefined);
  resetSession();
});

describe('workspace switcher', () => {
  it('has the Solo source first, with unique ids', () => {
    expect(workspaceSources[0]?.id).toBe('solo');
    const ids = workspaceSources.map((s) => s.id);
    expect(new Set(ids).size).toBe(ids.length);
  });

  it('lists this computer and the teams from the setup profile', async () => {
    const user = userEvent.setup();
    const core = fakeCore({
      step: 'done',
      teams: [{ name: 'Research lab', address: 'https://core.lab.example', role: 'researcher' }],
    });
    const { container, fake } = await renderDesktop('/', { core });
    await user.click(await screen.findByRole('button', { name: 'This computer' }));
    const dialog = await screen.findByRole('dialog', { name: 'Switch workspace' });
    expect(
      within(dialog)
        .getByRole('button', { name: /This computer/ })
        .getAttribute('aria-current'),
    ).toBe('true');
    const team = await within(dialog).findByRole('button', { name: /Research lab/ });
    expect(team.textContent).toContain('Your role: researcher');
    expect(await axeViolations(container)).toEqual([]);
    const { server } = await import('../../mocks/test-setup');
    const { http, HttpResponse } = await import('msw');
    const { API_URL } = await import('../../lib/api');
    const { mrl } = await import('../../app/session');
    const address = 'https://core.lab.example';
    const requests: unknown[] = [];
    server.use(
      http.post(API_URL + '/api/v1/team/desktop', () =>
        HttpResponse.json({
          identity: {
            org: 'org_lab',
            name: 'Research lab',
            role: 'researcher',
            address,
            user: 'usr_me',
          },
        }),
      ),
      http.post(API_URL + '/api/v1/team/workspace', async ({ request }) => {
        const body = (await request.json()) as { path: string };
        requests.push(body);
        return HttpResponse.json(
          body.path.endsWith('/runs') ? { job_id: 'job_queued' } : { orgs: [] },
        );
      }),
    );
    await user.click(team);
    expect(within(dialog).getByText('https://core.lab.example')).toBeDefined();
    await user.click(within(dialog).getByRole('button', { name: 'Open team' }));
    await screen.findByRole('button', { name: 'Research lab' });
    expect(fake.bridge.workspace.open).not.toHaveBeenCalled();
    const body = { algorithm_id: 'sft', base_model_version_id: 'mv_test', name: 'Training' };
    const result = await mrl().POST('/api/v1/projects/{prj}/runs', {
      path: { prj: 'prj_lab' },
      body,
      headers: { 'Idempotency-Key': 'once' },
    });
    expect(result.job_id).toBe('job_queued');
    expect(requests).toContainEqual(
      expect.objectContaining({
        address,
        path: '/api/v1/projects/prj_lab/runs',
        method: 'POST',
        body: JSON.stringify(body),
        idempotency_key: 'once',
      }),
    );
    await user.click(screen.getByRole('button', { name: 'Research lab' }));
    const switcher = within(await screen.findByRole('dialog', { name: 'Switch workspace' }));
    expect(switcher.getAllByRole('button', { name: /Research lab/ })).toHaveLength(1);
    expect(
      switcher.getByRole('button', { name: /Research lab/ }).getAttribute('aria-current'),
    ).toBe('true');
    await user.click(switcher.getByRole('button', { name: /This computer/ }));
    await screen.findByRole('button', { name: 'This computer' });
  });
});
