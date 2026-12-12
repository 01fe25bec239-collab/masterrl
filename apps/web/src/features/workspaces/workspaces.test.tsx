import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { resetSession, setDesktopBridge } from '../../app/session';
import { fakeCore } from '../../app/session/fake-core';
import { renderDesktop, axeViolations } from '../../app/session/test-render';
import { workspaceSources } from './workspace-sources.registry';

afterEach(() => {
  setDesktopBridge(undefined);
  resetSession();
  vi.unstubAllGlobals();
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

const teamAddress = 'https://lab.example';
async function openTeam() {
  const { server } = await import('../../mocks/test-setup');
  const { http, HttpResponse } = await import('msw');
  const { API_URL } = await import('../../lib/api');
  const { switchWorkspace } = await import('../team/active');
  const view = await renderDesktop('/', {
    core: fakeCore({
      step: 'done',
      signIn: 'active',
      teams: [{ name: 'Lab', role: 'owner', address: teamAddress }],
    }),
  });
  server.use(
    http.post(API_URL + '/api/v1/team/desktop', async ({ request }) =>
      HttpResponse.json({
        identity: {
          name: 'Lab',
          org: 'org_team',
          address: ((await request.json()) as { address: string }).address,
          user: 'usr_a',
          role: 'owner',
        },
        overview: {
          history: [],
          usage: [],
          queue: [],
          members: [],
          machines: [],
          personal: [],
          revision: 1,
          transport: 'lan',
          preemption: false,
        },
      }),
    ),
  );
  await switchWorkspace(teamAddress);
  return { server, http, HttpResponse, API_URL, router: view.router };
}
it('uses Solo resources for copying and installation while viewing a team', async () => {
  const { server, http, HttpResponse, API_URL, router } = await openTeam();
  const scopes = (name: string) => ({
    orgs: [
      {
        id: 'org',
        name,
        workspaces: [
          { id: 'empty', name: 'Empty', projects: [] },
          { id: 'ws', name, projects: [{ id: 'prj_' + name, name }] },
        ],
      },
    ],
  });
  const machines = (name: string) => ({
    items: [{ id: 'node_' + name, hostname: name, status: 'ONLINE' }],
  });
  server.use(
    http.get(API_URL + '/api/v1/machines', () => HttpResponse.json(machines('Local machine'))),
    http.get(API_URL + '/api/v1/me/scopes', () => HttpResponse.json(scopes('Local project'))),
    http.post(API_URL + '/api/v1/team/workspace', async ({ request }) => {
      const { path } = (await request.json()) as { path: string };
      return HttpResponse.json(
        path.endsWith('/machines') ? machines('Remote machine') : scopes('Remote project'),
      );
    }),
  );
  await act(() => router.navigate({ to: '/team' }));
  await screen.findByText('Copy a Solo project');
  expect(await screen.findByText(/Copy Local project/)).toBeDefined();
  await userEvent.click(screen.getByRole('button', { name: 'Leave view' }));
  expect(await screen.findByRole('option', { name: 'Local machine' })).toBeDefined();
  expect(screen.queryByRole('option', { name: 'Remote machine' })).toBeNull();
});
it('keeps full parts and both files on the original team when switching between files', async () => {
  const { server, http, HttpResponse, API_URL } = await openTeam();
  const { activeAddress, switchWorkspace } = await import('../team/active');
  const { UploadPanel } = await import('../models/UploadPanel');
  vi.stubGlobal(
    'Worker',
    class {
      onmessage?: (event: { data: { hash: string } }) => void;
      postMessage() {
        this.onmessage?.({ data: { hash: '00'.repeat(32) } });
      }
      terminate() {}
    },
  );
  const size = 2 * 1024 * 1024;
  const writes: string[] = [];
  server.use(
    http.post(API_URL + '/api/v1/team/workspace', async ({ request }) => {
      const { path, address, body } = (await request.json()) as {
        path: string;
        address: string;
        body?: string;
      };
      writes.push(address + path);
      if (path.endsWith(':complete') && activeAddress() === teamAddress)
        await switchWorkspace('https://other.example');
      return HttpResponse.json({
        id: 'up_data',
        state: 'OPEN',
        project_id: 'prj_team',
        filename: body ? (JSON.parse(body) as { filename: string }).filename : 'data.bin',
        sha256: '00'.repeat(32),
        part_count: 1,
        part_size: size,
        parts_received: [],
        expires_at: '2099-01-01T00:00:00Z',
      });
    }),
    http.put(API_URL + '/api/v1/uploads/up_data/parts/0', () => {
      writes.push('Solo');
      return HttpResponse.json({});
    }),
    http.put(API_URL + '/api/v1/team/workspace/uploads/up_data/parts/0', async ({ request }) => {
      writes.push(
        (new URL(request.url).searchParams.get('address') ?? '') +
          ' part ' +
          String((await request.arrayBuffer()).byteLength),
      );
      return HttpResponse.json({});
    }),
  );
  render(
    <QueryClientProvider client={new QueryClient()}>
      <UploadPanel project="prj_team" onFiles={() => {}} />
    </QueryClientProvider>,
  );
  const user = userEvent.setup();
  await user.upload(
    screen.getByLabelText(/Choose files/),
    ['data.bin', 'other.bin'].map((name) => new File([new Uint8Array(size)], name)),
  );
  await user.click(screen.getByRole('button', { name: 'Upload or resume' }));
  await screen.findByText('Files uploaded.');
  expect(activeAddress()).toBe('https://other.example');
  const fileWrites = [
    teamAddress + '/api/v1/uploads',
    teamAddress + ' part ' + String(size),
    teamAddress + '/api/v1/uploads/up_data:complete',
  ];
  expect(writes).toEqual([...fileWrites, ...fileWrites]);
});
