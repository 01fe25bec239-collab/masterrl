import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse, type JsonBodyType } from 'msw';
import { afterEach, describe, expect, it } from 'vitest';
import { setPrefs } from '../../app/prefs';
import { resetSession, setDesktopBridge } from '../../app/session';
import { fakeCore } from '../../app/session/fake-core';
import { axeViolations, renderDesktop } from '../../app/session/test-render';
import { API_URL } from '../../lib/api';
import { server } from '../../mocks/test-setup';

const url = (path: string) => `${API_URL}/api/v1${path}`;
const json = (body: unknown, status = 200) => HttpResponse.json(body as JsonBodyType, { status });

const NODE_A = 'node_01AAAAAAAAAAAAAAAAAAAAAAAA';
const NODE_B = 'node_01BBBBBBBBBBBBBBBBBBBBBBBB';
const POOL = 'pool_01PPPPPPPPPPPPPPPPPPPPPPPP';

function machine(id: string, hostname: string, extra: Record<string, unknown> = {}) {
  return {
    id,
    hostname,
    pool_id: POOL,
    pool_name: 'Home',
    status: 'ONLINE',
    platform: 'PLATFORM_WSL2',
    arch: 'x86_64',
    gpu_count: 1,
    gpu_models: ['RTX 3050'],
    memory_bytes: 16 * 2 ** 30,
    running_attempts: 0,
    ssh: true,
    this_computer: false,
    transport: 'ssh',
    agent_version: '0.7.0',
    last_heartbeat_at: '2026-11-30T10:00:00Z',
    doctor_at: null,
    status_reason: null,
    ...extra,
  };
}

const machines = [machine(NODE_A, 'laptop-a'), machine(NODE_B, 'laptop-b')];

afterEach(() => {
  setDesktopBridge(undefined);
  resetSession();
});

function common() {
  server.use(
    http.get(url('/machines'), () => json({ items: machines })),
    http.get(url('/pools'), () => json({ items: [{ id: POOL, name: 'Home' }] })),
  );
}

describe('machines', () => {
  it('suggests SSH, trusts the key the person checked, and installs in one click', async () => {
    const user = userEvent.setup();
    common();
    const calls: { path: string; body: unknown }[] = [];
    let trusted = false;
    let polls = 0;
    server.use(
      http.post(url('/machines/transport-advice'), async ({ request }) => {
        calls.push({ path: 'advice', body: await request.json() });
        return json({
          recommended: 'ssh',
          reason: 'This computer can sign in to it, so the app installs the agent for you.',
          options: [
            { transport: 'ssh', label: 'SSH', recommended: true, when: 'You can sign in to it.' },
            {
              transport: 'tailscale',
              label: 'Tailscale',
              recommended: false,
              when: 'Different places.',
            },
          ],
        });
      }),
      http.get(url('/machines/ssh-hosts'), () =>
        json([{ alias: 'laptop-a', hostname: '192.168.1.20', user: 'sam', port: 22 }]),
      ),
      http.post(url('/machines/ssh-check'), () =>
        trusted
          ? json({
              ok: true,
              password_used: false,
              steps: [{ name: 'connect', ok: true, detail: 'signed in to laptop-a as sam' }],
            })
          : json({
              ok: false,
              password_used: false,
              code: 'MRL-LINK-185',
              fingerprint: 'SHA256:abcdef',
              steps: [
                {
                  name: 'connect',
                  ok: false,
                  detail: 'laptop-a has a key this computer has not seen',
                },
              ],
            }),
      ),
      http.post(url('/machines/ssh-trust'), async ({ request }) => {
        calls.push({ path: 'trust', body: await request.json() });
        trusted = true;
        return new HttpResponse(null, { status: 204 });
      }),
      http.post(url('/machines/installs'), async ({ request }) => {
        calls.push({ path: 'install', body: await request.json() });
        return json(
          {
            id: 'inst-1',
            pool_id: POOL,
            target: 'laptop-a',
            state: 'RUNNING',
            steps: [],
            created_at: '2026-11-30T10:00:00Z',
          },
          202,
        );
      }),
      http.get(url('/machines/installs/inst-1'), () => {
        polls += 1;
        const steps = [
          { name: 'connect', ok: true, detail: 'signed in to laptop-a as sam with your SSH key' },
          {
            name: 'upload',
            ok: true,
            detail: 'copied mrl-agent-linux-x86_64 (24 MB, SHA-256 checked)',
          },
        ];
        return json(
          polls < 2
            ? {
                id: 'inst-1',
                pool_id: POOL,
                target: 'laptop-a',
                state: 'RUNNING',
                steps,
                created_at: '2026-11-30T10:00:00Z',
              }
            : {
                id: 'inst-1',
                pool_id: POOL,
                target: 'laptop-a',
                state: 'SUCCEEDED',
                node_id: NODE_A,
                steps: [...steps, { name: 'verify', ok: true, detail: 'laptop-a is online' }],
                created_at: '2026-11-30T10:00:00Z',
              },
        );
      }),
    );
    const { container } = await renderDesktop('/machines', { core: fakeCore({ step: 'done' }) });
    expect(await screen.findByRole('link', { name: 'laptop-a' })).toBeDefined();
    await user.click(screen.getByRole('button', { name: 'Add a machine' }));
    const ssh = screen.getByRole('group', { name: 'Can this computer sign in to it with SSH?' });
    await user.click(within(ssh).getByRole('radio', { name: 'Yes' }));
    await user.click(screen.getByRole('button', { name: 'Suggest a way to connect' }));
    expect(await screen.findByRole('heading', { name: 'Suggested: SSH' })).toBeDefined();
    expect(calls[0]?.body).toEqual({ same_network: false, ssh: true, outbound_only: false });
    expect(await axeViolations(container)).toEqual([]);

    await user.type(screen.getByLabelText('Machine name or address'), 'laptop-a');
    await user.click(screen.getByRole('button', { name: 'Check the connection' }));
    expect(await screen.findByText('SHA256:abcdef')).toBeDefined();
    await user.click(screen.getByRole('button', { name: "Trust this machine's key" }));
    await user.click(await screen.findByRole('button', { name: 'Install the agent' }));
    expect(
      await screen.findByRole('heading', { name: 'laptop-a is ready' }, { timeout: 5000 }),
    ).toBeDefined();
    expect(screen.getByText('laptop-a is online')).toBeDefined();
    expect(
      screen
        .getByRole('link', { name: 'Open laptop-a and its Doctor report' })
        .getAttribute('href'),
    ).toContain(NODE_A);
    expect(calls.find((c) => c.path === 'trust')?.body).toEqual({
      host: 'laptop-a',
      port: null,
      fingerprint: 'SHA256:abcdef',
    });
    expect(calls.find((c) => c.path === 'install')?.body).toEqual({
      pool: POOL,
      target: 'laptop-a',
      user: null,
      port: null,
      password: null,
    });
    expect(await axeViolations(container)).toEqual([]);
  });

  it('adds this computer with one button and follows the install', async () => {
    const user = userEvent.setup();
    common();
    let body: unknown;
    server.use(
      http.post(url('/machines/installs'), async ({ request }) => {
        body = await request.json();
        return json(
          {
            id: 'inst-here',
            pool_id: POOL,
            target: 'this_computer',
            state: 'RUNNING',
            steps: [],
            created_at: '2026-11-30T10:00:00Z',
          },
          202,
        );
      }),
      http.get(url('/machines/installs/inst-here'), () =>
        json({
          id: 'inst-here',
          pool_id: POOL,
          target: 'this_computer',
          state: 'SUCCEEDED',
          node_id: NODE_A,
          steps: [{ name: 'verify', ok: true, detail: 'this computer is online' }],
          created_at: '2026-11-30T10:00:00Z',
        }),
      ),
    );
    const { container } = await renderDesktop('/machines', { core: fakeCore({ step: 'done' }) });
    await user.click(await screen.findByRole('button', { name: 'Add a machine' }));
    await user.click(screen.getByRole('button', { name: 'Add this computer' }));
    expect(await screen.findByRole('heading', { name: 'This computer is ready' })).toBeDefined();
    expect(body).toEqual({ pool: POOL, target: 'this_computer' });
    expect(
      screen.getByRole('link', { name: 'Open this computer and its Doctor report' }),
    ).toBeDefined();
    expect(await axeViolations(container)).toEqual([]);
  });

  it('gives the one-line install command for a machine that only dials out', async () => {
    const user = userEvent.setup();
    common();
    let body: unknown;
    // A new install has no pool yet: the first machine makes one.
    let pools: { id: string; name: string }[] = [];
    let made: unknown;
    server.use(
      http.get(url('/pools'), () => json({ items: pools })),
      http.post(url('/pools'), async ({ request }) => {
        made = await request.json();
        pools = [{ id: POOL, name: 'My machines' }];
        return json({ id: POOL, name: 'My machines' }, 201);
      }),
      http.post(url('/machines/transport-advice'), () =>
        json({
          recommended: 'cloudflare_tunnel',
          reason: 'The machine can only make outgoing connections.',
          options: [
            {
              transport: 'cloudflare_tunnel',
              label: 'Cloudflare Tunnel',
              recommended: true,
              when: 'Outgoing only.',
            },
          ],
        }),
      ),
      http.post(url('/machines/install-command'), async ({ request }) => {
        body = await request.json();
        return json(
          {
            command: 'curl … | sh -s -- --token mrlj_x',
            before: 'Run this on the machine.',
            expires_at: '2026-11-30T11:00:00Z',
          },
          201,
        );
      }),
    );
    await renderDesktop('/machines', { core: fakeCore({ step: 'done' }) });
    await user.click(await screen.findByRole('button', { name: 'Add a machine' }));
    const out = screen.getByRole('group', { name: /only make outgoing connections/ });
    await user.click(within(out).getByRole('radio', { name: 'Yes' }));
    await user.click(screen.getByRole('button', { name: 'Suggest a way to connect' }));
    await user.type(await screen.findByLabelText('Tunnel address'), 'agent.example.com');
    await user.click(screen.getByRole('button', { name: 'Show the install command' }));
    expect(await screen.findByText('curl … | sh -s -- --token mrlj_x')).toBeDefined();
    expect(body).toEqual({
      pool: POOL,
      system: 'linux',
      endpoint: { kind: 'cloudflare_tunnel', hostname: 'agent.example.com' },
    });
    expect(made).toEqual({ name: 'My machines' });
  });

  it('shows a machine: hardware, live use, its Doctor report and running work', async () => {
    setPrefs({ mode: 'advanced' });
    common();
    let refreshed = false;
    const encoder = new TextEncoder();
    const sample = {
      at: '2026-11-30T10:00:00Z',
      status: 'ONLINE',
      running_attempts: 1,
      ram_used_bytes: 6 * 2 ** 30,
      ram_total_bytes: 16 * 2 ** 30,
      unified_memory: false,
      memory_pressure: null,
      gpus: [
        {
          index: 0,
          model: 'RTX 3050',
          utilization_percent: 64,
          memory_used_bytes: 2 ** 31,
          memory_total_bytes: 2 ** 32,
          temperature_c: 70,
          thermal_throttling: false,
        },
      ],
    };
    let preparation = '';
    let preparationCount = 0;
    let listed = false;
    server.use(
      http.get(url(`/nodes/${NODE_A}`), () =>
        json({
          id: NODE_A,
          pool_id: POOL,
          hostname: 'laptop-a',
          lifecycle: 'STATIC',
          status: 'ONLINE',
          status_version: 1,
          session_epoch: 1,
          running_attempts: 1,
          labels: {},
          created_at: '2026-11-30T09:00:00Z',
          agent_version: '0.7.0',
          last_heartbeat_at: '2026-11-30T10:00:00Z',
          gpus: [
            {
              id: 'g',
              index: 0,
              model: 'RTX 3050',
              vram_total_bytes: 2 ** 32,
              vendor: 'nvidia',
              arch: 'sm_86',
              device_uuid: 'GPU-1',
              health: 'OK',
            },
          ],
        }),
      ),
      http.get(
        url(`/machines/${NODE_A}/live`),
        () =>
          new HttpResponse(
            new ReadableStream({
              start(c) {
                c.enqueue(encoder.encode(`event: sample\ndata: ${JSON.stringify(sample)}\n\n`));
              },
            }),
            { headers: { 'Content-Type': 'text/event-stream' } },
          ),
      ),
      http.get(url(`/machines/${NODE_A}/attempts`), () =>
        json({
          hidden: 1,
          items: [
            {
              attempt_id: 'att_1',
              job_id: 'job_1',
              kind: 'TRAIN',
              role: 'trainer',
              state: 'RUNNING',
              run_id: 'run_1',
              started_at: '2026-11-30T09:30:00Z',
            },
          ],
        }),
      ),
      http.get(url(`/machines/${NODE_A}/doctor/environment`), () =>
        json([
          ...(listed
            ? [
                {
                  operation: 'list',
                  task: '',
                  update: {
                    phase: 'ready',
                    profiles: [{ task: 'sft_lora', can_check_python: false }],
                  },
                },
              ]
            : []),
          ...(preparation
            ? [
                {
                  operation: 'prepare',
                  task: 'sft_lora',
                  update: { phase: preparation },
                },
              ]
            : []),
        ]),
      ),
      http.post(url(`/machines/${NODE_A}/doctor/environment`), async ({ request }) => {
        const body = await request.json();
        if (JSON.stringify(body) === '{"operation":"list"}') {
          listed = true;
        } else {
          expect(body).toEqual({ operation: 'prepare', task: 'sft_lora' });
          preparationCount += 1;
          preparation = preparationCount === 1 ? 'failed' : 'installing';
        }
        return new HttpResponse(null, { status: 202 });
      }),
      http.post(url(`/machines/${NODE_A}/doctor/run`), () => {
        refreshed = true;
        return json({
          node_id: NODE_A,
          taken_at: '2026-11-30T10:01:00Z',
          source: 'ssh',
          report: {},
        });
      }),
      http.get(url(`/machines/${NODE_A}/doctor`), () =>
        json({
          node_id: NODE_A,
          can_run: true,
          latest: {
            node_id: NODE_A,
            source: 'ssh',
            taken_at: '2026-11-30T09:59:00Z',
            report: {
              platform: 'PLATFORM_WSL2',
              fits: 'models up to 1.5B with LoRA',
              can: [
                {
                  task: 'sft_lora',
                  name: refreshed ? 'Updated fine-tuning report' : 'LoRA fine-tuning',
                  download_first_gb_low: 2,
                  download_first_gb_high: 3,
                },
              ],
              cannot: [{ task: 'mlx', name: 'MLX fine-tuning', blocked_by: 'needs Apple silicon' }],
              to_install: [
                {
                  id: 'cuda',
                  name: 'NVIDIA driver',
                  summary: 'Update the driver.',
                  download_gb_low: 0.6,
                  download_gb_high: 0.8,
                  system: true,
                },
              ],
              checks: [{ check: 'gpu', outcome: 'PASS', summary: 'RTX 3050 found' }],
            },
          },
        }),
      ),
      http.get(url('/machines/link-checks'), () => json({ items: [] })),
    );
    const { container } = await renderDesktop(`/machines/${NODE_A}`, {
      core: fakeCore({ step: 'done' }),
    });
    expect(await screen.findByRole('heading', { name: 'laptop-a', level: 1 })).toBeDefined();
    const doctor = await screen.findByRole('region', { name: 'Can' });
    expect(within(doctor).getByText(/LoRA fine-tuning/)).toBeDefined();
    expect(within(doctor).getByText(/first time downloads 2–3 GB/)).toBeDefined();
    expect(
      within(screen.getByRole('region', { name: "Can't" })).getByText(
        /MLX fine-tuning: needs Apple silicon/,
      ),
    ).toBeDefined();
    expect(
      within(screen.getByRole('region', { name: 'To install' })).getByText(
        /NVIDIA driver \(0\.6–0\.8 GB/,
      ),
    ).toBeDefined();
    expect(await screen.findByRole('region', { name: 'GPU 0: RTX 3050 usage' })).toBeDefined();
    expect(screen.getByText('Memory: 6.0 GB of 16 GB')).toBeDefined();
    expect(await screen.findByText('And 1 you can’t see.'.replace('’', "'"))).toBeDefined();
    await userEvent.setup().click(screen.getByRole('button', { name: 'Run the Doctor again' }));
    expect(await screen.findByText(/Updated fine-tuning report/)).toBeDefined();
    expect(screen.getByRole('button', { name: 'Run the Doctor again' })).toBeDefined();
    const user = userEvent.setup();
    await user.click(screen.getByRole('button', { name: 'Load task environments' }));
    await user.click(await screen.findByRole('button', { name: 'Prepare this task' }));
    await user.click(await screen.findByRole('button', { name: 'Resume download' }));
    expect(await screen.findByText(/Downloading and installing/)).toBeDefined();
    expect(
      screen.getByRole<HTMLButtonElement>('button', { name: 'Prepare this task' }).disabled,
    ).toBe(true);
    await waitFor(async () => {
      expect(await axeViolations(container)).toEqual([]);
    });
  });

  it('shows the Link Doctor result: speed, a blocked port and its firewall fix', async () => {
    const user = userEvent.setup();
    common();
    let started: unknown;
    const view = {
      id: 'chk-1',
      node_a: { id: NODE_A, name: 'laptop-a' },
      node_b: { id: NODE_B, name: 'laptop-b' },
      address: '192.168.1.20',
      port: 29500,
      state: 'DONE',
      waiting_for: [],
      created_at: '2026-11-30T10:00:00Z',
      finished_at: '2026-11-30T10:01:00Z',
      result: {
        rating: 'usable',
        ready: false,
        a_to_b_mbps: 410,
        b_to_a_mbps: 380,
        rtt_ms: 2.4,
        clock_offset_ms: 3,
        method: 'tcp',
        wifi: ['laptop-b'],
        alternatives: ['Train on laptop-a alone.'],
        findings: [
          {
            code: 'MRL-LINK-004',
            blocking: true,
            machine: 'laptop-a',
            detail: 'laptop-b reached laptop-a on port 29500 but not on 29501.',
            fix: [
              "In PowerShell as administrator, run `New-NetFirewallRule -DisplayName 'MasterRL link' -Direction Inbound -Protocol TCP -LocalPort 29500-29502 -Action Allow`.",
            ],
          },
          {
            code: 'MRL-LINK-003',
            blocking: false,
            machine: null,
            detail: 'laptop-b on Wi-Fi. Connect them with network cables.',
            fix: [],
          },
        ],
      },
    };
    server.use(
      http.post(url('/machines/link-checks'), async ({ request }) => {
        started = await request.json();
        return json(view, 201);
      }),
      http.get(url('/machines/link-checks/chk-1'), () => json(view)),
    );
    const { container } = await renderDesktop('/machines', { core: fakeCore({ step: 'done' }) });
    await user.click(await screen.findByRole('button', { name: 'Check the link' }));
    const result = await screen.findByRole('region', { name: 'Link check laptop-a and laptop-b' });
    expect(within(result).getByText('410 Mbit/s')).toBeDefined();
    expect(
      within(result).getByText(/A firewall is blocking the machines from talking/),
    ).toBeDefined();
    expect(within(result).getByText(/-LocalPort 29500-29502/)).toBeDefined();
    expect(within(result).getByText('Train on laptop-a alone.')).toBeDefined();
    expect(started).toEqual({
      node_a: NODE_A,
      node_b: NODE_B,
      project_id: 'prj_support_bot',
      address: null,
    });
    expect(await axeViolations(container)).toEqual([]);
  });
});
