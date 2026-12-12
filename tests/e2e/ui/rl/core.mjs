import { createServer } from 'node:http';
import { readFileSync } from 'node:fs';

const fixture = (path) =>
  JSON.parse(readFileSync(new URL('../../../../' + path, import.meta.url), 'utf8'));
const catalog = fixture('crates/mrl-server/src/modules/rewards/components.json');
const config_schema = fixture(
  'python/adapters/mrl-adapter-trl/src/mrl_adapter_trl/rl/grpo.schema.json',
);
const metricNames = [
  'rl/reward/mean',
  'rl/reward/component/math.verify/mean',
  'rl/kl_ref',
  'rl/entropy',
  'rl/clip_fraction',
];
const project_id = 'prj_lab',
  reward_id = 'rwd_math',
  now = '2026-12-10T10:00:00Z';
const samples = [0, 1].map((i) => ({
  i,
  total: i,
  resolution: 'SCORED',
  completion: i ? 'Five' : 'Seven',
  components: { 'math.verify': i },
}));

// Real HTTP streams let the browser observe a disconnect, resume and replay.
export async function mockCore() {
  const versions = [],
    reports = [],
    runs = [],
    requests = [],
    streams = new Set(),
    resumed = [];
  const state = { step: 1, ack: false, requests, runs, versions, resumed };
  let definition;
  function save(body) {
    const version_no = versions.length + 1;
    const version = {
      ...body,
      code: body.code_artifact_id ? { artifact_id: body.code_artifact_id } : null,
      sandbox_tier: 'standard',
      project_id,
      reward_id,
      version_no,
      id: 'rwdv_' + version_no,
      state: 'DRAFT',
      publishable: { ok: false, reasons: ['Run tests before publishing.'] },
      test_cases: body.test_cases.map((c, position) => ({ ...c, position })),
    };
    versions.unshift(version);
    return version;
  }
  function report(version, mode, results, other) {
    const entry = {
      job_id: 'job_' + (reports.length + 1),
      version_id: version.id,
      mode,
      created_at: now,
      results,
      state: 'READY',
      other_version_id: other,
    };
    reports.unshift(entry);
    return entry;
  }
  const server = createServer(async (req, res) => {
    res.setHeader('Access-Control-Allow-Origin', 'http://127.0.0.1:5241');
    res.setHeader(
      'Access-Control-Allow-Headers',
      'authorization,content-type,last-event-id,idempotency-key',
    );
    res.setHeader('Access-Control-Allow-Methods', 'GET,POST,OPTIONS');
    if (req.method === 'OPTIONS') {
      res.writeHead(204).end();
      return;
    }
    const url = new URL(req.url, 'http://127.0.0.1:7841');
    const path = url.pathname.slice('/api/v1'.length);
    let raw = '';
    for await (const chunk of req) raw += chunk;
    const body = raw ? JSON.parse(raw) : null;
    requests.push({ path, body, headers: req.headers });
    function send(json, status = 200) {
      res
        .writeHead(status, {
          'Content-Type': status >= 400 ? 'application/problem+json' : 'application/json',
        })
        .end(JSON.stringify(json));
    }
    const list = (items) => send({ items, next_cursor: null });
    const version = versions.find((v) => v.id === path.split('/')[2]?.split(':')[0]);
    const run = runs.find((r) => r.id === path.split('/')[2]);
    const step = state.step;
    switch (path) {
      case '/auth/me':
        return send({ principal_kind: 'local_owner', roles: [], sign_in: 'not_configured' });
      case '/me/scopes':
        return send({
          orgs: [
            {
              id: 'org_lab',
              name: 'Lab',
              workspaces: [
                { id: 'ws_lab', name: 'Lab', projects: [{ id: project_id, name: 'Lab' }] },
              ],
            },
          ],
        });
      case '/reward-components':
        return list(catalog.components.map((c) => ({ ...c, listed: true })));
      case '/projects/prj_lab/rewards':
        if (!body) return list(definition ? [definition] : []);
        definition = { ...body, project_id, id: reward_id, versions };
        return send(definition, 201);
      case '/rewards/rwd_math':
        return send(definition);
      case '/rewards/rwd_math/versions': {
        if (body.policy.spec.components.some((c) => c.use.startsWith('judge/'))) {
          const message = 'This reward uses judge models, which are not available yet.';
          return send(
            {
              type: 'about:blank',
              title: message,
              code: 'MRL-RWD-290',
              status: 422,
              detail: message,
              errors: [
                {
                  path: '/policy/spec/components/0/use',
                  code: 'MRL-RWD-290',
                  message,
                  hint: 'Use built-in components.',
                },
              ],
            },
            422,
          );
        }
        return send(save(body), 201);
      }
      case '/rewards:compare':
        return send(
          report(
            versions.find((v) => v.id === body.a),
            'compare',
            { comparison: { agreement: 0.5, mean_delta: 0.25 } },
            body.b,
          ),
          202,
        );
      case '/artifacts/art_preview:download':
        return send({
          method: 'GET',
          url: '/api/v1/transfer/v1.preview.sig',
          presigned: false,
          headers: {},
        });
      case '/transfer/v1.preview.sig':
        return res
          .writeHead(200, { 'Content-Type': 'application/octet-stream' })
          .end(samples.map((row) => JSON.stringify(row)).join('\n'));
      case '/projects/prj_lab/providers':
        return list([{ project_id, id: 'prv_judge', name: 'Judge A' }]);
      case '/providers/prv_judge/notice:acknowledge':
        state.ack = true;
      case '/providers/prv_judge/notice':
        return send({
          provider_id: 'prv_judge',
          use: 'judge_rewards',
          blocked: !state.ack,
          alternatives: [],
          notices: [
            {
              acknowledged: state.ack,
              notice: {
                title: 'Training use',
                id: 'distillation',
                version: 3,
                body: ['Check the provider terms for this use.'],
                accept: 'I accept these terms',
              },
            },
          ],
        });
      case '/projects/prj_lab/models':
        return list([{ id: 'mdl_a', name: 'Tiny model' }]);
      case '/models/mdl_a/versions':
        return list([{ id: 'mv_a', state: 'READY', seq: 1, kind: 'full_weights' }]);
      case '/projects/prj_lab/datasets':
        if (req.method === 'POST') return send({ id: 'ds_a' });
        return list([{ id: 'ds_a', name: 'Math' }]);
      case '/uploads':
        return send({ ...body, id: 'up_template', state: 'COMPLETED', parts_received: [] });
      case '/datasets/ds_a/versions':
        if (req.method === 'POST') return send({ id: 'dsv_a' });
        return list([
          { id: 'dsv_a', state: 'READY', seq: 1 },
          { id: 'dsv_bad', state: 'READY', seq: 2 },
        ]);
      case '/dataset-versions/dsv_a':
      case '/dataset-versions/dsv_bad':
        return send({
          id: path.split('/')[2],
          dataset_id: 'ds_a',
          state: 'READY',
          schema_id: path.endsWith('bad') ? 'sft.messages.v1' : 'rl.prompt.v1',
        });
      case '/guided/plan':
        return send({
          plans: [
            {
              title: 'Practice with checkable answers',
              method: 'grpo',
              machine: 'Test machine',
              node_id: 'node_test',
              engine: 'trl@1',
              recipe_id: 'grpo-verifiable',
              model_size_billions: { min: 1.5, max: 4 },
              fix: 'This method needs a reward.',
              verdict: 'does_not_fit',
              submission: null,
            },
          ],
        });
      case '/engines':
        return list([
          {
            name: 'trl',
            display_name: 'TRL',
            kind: 'engine',
            versions: [{ version: '1', algorithms: ['grpo', 'sft'], status: 'ENABLED' }],
          },
        ]);
      case '/safety/monitor-schema':
        return send({ actions: ['default', 'alert', 'pause'], detectors: [] });
      case '/machines':
        return list([{ id: 'node_test', hostname: 'Test machine', status: 'ONLINE' }]);
      case '/algorithms/grpo/schema':
        return send({ config_schema, presets: [] });
      case '/projects/prj_lab/runs:validate': {
        const reward = versions.find((v) => v.id === body.reward_version_id);
        const ok =
          body.algorithm_id === 'grpo' &&
          body.dataset_version_ids[0] === 'dsv_a' &&
          reward?.state === 'PUBLISHED' &&
          reward.policy.spec.failure.on_error.action !== 'mask';
        return send({
          ok,
          resolved_config: body.config,
          issues: [
            {
              severity: 'warning',
              message: 'The sample set is small.',
              hint: 'Try more examples.',
            },
          ],
        });
      }
      case '/projects/prj_lab/runs': {
        const created = {
          ...body,
          id: 'run_' + (runs.length + 1),
          state: 'RUNNING',
          job_id: 'job_run',
          project_id,
          created_at: now,
        };
        runs.push(created);
        return send(created, 201);
      }
      case '/streams': {
        res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' });
        if (req.headers['last-event-id']) resumed.push(req.headers['last-event-id']);
        res.write('retry: 250\n: ready\n\n');
        if (url.searchParams.get('topics')?.includes(':metrics')) {
          streams.add(res);
          res.on('close', () => streams.delete(res));
        }
        return;
      }
    }
    if (version) {
      if (path.endsWith('/reports'))
        return list(reports.filter((r) => r.version_id === version.id));
      if (path.endsWith(':test')) {
        version.state = 'TESTING';
        version.publishable = {
          ok: version.version_no === 1,
          reasons: version.version_no === 1 ? [] : ['Check for regressions.'],
        };
        for (const c of version.test_cases)
          c.last_result = { passed: true, total: c.expect.total, failures: [] };
        const result = report(version, 'test', { cases: 1, passed_cases: 1 });
        result.state = 'PENDING';
        setTimeout(() => {
          result.state = 'READY';
        }, 150);
        return send(result, 202);
      }
      if (path.endsWith(':preview'))
        return send(
          Object.assign(
            report(version, 'preview', { summary: { samples: 2, total: { mean: 0.5 } } }),
            { artifact_id: 'art_preview' },
          ),
          202,
        );
      if (path.endsWith(':regression')) {
        version.publishable = { ok: true, reasons: [] };
        return send(report(version, 'regression', { newly_failing: ['Addition'] }, 'rwdv_1'), 202);
      }
      if (path.endsWith(':publish')) {
        if (!version.publishable.ok) return send({ status: 409, title: 'Tests must pass.' }, 409);
        version.state = 'PUBLISHED';
      }
      if (path.endsWith(':deprecate')) version.state = 'DEPRECATED';
      return send(version);
    }
    if (run) {
      const series = metricNames.map((name, index) => ({
        name,
        series_id: index + 1,
        split: 'train',
      }));
      const history = (summary) =>
        send({
          items: [{ attempt_id: 'att_one', id: 1, summary: { trainer_step: step, ...summary } }],
          next_after: null,
        });
      if (path.endsWith('/metrics/query'))
        return send({
          run_id: run.id,
          series: series.map((s, i) => ({
            ...s,
            points: [
              { x: 0, value: 0, n: 1 },
              { x: step, value: (i + step) / 10, n: 1 },
            ],
          })),
        });
      if (path.endsWith('/metrics')) return send({ series, progress: null, resources: [] });
      if (path.endsWith('/samples'))
        return list(
          samples.map((s) => ({
            step,
            sample_id: 'sample_' + s.i,
            group_id: 'addition',
            prompt: '2 + 3?',
            policy_version: step,
            attempt_id: 'att_one',
            batch_id: step,
            reward_total: s.total,
            reward_components: s.components,
            completion: s.completion,
          })),
        );
      if (path.endsWith('/policy-versions'))
        return history({
          policy_version: step,
          state: 'POLICY_VERSION_STATE_ACTIVE',
          acked_workers: 1,
        });
      if (path.endsWith('/rollout-batches'))
        return history({
          batch_no: step,
          policy_version_min: step,
          policy_version_max: step,
          n_prompts: 1,
          n_samples: 2,
          truncated_frac: 0,
        });
      return send(run);
    }
    return send({ title: 'Missing route', status: 404 }, 404);
  });
  await new Promise((resolve, reject) =>
    server.once('error', reject).listen(7841, '127.0.0.1', resolve),
  );
  return {
    ...state,
    get step() {
      return state.step;
    },
    streams,
    advance(step, disconnect = false) {
      state.step = step;
      for (const res of streams) {
        const message = 'id: m.1.' + step + '\nevent: metrics\ndata: {"runs":[]}\n\n';
        res.write(message + message);
        if (disconnect) res.end();
      }
    },
    close: () =>
      new Promise((resolve) => {
        server.close(resolve);
        server.closeAllConnections();
      }),
  };
}
