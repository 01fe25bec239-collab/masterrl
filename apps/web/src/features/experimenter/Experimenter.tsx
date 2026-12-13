import { useMutation, useQuery } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { Button } from '@mrl/ui';
import { mrl } from '../../app/session';
import { usePrefs } from '../../app/prefs';
import { formValue, Failure, linkClass, panel, recordHref } from '../models/registry-ui';
import { submitOnce } from '../models/submission';
import { MachineSelect, control, useProviders } from '../providers/shared';
import { useSuites } from '../evals/api';
import { label, type Version } from '../weightlab/WeightLab';
import { defaultMode } from './Settings';

type Props = { prj: string; versions: Version[]; selected?: Version };
type Entry = {
  id: string;
  tool: string;
  state: string;
  reason: string;
  at: string;
  arguments: unknown;
  result?: {
    summary?: string;
    best?: string;
    run_id?: string;
    model_version_id?: string;
    id?: string;
    message?: string;
  };
};
type Session = {
  id: string;
  plan: {
    goal: string;
    max_runs: number;
    benchmark?: string;
    providers: string[];
    template?: { config?: object };
  };
  runs: number;
  gpu_seconds: number;
  spend: number;
  stopped: boolean;
  deadline: string;
  journal: Entry[];
};

// Ordinary retries recover the stored request. Only an explicit fresh attempt
// replaces it. Keep the replacement until the server confirms the result.
async function submitExperiment<T>(
  scope: string,
  request: object,
  fresh: boolean,
  submit: (key: string) => Promise<T>,
) {
  if (fresh) await submitOnce(scope, request, () => Promise.resolve(), 'new');
  const receipt = await submitOnce(scope, request, (headers) =>
    submit(headers['Idempotency-Key'] ?? crypto.randomUUID()),
  );
  await receipt.acknowledge?.();
  return receipt.value;
}

function send(
  prj: string,
  action: string,
  session?: string,
  id?: string,
  plan?: object,
  fresh = false,
) {
  return submitExperiment('experiment:' + prj, { session, action, id, plan }, fresh, (key) => {
    return mrl().POST('/api/v1/projects/{prj}/experimenter', {
      path: { prj },
      body: {
        action,
        session: session ?? key,
        id: id ?? key,
        plan: plan as Record<string, never> | undefined,
      },
    });
  });
}

function NewSession({ prj, versions, selected, opened }: Props & { opened: (id: string) => void }) {
  const [machine, setMachine] = useState('');
  const providers = useProviders(prj);
  const suites = useSuites(prj);
  const { mode } = usePrefs();
  const open = useMutation({
    mutationFn: async (data: FormData) => {
      const field = (key: string) => formValue(data, key);
      const number = (key: string) => Number(field(key));
      const provider = field('provider');
      const adapter = selected?.kind === 'adapter';
      const custom = field('training');
      const template: unknown = custom
        ? JSON.parse(custom)
        : {
            model_version_id: selected?.id,
            control: { method: adapter ? 'scale' : 'linear', other: field('other') || undefined },
          };
      return send(prj, 'open', undefined, undefined, {
        goal: field('goal'),
        success: field('success'),
        guards: field('guards')
          .split(',')
          .map((v) => v.trim())
          .filter(Boolean),
        variables: { [field('variable') || 'ratio']: [number('min'), number('max')] },
        mode: field('mode'),
        max_runs: number('runs'),
        max_gpu_hours: number('hours'),
        wall_seconds: number('minutes') * 60,
        machines: [machine],
        providers: provider ? [provider] : [],
        max_spend: number('spend'),
        template,
        benchmark: field('benchmark') || undefined,
        datasets: field('datasets')
          .split(/[\s,]+/)
          .filter(Boolean),
      });
    },
    onSuccess: (v) => {
      opened(String(v['session']));
    },
  });
  return (
    <form
      className={panel}
      onSubmit={(e) => {
        e.preventDefault();
        open.mutate(new FormData(e.currentTarget));
      }}
    >
      <h2 className="font-semibold">Plan an experiment</h2>
      <label>
        Goal
        <input
          className={control}
          name="goal"
          required
          placeholder="Improve accuracy without losing safety"
        />
      </label>
      <div className="grid gap-4 md:grid-cols-2">
        <label>
          Success metric
          <input className={control} name="success" required defaultValue="exact_match" />
        </label>
        <label>
          Guard metrics, separated by commas
          <input className={control} name="guards" placeholder="safety, reasoning/accuracy" />
        </label>
        <label>
          Evaluation suite
          <select className={control} name="benchmark">
            <option value="">Choose later through tools</option>
            {suites.data?.pages
              .flatMap((p) => p.items)
              .filter((s) => !s.archived)
              .map((s) => (
                <option key={s.id} value={s.versions[0]?.id}>
                  {s.name}
                </option>
              ))}
          </select>
        </label>
        <label>
          AI provider
          <select className={control} name="provider">
            <option value="">External tools only</option>
            {providers.data?.items.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
        </label>
        {selected?.kind !== 'adapter' && (
          <label>
            Merge with
            <select name="other" className={control}>
              <option value="">Choose another model</option>
              {versions
                .filter((v) => v.id !== selected?.id && v.kind === 'full_weights')
                .map((v) => (
                  <option value={v.id} key={v.id}>
                    {label(v)}
                  </option>
                ))}
            </select>
          </label>
        )}
        <label>
          Approvals
          <select name="mode" className={control} defaultValue={defaultMode()}>
            <option value="auto_review">Auto-review</option>
            <option value="ask_every_time">Ask every time</option>
            <option value="full_permission">Full permission for this session</option>
          </select>
        </label>
      </div>
      <p>
        Auto-review checks each action against the plan. Full permission skips that review. Hard
        limits and promotion gates always apply.
      </p>
      <fieldset className="grid gap-3 md:grid-cols-2">
        <legend className="font-semibold">
          Search range · {selected?.kind === 'adapter' ? 'adapter strength' : 'merge ratio'}
        </legend>
        <label>
          Minimum
          <input
            className={control}
            type="number"
            step="any"
            name="min"
            required
            defaultValue="0.2"
          />
        </label>
        <label>
          Maximum
          <input
            className={control}
            type="number"
            step="any"
            name="max"
            required
            defaultValue="0.8"
          />
        </label>
      </fieldset>
      {mode === 'advanced' && (
        <details>
          <summary className="cursor-pointer">Search training settings instead</summary>
          <label>
            Engine settings key
            <input className={control} name="variable" placeholder="learning_rate" />
          </label>
          <label>
            Approved dataset version IDs
            <input className={control} name="datasets" />
          </label>
          <label>
            Training submission as JSON
            <textarea className={control} rows={6} name="training" />
          </label>
          <p>
            Include a time limit and one role pinned to the allowed machine. Set
            config.engine.max_steps to at least 2. Trials use one tenth of the steps. The lowest
            final training loss earns a full run.
          </p>
        </details>
      )}
      <fieldset className="grid gap-4 md:grid-cols-2">
        <legend className="font-semibold">Session limits</legend>
        <MachineSelect value={machine} onChange={setMachine} />
        {(
          [
            ['runs', 'Maximum runs', 6],
            ['hours', 'GPU hours', 0],
            ['minutes', 'Wall time in minutes', 30],
            ['spend', 'Maximum provider spend in USD', 0],
          ] as const
        ).map(([name, title, value]) => (
          <label key={name}>
            {title}
            <input
              className={control}
              type="number"
              name={name}
              required
              min={value ? 1 : 0}
              step={value ? 1 : 'any'}
              defaultValue={value}
            />
          </label>
        ))}
      </fieldset>
      <p>
        AI planning sends your goal, metrics, ranges and recent suggestions to the chosen provider.
        No model files are sent.
      </p>
      <Failure error={open.error ?? providers.error ?? suites.error} />
      <Button type="submit" disabled={open.isPending}>
        Start session
      </Button>
    </form>
  );
}

function Journal({
  prj,
  session,
  versions,
  refresh,
}: {
  prj: string;
  session: Session;
  versions: Version[];
  refresh: () => void;
}) {
  const { id, plan, journal, stopped } = session;
  const command = useMutation({
    mutationFn: ({ action, entry, fresh }: { action: string; entry?: string; fresh?: boolean }) =>
      send(prj, action, id, entry, undefined, fresh),
    onSettled: refresh,
  });
  const evaluate = useMutation({
    mutationFn: ({ model, fresh = false }: { model: string; fresh?: boolean }) => {
      const args = { model_version_id: model, benchmark: plan.benchmark };
      return submitExperiment('session-eval:' + prj, { args, id }, fresh, (key) =>
        mrl().POST('/api/v1/projects/{prj}/tools', {
          path: { prj },
          body: {
            name: 'start_eval',
            session: id,
            id: key,
            arguments: args as unknown as Record<string, never>,
          },
        }),
      );
    },
    onSettled: refresh,
  });
  const pending = journal.filter((j) => j.state === 'pending');
  const act = (title: string, action: string, entry?: string, fresh = false) => (
    <Button
      disabled={command.isPending || stopped}
      onClick={() => {
        command.mutate({ action, entry, fresh });
      }}
    >
      {title}
    </Button>
  );
  const report = journal.filter((j) => j.tool === 'report').at(-1);
  return (
    <div className="grid gap-4">
      <section className={panel}>
        <h2 className="font-semibold">{plan.goal}</h2>
        <p>
          {session.runs} of {plan.max_runs} runs reserved ·{' '}
          {(session.gpu_seconds / 3600).toFixed(2)} GPU hours · ${session.spend.toFixed(4)} reserved
        </p>
        <p>{stopped ? 'Session ended' : 'Ends ' + new Date(session.deadline).toLocaleString()}</p>
        <details>
          <summary>Plan and MCP connection</summary>
          <pre className="whitespace-pre-wrap break-all">{JSON.stringify(plan, null, 2)}</pre>
          <p>Use your personal token with this path on the core.</p>
          <code className="break-all">
            /api/v1/projects/{prj}/mcp/{id}
          </code>
        </details>
        <div className="flex flex-wrap gap-2">
          {plan.providers.length > 0 && act('Try next setting', 'step')}
          {command.isError && command.variables.action === 'step' && (
            <div>
              Check the journal first. A fresh suggestion may incur another provider charge.
              {act('Start a fresh suggestion', 'step', undefined, true)}
            </div>
          )}
          {plan.template?.config && act('Run best trial at full size', 'advance')}
          {command.isError && command.variables.action === 'advance' && (
            <div>
              Check the journal first. A new run uses another run slot.
              {act('Start a fresh full-size run', 'advance', undefined, true)}
            </div>
          )}
          {act('Compare results', 'report')}
          {act('Stop session', 'stop')}
          {typeof Notification !== 'undefined' && Notification.permission === 'default' && (
            <Button onClick={() => void Notification.requestPermission()}>
              Enable desktop notifications
            </Button>
          )}
        </div>
        {plan.benchmark && (
          <form
            className="flex flex-wrap items-end gap-3"
            onSubmit={(e) => {
              e.preventDefault();
              evaluate.mutate({ model: formValue(new FormData(e.currentTarget), 'version') });
            }}
          >
            <label>
              Evaluate the baseline first, then a candidate
              <select className={control} required name="version">
                {versions.map((v) => (
                  <option key={v.id} value={v.id}>
                    {label(v)}
                  </option>
                ))}
              </select>
            </label>
            <Button disabled={stopped || evaluate.isPending} type="submit">
              Start evaluation
            </Button>
            {evaluate.isError && (
              <div>
                Check the journal first. A new evaluation of {evaluate.variables.model} uses another
                run slot.
                <Button
                  type="button"
                  disabled={stopped}
                  onClick={() => {
                    evaluate.mutate({ model: evaluate.variables.model, fresh: true });
                  }}
                >
                  Start a fresh evaluation
                </Button>
              </div>
            )}
          </form>
        )}
        <Failure error={command.error ?? evaluate.error} />
      </section>
      <section className={panel}>
        <h2 className="font-semibold">Approval inbox</h2>
        {pending.length === 0 && <p>No requests waiting.</p>}
        {pending.map((j) => (
          <article key={j.id}>
            <h3>{j.tool.replaceAll('_', ' ')}</h3>
            <p>{j.reason}</p>
            <pre className="whitespace-pre-wrap break-all">
              {JSON.stringify(j.arguments, null, 2)}
            </pre>
            <div className="flex gap-2">
              {!j.reason.includes('hard limits') && act('Approve', 'approve', j.id)}
              {act('Decline', 'decline', j.id)}
            </div>
          </article>
        ))}
      </section>
      {report && (
        <section className={panel}>
          <h2 className="font-semibold">Results with 95% confidence intervals</h2>
          <p>{report.result?.summary}</p>
          {report.result?.best && (
            <>
              {report.result.best}
              {act('Apply recommendation', 'apply', report.id)}
            </>
          )}
          <pre className="whitespace-pre-wrap break-all">
            {JSON.stringify(report.result, null, 2)}
          </pre>
        </section>
      )}
      <section className={panel}>
        <h2 className="font-semibold">Experiment journal</h2>
        <p role="status">
          {journal.length} entries · {pending.length} waiting for review
        </p>
        {[...journal].reverse().map((j) => {
          const run = j.result?.run_id ?? (j.tool === 'start_run' ? j.result?.id : undefined);
          return (
            <article key={j.id} className="border-t border-border pt-3">
              <h3 className="font-medium">
                {j.tool.replaceAll('_', ' ')} · {j.state}
              </h3>
              <time dateTime={j.at}>{new Date(j.at).toLocaleString()}</time>
              <p>{j.reason}</p>
              {run && (
                <a className={linkClass} href={recordHref('runs', run)}>
                  View run
                </a>
              )}
              {j.result?.model_version_id && (
                <a className={linkClass} href={recordHref('weight-lab', j.result.model_version_id)}>
                  Inspect output
                </a>
              )}
              {j.state === 'reserved' &&
                j.tool !== 'suggest' &&
                act('Resume request', 'retry', j.id)}
              <details>
                <summary>Settings and outcome</summary>
                <pre className="whitespace-pre-wrap break-all">
                  {JSON.stringify({ input: j.arguments, result: j.result }, null, 2)}
                </pre>
              </details>
            </article>
          );
        })}
      </section>
    </div>
  );
}

export default function Experimenter(props: Props) {
  const { prj } = props;
  const [selected, setSelected] = useState('');
  const sessions = useQuery({
    queryKey: ['experiments-ai', prj],
    queryFn: async () =>
      (await mrl().GET('/api/v1/projects/{prj}/experimenter', { path: { prj } })) as unknown as {
        sessions: Session[];
      },
    refetchInterval: 3000,
  });
  const current = sessions.data?.sessions.find((s) => s.id === selected);
  useEffect(() => {
    if (typeof Notification === 'undefined' || Notification.permission !== 'granted') return;
    for (const session of sessions.data?.sessions ?? []) {
      if (session.stopped) continue;
      const latest = session.journal.filter((j) => j.state === 'pending').at(-1);
      if (!latest) continue;
      const key = 'mrl.approval.' + session.id + '.' + latest.id;
      try {
        if (sessionStorage.getItem(key)) continue;
        const notice = new Notification('Weight Lab', {
          body: 'An experiment needs your approval.',
          tag: key,
        });
        notice.onclick = () => {
          setSelected(session.id);
        };
        sessionStorage.setItem(key, 'shown');
      } catch {
        return;
      }
    }
  }, [sessions.data]);
  return (
    <>
      <Failure error={sessions.error} />
      <label>
        Session
        <select
          className={control}
          value={selected}
          onChange={(e) => {
            setSelected(e.target.value);
          }}
        >
          <option value="">New experiment</option>
          {sessions.data?.sessions.map((s) => (
            <option key={s.id} value={s.id}>
              {s.plan.goal}
              {!s.stopped && s.journal.some((j) => j.state === 'pending') ? ' · Review needed' : ''}
            </option>
          ))}
        </select>
      </label>
      {current ? (
        <Journal
          key={current.id}
          prj={prj}
          versions={props.versions}
          session={current}
          refresh={() => void sessions.refetch()}
        />
      ) : (
        <NewSession
          {...props}
          opened={(id) => {
            setSelected(id);
            void sessions.refetch();
          }}
        />
      )}
    </>
  );
}
