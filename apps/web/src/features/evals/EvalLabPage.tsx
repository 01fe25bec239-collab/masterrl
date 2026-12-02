import { Link } from '@tanstack/react-router';
import { useId, useRef, useState, type ReactNode } from 'react';
import { describeError, ProblemError } from '@mrl/api-client';
import { AsyncView, Button, PageHeader, PlainError } from '@mrl/ui';
import { usePrefs } from '../../app/prefs';
import type { Schemas } from '../../app/session';
import { useBenchmarkVersion } from '../benchmarks/api';
import { BenchmarksPanel } from '../benchmarks/BenchmarksPanel';
import { PolicyPanel } from '../promotion/PolicyPanel';
import {
  primaryResult,
  useCreateSuite,
  useEvaluations,
  useProjectId,
  useStartEvaluation,
  useSuites,
  type Evaluation,
  type Suite,
} from './api';
import { Field, IntervalCell, StateBadge } from './parts';

const METRICS = ['exact_match', 'contains', 'token_f1', 'rouge_l', 'loss'] as const;

function NewSuite({ prj }: { prj: string }) {
  const { mode } = usePrefs();
  const create = useCreateSuite(prj);
  const [name, setName] = useState('');
  const [data, setData] = useState('');
  const [metric, setMetric] = useState<string>('exact_match');
  const isBenchmark = data.trim().startsWith('bmv_');
  const benchmark = useBenchmarkVersion(isBenchmark ? data.trim() : undefined);
  const readyBenchmark = benchmark.data?.state === 'READY' ? benchmark.data.resolved : null;
  const [spec, setSpec] = useState('');
  const ids = { name: useId(), data: useId(), metric: useId(), spec: useId() };
  const fields = create.error instanceof ProblemError ? create.error.fieldErrors() : {};
  const error = create.isError ? describeError(create.error) : null;
  const submit = () => {
    if (mode === 'advanced' && spec.trim()) {
      let parsed: unknown;
      try {
        parsed = JSON.parse(spec);
      } catch {
        return;
      }
      create.mutate({ name: name.trim(), spec: parsed as Schemas['EvalSuiteSpec'] });
      return;
    }
    if (isBenchmark && !readyBenchmark) return;
    const choice = readyBenchmark?.output === 'multiple_choice';
    create.mutate({
      name: name.trim(),
      spec: {
        tasks: [
          {
            id: 'main',
            provider: choice ? 'lmeval' : 'custom',
            ...(choice ? { output: 'multiple_choice' } : {}),
            ...(isBenchmark
              ? { benchmark_version_id: data.trim() }
              : { dataset_version_id: data.trim() }),
            metrics: readyBenchmark?.scoring.metrics ?? [{ name: metric }],
            primary_metric: readyBenchmark?.scoring.primary_metric,
          },
        ],
      },
    });
  };
  const specInvalid = mode === 'advanced' && spec.trim() !== '' && !isJson(spec);
  return (
    <form
      aria-label="New suite"
      className="flex max-w-xl flex-col gap-3 rounded-md border border-border p-4"
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
    >
      <h2 className="font-semibold">New suite</h2>
      <Field
        id={ids.name}
        label="Name"
        value={name}
        onChange={setName}
        placeholder="domain-qa"
        error={fields['/name']}
        hint="Lowercase letters, digits, dots and dashes."
      />
      <Field
        id={ids.data}
        label="Test data (a dataset version or a benchmark version)"
        value={data}
        onChange={setData}
        placeholder="dsv_… or bmv_…"
        error={
          fields['/spec/tasks/0/dataset_version_id'] ?? fields['/spec/tasks/0/benchmark_version_id']
        }
      />
      {isBenchmark ? (
        <p role="status">
          {readyBenchmark
            ? `Uses the saved metrics: ${readyBenchmark.scoring.metrics.map((m) => m.name).join(', ')}.`
            : 'Choose a ready benchmark version.'}
        </p>
      ) : (
        <div className="flex flex-col gap-1">
          <label htmlFor={ids.metric} className="font-medium">
            How answers are scored
          </label>
          <select
            id={ids.metric}
            className="w-56 rounded-md border border-border bg-bg px-3 py-2"
            value={metric}
            onChange={(e) => {
              setMetric(e.target.value);
            }}
          >
            {METRICS.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        </div>
      )}
      {mode === 'advanced' && (
        <div className="flex flex-col gap-1">
          <label htmlFor={ids.spec} className="font-medium">
            Full suite spec (JSON, optional: replaces the fields above)
          </label>
          <textarea
            id={ids.spec}
            rows={6}
            className="rounded-md border border-border bg-bg px-3 py-2 font-mono text-sm"
            value={spec}
            aria-invalid={specInvalid ? true : undefined}
            onChange={(e) => {
              setSpec(e.target.value);
            }}
          />
          {specInvalid && <span className="text-sm text-danger">This is not valid JSON yet.</span>}
        </div>
      )}
      <div>
        <Button
          type="submit"
          variant="primary"
          disabled={
            create.isPending ||
            name.trim() === '' ||
            (data.trim() === '' && !spec.trim()) ||
            specInvalid
          }
        >
          {create.isPending ? 'Saving…' : 'Save suite'}
        </Button>
      </div>
      {create.isSuccess && <p role="status">Suite saved.</p>}
      {error && (
        <PlainError
          headingLevel={3}
          code={error.code}
          detail={Object.values(fields)[0] ?? error.detail}
          traceId={error.traceId}
        />
      )}
    </form>
  );
}

function isJson(s: string): boolean {
  try {
    JSON.parse(s);
    return true;
  } catch {
    return false;
  }
}

function StartEvaluation({ prj, suite }: { prj: string; suite: Suite }) {
  const start = useStartEvaluation(prj);
  const [model, setModel] = useState('');
  const [baseline, setBaseline] = useState('');
  const [useGpu, setUseGpu] = useState(false);
  const baselineId = useId();
  const submitted = useRef<{ fingerprint: string; key: string } | undefined>(undefined);
  const id = useId();
  const version = suite.versions[0];
  const error = start.isError ? describeError(start.error) : null;
  const fields = start.error instanceof ProblemError ? start.error.fieldErrors() : {};
  if (!version) return null;
  return (
    <form
      aria-label={`Evaluate with ${suite.name}`}
      className="flex flex-wrap items-end gap-2"
      onSubmit={(e) => {
        e.preventDefault();
        const subject = model.trim();
        const baselineSubjectId = baseline.trim();
        const baselineSubject = baselineSubjectId.startsWith('mv_')
          ? { baseline_model_version_id: baselineSubjectId }
          : baselineSubjectId.startsWith('ckpt_')
            ? { baseline_checkpoint_id: baselineSubjectId }
            : { baseline_evaluation_id: baselineSubjectId || null };
        const body = {
          suite_version_id: version.id,
          ...baselineSubject,
          use_gpu: useGpu,
          ...(subject.startsWith('ckpt_')
            ? { checkpoint_id: subject }
            : { model_version_id: subject }),
        };
        const fingerprint = JSON.stringify(body);
        if (submitted.current?.fingerprint !== fingerprint) {
          submitted.current = { fingerprint, key: crypto.randomUUID() };
        }
        start.mutate(
          { key: submitted.current.key, body },
          {
            onSuccess: () => {
              submitted.current = undefined;
            },
          },
        );
      }}
    >
      <Field
        id={id}
        label="Model version or checkpoint"
        value={model}
        onChange={setModel}
        placeholder="mv_… or ckpt_…"
      />
      <Field
        id={baselineId}
        label="Baseline evaluation or subject (optional)"
        value={baseline}
        onChange={setBaseline}
        placeholder="evr_…, mv_… or ckpt_…"
      />
      <label className="flex items-center gap-2">
        <input
          type="checkbox"
          checked={useGpu}
          onChange={(e) => {
            setUseGpu(e.target.checked);
          }}
        />
        Use a GPU
      </label>
      <Button type="submit" disabled={model.trim() === '' || start.isPending}>
        {start.isPending ? 'Starting…' : 'Evaluate'}
      </Button>
      {start.isSuccess && (
        <p role="status">
          Started.{' '}
          <Link to={`/evals/${start.data.id}`} className="text-accent underline">
            Open the evaluation
          </Link>
        </p>
      )}
      {error && (
        <PlainError
          headingLevel={3}
          code={error.code}
          detail={Object.values(fields)[0] ?? error.detail}
          traceId={error.traceId}
        />
      )}
    </form>
  );
}

function SuitesPanel({ prj }: { prj: string }) {
  const suites = useSuites(prj);
  return (
    <div className="flex flex-col gap-4">
      <AsyncView
        noun="suites"
        status={suites.status}
        data={suites.data?.pages.flatMap((p) => p.items)}
        error={describeError(suites.error)}
        onRetry={() => void suites.refetch()}
        isEmpty={(items) => items.length === 0}
        empty={{
          icon: 'beaker',
          title: 'No suites yet',
          description: 'A suite is a fixed set of test items and how answers are scored.',
        }}
      >
        {(items) => (
          <ul aria-label="Suites" className="flex flex-col divide-y divide-border">
            {items.map((s) => (
              <li key={s.id} className="flex flex-col gap-2 py-3">
                <span>
                  <span className="font-medium">{s.name}</span>{' '}
                  <span className="text-sm text-fg-muted">
                    version {s.versions[0]?.seq ?? 1} · used for {s.reuse_count} promotion decisions
                    {s.sealed ? ' · sealed (items hidden)' : ''}
                  </span>
                </span>
                {s.reuse_count >= 10 && (
                  <span className="text-sm">
                    Many decisions used this suite; its results may now flatter models tuned to it.
                    Consider a fresh suite.
                  </span>
                )}
                <StartEvaluation prj={prj} suite={s} />
              </li>
            ))}
          </ul>
        )}
      </AsyncView>
      <NewSuite prj={prj} />
    </div>
  );
}

function EvaluationsPanel({ prj }: { prj: string }) {
  const evaluations = useEvaluations(prj);
  return (
    <AsyncView
      noun="evaluations"
      status={evaluations.status}
      data={evaluations.data?.pages.flatMap((p) => p.items)}
      error={describeError(evaluations.error)}
      onRetry={() => void evaluations.refetch()}
      isEmpty={(items) => items.length === 0}
      empty={{
        icon: 'chart',
        title: 'No evaluations yet',
        description: 'Pick a suite and a model version to evaluate.',
      }}
    >
      {(items) => <EvaluationTable items={items} />}
    </AsyncView>
  );
}

/** Evaluations with their main result (also used by the run's Evaluations tab). */
export function EvaluationTable({ items }: { items: Evaluation[] }) {
  return (
    <table className="w-full text-left">
      <caption className="sr-only">Evaluations, newest first</caption>
      <thead>
        <tr className="border-b border-border">
          <th scope="col" className="py-2 pr-4">
            Evaluation
          </th>
          <th scope="col" className="py-2 pr-4">
            Subject
          </th>
          <th scope="col" className="py-2 pr-4">
            State
          </th>
          <th scope="col" className="py-2 pr-4">
            Main result
          </th>
        </tr>
      </thead>
      <tbody>
        {items.map((e) => {
          const r = primaryResult(e);
          return (
            <tr key={e.id} className="border-b border-border align-top">
              <td className="py-2 pr-4">
                <Link to={`/evals/${e.id}`} className="text-accent underline">
                  {e.suite_name} v{e.suite_seq}
                </Link>
                {e.warnings.length > 0 && (
                  <span className="ml-2 text-sm">({e.warnings.length} warnings)</span>
                )}
              </td>
              <td className="py-2 pr-4">
                <code className="text-sm">
                  {e.subject.checkpoint_id ?? e.subject.model_version_id}
                </code>
              </td>
              <td className="py-2 pr-4">
                <StateBadge state={e.state} />
              </td>
              <td className="py-2 pr-4">
                {r ? (
                  <span className="flex flex-col">
                    <span className="text-sm text-fg-muted">
                      {r.task} · {r.metric}
                    </span>
                    <IntervalCell value={r.value} lo={r.ci_lo} hi={r.ci_hi} />
                  </span>
                ) : (
                  <span className="text-fg-muted">—</span>
                )}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

type Tab = 'suites' | 'evaluations' | 'benchmarks' | 'promotion';

function Tabs({
  tabs,
  current,
  onChange,
  panel,
}: {
  tabs: { id: Tab; label: string }[];
  current: Tab;
  onChange: (t: Tab) => void;
  panel: ReactNode;
}) {
  const base = useId();
  return (
    <div>
      <div
        role="tablist"
        aria-label="Evaluation Lab sections"
        className="mb-4 flex gap-2 border-b border-border"
      >
        {tabs.map((t, i) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            id={`${base}-${t.id}`}
            aria-selected={current === t.id}
            aria-controls={`${base}-panel`}
            tabIndex={current === t.id ? 0 : -1}
            className={`px-3 py-2 ${current === t.id ? 'border-b-2 border-accent font-medium' : 'text-fg-muted'}`}
            onClick={() => {
              onChange(t.id);
            }}
            onKeyDown={(e) => {
              const step = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
              if (step === 0) return;
              const next = tabs[(i + step + tabs.length) % tabs.length];
              if (next) {
                onChange(next.id);
                document.getElementById(`${base}-${next.id}`)?.focus();
              }
            }}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div role="tabpanel" id={`${base}-panel`} aria-labelledby={`${base}-${current}`}>
        {panel}
      </div>
    </div>
  );
}

/** The Evaluation Lab: suites, benchmarks, evaluations and (Advanced) the promotion policy. */
export default function EvalLabPage() {
  const prj = useProjectId();
  const { mode } = usePrefs();
  const [tab, setTab] = useState<Tab>('evaluations');
  const tabs: { id: Tab; label: string }[] = [
    { id: 'evaluations', label: 'Evaluations' },
    { id: 'suites', label: 'Suites' },
    { id: 'benchmarks', label: 'Benchmarks' },
    ...(mode === 'advanced' ? [{ id: 'promotion' as const, label: 'Promotion policy' }] : []),
  ];
  const current = tabs.some((t) => t.id === tab) ? tab : 'evaluations';
  return (
    <>
      <PageHeader
        title="Evaluation Lab"
        description="Test models on fixed sets of items and compare them with 95% intervals."
      />
      {!prj ? (
        <p>Pick a project first.</p>
      ) : (
        <Tabs
          tabs={tabs}
          current={current}
          onChange={setTab}
          panel={
            current === 'suites' ? (
              <SuitesPanel prj={prj} />
            ) : current === 'benchmarks' ? (
              <BenchmarksPanel prj={prj} />
            ) : current === 'promotion' ? (
              <PolicyPanel prj={prj} />
            ) : (
              <EvaluationsPanel prj={prj} />
            )
          }
        />
      )}
    </>
  );
}
