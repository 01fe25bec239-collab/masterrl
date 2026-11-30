import { useId, useState } from 'react';
import { describeError, ProblemError } from '@mrl/api-client';
import { AsyncView, Button, PlainError } from '@mrl/ui';
import { useSuites } from '../evals/api';
import { usePolicy, useSavePolicy, type PolicySpec } from './api';

type GateDraft = {
  suite_id: string;
  task: string;
  metric: string;
  min: string;
  maxDrop: string;
  version: string;
  baseline: string;
};

const blank: GateDraft = {
  suite_id: '',
  task: '',
  metric: '',
  min: '',
  maxDrop: '',
  version: '',
  baseline: '',
};

function toDraft(p: PolicySpec | null | undefined): { gates: GateDraft[]; approvals: string } {
  if (!p) return { gates: [{ ...blank }], approvals: '1' };
  return {
    approvals: String(p.approvals ?? 1),
    gates: p.gates.map((g) => ({
      suite_id: g.suite_id,
      task: g.task,
      metric: g.metric ?? '',
      min: g.min_value === null || g.min_value === undefined ? '' : String(g.min_value),
      version: g.suite_version_id ?? '',
      baseline: g.vs_baseline?.baseline_evaluation_id ?? '',
      maxDrop: g.vs_baseline ? String(g.vs_baseline.max_drop ?? 0) : '',
    })),
  };
}

function Editor({ prj, initial }: { prj: string; initial: PolicySpec | null | undefined }) {
  const suites = useSuites(prj);
  const save = useSavePolicy(prj);
  const start = toDraft(initial);
  const [gates, setGates] = useState<GateDraft[]>(start.gates);
  const [approvals, setApprovals] = useState(start.approvals);
  const base = useId();
  const fields = save.error instanceof ProblemError ? save.error.fieldErrors() : {};
  const error = save.isError ? describeError(save.error) : null;
  const options = suites.data?.pages.flatMap((p) => p.items) ?? [];
  const set = (i: number, patch: Partial<GateDraft>) => {
    setGates((cur) => cur.map((g, j) => (j === i ? { ...g, ...patch } : g)));
  };
  const body = (): PolicySpec => ({
    approvals: Number(approvals),
    gates: gates.map((g) => ({
      suite_id: g.suite_id,
      ...(g.version ? { suite_version_id: g.version } : {}),
      task: g.task.trim(),
      ...(g.metric.trim() ? { metric: g.metric.trim() } : {}),
      ...(g.min.trim() ? { min_value: Number(g.min) } : {}),
      ...(g.maxDrop.trim()
        ? {
            vs_baseline: { max_drop: Number(g.maxDrop), baseline_evaluation_id: g.baseline.trim() },
          }
        : {}),
    })),
  });
  return (
    <form
      aria-label="Promotion policy"
      className="flex max-w-3xl flex-col gap-4"
      onSubmit={(e) => {
        e.preventDefault();
        save.mutate(body());
      }}
    >
      <p>
        A model version is approved only when every gate below is met on its latest finished
        evaluation, and at least one met gate doesn&apos;t score with a reward it was trained on.
      </p>
      {gates.map((g, i) => {
        const id = `${base}-${String(i)}`;
        const at = `/gates/${String(i)}`;
        return (
          <fieldset
            key={id}
            className="flex flex-wrap items-end gap-3 rounded-md border border-border p-3"
          >
            <legend className="px-1 font-medium">Gate {i + 1}</legend>
            <div className="flex flex-col gap-1">
              <label htmlFor={`${id}-suite`}>Suite</label>
              <select
                id={`${id}-suite`}
                className="rounded-md border border-border bg-bg px-2 py-1"
                value={g.suite_id}
                aria-invalid={fields[`${at}/suite_id`] ? true : undefined}
                onChange={(e) => {
                  set(i, { suite_id: e.target.value, version: '', baseline: '' });
                }}
              >
                <option value="">Pick a suite</option>
                {options.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name}
                  </option>
                ))}
              </select>
            </div>
            {(['task', 'metric', 'min'] as const).map((k) => (
              <div key={k} className="flex flex-col gap-1">
                <label htmlFor={`${id}-${k}`}>
                  {k === 'task'
                    ? 'Task'
                    : k === 'metric'
                      ? 'Metric (optional)'
                      : 'At least (optional)'}
                </label>
                <input
                  id={`${id}-${k}`}
                  className="w-36 rounded-md border border-border bg-bg px-2 py-1"
                  inputMode={k === 'min' ? 'decimal' : undefined}
                  value={g[k]}
                  aria-invalid={fields[`${at}/${k === 'min' ? 'min_value' : k}`] ? true : undefined}
                  onChange={(e) => {
                    set(i, { [k]: e.target.value });
                  }}
                />
              </div>
            ))}
            <label className="flex flex-col gap-1">
              Suite version
              <select
                value={g.version}
                onChange={(e) => {
                  set(i, { version: e.target.value, baseline: '' });
                }}
              >
                <option value="">Latest version at save</option>
                {options
                  .find((s) => s.id === g.suite_id)
                  ?.versions.map((v) => (
                    <option key={v.id} value={v.id}>
                      Version {v.seq}
                    </option>
                  ))}
              </select>
            </label>
            {g.maxDrop.trim() && (
              <label className="flex flex-col gap-1">
                Baseline evaluation ID
                <input
                  required
                  value={g.baseline}
                  onChange={(e) => {
                    set(i, { baseline: e.target.value });
                  }}
                />
              </label>
            )}
            <label className="flex flex-col gap-1">
              Maximum drop from baseline (optional)
              <input
                type="number"
                min="0"
                step="any"
                value={g.maxDrop}
                onChange={(e) => {
                  set(i, { maxDrop: e.target.value });
                }}
              />
            </label>
            {gates.length > 1 && (
              <Button
                size="sm"
                aria-label={`Remove gate ${String(i + 1)}`}
                onClick={() => {
                  setGates((cur) => cur.filter((_, j) => j !== i));
                }}
              >
                Remove
              </Button>
            )}
          </fieldset>
        );
      })}
      <div className="flex flex-wrap items-end gap-3">
        <Button
          onClick={() => {
            setGates((cur) => [...cur, { ...blank }]);
          }}
          disabled={gates.length >= 20}
        >
          Add a gate
        </Button>
        <div className="flex flex-col gap-1">
          <label htmlFor={`${base}-approvals`}>Approvals needed (1–5)</label>
          <input
            id={`${base}-approvals`}
            type="number"
            min={1}
            max={5}
            className="w-24 rounded-md border border-border bg-bg px-2 py-1"
            value={approvals}
            onChange={(e) => {
              setApprovals(e.target.value);
            }}
          />
        </div>
      </div>
      <div>
        <Button type="submit" variant="primary" disabled={save.isPending}>
          {save.isPending ? 'Saving…' : 'Save policy'}
        </Button>
      </div>
      {save.isSuccess && <p role="status">Policy saved.</p>}
      {error && (
        <PlainError
          headingLevel={3}
          code={error.code}
          detail={
            Object.entries(fields)
              .map(([p, m]) => `${p}: ${m}`)
              .join(' ') || error.detail
          }
          traceId={error.traceId}
        />
      )}
    </form>
  );
}

/** The project's promotion policy (gates and approvals). */
export function PolicyPanel({ prj }: { prj: string }) {
  const policy = usePolicy(prj);
  return (
    <AsyncView
      noun="the promotion policy"
      status={policy.status}
      data={policy.data}
      error={describeError(policy.error)}
      onRetry={() => void policy.refetch()}
      empty={{ title: '', description: '' }}
    >
      {(p) => <Editor prj={prj} initial={p.policy} />}
    </AsyncView>
  );
}
