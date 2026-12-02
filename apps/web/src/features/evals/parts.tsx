// Small pieces the Evaluation Lab pages share.
import { Icon } from '@mrl/ui';
import { formatInterval, stateWords, type Result, type Warning } from './api';

/** A mean with its 95% interval: the numbers, and a bar for sighted readers. */
export function IntervalCell({ value, lo, hi }: { value: number; lo: number; hi: number }) {
  const span = Math.max(Math.abs(lo), Math.abs(hi), Math.abs(value), 1e-9);
  const pos = (x: number) => `${String(Math.round(50 + (x / span) * 45))}%`;
  return (
    <span className="flex flex-col gap-1">
      <span>
        <span className="font-medium">{value.toFixed(3)}</span>{' '}
        <span className="text-sm text-fg-muted">
          [{lo.toFixed(3)}, {hi.toFixed(3)}]
        </span>
      </span>
      <span aria-hidden="true" className="relative block h-1.5 w-32 rounded bg-surface">
        <span
          className="absolute top-0 h-1.5 rounded bg-accent/40"
          style={{ left: pos(lo), right: `calc(100% - ${pos(hi)})` }}
        />
        <span className="absolute top-0 h-1.5 w-0.5 bg-accent" style={{ left: pos(value) }} />
      </span>
      <span className="sr-only">{formatInterval(value, lo, hi)}</span>
    </span>
  );
}

const warningTitle: Record<string, string> = {
  contaminated_eval: 'Possible contamination',
  scoring_failures: 'Some answers could not be scored',
  multiple_comparisons: 'Many comparisons',
};

/** Warnings as badges with their plain message. */
export function WarningList({ warnings }: { warnings: Warning[] }) {
  if (warnings.length === 0) return null;
  return (
    <ul aria-label="Warnings" className="flex flex-col gap-2">
      {warnings.map((w, i) => (
        <li
          key={`${w.code}-${String(i)}`}
          className="flex items-start gap-2 rounded-md border border-accent/40 bg-surface p-2"
        >
          <Icon name="alert" />
          <span>
            <span className="font-medium">{warningTitle[w.code] ?? 'Warning'}:</span> {w.message}
          </span>
        </li>
      ))}
    </ul>
  );
}

/** A badge for an evaluation's or benchmark version's state. */
export function StateBadge({ state }: { state: string }) {
  const tone =
    state === 'READY'
      ? 'border-accent text-fg'
      : state === 'FAILED' || state === 'INVALID' || state === 'BLOCKED' || state === 'REJECTED'
        ? 'border-danger text-danger'
        : 'border-border text-fg-muted';
  return (
    <span className={`inline-block rounded-full border px-2 py-0.5 text-sm ${tone}`}>
      {stateWords[state] ?? state.charAt(0) + state.slice(1).toLowerCase()}
    </span>
  );
}

/** Tasks as rows, metrics as columns, each cell a mean with its interval. */
export function ResultsMatrix({ results, caption }: { results: Result[]; caption: string }) {
  const tasks = [...new Set(results.map((r) => r.task))];
  const metrics = [...new Set(results.map((r) => r.metric))];
  const at = (t: string, m: string) => results.find((r) => r.task === t && r.metric === m);
  return (
    // Wide matrices scroll; the region is focusable so the keyboard can scroll it too.
    <div
      role="region"
      aria-label="Results by task and metric"
      // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- a scrolling region must take focus so the keyboard can scroll it (axe scrollable-region-focusable)
      tabIndex={0}
      className="overflow-x-auto"
    >
      <table className="w-full text-left">
        <caption className="mb-2 text-left text-sm text-fg-muted">{caption}</caption>
        <thead>
          <tr className="border-b border-border">
            <th scope="col" className="py-2 pr-4">
              Task
            </th>
            {metrics.map((m) => (
              <th key={m} scope="col" className="py-2 pr-4">
                {m}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {tasks.map((t) => (
            <tr key={t} className="border-b border-border align-top">
              <th scope="row" className="py-2 pr-4 font-medium">
                {t}
              </th>
              {metrics.map((m) => {
                const r = at(t, m);
                return (
                  <td key={m} className="py-2 pr-4">
                    {r ? (
                      <>
                        <IntervalCell value={r.value} lo={r.ci_lo} hi={r.ci_hi} />
                        <span className="text-sm text-fg-muted">
                          {r.n} items ·{' '}
                          {r.higher_is_better ? 'higher is better' : 'lower is better'}
                          {r.primary ? ' · main metric' : ''}
                        </span>
                      </>
                    ) : (
                      <span className="text-fg-muted">—</span>
                    )}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** A labelled text field. */
export function Field({
  id,
  label,
  value,
  onChange,
  placeholder,
  error,
  hint,
}: {
  id: string;
  label: string;
  value: string;
  onChange: (v: string) => void;
  placeholder?: string;
  error?: string;
  hint?: string;
}) {
  return (
    <div className="flex flex-col gap-1">
      <label htmlFor={id} className="font-medium">
        {label}
      </label>
      <input
        id={id}
        className="rounded-md border border-border bg-bg px-3 py-2"
        value={value}
        placeholder={placeholder}
        aria-invalid={error ? true : undefined}
        aria-describedby={error || hint ? `${id}-note` : undefined}
        onChange={(e) => {
          onChange(e.target.value);
        }}
      />
      {(error ?? hint) && (
        <span id={`${id}-note`} className={error ? 'text-sm text-danger' : 'text-sm text-fg-muted'}>
          {error ?? hint}
        </span>
      )}
    </div>
  );
}
