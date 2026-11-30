import { z } from 'zod';
import { Histogram } from '@mrl/ui';
const valid = z.object({
  passed: z.boolean(),
  valid: z.number(),
  invalid: z.number(),
  duplicates: z.number(),
  examples: z.array(z.object({ record: z.number(), message: z.string(), path: z.string() })),
  checks: z.record(z.string(), z.string()),
  check_passed: z.record(z.string(), z.boolean().nullable()).optional(),
});
export function ValidationReport({ value }: { value: unknown }) {
  const report = valid.safeParse(value);
  if (!report.success) return <p>No validation report yet.</p>;
  const r = report.data;
  return (
    <>
      <p>
        {r.passed ? 'Validation passed' : 'Validation failed'} · {r.valid} valid · {r.invalid}{' '}
        invalid · {r.duplicates} duplicates
      </p>
      <ul>
        {Object.entries(r.checks).map(([name, method]) => {
          const passed = r.check_passed?.[name];
          return (
            <li key={name}>
              {name.replaceAll('_', ' ')} · {method}
              {passed === undefined
                ? ''
                : ` · ${passed === null ? 'Not run' : passed ? 'Passed' : 'Failed'}`}
            </li>
          );
        })}
      </ul>
      {r.examples.map((e) => (
        <p key={JSON.stringify(e)}>
          Record {e.record} · {e.path} · {e.message}
        </p>
      ))}
    </>
  );
}
const lengths = z.object({ min: z.number(), mean: z.number(), max: z.number() });
const bin = z.object({ low: z.number(), high: z.number(), count: z.number() });
const statistics = z.object({
  field_lengths: z.record(z.string(), lengths),
  field_length_histograms: z.record(z.string(), z.array(bin)).optional(),
});
export function Statistics({ value, splits }: { value: unknown; splits: unknown }) {
  const result = statistics.safeParse(value);
  const counts = z.record(z.string(), z.number()).safeParse(splits);
  return (
    <>
      {counts.success && (
        <p>
          {Object.entries(counts.data)
            .map(([name, count]) => name + ' · ' + count.toLocaleString() + ' records')
            .join(' / ')}
        </p>
      )}
      {result.success ? (
        <table>
          <caption>Field lengths (characters)</caption>
          <thead>
            <tr>
              <th>Field</th>
              <th>Minimum</th>
              <th>Average</th>
              <th>Maximum</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(result.data.field_lengths).map(([k, v]) => (
              <tr key={k}>
                <th>{k}</th>
                <td>{v.min}</td>
                <td>{Math.round(v.mean)}</td>
                <td>{v.max}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <p>No statistics yet.</p>
      )}
      {result.success &&
        Object.entries(result.data.field_length_histograms ?? {}).map(([field, bins]) => (
          <Histogram
            key={field}
            title={`${field} length distribution`}
            valueLabel="Characters"
            bins={bins.map(({ low, high, count }) => ({ start: low, end: high, count }))}
          />
        ))}
    </>
  );
}
const tokenReport = z.object({
  over_context_pct: z.number(),
  histogram: z.array(bin.extend({ high: z.number().nullable() })),
  samples: z.array(
    z.object({
      record: z.number(),
      tokens: z.number(),
      text: z.string(),
      segments: z.array(z.object({ text: z.string(), trained: z.boolean() })),
      token_offsets: z.array(z.tuple([z.number(), z.number()]).nullable()).optional(),
    }),
  ),
});
export function PreviewReport({ value }: { value: unknown }) {
  const tokens = tokenReport.safeParse(value);
  if (tokens.success) {
    const histogram = tokens.data.histogram;
    const overflow = histogram.find((bin) => bin.high === null);
    return (
      <>
        <p>
          {tokens.data.over_context_pct}% exceed the context window. Highlighted text contributes to
          training.
        </p>
        <Histogram
          title={overflow ? 'Token lengths within the context window' : 'Token lengths'}
          valueLabel="Tokens per sequence"
          bins={histogram.flatMap((b) =>
            b.high === null ? [] : [{ start: b.low, end: b.high, count: b.count }],
          )}
        />
        {overflow && (
          <p>
            Over {overflow.low} tokens: {overflow.count} sequences
          </p>
        )}
        {tokens.data.samples.map((s, index) => (
          <div key={index}>
            <h3>
              Record {s.record} · {s.tokens} tokens
            </h3>
            <p className="whitespace-pre-wrap">
              {s.segments.length
                ? s.segments.map((v, i) => (v.trained ? <mark key={i}>{v.text}</mark> : v.text))
                : s.text}
            </p>
            {s.token_offsets && <TokenOffsets text={s.text} offsets={s.token_offsets} />}
          </div>
        ))}
      </>
    );
  }
  const rows = z
    .object({
      rows: z.array(
        z.object({
          index: z.number(),
          before: z.unknown(),
          after: z.unknown(),
          split: z.string().nullish(),
          truncated: z.boolean().optional(),
          dropped: z.object({ reason: z.string() }).nullish(),
        }),
      ),
      truncated: z.boolean().optional(),
    })
    .safeParse(value);
  if (rows.success)
    return (
      <div className="overflow-auto">
        {rows.data.truncated && <p>Some preview records were too large to show in full.</p>}
        <table>
          <caption>Transform preview</caption>
          <thead>
            <tr>
              <th>Record</th>
              <th>Before</th>
              <th>After</th>
              <th>Split</th>
            </tr>
          </thead>
          <tbody>
            {rows.data.rows.map((r) => (
              <tr key={r.index}>
                <th>{r.index}</th>
                {r.truncated ? (
                  <td colSpan={3}>Record is too large to display in this preview.</td>
                ) : (
                  <>
                    <td>{JSON.stringify(r.before)}</td>
                    <td>{r.dropped?.reason ?? JSON.stringify(r.after)}</td>
                    <td>{r.split ?? '—'}</td>
                  </>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  return <pre className="overflow-auto">{JSON.stringify(value, null, 2)}</pre>;
}

function TokenOffsets({ text, offsets }: { text: string; offsets: ([number, number] | null)[] }) {
  const characters = Array.from(text);
  return (
    <details>
      <summary>Token offsets</summary>
      <p>Positions count Unicode characters. The end position is excluded.</p>
      <ol className="max-h-64 list-decimal overflow-auto pl-8">
        {offsets.map((span, i) => (
          <li key={i}>
            {span ? (
              <>
                {span[0]}–{span[1]} ·{' '}
                <code className="whitespace-pre-wrap">
                  {JSON.stringify(characters.slice(...span).join(''))}
                </code>
              </>
            ) : (
              'Special token'
            )}
          </li>
        ))}
      </ol>
    </details>
  );
}
