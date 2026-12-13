import { useMutation, useQuery } from '@tanstack/react-query';
import { useState } from 'react';
import { z } from 'zod';
import { Button } from '@mrl/ui';
import { usePrefs } from '../../app/prefs';
import { mrl } from '../../app/session';
import { Failure, panel } from '../models/registry-ui';
import { control } from '../providers/shared';
import type { Version } from './WeightLab';

const tensor = z.object({
  name: z.string(),
  norm: z.number(),
  mean: z.number(),
  std: z.number(),
  sparsity: z.number(),
  count: z.number(),
  sampled: z.boolean(),
  samples: z.number(),
  bins: z.array(z.number()).max(12),
  min: z.number(),
  max: z.number(),
  change: z.number().optional(),
  adapter_rank: z.number().optional(),
});
const inspection = z.object({
  state: z.string(),
  stats: z
    .object({ parameters: z.number(), sampled: z.boolean(), tensors: z.array(tensor) })
    .optional(),
});
type Tensor = z.infer<typeof tensor>;
const fmt = (v: number) => v.toLocaleString(undefined, { maximumSignificantDigits: 4 });
function Changes({ rows }: { rows: Tensor[] }) {
  const top = rows
    .filter((t) => t.change !== undefined)
    .sort((a, b) => (b.change ?? 0) - (a.change ?? 0));
  const max = top[0]?.change;
  if (!max)
    return (
      <p>
        {max === 0
          ? 'No change was measured against the base.'
          : 'This version has no matching base to compare.'}
      </p>
    );
  const grid = new Map<string, Map<string, number>>();
  const modules = new Set<string>();
  for (const t of top) {
    const match = /(?:layers|blocks|h)\.(\d+)\.(.+)/.exec(t.name);
    if (!match) continue;
    const layer = match[1] ?? '',
      key = match[2] ?? '';
    const row = grid.get(layer) ?? new Map<string, number>();
    row.set(key, t.change ?? 0);
    grid.set(layer, row);
    modules.add(key);
  }
  return (
    <section className={panel}>
      <h2 className="font-semibold">Biggest changes</h2>
      <p>
        These tensors moved furthest from the base. Larger changes alone do not mean better answers.
      </p>
      <ol>
        {top.slice(0, 5).map((t) => (
          <li className="break-all" key={t.name}>
            {t.name} · {fmt(t.change ?? 0)}
          </li>
        ))}
      </ol>
      {grid.size > 0 && (
        <div
          className="overflow-auto"
          // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- allow keyboard scrolling of the table
          tabIndex={0}
          role="region"
          aria-label="Layer change heatmap"
        >
          <table>
            <caption>Change by layer and module · darker cells changed more</caption>
            <thead>
              <tr>
                <th>Layer</th>
                {[...modules].slice(0, 24).map((k) => (
                  <th className="px-3" key={k}>
                    {k}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {[...grid].slice(0, 256).map(([layer, row]) => (
                <tr key={layer}>
                  <th>{layer}</th>
                  {[...modules].slice(0, 24).map((k) => (
                    <td className="relative p-2 text-center" key={k}>
                      <span
                        aria-hidden
                        className="absolute inset-0 bg-accent"
                        style={{ opacity: (0.22 * (row.get(k) ?? 0)) / max }}
                      />
                      {row.has(k) ? fmt(row.get(k) ?? 0) : '—'}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
function Table({ rows }: { rows: Tensor[] }) {
  const [sort, setSort] = useState<'count' | 'norm' | 'change'>('norm');
  const [query, setQuery] = useState('');
  const [limit, setLimit] = useState(100);
  const { mode } = usePrefs();
  const filtered = rows
    .filter((t) => t.name.includes(query))
    .sort((a, b) => (b[sort] ?? 0) - (a[sort] ?? 0));
  const max = rows.reduce((m, t) => Math.max(m, t.norm), 1);
  return (
    <section className={panel}>
      <h2 className="font-semibold">Layers and tensors</h2>
      <div className="flex flex-wrap gap-3">
        <label>
          Find a tensor
          <input
            className={control}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
            }}
          />
        </label>
        <label>
          Sort by
          <select
            className={control}
            value={sort}
            onChange={(e) => {
              setSort(e.target.value as typeof sort);
            }}
          >
            <option value="norm">Magnitude</option>
            <option value="count">Parameters</option>
            <option value="change">Change</option>
          </select>
        </label>
      </div>
      <div
        // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- allow keyboard scrolling of the table
        tabIndex={0}
        role="region"
        aria-label="Tensor statistics"
        className="overflow-auto"
      >
        <table className="w-full text-left text-sm">
          <thead>
            <tr>
              {['Tensor', 'Parameters', 'Magnitude', 'Mean', 'Std. dev.', 'Zeros', 'Change'].map(
                (k) => (
                  <th className="p-2" key={k}>
                    {k}
                  </th>
                ),
              )}
            </tr>
          </thead>
          <tbody>
            {filtered.slice(0, limit).map((t) => (
              <tr className="border-t border-border" key={t.name}>
                <th className="p-2 font-normal">
                  <details>
                    <summary className="cursor-pointer">
                      {t.name}
                      {t.sampled ? ' · sampled' : ''}
                    </summary>
                    <p>
                      {t.samples.toLocaleString()} values from {fmt(t.min)} to {fmt(t.max)}
                    </p>
                    <div
                      className="flex h-20 items-end gap-1"
                      role="img"
                      aria-label={'Histogram counts, low to high ' + t.bins.join(', ')}
                    >
                      {t.bins.map((n, i) => (
                        <span
                          key={i}
                          title={String(n)}
                          className="w-3 bg-accent"
                          style={{ height: String((n / Math.max(1, ...t.bins)) * 100) + '%' }}
                        />
                      ))}
                    </div>
                  </details>
                </th>
                <td className="p-2">{t.count.toLocaleString()}</td>
                <td className="p-2">
                  {fmt(t.norm)}
                  {t.adapter_rank && (
                    <div>
                      Rank {t.adapter_rank}{' '}
                      <meter aria-label="Adapter magnitude" min={0} max={max} value={t.norm} />
                    </div>
                  )}
                </td>
                <td className="p-2">{fmt(t.mean)}</td>
                <td className="p-2">{fmt(t.std)}</td>
                <td className="p-2">{fmt(100 * t.sparsity)}%</td>
                <td className="p-2">{t.change === undefined ? '—' : fmt(t.change)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {filtered.length > limit && (
        <Button
          onClick={() => {
            setLimit(limit + 100);
          }}
        >
          Show more tensors
        </Button>
      )}
      {mode === 'beginner' && (
        <p>
          Magnitude measures the overall size of the weights. Standard deviation describes their
          spread. Open a tensor to see the distribution.
        </p>
      )}
    </section>
  );
}
export default function Inspector({ prj, version }: { prj: string; version: Version }) {
  const check = useQuery({
    queryKey: ['weights', prj, version.id],
    queryFn: async () =>
      inspection.parse(
        await mrl().GET('/api/v1/projects/{prj}/weight-lab', {
          path: { prj },
          query: { version: version.id },
        }),
      ),
    refetchInterval: (q) =>
      ['NEW', 'FAILED', 'CANCELLED', 'COMPLETED', 'REJECTED'].includes(q.state.data?.state ?? 'NEW')
        ? false
        : 2000,
  });
  const inspect = useMutation({
    mutationFn: () =>
      mrl().POST('/api/v1/projects/{prj}/weight-lab', {
        path: { prj },
        body: { id: crypto.randomUUID(), model_version_id: version.id },
      }),
    onSuccess: () => void check.refetch(),
  });
  const stats = check.data?.stats;
  return (
    <>
      <Failure error={inspect.error ?? check.error} />
      {stats ? (
        <>
          <p role="status">
            {stats.parameters.toLocaleString()} parameters ·{' '}
            {stats.sampled ? 'Sampled estimates for large tensors' : 'All weights measured'}
          </p>
          <Changes rows={stats.tensors} />
          <Table rows={stats.tensors} />
        </>
      ) : (
        check.data && (
          <section className={panel}>
            {['NEW', 'FAILED', 'CANCELLED', 'REJECTED'].includes(check.data.state) ? (
              <>
                <p>Read the safetensors files once and save the statistics for this version.</p>
                <Button
                  disabled={inspect.isPending}
                  onClick={() => {
                    inspect.mutate();
                  }}
                >
                  Inspect weights
                </Button>
              </>
            ) : (
              <p role="status">Inspection · {check.data.state}</p>
            )}
          </section>
        )
      )}
    </>
  );
}
