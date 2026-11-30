import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Button } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { Failure, panel } from '../models/registry-ui';
/** Longest-path columns keep converging branches together. Cycle members occupy a final column. */
export function layout({ nodes, edges }: Schemas['Graph']) {
  const links = new Map(nodes.map((n) => [n.id, [] as string[]]));
  const incoming = new Map(nodes.map((n) => [n.id, 0]));
  for (const edge of edges)
    if (links.has(edge.from) && links.has(edge.to)) {
      links.get(edge.from)?.push(edge.to);
      incoming.set(edge.to, (incoming.get(edge.to) ?? 0) + 1);
    }
  const queue = nodes.filter((n) => !incoming.get(n.id)).map((n) => n.id),
    depth = new Map<string, number>();
  let max = 0;
  for (let i = 0; i < queue.length; i++) {
    const from = queue[i];
    if (!from) continue;
    const level = depth.get(from) ?? 0;
    max = Math.max(max, level);
    for (const to of links.get(from) ?? []) {
      depth.set(to, Math.max(depth.get(to) ?? 0, level + 1));
      const count = (incoming.get(to) ?? 1) - 1;
      incoming.set(to, count);
      if (!count) queue.push(to);
    }
  }
  const rows = new Map<number, number>();
  return new Map(
    nodes.map((n) => {
      const col = incoming.get(n.id) ? max + 1 : (depth.get(n.id) ?? 0);
      const row = rows.get(col) ?? 0;
      rows.set(col, row + 1);
      return [n.id, { x: 8 + col * 260, y: 8 + row * 64 }];
    }),
  );
}
function Diagram({ graph }: { graph: Schemas['Graph'] }) {
  const pos = layout(graph);
  const points = [...pos.values()];
  const width = Math.max(220, ...points.map((p) => p.x + 210)),
    height = Math.max(54, ...points.map((p) => p.y + 52));
  return (
    <div
      className="overflow-auto"
      // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- keyboard users scroll the graph viewport
      tabIndex={0}
      role="region"
      aria-label="Scrollable lineage diagram"
    >
      <svg
        width={width}
        height={height}
        role="img"
        aria-label="Lineage connections. The table lists every relationship."
      >
        <defs>
          <marker
            id="lineage-arrow"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="6"
            markerHeight="6"
            orient="auto"
          >
            <path d="M0 0L10 5L0 10Z" fill="currentColor" />
          </marker>
        </defs>
        {graph.edges.map((e) => {
          const a = pos.get(e.from),
            b = pos.get(e.to);
          return (
            a &&
            b && (
              <path
                key={JSON.stringify(e)}
                d={`M${a.x + 200} ${a.y + 20} L${b.x} ${b.y + 20}`}
                fill="none"
                stroke="currentColor"
                markerEnd="url(#lineage-arrow)"
              >
                <title>{e.relation}</title>
              </path>
            )
          );
        })}
        {graph.nodes.map((n) => {
          const p = pos.get(n.id);
          return (
            p && (
              <g transform={`translate(${p.x} ${p.y})`} key={n.id}>
                <title>{n.redacted ? 'Restricted item' : n.id}</title>
                <rect width="200" height="40" rx="6" className="fill-surface stroke-border" />
                <text x="8" y="25" className="fill-fg text-sm">
                  {n.redacted
                    ? 'Restricted item'
                    : n.id.length > 23
                      ? n.id.slice(0, 20) + '…'
                      : n.id}
                </text>
              </g>
            )
          );
        })}
      </svg>
    </div>
  );
}
export function Graph({ id }: { id: string }) {
  const [table, setTable] = useState(false);
  const q = useQuery({
    queryKey: ['lineage', id],
    queryFn: () => mrl().GET('/api/v1/lineage/{id}', { path: { id } }),
  });
  const graph = q.data;
  const hidden = new Set(graph?.nodes.filter((n) => n.redacted).map((n) => n.id));
  const label = (id: string) => (hidden.has(id) ? 'Restricted item' : id);
  return (
    <section className={panel}>
      <h2>Connections</h2>
      <Failure error={q.error} />
      {q.isPending && <p role="status">Loading lineage…</p>}
      {graph && (
        <>
          <p>
            {graph.nodes.length} items · {graph.edges.length} relationships
          </p>
          {graph.truncated && (
            <p>The server reached its limit. Open a related item to explore further.</p>
          )}
          <Button
            aria-pressed={table}
            onClick={() => {
              setTable(!table);
            }}
          >
            {table ? 'Show diagram' : 'Show as table'}
          </Button>
          {table ? (
            <>
              <table>
                <caption>Lineage relationships</caption>
                <thead>
                  <tr>
                    <th>From</th>
                    <th>Relationship</th>
                    <th>To</th>
                  </tr>
                </thead>
                <tbody>
                  {graph.edges.map((e) => (
                    <tr key={JSON.stringify(e)}>
                      <td>{label(e.from)}</td>
                      <td>{e.relation.replaceAll('_', ' ')}</td>
                      <td>{label(e.to)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {!graph.edges.length && <p>{label(graph.root)} has no recorded relationships.</p>}
            </>
          ) : (
            <Diagram graph={graph} />
          )}
        </>
      )}
    </section>
  );
}
