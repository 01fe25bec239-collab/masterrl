import { z } from 'zod';
import type { Schemas } from '../../app/session';
import { linkClass, recordHref } from './registry-ui';
const compatibility = z.record(
  z.string(),
  z.record(
    z.string(),
    z.object({ ok: z.boolean(), problems: z.array(z.object({ message: z.string() })) }),
  ),
);
export function Compatibility({ value }: { value: unknown }) {
  const parsed = compatibility.safeParse(value);
  if (!parsed.success || !Object.keys(parsed.data).length)
    return <p>No compatibility report is available.</p>;
  return (
    <ul>
      {Object.entries(parsed.data).flatMap(([engine, methods]) =>
        Object.entries(methods).map(([method, result]) => (
          <li key={engine + '/' + method}>
            <strong>
              {engine} · {method}
            </strong>{' '}
            — {result.ok ? 'Compatible' : 'Unavailable'}
            {result.problems.map((p) => (
              <p key={p.message}>{p.message}</p>
            ))}
          </li>
        )),
      )}
    </ul>
  );
}
/** Version list or training-wizard picker, with incompatible states disabled in picker mode. */
export function VersionTable({
  versions,
  onPick,
}: {
  versions: Schemas['ModelVersionInfo'][];
  onPick?: (v: Schemas['ModelVersionInfo']) => void;
}) {
  return (
    <table>
      <caption className="sr-only">Model versions</caption>
      <thead>
        <tr>
          <th>Version</th>
          <th>State</th>
          <th>Kind</th>
          <th>Parameters</th>
          <th>License</th>
          <th>Stage</th>
        </tr>
      </thead>
      <tbody>
        {versions.map((v) => (
          <tr key={v.id}>
            <td>
              {onPick ? (
                <button
                  className={linkClass}
                  disabled={v.state !== 'READY' || v.kind === 'inference_only'}
                  onClick={() => {
                    onPick(v);
                  }}
                >
                  Version {v.seq}
                </button>
              ) : (
                <a className={linkClass} href={recordHref('model-versions', v.id)}>
                  Version {v.seq}
                </a>
              )}
            </td>
            <td>{v.state}</td>
            <td>{v.kind?.replaceAll('_', ' ') ?? 'Pending'}</td>
            <td>{v.param_count?.toLocaleString() ?? 'Unknown'}</td>
            <td>{v.license.spdx ?? v.license.kind ?? 'Unknown'}</td>
            <td>{v.stage}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
