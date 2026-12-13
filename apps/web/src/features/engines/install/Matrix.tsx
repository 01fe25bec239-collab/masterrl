import raw from '../../../../../../support-matrix.yaml?raw';

interface Cell {
  engine: string;
  version: string;
  algorithm: string;
  hardware: string;
  label: string;
  expires?: string;
  run?: string;
}

const cells = JSON.parse(raw) as Cell[];

/** Keep an old build from presenting expired checks as current. */
export function evidence(cell: Cell, now: number) {
  return cell.label === 'Verified' && cell.expires && Date.parse(cell.expires) > now && cell.run
    ? cell.run
    : undefined;
}

export default function Matrix() {
  const now = new Date().getTime();
  return (
    <details>
      <summary>Hardware checks for built-in engines</summary>
      <p>
        Verified methods passed a training test in the last 14 days. Estimates come from the engine
        description.
      </p>
      <table className="w-full text-left">
        <caption>Training methods by engine and hardware</caption>
        <thead>
          <tr>
            <th>Engine</th>
            <th>Method</th>
            <th>Hardware</th>
            <th>Evidence</th>
          </tr>
        </thead>
        <tbody>
          {cells.map((cell) => {
            const run = evidence(cell, now);
            return (
              <tr key={JSON.stringify(cell)}>
                <td>
                  {cell.engine} {cell.version}
                </td>
                <td>{cell.algorithm}</td>
                <td>{cell.hardware.toUpperCase()}</td>
                <td>
                  {run ? (
                    <a className="underline" href={run}>
                      Verified
                    </a>
                  ) : (
                    'Estimated'
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </details>
  );
}
