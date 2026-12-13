import type { components } from '@mrl/api-client/generated/mrl-api-v1';
import { useState } from 'react';
import { Button } from '@mrl/ui';

type Overview = components['schemas']['TeamOverview'];

export function TeamUsage({ data, name }: { data: Overview; name: (id: string) => string }) {
  const [people, setPeople] = useState(true);
  const rows = new Map<string, { label: string; hours: number }>();
  for (const entry of data.usage) {
    const key = people ? entry.member : entry.project_id;
    const label = people ? name(entry.member) : entry.project;
    rows.set(key, { label, hours: (rows.get(key)?.hours ?? 0) + entry.gpu_hours });
  }
  const sorted = Array.from(rows.entries()).sort((a, b) => b[1].hours - a[1].hours);
  const max = sorted[0]?.[1].hours || 1;
  return (
    <section aria-labelledby="team-usage" className="grid gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-lg font-semibold" id="team-usage">
          GPU hours
        </h2>
        <div className="flex gap-1">
          <Button
            size="sm"
            aria-pressed={people}
            onClick={() => {
              setPeople(true);
            }}
          >
            By member
          </Button>
          <Button
            size="sm"
            aria-pressed={!people}
            onClick={() => {
              setPeople(false);
            }}
          >
            By project
          </Button>
        </div>
      </div>
      <p className="text-sm text-fg-muted">
        All reserved time, including running jobs. No charges.
      </p>
      {sorted.length === 0 ? (
        <p>No GPU time recorded yet.</p>
      ) : (
        <ul className="grid gap-3">
          {sorted.map(([key, row]) => (
            <li key={key}>
              <div className="flex justify-between gap-3">
                <span>{row.label}</span>
                <span className="font-medium tabular-nums">{row.hours.toFixed(2)} h</span>
              </div>
              <div aria-hidden="true" className="mt-1 h-2 rounded bg-surface">
                <div
                  className="h-full rounded bg-accent"
                  style={{ width: String((100 * row.hours) / max) + '%' }}
                />
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
