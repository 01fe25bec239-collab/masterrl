import { useState } from 'react';
const sources = import.meta.glob<{ title: string; required?: string[] }>(
  '../../../../../schemas/datasets/*.schema.json',
  { eager: true, import: 'default' },
);
export const schemaFields = new Map(
  Object.values(sources)
    .filter((s) => s.required)
    .map((s) => [s.title, s.required ?? []]),
);
export function ColumnMapper({
  fields,
  onChange,
}: {
  fields: string[];
  onChange: (mapping: Record<string, string>) => void;
}) {
  const [names, setNames] = useState<Record<string, string>>({});
  return (
    <fieldset className="grid gap-2">
      <legend>Source columns</legend>
      {fields.map((field) => (
        <label key={field}>
          Source for {field}{' '}
          <input
            required
            value={names[field] ?? field}
            onChange={(e) => {
              const next = { ...names, [field]: e.target.value };
              setNames(next);
              onChange(next);
            }}
          />
        </label>
      ))}
    </fieldset>
  );
}
