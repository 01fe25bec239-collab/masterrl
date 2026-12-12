import { Button, SchemaForm, type JsonObject } from '@mrl/ui';
import { usePrefs } from '../../app/prefs';
import { Failure } from '../models/registry-ui';
import { Notice, control, useProviders } from '../providers/shared';
import { text, object } from '../training/draft';
import type { WidgetProps } from './components.registry';

export function Builtin({ item, entry, onChange }: WidgetProps) {
  const { mode } = usePrefs();
  if (!entry?.listed) return <p role="alert">This component is no longer available.</p>;
  return (
    <>
      <small>
        Range {entry.value_range.join(' to ')} · Uses {entry.needs.join(', ') || 'the answer'}
        {entry.kind === 'code_exec' ? ' · Runs Python inside a separate sandbox' : ''}
        {entry.beta ? ' · Beta' : ''}
      </small>
      <SchemaForm
        schema={entry.param_schema}
        label={item.id + ' settings'}
        level={mode}
        value={item.params ?? {}}
        onChange={(params) => {
          onChange({ ...item, params });
        }}
      />
      {item.use === 'builtin/format.json_schema@1' && (
        <JsonSettings
          label="Required JSON schema"
          value={object(item.params?.schema)}
          onChange={(schema) => {
            onChange({ ...item, params: { ...item.params, schema } });
          }}
        />
      )}
    </>
  );
}

function JsonSettings({
  label,
  value,
  onChange,
}: {
  label: string;
  value: JsonObject;
  onChange: (next: JsonObject) => void;
}) {
  return (
    <label>
      {label}
      <textarea
        className={control}
        defaultValue={JSON.stringify(value)}
        onChange={(e) => {
          try {
            const next = JSON.parse(e.target.value) as JsonObject | null;
            if (!next || typeof next !== 'object' || Array.isArray(next)) throw new Error();
            e.target.setCustomValidity('');
            onChange(next);
          } catch {
            e.target.setCustomValidity('Enter a JSON object.');
            e.target.reportValidity();
          }
        }}
      />
    </label>
  );
}

export function Python({ item, onChange }: WidgetProps) {
  return (
    <>
      <label>
        Python reference
        <input
          className={control}
          defaultValue={item.use}
          required
          pattern="(org|hub)/[a-z0-9][a-z0-9._\-]*@[0-9]+"
          onChange={(e) => {
            if (e.target.validity.valid) onChange({ ...item, use: e.target.value });
          }}
        />
      </label>
      <p>Use the name and major version in your bundle, such as org/custom@1.</p>
      <JsonSettings
        label="Python settings (JSON)"
        value={item.params ?? {}}
        onChange={(params) => {
          onChange({ ...item, params });
        }}
      />
    </>
  );
}

export function Rubric({ project, item, onChange }: WidgetProps) {
  const providers = useProviders(project);
  const params = item.params ?? {};
  const provider = text(params.provider_id);
  const criteria = Array.isArray(params.criteria) ? params.criteria.map(object) : [];
  function save(next: JsonObject) {
    onChange({ ...item, params: { ...params, ...next } });
  }
  const select = (provider_id: string) => {
    save({ provider_id });
  };
  return (
    <>
      <label>
        Judge provider
        <select
          className={control}
          value={provider}
          onChange={(e) => {
            select(e.target.value);
          }}
        >
          <option value="">Choose a provider</option>
          {providers.data?.items.map((p) => (
            <option key={p.id} value={p.id}>
              {p.display_name ?? p.name}
            </option>
          ))}
        </select>
      </label>
      <Failure error={providers.error} />
      {providers.data?.items.length === 0 && <p>Add a provider in Settings first.</p>}
      {provider && (
        <Notice key={provider} p={provider} purpose="judge_rewards" onAlternative={select} />
      )}
      {criteria.map((criterion, i) => {
        const update = (patch: JsonObject) => {
          save({ criteria: criteria.map((c, j) => (i === j ? { ...c, ...patch } : c)) });
        };
        return (
          <div key={i} className="flex flex-wrap items-end gap-2">
            <label className="grow">
              Criterion {i + 1}
              <input
                className={control}
                value={text(criterion.description)}
                onChange={(e) => {
                  update({ description: e.target.value });
                }}
              />
            </label>
            <label>
              Criterion {i + 1} weight
              <input
                className={control}
                type="number"
                step="any"
                value={Number(criterion.weight) || ''}
                onChange={(e) => {
                  update({ weight: e.target.valueAsNumber || 0 });
                }}
              />
            </label>
            <Button
              variant="secondary"
              onClick={() => {
                save({ criteria: criteria.filter((_, j) => i !== j) });
              }}
            >
              Remove criterion {i + 1}
            </Button>
          </div>
        );
      })}
      <div>
        <Button
          variant="secondary"
          onClick={() => {
            save({ criteria: [...criteria, { description: '', weight: 1 }] });
          }}
        >
          Add criterion
        </Button>
      </div>
    </>
  );
}
