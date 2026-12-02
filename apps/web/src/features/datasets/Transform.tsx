import { ColumnMapper, schemaFields } from './ColumnMapper';
import { submitOnce, useRegistrySubmission } from '../models/submission';
import { WorkReport, useWorkReport } from './WorkReport';
import { useState } from 'react';
import { Button } from '@mrl/ui';
import { mrl } from '../../app/session';
import { Failure, recordHref } from '../models/registry-ui';
export function transformSpec(target: string, columns: Record<string, string>, percent: number) {
  const mapping = Object.fromEntries(
    Object.entries(columns)
      .filter(([dest, source]) => source.trim() !== dest)
      .map(([dest, source]) => [source.trim(), dest]),
  );
  const rename = Object.keys(mapping).length ? [{ op: 'map_columns', columns: mapping }] : [];
  return {
    schema_version: 'transform/v1',
    name: 'Prepare training split',
    to: target,
    steps: [
      ...rename,
      { op: 'split', train: percent / 100, validation: (100 - percent) / 100, seed: 1 },
    ],
  };
}
export function Transform({ id, ds, schema }: { id: string; ds: string; schema: string }) {
  const [target, setTarget] = useState(schema),
    [columns, setColumns] = useState<Record<string, string>>({}),
    [share, setShare] = useState(90);
  const spec = transformSpec(target, columns, share);
  // OpenAPI describes this free-form JSON object as Record<string, never>.
  const body = { transform_spec: spec as unknown as Record<string, never> };
  const preview = useRegistrySubmission(
    async ({
      body,
      fresh,
    }: {
      body: { transform_spec: Record<string, never> };
      fresh?: boolean;
    }) => {
      const receipt = await submitOnce(
        'transform preview:' + id,
        body,
        (headers) =>
          mrl().POST('/api/v1/dataset-versions/{dsv}:transform-preview', {
            path: { dsv: id },
            body,
            headers,
          }),
        fresh ? 'new' : 'reuse',
      );
      return { value: { key: JSON.stringify(body.transform_spec), result: receipt.value } };
    },
  );
  const commit = useRegistrySubmission(
    (body: { transform_spec: Record<string, never> }) =>
      submitOnce('transform:' + id, body, (headers) =>
        mrl().POST('/api/v1/datasets/{ds}/versions', {
          path: { ds },
          body: { ...body, source: 'transform', parent_version_id: id },
          headers,
        }),
      ),
    (v) => recordHref('dataset-versions', v.id),
  );
  const ready = preview.data?.key === JSON.stringify(spec);
  const report = useWorkReport(id, ready ? preview.data?.result.job_id : undefined);
  return (
    <div className="grid gap-3">
      <label>
        Output schema{' '}
        <select
          value={target}
          onChange={(e) => {
            setTarget(e.target.value);
            setColumns({});
          }}
        >
          {[...schemaFields.keys()].map((name) => (
            <option key={name}>{name}</option>
          ))}
        </select>
      </label>
      <ColumnMapper key={target} fields={schemaFields.get(target) ?? []} onChange={setColumns} />
      <label>
        Training share (%){' '}
        <input
          type="number"
          min="0"
          max="100"
          value={share}
          onChange={(e) => {
            setShare(e.target.valueAsNumber);
          }}
        />
      </label>
      <Button
        disabled={
          preview.isPending ||
          !target ||
          !(share >= 0 && share <= 100) ||
          (schemaFields.get(target) ?? []).some((field) => !(columns[field] ?? field).trim()) ||
          new Set((schemaFields.get(target) ?? []).map((field) => (columns[field] ?? field).trim()))
            .size !== (schemaFields.get(target) ?? []).length
        }
        onClick={() => {
          preview.mutate({ body });
        }}
      >
        Preview transform
      </Button>
      <Failure error={preview.error ?? commit.error} />
      {ready && (
        <>
          <WorkReport query={report} />
          <Button
            disabled={preview.isPending}
            onClick={() => {
              preview.mutate({ body, fresh: true });
            }}
          >
            Queue another transform preview
          </Button>
          <Button
            variant="primary"
            disabled={commit.isPending || !report.data?.report || !!report.data.failure}
            onClick={() => {
              commit.mutate(body);
            }}
          >
            Create transformed version
          </Button>
        </>
      )}
    </div>
  );
}
