import { WorkReport, useWorkReport } from './WorkReport';
import { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { Button } from '@mrl/ui';
import { mrl } from '../../app/session';
import { Failure, recordHref } from '../models/registry-ui';
export function transformSpec(target: string, source: string, field: string, percent: number) {
  const rename =
    source.trim() && field.trim() ? [{ op: 'rename', from: source.trim(), to: field.trim() }] : [];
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
    [source, setSource] = useState(''),
    [field, setField] = useState(''),
    [share, setShare] = useState(90);
  const spec = transformSpec(target, source, field, share);
  // OpenAPI describes this free-form JSON object as Record<string, never>.
  const body = { transform_spec: spec as unknown as Record<string, never> };
  const preview = useMutation({
    mutationFn: async () => ({
      key: JSON.stringify(spec),
      result: await mrl().POST('/api/v1/dataset-versions/{dsv}:transform-preview', {
        path: { dsv: id },
        body,
      }),
    }),
  });
  const commit = useMutation({
    mutationFn: () =>
      mrl().POST('/api/v1/datasets/{ds}/versions', {
        path: { ds },
        body: { ...body, source: 'transform', parent_version_id: id },
      }),
    onSuccess: (v) => {
      window.location.assign(recordHref('dataset-versions', v.id));
    },
  });
  const ready = preview.data?.key === JSON.stringify(spec);
  const report = useWorkReport(id, ready ? preview.data?.result.job_id : undefined);
  return (
    <div className="grid gap-3">
      <label>
        Output schema{' '}
        <input
          value={target}
          onChange={(e) => {
            setTarget(e.target.value);
          }}
        />
      </label>
      <label>
        Source column (optional){' '}
        <input
          value={source}
          onChange={(e) => {
            setSource(e.target.value);
          }}
        />
      </label>
      <label>
        Rename column to{' '}
        <input
          value={field}
          onChange={(e) => {
            setField(e.target.value);
          }}
        />
      </label>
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
          Boolean(source.trim()) !== Boolean(field.trim())
        }
        onClick={() => {
          preview.mutate();
        }}
      >
        Preview transform
      </Button>
      <Failure error={preview.error ?? commit.error} />
      {ready && (
        <>
          <WorkReport query={report} />
          <Button
            variant="primary"
            disabled={commit.isPending || !report.data?.report || !!report.data.failure}
            onClick={() => {
              commit.mutate();
            }}
          >
            Create transformed version
          </Button>
        </>
      )}
    </div>
  );
}
