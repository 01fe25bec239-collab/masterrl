import { Button } from '@mrl/ui';
import { mrl } from '../../app/session';
import { Failure, usePages } from '../models/registry-ui';

type Option = { id: string; name: string };
type Source = { kind?: string | null; id: string; state: string; seq: number };

function Select({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: Option[];
  onChange: (id: string) => void;
}) {
  return (
    <label className="grid max-w-lg gap-1">
      {label}
      <select
        className="rounded border border-border bg-bg p-2 text-fg"
        value={value}
        onChange={(e) => {
          onChange(e.target.value);
        }}
      >
        <option value="">Choose…</option>
        {value && !options.some((entry) => entry.id === value) && (
          <option value={value}>{value}</option>
        )}
        {options.map(({ id, name }) => (
          <option key={id} value={id}>
            {name}
          </option>
        ))}
      </select>
    </label>
  );
}

function Versions({
  fullWeightsOnly,
  kind,
  parent,
  value,
  onChange,
}: {
  fullWeightsOnly?: boolean;
  kind: 'model' | 'dataset';
  parent: string;
  value: string;
  onChange: (version: string) => void;
}) {
  const versions = usePages<{ items: Source[]; next_cursor?: string | null }>(
    ['training versions', kind, parent],
    (cursor) =>
      kind === 'model'
        ? mrl().GET('/api/v1/models/{mdl}/versions', { path: { mdl: parent }, query: { cursor } })
        : mrl().GET('/api/v1/datasets/{ds}/versions', { path: { ds: parent }, query: { cursor } }),
  );
  const options =
    versions.data?.pages
      .flatMap((p) => p.items)
      .filter((v) => v.state === 'READY' && (!fullWeightsOnly || v.kind === 'full_weights'))
      .map((v) => ({ id: v.id, name: 'Version ' + String(v.seq) })) ?? [];
  return (
    <>
      <Select
        label={kind === 'model' ? 'Model version' : 'Dataset version'}
        value={fullWeightsOnly && !options.some((v) => v.id === value) ? '' : value}
        options={options}
        onChange={onChange}
      />
      {versions.isPending && <p role="status">Loading versions…</p>}
      <Failure error={versions.error} />
      {versions.hasNextPage && (
        <Button onClick={() => void versions.fetchNextPage()}>More versions</Button>
      )}
      {versions.isSuccess && !versions.hasNextPage && !options.length && (
        <p>There are no ready versions yet.</p>
      )}
    </>
  );
}

export function ProjectPicker({
  fullWeightsOnly,
  kind,
  project,
  parent,
  value,
  onChange,
}: {
  kind: 'model' | 'dataset';
  fullWeightsOnly?: boolean;
  project: string;
  parent: string;
  value: string;
  onChange: (parent: string, version: string) => void;
}) {
  const records = usePages<{ items: Option[]; next_cursor?: string | null }>(
    ['training sources', kind, project],
    (cursor) =>
      kind === 'model'
        ? mrl().GET('/api/v1/projects/{prj}/models', { path: { prj: project }, query: { cursor } })
        : mrl().GET('/api/v1/projects/{prj}/datasets', {
            path: { prj: project },
            query: { cursor },
          }),
  );
  return (
    <div className="grid gap-3">
      <Select
        label={kind === 'model' ? 'Model' : 'Dataset'}
        value={parent}
        options={records.data?.pages.flatMap((page) => page.items) ?? []}
        onChange={(id) => {
          onChange(id, '');
        }}
      />
      <Failure error={records.error} />
      {records.hasNextPage && (
        <Button onClick={() => void records.fetchNextPage()}>More choices</Button>
      )}
      {parent && (
        <Versions
          fullWeightsOnly={fullWeightsOnly}
          kind={kind}
          parent={parent}
          value={value}
          onChange={(version) => {
            onChange(parent, version);
          }}
        />
      )}
      <a className="text-accent underline" href={kind === 'model' ? '#/models' : '#/datasets'}>
        {kind === 'model' ? 'Open Model Registry' : 'Open Dataset Studio'}
      </a>
    </div>
  );
}
