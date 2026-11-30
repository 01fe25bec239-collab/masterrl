import { submitOnce, useRegistrySubmission } from './submission';
import { useQuery } from '@tanstack/react-query';
import { useState } from 'react';
import { Button, PageHeader } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import {
  formValue,
  Project,
  Failure,
  Field,
  panel,
  linkClass,
  recordHref,
  usePages,
} from './registry-ui';
import { UploadPanel } from './UploadPanel';

function Models({ prj }: { prj: string }) {
  const list = usePages(['models', prj], (cursor) =>
    mrl().GET('/api/v1/projects/{prj}/models', { path: { prj }, query: { cursor } }),
  );
  const [source, setSource] = useState('hub');
  const [files, setFiles] = useState<Record<string, string> | null>(null);
  const add = useRegistrySubmission(
    (body: Schemas['ImportModel']) =>
      submitOnce('import:' + prj, body, (headers) =>
        mrl().POST('/api/v1/projects/{prj}/models:import', { path: { prj }, body, headers }),
      ),
    (v) => recordHref('model-versions', v.id),
  );
  return (
    <div className="grid gap-5">
      <details className={panel}>
        <summary className={linkClass}>Import model</summary>
        <form
          className="mt-4 grid max-w-xl gap-4"
          onSubmit={(e) => {
            e.preventDefault();
            if (source === 'upload' && !files) return;
            const data = new FormData(e.currentTarget);
            const val = (k: string) => formValue(data, k);
            const input: Schemas['ImportSource'] =
              source === 'hub'
                ? { kind: 'hub', repo: val('repo'), revision: val('revision') || null }
                : source === 'upload'
                  ? { kind: 'upload', files: files ?? {} }
                  : { kind: 'node_path', path: val('path'), node_id: val('node') || null };
            add.mutate({
              name: val('name'),
              source: input,
              base_model_version_id: val('base') || null,
            });
          }}
        >
          <Field label="Model name" name="name" />
          <label>
            Import from{' '}
            <select
              value={source}
              onChange={(e) => {
                setSource(e.target.value);
                setFiles(null);
              }}
            >
              <option value="hub">Hugging Face Hub</option>
              <option value="upload">Your files</option>
              <option value="node_path">Machine folder</option>
            </select>
          </label>
          {source === 'hub' ? (
            <>
              <Field label="Repository (owner/name)" name="repo" />
              <Field label="Revision" name="revision" initial="main" />
            </>
          ) : source === 'upload' ? (
            <UploadPanel project={prj} onFiles={setFiles} />
          ) : (
            <>
              <Field label="Folder on the machine" name="path" />
              <Field label="Machine ID (optional)" name="node" required={false} />
            </>
          )}
          <Field label="Base version ID (for adapters)" name="base" required={false} />
          <Button
            variant="primary"
            type="submit"
            disabled={add.isPending || (source === 'upload' && !files)}
          >
            Start import
          </Button>
          <Failure error={add.error} />
        </form>
      </details>
      <section className={panel}>
        <h2 className="text-lg font-semibold">Models in this project</h2>
        <Failure error={list.error} />
        {list.isPending
          ? 'Loading models…'
          : list.data?.pages[0]?.items.length === 0
            ? 'No models yet. Import your first model above.'
            : null}
        {list.data?.pages
          .flatMap((page) => page.items)
          .map((model) => (
            <ModelRow key={model.id} model={model} />
          ))}
        {list.hasNextPage && <Button onClick={() => void list.fetchNextPage()}>More models</Button>}
      </section>
    </div>
  );
}
function ModelRow({ model }: { model: Schemas['ModelInfo'] }) {
  const latest = useQuery({
    queryKey: ['latest model version', model.id],
    queryFn: () =>
      mrl().GET('/api/v1/models/{mdl}/versions', {
        path: { mdl: model.id },
        query: { limit: '1' },
      }),
    staleTime: 0,
    select: (page) => page.items[0],
  });
  const version = latest.data;
  return (
    <div className="flex flex-wrap justify-between gap-2 border-t border-border py-3">
      <a className={linkClass} href={recordHref('models', model.id)}>
        {model.name}
      </a>
      {version ? (
        <span>
          Version {version.seq} · {version.kind?.replaceAll('_', ' ') ?? 'Pending'} ·{' '}
          {version.architecture ?? model.family ?? 'Unknown architecture'} ·{' '}
          {version.param_count?.toLocaleString() ?? 'Unknown'} parameters · {version.stage} ·{' '}
          {version.license.spdx ?? 'Review license'}
        </span>
      ) : (
        <span>{model.family}</span>
      )}
    </div>
  );
}

export default function ModelsPage() {
  return (
    <>
      <PageHeader
        title="Model Registry"
        description="Import models and review the versions available for training."
      />
      <Project>{(id) => <Models key={id} prj={id} />}</Project>
    </>
  );
}
