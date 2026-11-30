import { submitOnce } from './submission';
import { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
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
  const [files, setFiles] = useState<Record<string, string>>({});
  const add = useMutation({
    mutationFn: (body: Schemas['ImportModel']) =>
      submitOnce('import:' + prj, body, (headers) =>
        mrl().POST('/api/v1/projects/{prj}/models:import', { path: { prj }, body, headers }),
      ),
    onSuccess: (v) => {
      window.location.hash = recordHref('model-versions', v.id);
    },
  });
  return (
    <div className="grid gap-5">
      <details className={panel}>
        <summary className={linkClass}>Import model</summary>
        <form
          className="mt-4 grid max-w-xl gap-4"
          onSubmit={(e) => {
            e.preventDefault();
            const data = new FormData(e.currentTarget);
            const val = (k: string) => formValue(data, k);
            const input: Schemas['ImportSource'] =
              source === 'hub'
                ? { kind: 'hub', repo: val('repo'), revision: val('revision') || null }
                : source === 'upload'
                  ? { kind: 'upload', files }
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
            <UploadPanel
              project={prj}
              onFile={(name, id) => {
                setFiles((prev) => ({ ...prev, [name]: id }));
              }}
            />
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
            disabled={add.isPending || (source === 'upload' && !Object.keys(files).length)}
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
            <div className="flex justify-between border-t border-border py-3" key={model.id}>
              <a className={linkClass} href={recordHref('models', model.id)}>
                {model.name}
              </a>
              {model.family}
            </div>
          ))}
        {list.hasNextPage && <Button onClick={() => void list.fetchNextPage()}>More models</Button>}
      </section>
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
