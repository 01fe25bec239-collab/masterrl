import { submitOnce } from '../models/submission';
import { useState } from 'react';
import { useQuery, useMutation } from '@tanstack/react-query';
import { PageHeader, Button } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import {
  Field,
  Failure,
  formValue,
  linkClass,
  panel,
  recordHref,
  usePages,
  useRegistryId,
} from '../models/registry-ui';
import { UploadPanel } from '../models/UploadPanel';
function Dataset({ ds }: { ds: string }) {
  const info = useQuery({
    queryKey: ['dataset', ds],
    queryFn: () => mrl().GET('/api/v1/datasets/{ds}', { path: { ds } }),
  });
  const versions = usePages(['dataset versions', ds], (cursor) =>
    mrl().GET('/api/v1/datasets/{ds}/versions', { path: { ds }, query: { cursor } }),
  );
  const [source, setSource] = useState('upload');
  const [files, setFiles] = useState<Record<string, string>>({});
  const add = useMutation({
    mutationFn: (body: Schemas['DatasetVersionSource']) =>
      submitOnce('dataset version:' + ds, body, (headers) =>
        mrl().POST('/api/v1/datasets/{ds}/versions', { path: { ds }, body, headers }),
      ),
    onSuccess: (v) => {
      window.location.hash = recordHref('dataset-versions', v.id);
    },
  });
  return (
    <>
      <PageHeader
        title={info.data?.name ?? 'Dataset details'}
        description={info.data?.description}
      />
      <Failure error={info.error ?? versions.error} />
      <div className="grid gap-4">
        {info.data && (
          <section className={panel}>
            <h2>New version</h2>
            {info.data.sensitivity === 'restricted-pii' && (
              <p>Restricted personal data. Handle individual records with care.</p>
            )}
            <form
              className="grid max-w-xl gap-4"
              onSubmit={(e) => {
                e.preventDefault();
                const data = new FormData(e.currentTarget);
                const schema_id = formValue(data, 'schema');
                add.mutate(
                  source === 'upload'
                    ? { source: 'upload', schema_id, uploads: Object.values(files) }
                    : {
                        source: 'hub',
                        schema_id,
                        repo: formValue(data, 'repo'),
                        revision: formValue(data, 'revision'),
                      },
                );
              }}
            >
              <Field label="Dataset schema" name="schema" initial="pretrain.text.v1" />
              <label>
                Data source{' '}
                <select
                  value={source}
                  onChange={(e) => {
                    setSource(e.target.value);
                  }}
                >
                  <option value="upload">Your files</option>
                  <option value="hub">Hugging Face Hub</option>
                </select>
              </label>
              {source === 'upload' ? (
                <UploadPanel
                  project={info.data.project_id}
                  onFile={(name, id) => {
                    setFiles((prev) => ({ ...prev, [name]: id }));
                  }}
                />
              ) : (
                <>
                  <Field label="Repository (owner/name)" name="repo" />
                  <Field label="Revision" name="revision" initial="main" />
                </>
              )}
              <Button
                type="submit"
                variant="primary"
                disabled={add.isPending || (source === 'upload' && !Object.keys(files).length)}
              >
                Prepare version
              </Button>
              <Failure error={add.error} />
            </form>
          </section>
        )}
        <section className={panel}>
          <h2>Versions</h2>
          {versions.data?.pages[0]?.items.length === 0 ? 'No versions yet.' : null}
          {versions.data?.pages
            .flatMap((p) => p.items)
            .map((v) => (
              <p key={v.id}>
                <a className={linkClass} href={recordHref('dataset-versions', v.id)}>
                  Version {v.seq}
                </a>{' '}
                · {v.state} · {v.schema_id}
              </p>
            ))}
          {versions.hasNextPage && (
            <Button onClick={() => void versions.fetchNextPage()}>More versions</Button>
          )}
        </section>
      </div>
    </>
  );
}
export default function DatasetPage() {
  const ds = useRegistryId();
  return <Dataset key={ds} ds={ds} />;
}
