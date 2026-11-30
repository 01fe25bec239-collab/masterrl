import { submitOnce } from '../models/submission';
import { useMutation } from '@tanstack/react-query';
import { PageHeader, Button } from '@mrl/ui';
import { mrl } from '../../app/session';
import {
  Project,
  Field,
  Failure,
  formValue,
  linkClass,
  panel,
  recordHref,
  usePages,
} from '../models/registry-ui';
function Datasets({ prj }: { prj: string }) {
  const list = usePages(['datasets', prj], (cursor) =>
    mrl().GET('/api/v1/projects/{prj}/datasets', { path: { prj }, query: { cursor } }),
  );
  const add = useMutation({
    mutationFn: (name: string) =>
      submitOnce('dataset:' + prj, { name }, (headers) =>
        mrl().POST('/api/v1/projects/{prj}/datasets', { path: { prj }, body: { name }, headers }),
      ),
    onSuccess: (ds) => {
      window.location.hash = recordHref('datasets', ds.id);
    },
  });
  return (
    <div className="grid gap-4">
      <details className={panel}>
        <summary className={linkClass}>Create dataset</summary>
        <form
          className="mt-4 grid max-w-xl gap-3"
          onSubmit={(e) => {
            e.preventDefault();
            add.mutate(formValue(new FormData(e.currentTarget), 'name'));
          }}
        >
          <Field label="Dataset name" name="name" />
          <Button type="submit" variant="primary" disabled={add.isPending}>
            Create dataset
          </Button>
          <Failure error={add.error} />
        </form>
      </details>
      <section className={panel}>
        <h2>Datasets in this project</h2>
        <Failure error={list.error} />
        {list.isPending
          ? 'Loading datasets…'
          : list.data?.pages[0]?.items.length === 0
            ? 'No datasets yet.'
            : null}
        {list.data?.pages
          .flatMap((p) => p.items)
          .map((ds) => (
            <div className="flex justify-between border-t border-border py-3" key={ds.id}>
              <a href={recordHref('datasets', ds.id)} className={linkClass}>
                {ds.name}
              </a>
              <span>
                {ds.sensitivity} · {ds.license}
              </span>
            </div>
          ))}
        {list.hasNextPage && (
          <Button onClick={() => void list.fetchNextPage()}>More datasets</Button>
        )}
      </section>
    </div>
  );
}
export default function DatasetsPage() {
  return (
    <>
      <PageHeader
        title="Dataset Studio"
        description="Prepare and inspect the data used for training."
      />
      <Project>{(prj) => <Datasets key={prj} prj={prj} />}</Project>
    </>
  );
}
