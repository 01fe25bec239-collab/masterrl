import { useQuery } from '@tanstack/react-query';
import { PageHeader, Button } from '@mrl/ui';
import { mrl } from '../../app/session';
import { Failure, usePages, useRegistryId, recordHref, linkClass, panel } from './registry-ui';
export default function ModelPage() {
  const mdl = useRegistryId();
  const model = useQuery({
    queryKey: ['model', mdl],
    queryFn: () => mrl().GET('/api/v1/models/{mdl}', { path: { mdl } }),
  });
  const versions = usePages(['model versions', mdl], (cursor) =>
    mrl().GET('/api/v1/models/{mdl}/versions', { path: { mdl }, query: { cursor } }),
  );
  return (
    <>
      <PageHeader
        title={model.data?.name ?? 'Model details'}
        description="Choose a version to review its files and training requirements."
      />
      <section className={panel}>
        <h2>Versions</h2>
        <Failure error={model.error ?? versions.error} />
        {versions.isPending ? 'Loading versions…' : null}
        {versions.data?.pages[0]?.items.length === 0 ? 'No versions yet.' : null}
        {versions.data?.pages
          .flatMap((p) => p.items)
          .map((v) => (
            <p key={v.id}>
              <a className={linkClass} href={recordHref('model-versions', v.id)}>
                Version {v.seq}
              </a>{' '}
              · {v.state} · {v.kind} · {v.stage} · {v.license.spdx ?? 'Unknown license'}
            </p>
          ))}
        {versions.hasNextPage && (
          <Button onClick={() => void versions.fetchNextPage()}>More versions</Button>
        )}
      </section>
    </>
  );
}
