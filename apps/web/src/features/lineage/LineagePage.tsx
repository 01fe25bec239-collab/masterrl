import { PageHeader, Button } from '@mrl/ui';
import { Graph } from './Graph';
import { Field, formValue, recordHref, useRegistryId } from '../models/registry-ui';
export default function LineagePage() {
  const id = useRegistryId();
  return (
    <>
      <PageHeader
        title="Lineage"
        description="Trace where an item came from and what was made from it."
      />
      <form
        className="mb-4 flex items-end gap-3"
        onSubmit={(e) => {
          e.preventDefault();
          window.location.assign(
            recordHref('lineage', formValue(new FormData(e.currentTarget), 'id')),
          );
        }}
      >
        <Field key={id} name="id" label="Version, artifact or run ID" initial={id} />
        <Button type="submit">Find connections</Button>
      </form>
      {id && <Graph key={id} id={id} />}
    </>
  );
}
