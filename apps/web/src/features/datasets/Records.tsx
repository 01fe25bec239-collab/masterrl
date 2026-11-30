import { useState } from 'react';
import { z } from 'zod';
import { DataTable, Button } from '@mrl/ui';
import { describeError } from '@mrl/api-client';
import { mrl } from '../../app/session';
import { Field, formValue, usePages } from '../models/registry-ui';
const page = z.object({
  items: z.array(z.object({ index: z.number(), record: z.record(z.string(), z.unknown()) })),
  next_cursor: z.string().nullish(),
});
export function RecordViewer({ record }: { record: Record<string, unknown> }) {
  const messages = z
    .array(z.object({ role: z.string(), content: z.string() }))
    .safeParse(record.messages);
  if (messages.success)
    return (
      <dl>
        {messages.data.map((m, i) => (
          <div key={i}>
            <dt className="font-semibold text-accent">{m.role}</dt>
            <dd>{m.content}</dd>
          </div>
        ))}
      </dl>
    );
  return <pre className="whitespace-pre-wrap break-all">{JSON.stringify(record, null, 2)}</pre>;
}
export function Records({ id }: { id: string }) {
  const [filter, setFilter] = useState('');
  const [selected, setSelected] = useState<Record<string, unknown>>();
  // P27's generated operation puts cursor and filter in path parameters.
  const list = usePages(['dataset records', id, filter], (cursor) => {
    const q = new URLSearchParams({ limit: '30' });
    if (cursor) q.set('cursor', cursor);
    if (filter) q.set('filter', filter);
    return mrl().get(
      ('/api/v1/dataset-versions/' +
        encodeURIComponent(id) +
        '/records?' +
        q.toString()) as `/api/${string}`,
      page,
    );
  });
  return (
    <>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          setFilter(formValue(new FormData(e.currentTarget), 'filter'));
          setSelected(undefined);
        }}
      >
        <Field name="filter" label="Filter records" required={false} />
        <Button type="submit">Apply filter</Button>
      </form>
      <DataTable
        label="Records"
        rows={list.data?.pages.flatMap((p) => p.items) ?? []}
        status={list.status}
        error={list.error ? describeError(list.error) : undefined}
        getRowId={(r) => String(r.index)}
        columns={[
          {
            id: 'row',
            header: 'Record',
            cell: (r) => (
              <Button
                onClick={() => {
                  setSelected(r.record);
                }}
              >
                Open {r.index + 1}
              </Button>
            ),
          },
          { id: 'value', header: 'Preview', cell: (r) => JSON.stringify(r.record).slice(0, 140) },
        ]}
        empty={{ title: 'No matching records', description: 'Try another filter.' }}
      />
      {list.hasNextPage && (
        <Button disabled={list.isFetchingNextPage} onClick={() => void list.fetchNextPage()}>
          More records
        </Button>
      )}
      {selected && <RecordViewer record={selected} />}
    </>
  );
}
