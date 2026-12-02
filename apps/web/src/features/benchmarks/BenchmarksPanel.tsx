import { Link } from '@tanstack/react-router';
import { useId, useState } from 'react';
import { describeError, ProblemError } from '@mrl/api-client';
import { AsyncView, Button, PlainError } from '@mrl/ui';
import { Field } from '../evals/parts';
import { useBenchmarks, useCreateBenchmark } from './api';

/** The project's benchmarks, and a form to add one (versions are added on its page). */
export function BenchmarksPanel({ prj }: { prj: string }) {
  const list = useBenchmarks(prj);
  const create = useCreateBenchmark(prj);
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const ids = { name: useId(), description: useId() };
  const fields = create.error instanceof ProblemError ? create.error.fieldErrors() : {};
  const error = create.isError ? describeError(create.error) : null;
  return (
    <div className="flex flex-col gap-4">
      <AsyncView
        noun="benchmarks"
        status={list.status}
        data={list.data?.pages.flatMap((p) => p.items)}
        error={describeError(list.error)}
        onRetry={() => void list.refetch()}
        isEmpty={(items) => items.length === 0}
        empty={{
          icon: 'file',
          title: 'No benchmarks yet',
          description:
            'Bring your own test set: a file, a Hugging Face dataset or an lm-eval task.',
        }}
      >
        {(items) => (
          <ul aria-label="Benchmarks" className="flex flex-col divide-y divide-border">
            {items.map((b) => {
              const latest = b.versions[0];
              return (
                <li key={b.id} className="flex flex-col py-3">
                  <Link to={`/benchmarks/${b.id}`} className="font-medium text-accent underline">
                    {b.name}
                  </Link>
                  <span className="text-sm text-fg-muted">
                    {b.versions.length} versions
                    {latest ? ` · latest ${latest.state.toLowerCase()}` : ''} · used for{' '}
                    {b.reuse_count} promotion decisions
                    {latest && latest.contamination.length > 0 ? ' · overlaps training data' : ''}
                  </span>
                </li>
              );
            })}
          </ul>
        )}
      </AsyncView>
      <form
        aria-label="New benchmark"
        className="flex max-w-xl flex-col gap-3 rounded-md border border-border p-4"
        onSubmit={(e) => {
          e.preventDefault();
          create.mutate({ name: name.trim(), description: description.trim() });
        }}
      >
        <h2 className="font-semibold">New benchmark</h2>
        <Field
          id={ids.name}
          label="Name"
          value={name}
          onChange={setName}
          placeholder="support-tickets"
          error={fields['/name']}
        />
        <Field
          id={ids.description}
          label="Description (optional)"
          value={description}
          onChange={setDescription}
        />
        <div>
          <Button type="submit" variant="primary" disabled={name.trim() === '' || create.isPending}>
            {create.isPending ? 'Saving…' : 'Add benchmark'}
          </Button>
        </div>
        {create.isSuccess && (
          <p role="status">
            Added.{' '}
            <Link to={`/benchmarks/${create.data.id}`} className="text-accent underline">
              Add its first version
            </Link>
          </p>
        )}
        {error && (
          <PlainError
            headingLevel={3}
            code={error.code}
            detail={Object.values(fields)[0] ?? error.detail}
            traceId={error.traceId}
          />
        )}
      </form>
    </div>
  );
}
