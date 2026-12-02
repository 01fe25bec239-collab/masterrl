import { useInfiniteQuery } from '@tanstack/react-query';
import { useParams } from '@tanstack/react-router';
import { useState, type ReactNode } from 'react';
import { Button, PlainError } from '@mrl/ui';
import { describeError, ProblemError } from '@mrl/api-client';
import { useCurrentScope } from '../../app/scopes';

export function formValue(data: FormData, key: string) {
  const v = data.get(key);
  return typeof v === 'string' ? v.trim() : '';
}
export function useRegistryId() {
  return useParams({ strict: false, select: (params) => params.id ?? '' });
}
export function retryableRequest(error: unknown): boolean {
  return error instanceof ProblemError
    ? error.status >= 500 || error.status === 429
    : error instanceof TypeError;
}

export function Failure({ error }: { error: unknown }) {
  if (!error) return null;
  const info = describeError(error);
  return (
    <>
      <PlainError
        {...info}
        detail={info.detail ?? (error instanceof Error ? error.message : undefined)}
      />
      {error instanceof ProblemError &&
        error.problem.errors?.map((e) => (
          <p key={e.path + e.code}>
            {e.message} {e.hint}
          </p>
        ))}
    </>
  );
}
export function Project({ children }: { children: (id: string) => ReactNode }) {
  const { current, query } = useCurrentScope();
  const [id, setId] = useState('');
  if (current.project) return children(current.project.id);
  if (query.isPending) return <p role="status">Finding your project…</p>;
  return (
    <>
      <Failure error={query.error} />
      <form
        onSubmit={(e) => {
          e.preventDefault();
          setId(formValue(new FormData(e.currentTarget), 'project'));
        }}
      >
        <label>
          Project ID <input required name="project" />
        </label>{' '}
        <Button type="submit">Open project</Button>
      </form>
      {id && children(id)}
    </>
  );
}
export function usePages<T extends { items: unknown[]; next_cursor?: string | null }>(
  key: string[],
  load: (cursor?: string) => Promise<T>,
) {
  return useInfiniteQuery({
    queryKey: key,
    staleTime: 0,
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam }) => load(pageParam),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
  });
}
export const linkClass = 'font-medium text-accent underline underline-offset-4';
export function recordHref(section: string, id: string) {
  return '#/' + section + '/' + encodeURIComponent(id);
}
export function Field({
  label,
  name,
  required = true,
  initial,
}: {
  label: string;
  name: string;
  required?: boolean;
  initial?: string;
}) {
  return (
    <label className="grid gap-1 text-sm font-medium">
      {label}
      <input
        key={name}
        className="rounded-md border border-border bg-bg px-3 py-2 text-fg"
        name={name}
        required={required}
        defaultValue={initial}
      />
    </label>
  );
}
export const panel = 'grid gap-4 rounded-lg border border-border bg-surface p-5';
