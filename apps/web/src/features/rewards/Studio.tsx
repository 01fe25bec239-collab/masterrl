import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Button, PageHeader } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import {
  Project,
  Failure,
  linkClass,
  recordHref,
  usePages,
  useRegistryId,
  panel,
  Field,
  formValue,
} from '../models/registry-ui';
import { useRegistrySubmission } from '../models/submission';
import { submitReward } from './submission';
import { control } from '../providers/shared';
import { Editor } from './Editor';
import { editPolicy } from './model';

export function useRewards(prj: string) {
  return usePages(['rewards', prj, 'list'], (cursor) =>
    mrl().GET('/api/v1/projects/{prj}/rewards', { path: { prj }, query: { cursor } }),
  );
}

function List({ project }: { project: string }) {
  const list = useRewards(project);
  const add = useRegistrySubmission(
    (body: Schemas['RewardCreateRequest']) =>
      submitReward('reward:' + project, body, (headers, client) =>
        client.POST('/api/v1/projects/{prj}/rewards', { path: { prj: project }, headers, body }),
      ),
    (result) => recordHref('rewards', result.id),
  );
  const policies = list.data?.pages.flatMap((p) => p.items).filter((p) => p.project_id === project);
  return (
    <>
      <PageHeader
        title="Reward Studio"
        description="Teach a model what makes an answer good. Build a scoring policy, check it on examples and publish a version for training."
      />
      <form
        className={panel}
        onSubmit={(e) => {
          e.preventDefault();
          const fields = new FormData(e.currentTarget);
          add.mutate({
            name: formValue(fields, 'name'),
            description: formValue(fields, 'description'),
          });
        }}
      >
        <h2 className="text-xl font-semibold">New policy</h2>
        <Field name="name" label="Policy name" />
        <small>
          Use a short name such as math-answers, with lowercase letters, numbers, dots, underscores
          or hyphens.
        </small>
        <Field name="description" label="What should earn points? (optional)" required={false} />
        <div>
          <Button type="submit" variant="primary" disabled={add.isPending}>
            Create policy
          </Button>
        </div>
        <Failure error={add.error} />
      </form>
      <section className={panel}>
        <h2 className="text-xl font-semibold">Project policies</h2>
        {list.isPending && <p role="status">Loading policies…</p>}
        <Failure error={list.error} />
        {policies?.length === 0 && <p>Create your first policy to start testing answers.</p>}
        {policies?.map((p) => (
          <article key={p.id} className="grid gap-1 border-t border-border pt-3">
            <h3>
              <a className={linkClass} href={recordHref('rewards', p.id)}>
                {p.name}
              </a>
            </h3>
            <p>{p.description}</p>
            <p>
              {p.versions.length} versions ·{' '}
              {p.versions.filter((v) => v.state === 'PUBLISHED').length} published
            </p>
          </article>
        ))}
        {list.hasNextPage && (
          <Button onClick={() => void list.fetchNextPage()}>More policies</Button>
        )}
      </section>
    </>
  );
}

export default function Studio() {
  return <Project>{(project) => <List key={project} project={project} />}</Project>;
}

function Policy({ project, rwd }: { project: string; rwd: string }) {
  const definition = useQuery({
    queryKey: ['rewards', project, rwd],
    staleTime: 0,
    queryFn: async ({ signal }) => {
      const result = await mrl().GET('/api/v1/rewards/{rwd}', { path: { rwd }, signal });
      if (result.project_id !== project || result.id !== rwd)
        throw new Error('Open this policy in its own project.');
      return result;
    },
  });
  const catalog = useQuery({
    queryKey: ['reward components'],
    queryFn: () => mrl().GET('/api/v1/reward-components'),
  });
  return (
    <>
      <PageHeader
        title={definition.data?.name ?? 'Reward policy'}
        description={definition.data?.description}
        actions={
          <a className={linkClass} href="#/rewards">
            All policies
          </a>
        }
      />
      <Failure error={definition.error ?? catalog.error} />
      {(definition.isLoading || catalog.isLoading) && <p role="status">Loading the editor…</p>}
      {definition.data && catalog.data && (
        <Versions record={definition.data} catalog={catalog.data.items} />
      )}
    </>
  );
}

// A refetch after a concurrent save must not silently move the editor to someone else's version.
function Versions({
  record,
  catalog,
}: {
  record: Schemas['RewardDefinition'];
  catalog: Schemas['RewardComponentInfo'][];
}) {
  const { project_id: project, id: rwd } = record;
  const [rwdv, select] = useState(record.versions[0]?.id ?? '');
  const version = useQuery({
    queryKey: ['reward version', rwdv, project, rwd],
    enabled: !!rwdv,
    staleTime: 0,
    queryFn: async ({ signal }) => {
      const data = await mrl().GET('/api/v1/reward-versions/{rwdv}', { path: { rwdv }, signal });
      if (data.project_id !== project || data.reward_id !== rwd || data.id !== rwdv)
        throw new Error('Choose a version of this policy.');
      return data;
    },
  });
  const current = version.data;
  return (
    <>
      <Failure error={version.error} />
      {version.isLoading && <p role="status">Loading the version…</p>}
      {version.isError && (
        <Button onClick={() => void version.refetch()}>Retry loading the version</Button>
      )}
      {current && (
        <div className="flex flex-wrap items-end gap-4">
          <label>
            Policy version
            <select
              className={control}
              value={rwdv}
              onChange={(e) => {
                select(e.target.value);
              }}
            >
              {record.versions.map((v) => (
                <option key={v.id} value={v.id}>
                  Version {v.version_no} · {v.id === current.id ? current.state : v.state}
                </option>
              ))}
            </select>
          </label>
          <span className="break-all">{current.id}</span>
        </div>
      )}
      {(!rwdv || current) && (
        <Editor
          key={rwdv}
          definition={record}
          catalog={catalog}
          saved={editPolicy(record.name, current)}
          version={current}
          select={select}
        />
      )}
    </>
  );
}

export function PolicyPage() {
  const id = useRegistryId();
  return (
    <Project>{(project) => <Policy key={project + ':' + id} project={project} rwd={id} />}</Project>
  );
}
