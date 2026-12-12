import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { Button, PageHeader } from '@mrl/ui';
import { ProblemError } from '@mrl/api-client';
import { mrl, type Schemas } from '../../app/session';
import {
  Failure,
  Field,
  formValue,
  linkClass,
  panel,
  recordHref,
  usePages,
  useRegistryId,
} from '../models/registry-ui';
import { submitOnce, useRegistrySubmission } from '../models/submission';
import { MachineSelect, Notice, control, useNotice, useProviders } from '../providers/shared';
import Annotate, { Answers, LabelButtons } from './Annotate';

type Task = Schemas['FeedbackTask'];

function count(value: unknown) {
  return typeof value === 'number' ? value : 0;
}

function LabelWithAI({ task }: { task: Task }) {
  const [provider, setProvider] = useState('');
  const [node, setNode] = useState('');
  const providers = useProviders(task.project_id);
  const notice = useNotice(provider, 'ai_labels');
  const isCommand = providers.data?.items.find((p) => p.id === provider)?.kind === 'custom_command';
  const qc = useQueryClient();
  const path = { ft: task.id };
  const queryKey = ['feedback-labelings', task.id];
  const list = useQuery({
    queryKey,
    queryFn: () => mrl().GET('/api/v1/feedback/tasks/{ft}/labelings', { path }),
    refetchInterval: (q) =>
      q.state.data?.items.some((run) => run.state === 'RUNNING') ? 1500 : false,
  });
  const label = useRegistrySubmission(
    (body: Schemas['FeedbackLabelInput']) =>
      submitOnce(`feedback-label:${task.id}`, body, (headers) =>
        mrl().POST('/api/v1/feedback/tasks/{ft}:label', { path, body, headers }),
      ),
    () => {
      void qc.invalidateQueries({ queryKey });
      return undefined;
    },
  );
  return (
    <section className={panel}>
      <h2 className="font-semibold">Label with AI</h2>
      {task.state === 'OPEN' && (
        <>
          <label className="grid gap-1">
            Provider
            <select
              className={control}
              value={provider}
              onChange={(e) => {
                setProvider(e.target.value);
              }}
            >
              <option value="">Choose a provider</option>
              {providers.data?.items.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.display_name ?? p.name}
                </option>
              ))}
            </select>
          </label>
          {providers.data?.items.length === 0 && (
            <a className={linkClass} href="#/settings#providers">
              Add a provider in Settings
            </a>
          )}
          {provider && <Notice p={provider} purpose="ai_labels" onAlternative={setProvider} />}
          {provider && !isCommand && <MachineSelect value={node} onChange={setNode} />}
          <div>
            <Button
              variant="primary"
              disabled={
                label.isPending || !notice.isSuccess || notice.data.blocked || (!node && !isCommand)
              }
              onClick={() => {
                label.mutate({ provider_id: provider, node_id: isCommand ? undefined : node });
              }}
            >
              Start AI labelling
            </Button>
          </div>
        </>
      )}
      {list.data?.items.map((run) => (
        <div key={run.id} className="border-t border-border pt-3">
          <p>
            {providers.data?.items.find((p) => p.id === run.provider_id)?.name ?? 'Provider'} ·{' '}
            {run.state === 'RUNNING'
              ? 'Labelling pairs…'
              : run.state === 'DONE'
                ? 'Finished'
                : 'Failed'}
          </p>
          {run.state === 'DONE' && (
            <p>
              {count(run.counts.labelled)} labelled · {count(run.counts.inconsistent)} inconsistent
              · {count(run.counts.invalid_output) + count(run.counts.call_failed)} unreadable or
              failed
            </p>
          )}
          {typeof run.reason?.message === 'string' && <p>{run.reason.message}</p>}
        </div>
      ))}
      <Failure error={providers.error ?? list.error ?? label.error} />
    </section>
  );
}

function Export({ task }: { task: Task }) {
  const prj = task.project_id;
  const path = { ft: task.id };
  const [dataset, setDataset] = useState('');
  const [source, setSource] = useState('human');
  const datasets = usePages(['feedback-datasets', prj], (cursor) =>
    mrl().GET('/api/v1/projects/{prj}/datasets', { path: { prj }, query: { cursor } }),
  );
  const create = useMutation({
    mutationFn: async (name: string) =>
      await submitOnce(`feedback-dataset:${prj}`, { name }, (headers) =>
        mrl().POST('/api/v1/projects/{prj}/datasets', { path: { prj }, body: { name }, headers }),
      ),
    onSuccess: async (result) => {
      setDataset(result.value.id);
      await datasets.refetch();
      await result.acknowledge?.();
    },
  });
  const created = create.data?.value;
  const exports = useQuery({
    queryKey: ['feedback-exports', task.id],
    queryFn: () => mrl().GET('/api/v1/feedback/tasks/{ft}/exports', { path }),
  });
  const save = useRegistrySubmission(
    (body: Schemas['FeedbackExportInput']) =>
      submitOnce(`feedback-export:${task.id}`, body, (headers) =>
        mrl().POST('/api/v1/feedback/tasks/{ft}:export', { path, body, headers }),
      ),
    () => {
      void exports.refetch();
      return undefined;
    },
  );
  return (
    <section className={panel}>
      <h2 className="font-semibold">Export labels</h2>
      <details>
        <summary className="cursor-pointer font-medium">Create a destination dataset</summary>
        <form
          className="mt-3 grid gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            create.mutate(formValue(new FormData(e.currentTarget), 'name'));
          }}
        >
          <Field label="Dataset name" name="name" />
          <div>
            <Button type="submit" disabled={create.isPending}>
              Create dataset
            </Button>
          </div>
          <Failure error={create.error} />
        </form>
      </details>
      <form
        className="grid gap-3"
        onSubmit={(e) => {
          e.preventDefault();
          const fields = new FormData(e.currentTarget);
          save.mutate({
            dataset_id: dataset,
            source,
            exclude_failing_gold: fields.has('gold'),
            override_gate: fields.has('override'),
          });
        }}
      >
        <label className="grid gap-1">
          Dataset
          <select
            className={control}
            required
            value={dataset}
            onChange={(e) => {
              setDataset(e.target.value);
            }}
          >
            <option value="">Choose a dataset</option>
            {datasets.data?.pages
              .flatMap((p) => p.items)
              .map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name}
                </option>
              ))}
            {created &&
              !datasets.data?.pages.some((p) => p.items.some((d) => d.id === created.id)) && (
                <option value={created.id}>{created.name}</option>
              )}
          </select>
        </label>
        {datasets.hasNextPage && (
          <div>
            <Button onClick={() => void datasets.fetchNextPage()}>Load more datasets</Button>
          </div>
        )}
        <label className="grid gap-1">
          Label source
          <select
            className={control}
            value={source}
            onChange={(e) => {
              setSource(e.target.value);
            }}
          >
            <option value="human">People</option>
            {task.kind === 'pairwise' && (
              <>
                <option value="ai">AI</option>
                <option value="both">People first, AI when no human label exists</option>
              </>
            )}
          </select>
        </label>
        <label>
          <input name="gold" type="checkbox" defaultChecked /> Exclude labels from people below the
          gold accuracy minimum
        </label>
        <details>
          <summary className="cursor-pointer font-medium">Export override</summary>
          <label>
            <input name="override" type="checkbox" /> Allow export below minimum agreement or
            overlap (project maintainers)
          </label>
        </details>
        <div>
          <Button variant="primary" type="submit" disabled={!dataset || save.isPending}>
            Export dataset version
          </Button>
        </div>
      </form>
      {save.data && (
        <p role="status">
          {save.data.rows} rows submitted for validation.{' '}
          <a
            className={linkClass}
            href={recordHref('dataset-versions', save.data.dataset_version_id)}
          >
            Open dataset version
          </a>
        </p>
      )}
      {exports.data && exports.data.items.length > 0 && (
        <ul className="grid gap-2">
          {exports.data.items.map(
            (item) =>
              typeof item.dataset_version_id === 'string' && (
                <li key={item.dataset_version_id}>
                  <a
                    className={linkClass}
                    href={recordHref('dataset-versions', item.dataset_version_id)}
                  >
                    {item.dataset_version_id}
                  </a>
                </li>
              ),
          )}
        </ul>
      )}
      <Failure error={datasets.error ?? save.error ?? exports.error} />
    </section>
  );
}

function Dispute({ id, task }: { id: string; task: Task }) {
  const qc = useQueryClient();
  const path = { fi: id };
  const item = useQuery({
    queryKey: ['feedback-item', id],
    queryFn: () => mrl().GET('/api/v1/feedback/items/{fi}', { path }),
  });
  const resolve = useMutation({
    mutationFn: (body: Schemas['FeedbackResolveInput']) =>
      submitOnce(`feedback-resolve:${id}`, body, (headers) =>
        mrl().POST('/api/v1/feedback/items/{fi}:resolve', { path, body, headers }),
      ),
    onSuccess: async (result) => {
      await result.acknowledge?.();
      await qc.invalidateQueries({ queryKey: ['feedback-agreement', task.id] });
    },
  });
  return (
    <div className="grid gap-3 rounded-md border border-border p-3">
      {item.data && (
        <>
          <Answers item={item.data} />
          <LabelButtons
            item={item.data}
            shortcuts={false}
            disabled={resolve.isPending}
            save={(value) => {
              resolve.mutate({ value });
            }}
          />
        </>
      )}
      <div>
        <Button
          disabled={resolve.isPending}
          onClick={() => {
            resolve.mutate({ discard: true });
          }}
        >
          Discard item
        </Button>
      </div>
      <Failure error={item.error ?? resolve.error} />
    </div>
  );
}

function Manage({ task }: { task: Task }) {
  const path = { ft: task.id };
  const qc = useQueryClient();
  const refresh = () => qc.invalidateQueries({ queryKey: ['feedback-task', task.id] });
  const member = useMutation({
    mutationFn: (fields: FormData) =>
      mrl().PUT('/api/v1/feedback/tasks/{ft}/members/{user}', {
        path: { ...path, user: formValue(fields, 'user') },
        body: {
          member: fields.get('access') !== 'remove',
          pii_allowed: fields.get('access') === 'pii',
        },
      }),
  });
  const add = useMutation({
    mutationFn: (fields: FormData) => {
      const gold = formValue(fields, 'gold');
      const body = {
        items: [
          {
            prompt: formValue(fields, 'prompt'),
            response_a: formValue(fields, 'a'),
            ...(task.kind === 'pairwise' ? { response_b: formValue(fields, 'b') } : {}),
            ...(fields.has('pii') ? { origin: { sensitivity: 'restricted-pii' } } : {}),
            ...(gold
              ? {
                  gold:
                    task.kind === 'rating'
                      ? { rating: Number(gold) }
                      : task.kind === 'pairwise'
                        ? { choice: gold }
                        : { thumb: gold },
                }
              : {}),
          },
        ],
      };
      return submitOnce(`feedback-items:${task.id}`, body, (headers) =>
        mrl().POST('/api/v1/feedback/tasks/{ft}/items', { path, body, headers }),
      );
    },
    onSuccess: async (result) => {
      await result.acknowledge?.();
      await refresh();
    },
  });
  const guidelines = useMutation({
    mutationFn: (body: string) =>
      submitOnce(`feedback-guidelines:${task.id}`, body, (headers) =>
        mrl().POST('/api/v1/feedback/tasks/{ft}/guidelines', { path, body: { body }, headers }),
      ),
    onSuccess: async (result) => {
      await result.acknowledge?.();
      await refresh();
    },
  });
  const close = useMutation({
    mutationFn: () => mrl().POST('/api/v1/feedback/tasks/{ft}:close', { path }),
    onSuccess: refresh,
  });
  return (
    <details className={panel}>
      <summary className="cursor-pointer font-medium">Manage task</summary>
      <div className="mt-3 grid gap-5">
        <form
          className="grid gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            member.mutate(new FormData(e.currentTarget));
          }}
        >
          <Field label="Queue member user ID" name="user" />
          <label className="grid gap-1">
            Queue access (maintainers only)
            <select name="access" className={control}>
              <option value="member">Assign ordinary items</option>
              <option value="pii">Include restricted personal data</option>
              <option value="remove">Remove access</option>
            </select>
          </label>
          <div>
            <Button type="submit" disabled={member.isPending}>
              Update queue access
            </Button>
          </div>
          {member.isSuccess && <p role="status">Queue access updated.</p>}
          <Failure error={member.error} />
        </form>
        <form
          className="grid gap-3"
          onSubmit={(e) => {
            e.preventDefault();
            add.mutate(new FormData(e.currentTarget));
          }}
        >
          <label className="grid gap-1">
            Prompt
            <textarea className={control} name="prompt" required />
          </label>
          <label className="grid gap-1">
            First answer
            <textarea className={control} name="a" required />
          </label>
          {task.kind === 'pairwise' && (
            <label className="grid gap-1">
              Second answer
              <textarea className={control} name="b" required />
            </label>
          )}
          <label>
            <input type="checkbox" name="pii" /> Contains restricted personal data
          </label>
          {task.kind !== 'correction' && (
            <label className="grid gap-1">
              Gold answer
              <select className={control} name="gold">
                <option value="">Ordinary item</option>
                {task.kind === 'pairwise' ? (
                  <>
                    <option value="a">First answer</option>
                    <option value="b">Second answer</option>
                    <option value="tie">Tie</option>
                  </>
                ) : task.kind === 'thumbs' ? (
                  <>
                    <option value="up">Thumbs up</option>
                    <option value="down">Thumbs down</option>
                  </>
                ) : (
                  Array.from(
                    { length: task.config.scale_max - task.config.scale_min + 1 },
                    (_, i) => task.config.scale_min + i,
                  ).map((n) => (
                    <option key={n} value={n}>
                      {n}
                    </option>
                  ))
                )}
              </select>
            </label>
          )}
          <div>
            <Button type="submit" disabled={add.isPending}>
              Add item
            </Button>
          </div>
          {add.isSuccess && <p role="status">Item added.</p>}
          <Failure error={add.error} />
        </form>
        <form
          className="grid gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            guidelines.mutate(formValue(new FormData(e.currentTarget), 'guidelines'));
          }}
        >
          <label className="grid gap-1">
            Guidelines
            <textarea
              className={control}
              name="guidelines"
              rows={3}
              defaultValue={task.guidelines}
            />
          </label>
          <div>
            <Button type="submit" disabled={guidelines.isPending}>
              Save new guideline version
            </Button>
          </div>
          {guidelines.isSuccess && <p role="status">Guidelines saved.</p>}
          <Failure error={guidelines.error} />
        </form>
        <div>
          <Button
            disabled={close.isPending}
            onClick={() => {
              close.mutate();
            }}
          >
            Close task
          </Button>
        </div>
        <Failure error={close.error} />
      </div>
    </details>
  );
}

function Reviewer({ task }: { task: Task }) {
  const report = useQuery({
    queryKey: ['feedback-agreement', task.id],
    retry: false,
    queryFn: () => mrl().GET('/api/v1/feedback/tasks/{ft}/agreement', { path: { ft: task.id } }),
  });
  if (report.error instanceof ProblemError && report.error.status === 403) return null;
  if (!report.data) return <Failure error={report.error} />;
  const { alpha, kappa, annotators, disputed } = report.data;
  return (
    <>
      <section className={panel}>
        <h2 className="font-semibold">Label quality</h2>
        <p>
          Agreement (α) {alpha?.toFixed(2) ?? '—'} · Cohen’s κ {kappa?.toFixed(2) ?? '—'} ·{' '}
          {disputed.length} disputed
        </p>
        {annotators.length > 0 && (
          <ul className="grid gap-2">
            {annotators.map((a) => (
              <li key={a.annotator}>
                {a.annotator} · {a.labels} labels ·{' '}
                {a.gold_accuracy != null
                  ? `${(a.gold_accuracy * 100).toFixed(0)}% gold accuracy`
                  : 'No gold accuracy yet'}{' '}
                {a.fails_gold && ' · Below minimum'} {a.too_fast && ' · Unusually fast'}
              </li>
            ))}
          </ul>
        )}
        {disputed.map((id) => (
          <Dispute key={id} id={id} task={task} />
        ))}
      </section>
      {task.state === 'OPEN' && <Manage task={task} />}
      {task.kind === 'pairwise' && <LabelWithAI task={task} />}
      <Export task={task} />
    </>
  );
}

export default function FeedbackTaskPage() {
  const id = useRegistryId();
  const query = useQuery({
    queryKey: ['feedback-task', id],
    queryFn: () => mrl().GET('/api/v1/feedback/tasks/{ft}', { path: { ft: id } }),
  });
  const task = query.data;
  return (
    <div className="grid gap-4">
      <a className={linkClass} href="#/feedback">
        All feedback tasks
      </a>
      <PageHeader
        title={task?.name ?? 'Feedback task'}
        description={task ? `${task.complete} of ${task.items} reviewed` : undefined}
      />
      {query.isPending && <p role="status">Loading task…</p>}
      <Failure error={query.error} />
      {task &&
        (task.state === 'OPEN' ? <Annotate key={task.id} task={task} /> : <p>Task closed.</p>)}
      {task && <Reviewer key={`review-${task.id}`} task={task} />}
    </div>
  );
}
