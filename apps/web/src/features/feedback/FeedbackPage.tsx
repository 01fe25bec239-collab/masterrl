import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { Button, PageHeader } from '@mrl/ui';
import { mrl } from '../../app/session';
import {
  Failure,
  Field,
  Project,
  formValue,
  linkClass,
  panel,
  recordHref,
} from '../models/registry-ui';
import { submitOnce, useRegistrySubmission } from '../models/submission';
import { control } from '../providers/shared';

const kinds = {
  pairwise: 'Compare two answers',
  thumbs: 'Thumbs up or down',
  rating: 'Rate an answer',
  correction: 'Write a correction',
};

function FeedbackQueue({ prj }: { prj: string }) {
  const qc = useQueryClient();
  const [kind, setKind] = useState('pairwise');
  const queryKey = ['feedback', prj];
  const tasks = useQuery({
    queryKey,
    queryFn: () => mrl().GET('/api/v1/projects/{prj}/feedback/tasks', { path: { prj } }),
  });
  const create = useRegistrySubmission(
    (fields: FormData) => {
      const prompt = formValue(fields, 'prompt');
      const body = {
        name: formValue(fields, 'name'),
        kind,
        guidelines: formValue(fields, 'guidelines'),
        config: {
          assignment_ttl_seconds: 1800,
          gold_ratio: Number(formValue(fields, 'goldRatio')),
          min_gold_accuracy: 0.7,
          no_self_review: true,
          scale_min: 1,
          scale_max: 5,
          overlap: Number(formValue(fields, 'overlap')),
          min_agreement: Number(formValue(fields, 'agreement')),
        },
        items: prompt
          ? [
              {
                prompt,
                response_a: formValue(fields, 'a'),
                ...(fields.has('pii') ? { origin: { sensitivity: 'restricted-pii' } } : {}),
                ...(kind === 'pairwise' ? { response_b: formValue(fields, 'b') } : {}),
              },
            ]
          : [],
      };
      return submitOnce(`feedback-create:${prj}`, body, (headers) =>
        mrl().POST('/api/v1/projects/{prj}/feedback/tasks', { path: { prj }, body, headers }),
      );
    },
    () => {
      void qc.invalidateQueries({ queryKey });
      return undefined;
    },
  );
  return (
    <div className="grid gap-4">
      <details className={panel}>
        <summary className="cursor-pointer font-medium">Create feedback task</summary>
        <form
          className="mt-4 grid max-w-xl gap-3"
          onSubmit={(e) => {
            e.preventDefault();
            create.mutate(new FormData(e.currentTarget));
          }}
        >
          <Field label="Task name" name="name" />
          <label className="grid gap-1">
            Label type
            <select
              className={control}
              value={kind}
              onChange={(e) => {
                setKind(e.target.value);
              }}
            >
              {Object.entries(kinds).map(([id, label]) => (
                <option key={id} value={id}>
                  {label}
                </option>
              ))}
            </select>
          </label>
          <label className="grid gap-1">
            Guidelines
            <textarea className={control} name="guidelines" rows={3} />
          </label>
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="grid gap-1">
              People per item
              <input
                className={control}
                name="overlap"
                type="number"
                defaultValue={1}
                min={1}
                max={10}
                required
              />
            </label>
            <label className="grid gap-1">
              Target share of gold items
              <input
                className={control}
                name="goldRatio"
                type="number"
                defaultValue={0}
                min={0}
                max={0.5}
                step="0.01"
                required
              />
            </label>
            <label className="grid gap-1">
              Minimum agreement
              <input
                className={control}
                name="agreement"
                type="number"
                defaultValue={0}
                min={0}
                max={1}
                step="0.01"
                required
              />
            </label>
          </div>
          <details>
            <summary className="cursor-pointer font-medium">Add a first item</summary>
            <div className="mt-3 grid gap-3">
              <label>
                <input type="checkbox" name="pii" /> Contains restricted personal data
              </label>
              <label className="grid gap-1">
                Prompt
                <textarea className={control} name="prompt" />
              </label>
              <label className="grid gap-1">
                First answer
                <textarea className={control} name="a" />
              </label>
              {kind === 'pairwise' && (
                <label className="grid gap-1">
                  Second answer
                  <textarea className={control} name="b" />
                </label>
              )}
            </div>
          </details>
          <div>
            <Button variant="primary" type="submit" disabled={create.isPending}>
              Create task
            </Button>
          </div>
          {create.data && (
            <p role="status">
              <a className={linkClass} href={recordHref('feedback', create.data.id)}>
                Open {create.data.name}
              </a>
            </p>
          )}
          <Failure error={create.error} />
        </form>
      </details>
      <section className={panel}>
        <h2 className="font-semibold">Feedback tasks</h2>
        <Failure error={tasks.error} />
        {tasks.isPending && <p role="status">Loading tasks…</p>}
        {tasks.data?.items.length === 0 && <p>No feedback tasks yet.</p>}
        <ul className="divide-y divide-border">
          {tasks.data?.items.map((task) => (
            <li className="flex flex-wrap items-baseline justify-between gap-2 py-3" key={task.id}>
              <a className={linkClass} href={recordHref('feedback', task.id)}>
                {task.name}
              </a>
              <span>
                {task.state === 'CLOSED' ? 'Closed · ' : ''}
                {task.complete} of {task.items} reviewed
              </span>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}

export default function FeedbackPage() {
  return (
    <>
      <PageHeader title="Feedback" description="Review answers and export labels to a dataset." />
      <Project>{(prj) => <FeedbackQueue key={prj} prj={prj} />}</Project>
    </>
  );
}
