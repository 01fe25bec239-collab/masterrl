import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Button, PageHeader } from '@mrl/ui';
import { usePrefs } from '../../../app/prefs';
import { mrl } from '../../../app/session';
import {
  Failure,
  Field,
  Project,
  formValue,
  linkClass,
  panel,
  recordHref,
} from '../../models/registry-ui';
import { useRegistrySubmission } from '../../models/submission';
import { control } from '../../providers/shared';
import { submitReward } from '../submission';
import { ModelScores } from '../rm/ModelScores';
import { JudgeScores } from '../judge/JudgeScores';

export function readPairs(fields: FormData) {
  function column(key: string) {
    const lines = formValue(fields, key).split(/\r?\n/);
    if (lines.some((line) => !line.trim() || !Number.isFinite(Number(line))))
      throw new Error('Enter one number on each line.');
    return lines.map(Number);
  }
  const human = column('human'),
    rm = column('rm'),
    judge = column('judge'),
    verifier = column('verifier');
  if (
    human.length < 2 ||
    human.length > 2000 ||
    [rm, judge, verifier].some((values) => values.length !== human.length)
  )
    throw new Error('Enter the same 2 to 2000 pairs in every column.');
  function score(values: number[], index: number) {
    const value = values[index];
    if (value === undefined) throw new Error('Every pair needs four scores.');
    return value;
  }
  return human.map((vote, i) => ({
    id: String(i + 1),
    human: vote,
    rm: score(rm, i),
    judge: score(judge, i),
    verifier: score(verifier, i),
  }));
}

function Scatter({ points, label }: { points: number[][]; label: string }) {
  const limit = (index: number) => Math.max(...points.map((p) => Math.abs(p[index] ?? 0))) || 1;
  const x = limit(0),
    y = limit(1);
  return (
    <svg
      viewBox="0 0 110 110"
      width="110"
      height="110"
      role="img"
      aria-label={
        label +
        ' score differences, first ' +
        String(points.length) +
        ' pairs. Horizontal and vertical axes meet at zero.'
      }
    >
      <path d="M5 55h100M55 5v100" stroke="currentColor" opacity=".5" />
      {points.map(([a, b], i) => (
        <circle
          key={i}
          cx={55 + (50 * (a ?? 0)) / x}
          cy={55 - (50 * (b ?? 0)) / y}
          r="2"
          fill="currentColor"
        />
      ))}
    </svg>
  );
}

function percent(value: number) {
  return (100 * value).toFixed(1) + '%';
}

export function Compare({ prj }: { prj: string }) {
  const advanced = usePrefs().mode === 'advanced';
  const result = useRegistrySubmission(async (fields: FormData) => {
    const body = readPairs(fields);
    return submitReward('agreement:' + prj, body, (headers, client) =>
      client.POST('/api/v1/projects/{prj}/reward-agreement', { path: { prj }, headers, body }),
    );
  });
  return (
    <section className={panel}>
      <h2>Compare preferences</h2>
      <p>
        Enter one answer pair per line in the same order in every column. Positive scores prefer A,
        negative scores prefer B and zero means a tie.
      </p>
      <form
        className="grid gap-3"
        onSubmit={(event) => {
          event.preventDefault();
          result.mutate(new FormData(event.currentTarget));
        }}
      >
        <div className="grid gap-3 md:grid-cols-2">
          <label>
            Human votes
            <textarea className={control} required name="human" rows={4} />
            <small>Use 1, −1 or 0 for each decision.</small>
          </label>
          <ModelScores />
          <JudgeScores />
          <label>
            Verifier scores
            <textarea className={control} required name="verifier" rows={4} />
            <small>Subtract B’s score from A’s using an independent rule.</small>
          </label>
        </div>
        <Button type="submit" disabled={result.isPending}>
          Compare scores
        </Button>
      </form>
      <Failure error={result.error} />
      {result.data && (
        <div className="overflow-x-auto">
          <p role="status">
            Compared {result.data[0]?.n} pairs. A tie agrees only with another tie.
          </p>
          <table className="w-full text-left">
            <caption>Share of matching preferences</caption>
            <thead>
              <tr>
                <th scope="col">Evaluators</th>
                <th scope="col">Agreement</th>
                <th scope="col">95% interval</th>
                {advanced && (
                  <>
                    <th scope="col">Spearman rank correlation</th>
                    <th scope="col">Scores (horizontal, vertical)</th>
                  </>
                )}
              </tr>
            </thead>
            <tbody>
              {result.data.map((row) => {
                const name = (v: string) => (v === 'rm' ? 'reward model' : v);
                const label = name(row.left) + ' and ' + name(row.right);
                return (
                  <tr key={label}>
                    <th scope="row">{label}</th>
                    <td>{percent(row.agreement)}</td>
                    <td>
                      {percent(row.lo)} – {percent(row.hi)}
                    </td>
                    {advanced && (
                      <>
                        <td>
                          {row.spearman?.toFixed(3) ??
                            (row.n < 3 ? 'At least 3 pairs needed' : 'No variation')}
                        </td>
                        <td>
                          <Scatter points={row.scatter} label={label} />
                        </td>
                      </>
                    )}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export function Rounds({ prj }: { prj: string }) {
  const cache = useQueryClient();
  const queryKey = ['feedback-rounds', prj];
  const rounds = useQuery({
    queryKey,
    queryFn: () => mrl().GET('/api/v1/projects/{prj}/feedback/rounds', { path: { prj } }),
  });
  const sample = useRegistrySubmission(
    (fields: FormData) => {
      const body = {
        run_id: formValue(fields, 'run'),
        checkpoint_id: formValue(fields, 'checkpoint'),
        guidelines: formValue(fields, 'guidelines'),
      };
      return submitReward('sample-round:' + prj, body, (headers, client) =>
        client.POST('/api/v1/projects/{prj}/feedback/rounds', { path: { prj }, headers, body }),
      );
    },
    () => {
      void cache.invalidateQueries({ queryKey });
      void cache.invalidateQueries({ queryKey: ['feedback', prj] });
      return undefined;
    },
  );
  return (
    <section className={panel}>
      <h2>Feedback rounds</h2>
      <p>
        Pause a run with paired answers. Sample up to 100 pairs, then open the task to collect
        labels. Export the labels and use that dataset to train a reward model or run DPO.
      </p>
      <form
        className="grid gap-3"
        onSubmit={(event) => {
          event.preventDefault();
          sample.mutate(new FormData(event.currentTarget));
        }}
      >
        <Field label="Paused run ID" name="run" />
        <Field label="Checkpoint ID" name="checkpoint" />
        <Field label="Instructions for reviewers" name="guidelines" />
        <Button type="submit" disabled={sample.isPending}>
          Sample pairs
        </Button>
      </form>
      <Failure error={rounds.error ?? sample.error} />
      {sample.data && <p role="status">Sampled {sample.data.pairs} pairs.</p>}
      <ul>
        {rounds.data?.map((row) => (
          <li
            className="break-all"
            key={[row.task_id, row.dataset_version_id, row.training_run_id].join(':')}
          >
            <a className={linkClass} href={recordHref('feedback', row.task_id)}>
              Review {row.pairs} pairs from {row.checkpoint_id}
            </a>
            {row.dataset_version_id && <p>Dataset {row.dataset_version_id}</p>}
            {row.training_run_id && <p>Training run {row.training_run_id}</p>}
          </li>
        ))}
      </ul>
    </section>
  );
}

export default function ComparePage() {
  return (
    <>
      <PageHeader
        title="Reward agreement"
        description="Check whether scores reflect human choices."
      />
      <Project>
        {(prj) => (
          <div key={prj} className="grid gap-5">
            <Compare prj={prj} />
            <Rounds prj={prj} />
          </div>
        )}
      </Project>
    </>
  );
}
