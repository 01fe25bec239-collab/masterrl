import { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Button } from '@mrl/ui';
import { mrl } from '../../app/session';
import { control } from '../providers/shared';
import { panel, Failure, linkClass, recordHref, formValue } from '../models/registry-ui';
import { submitOnce } from '../models/submission';
import { useServingSubmit } from '../playground/submission';
import { label, type Version } from './WeightLab';

const prompts = [
  'Explain why the sky is blue.',
  'Write a friendly welcome.',
  'What is 17 times 6?',
  'Summarize how a battery works.',
  'Write a two-line poem about rain.',
];

function Preview({ prj, versions }: { prj: string; versions: Version[] }) {
  const submit = useServingSubmit();
  const [questions, setQuestions] = useState(prompts.join('\n'));
  const data = useQuery({
    queryKey: ['playground', prj],
    queryFn: () => mrl().GET('/api/v1/projects/{prj}/playground', { path: { prj } }),
    refetchInterval: 3000,
  });
  const sessions = versions.map((v) =>
    data.data?.sessions.find((s) => s.subject === v.id && ['READY', 'STARTING'].includes(s.state)),
  );
  const start = useMutation({
    mutationFn: async (fields: FormData) => {
      for (const [i, v] of versions.entries()) {
        if (sessions[i]) continue;
        const body = {
          node_id: formValue(fields, 'machine'),
          engine: formValue(fields, 'engine'),
          subject: v.id,
          idle_minutes: 10,
        };
        const r = await submit('serve:' + prj, body, (headers) =>
          mrl().POST('/api/v1/projects/{prj}/playground/sessions', {
            path: { prj },
            headers,
            body: { ...body, id: headers['Idempotency-Key'] ?? crypto.randomUUID() },
          }),
        );
        await r.acknowledge?.();
      }
    },
    onSettled: () => void data.refetch(),
  });
  const lines = questions
    .split('\n')
    .map((q) => q.trim())
    .filter(Boolean);
  const compare = useMutation({
    mutationFn: async () => {
      const answers = [];
      for (const prompt of lines) {
        const pair = await Promise.all(
          sessions.map(async (s) => {
            if (!s) throw new Error('Start both versions first.');
            const body = {
              session_id: s.id,
              messages: [{ role: 'user', content: prompt }],
              temperature: 0,
              max_tokens: 96,
            };
            const r = await submit('playground-chat:' + prj, body, (headers) =>
              mrl().POST('/api/v1/projects/{prj}/playground/chat', {
                path: { prj },
                headers,
                body,
              }),
            );
            await r.acknowledge?.();
            return r.value.text;
          }),
        );
        answers.push({ prompt, pair });
      }
      return answers;
    },
  });
  return (
    <section className={panel}>
      <h2 className="font-semibold">Playground preview</h2>
      <p>
        Compare the original and candidate on five prompts. New sessions stop after ten idle
        minutes.{' '}
        <a className={linkClass} href="#/playground">
          Manage sessions
        </a>
      </p>
      <Failure error={data.error ?? start.error ?? compare.error} />
      {sessions.some((s) => !s) ? (
        <form
          className="flex flex-wrap items-end gap-3"
          onSubmit={(e) => {
            e.preventDefault();
            start.mutate(new FormData(e.currentTarget));
          }}
        >
          <label>
            Preview machine
            <select className={control} required name="machine">
              {data.data?.machines.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </label>
          <label>
            Engine
            <select className={control} required name="engine">
              {data.data?.engines
                .filter((e) => !e.unavailable)
                .map((e) => (
                  <option key={e.id} value={e.id}>
                    {e.label}
                  </option>
                ))}
            </select>
          </label>
          <Button type="submit" disabled={start.isPending}>
            Start preview
          </Button>
        </form>
      ) : (
        <>
          <label>
            Five prompts, one per line
            <textarea
              className={control}
              rows={5}
              value={questions}
              onChange={(e) => {
                setQuestions(e.target.value);
              }}
            />
          </label>
          <Button
            disabled={
              compare.isPending || lines.length !== 5 || sessions.some((s) => s?.state !== 'READY')
            }
            onClick={() => {
              compare.mutate();
            }}
          >
            Compare answers
          </Button>
        </>
      )}
      {compare.data?.map(({ prompt, pair }, i) => (
        <article key={i}>
          <h3 className="font-semibold">{prompt}</h3>
          <div className="grid gap-4 md:grid-cols-2">
            {versions.map((v, j) => (
              <p className="whitespace-pre-wrap break-words" key={v.id}>
                <strong>{label(v)}</strong>
                <br />
                {pair[j]}
              </p>
            ))}
          </div>
        </article>
      ))}
    </section>
  );
}

export default function Controls({
  prj,
  version,
  list,
  refresh,
}: {
  prj: string;
  version: Version;
  list: Version[];
  refresh: () => void;
}) {
  const adapter = version.kind === 'adapter';
  const [method, setMethod] = useState(adapter ? 'scale' : 'linear');
  const [ratio, setRatio] = useState(adapter ? 1 : 0.5);
  const create = useMutation({
    mutationFn: async (fields: FormData) => {
      const layers =
        method === 'blend'
          ? formValue(fields, 'layers')
              .split(/[,\s]+/)
              .map(Number)
          : [];
      const op = {
        method,
        ratio: method === 'unmerge' ? 1 : ratio,
        other: formValue(fields, 'other') || undefined,
        layers,
      };
      const body = {
        model_version_id: version.id,
        control: op as unknown as Record<string, never>,
      };
      const receipt = await submitOnce('weight-control:' + prj, body, (headers) =>
        mrl().POST('/api/v1/projects/{prj}/weight-lab', {
          path: { prj },
          body: { ...body, id: headers['Idempotency-Key'] ?? crypto.randomUUID() },
        }),
      );
      await receipt.acknowledge?.();
      return String(receipt.value['model_version_id']);
    },
    onSuccess: refresh,
  });
  const output = list.find((v) => v.id === create.data);
  return (
    <>
      <form
        className={panel}
        onSubmit={(e) => {
          e.preventDefault();
          create.mutate(new FormData(e.currentTarget));
        }}
      >
        <h2 className="font-semibold">Weight Controls</h2>
        <label>
          Method
          <select
            className={control}
            value={method}
            onChange={(e) => {
              setMethod(e.target.value);
            }}
          >
            {adapter ? (
              <option value="scale">Adapter strength</option>
            ) : (
              <>
                <option value="linear">Linear merge</option>
                <option value="slerp">SLERP · spherical merge</option>
                <option value="ties">TIES · resolve conflicting updates</option>
                <option value="dare">DARE · drop and rescale updates</option>
                <option value="blend">Blend selected layers</option>
              </>
            )}
            {version.base && <option value="unmerge">Un-merge to base</option>}
          </select>
        </label>
        {!adapter && method !== 'unmerge' && (
          <label>
            Second version
            <select className={control} required name="other">
              <option value="">Choose a compatible version</option>
              {list
                .filter(
                  (v) => v.id !== version.id && v.kind === 'full_weights' && v.state === 'READY',
                )
                .map((v) => (
                  <option key={v.id} value={v.id}>
                    {label(v)}
                  </option>
                ))}
            </select>
          </label>
        )}
        {['ties', 'dare'].includes(method) && (
          <p>Choose two fine-tunes that share the same recorded base.</p>
        )}
        {method === 'blend' && (
          <label>
            Layers to blend, separated by commas
            <input
              className={control}
              required
              pattern="[0-9]+(, *[0-9]+)*"
              name="layers"
              placeholder="0, 1, 2"
            />
          </label>
        )}
        {method !== 'unmerge' && (
          <label>
            {adapter ? 'Adapter strength' : 'Second version share'} ·{' '}
            {adapter ? String(ratio) + '×' : String(Math.round(ratio * 100)) + '%'}
            <input
              className="w-full"
              type="range"
              min="0"
              max={adapter ? 2 : 1}
              step="0.01"
              value={ratio}
              onChange={(e) => {
                setRatio(Number(e.target.value));
              }}
            />
          </label>
        )}
        <p>Creates a new experimental version. Preview the result before requesting promotion.</p>
        <Button disabled={create.isPending} type="submit">
          Create experimental version
        </Button>
        <Failure error={create.error} />
      </form>
      {create.data && (
        <p role="status">
          Candidate · {output?.state ?? 'Queued'}{' '}
          {output?.state === 'READY' && (
            <a className={linkClass} href={recordHref('weight-lab', output.id)}>
              Inspect candidate
            </a>
          )}
        </p>
      )}
      {output?.state === 'READY' && (
        <Preview key={output.id} prj={prj} versions={[version, output]} />
      )}
    </>
  );
}
