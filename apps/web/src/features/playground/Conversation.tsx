import { useMutation, useQuery } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { Button } from '@mrl/ui';
import { usePrefs } from '../../app/prefs';
import { mrl, type Schemas } from '../../app/session';
import { Failure, formValue, panel } from '../models/registry-ui';
import { submitOnce } from '../models/submission';
import { control } from '../providers/shared';
import { comparison, pairwiseTask } from './feedback';
import { useServingSubmit } from './submission';

type Model = Schemas['PlaygroundSession'] & { label: string };
type SetOfPrompts = Schemas['PlaygroundPrompts'];
type Answer = { model: Model; text: string; error?: unknown; acknowledge?: () => Promise<void> };
type Round = { prompt: string; answers: Answer[]; pending?: string };

function PromptSets({
  prj,
  sets,
  prompt,
  select,
  refresh,
}: {
  prj: string;
  sets: SetOfPrompts[];
  prompt: string;
  select: (p: string) => void;
  refresh: () => void;
}) {
  const save = useMutation({
    mutationFn: (body: SetOfPrompts) =>
      mrl().PUT('/api/v1/projects/{prj}/playground/prompts', { path: { prj }, body }),
    onSuccess: refresh,
  });
  return (
    <details>
      <summary className="cursor-pointer font-medium">Saved prompts</summary>
      <div className="mt-3 grid gap-3">
        <form
          className="flex flex-wrap items-end gap-3"
          onSubmit={(e) => {
            e.preventDefault();
            const name = formValue(new FormData(e.currentTarget), 'name');
            save.mutate({ name, prompts: [prompt] });
          }}
        >
          <label>
            Set name
            <input className={control} name="name" maxLength={80} required list="playground-sets" />
          </label>
          <datalist id="playground-sets">
            {sets.map((s) => (
              <option key={s.name} value={s.name} />
            ))}
          </datalist>
          <Button type="submit" disabled={!prompt.trim() || save.isPending}>
            Save prompt
          </Button>
        </form>
        {save.isSuccess && <p role="status">Prompt saved.</p>}
        <Failure error={save.error} />
        {sets.map((s) => (
          <div key={s.name} className="grid gap-2">
            <h3 className="text-sm font-semibold">{s.name}</h3>
            {s.prompts.map((p, i) => (
              <Button
                key={i}
                className="justify-start text-left"
                onClick={() => {
                  select(p);
                }}
              >
                <span className="truncate">{p}</span>
              </Button>
            ))}
          </div>
        ))}
      </div>
    </details>
  );
}

function Vote({ prj, round }: { prj: string; round: Round }) {
  const [task, setTask] = useState('');
  const tasks = useQuery({
    queryKey: ['feedback', prj],
    queryFn: () => mrl().GET('/api/v1/projects/{prj}/feedback/tasks', { path: { prj } }),
  });
  const choices =
    tasks.data?.items.filter((t) => t.state === 'OPEN' && t.kind === 'pairwise') ?? [];
  const create = useMutation({
    mutationFn: async () => {
      const receipt = await submitOnce(
        'playground-feedback:' + prj,
        { kind: 'pairwise' },
        (headers) =>
          mrl().POST('/api/v1/projects/{prj}/feedback/tasks', {
            path: { prj },
            body: pairwiseTask(headers['Idempotency-Key'] ?? crypto.randomUUID()),
            headers,
          }),
      );
      await receipt.acknowledge?.();
      await tasks.refetch();
    },
  });
  const mark = useMutation({
    mutationFn: async (winner: Answer) => {
      const ft = task || choices[0]?.id;
      if (!ft) throw new Error('Choose an open pairwise feedback task.');
      const me = await mrl().GET('/api/v1/auth/me');
      const items = round.answers
        .filter((a) => a !== winner && a.text.trim())
        .map((other) => comparison(me, round.prompt, winner, other));
      const receipt = await submitOnce('playground-mark:' + ft, { items }, (headers) =>
        mrl().POST('/api/v1/feedback/tasks/{ft}/items', { path: { ft }, body: { items }, headers }),
      );
      await receipt.acknowledge?.();
      return receipt.value.ids.length;
    },
  });
  if (mark.isSuccess)
    return (
      <p role="status">
        Saved {mark.data} pairwise {mark.data === 1 ? 'item' : 'items'} in Feedback.
      </p>
    );
  if (tasks.isPending) return <p role="status">Finding feedback tasks…</p>;
  if (!choices.length)
    return (
      <>
        <Failure error={tasks.error ?? create.error} />
        {!tasks.error && (
          <Button
            disabled={create.isPending}
            onClick={() => {
              create.mutate();
            }}
          >
            Create a pairwise task to mark a better answer
          </Button>
        )}
      </>
    );
  return (
    <div className="grid gap-2">
      <label>
        Pairwise feedback task
        <select
          className={control}
          value={task || choices[0]?.id}
          onChange={(e) => {
            setTask(e.target.value);
          }}
        >
          {choices.map((t) => (
            <option key={t.id} value={t.id}>
              {t.name}
            </option>
          ))}
        </select>
      </label>
      <div className="flex flex-wrap gap-2">
        {round.answers.map((a, i) => (
          <Button
            key={a.model.id}
            disabled={!a.text.trim() || mark.isPending}
            onClick={() => {
              mark.mutate(a);
            }}
          >
            Better · {i + 1} · {a.model.label}
          </Button>
        ))}
      </div>
      <Failure error={mark.error} />
    </div>
  );
}

export function Conversation({
  prj,
  sessions,
  sets,
  refresh,
}: {
  prj: string;
  sessions: Model[];
  sets: SetOfPrompts[];
  refresh: () => void;
}) {
  const { mode } = usePrefs();
  const submit = useServingSubmit();
  const [prompt, setPrompt] = useState('');
  const [rounds, setRounds] = useState<Round[]>([]);
  const compare = sessions.length > 1;
  const last = rounds.at(-1);
  useEffect(() => {
    // A response that arrives after leaving this view still needs its key on retry.
    if (last) for (const answer of last.answers) void answer.acknowledge?.();
  }, [last]);
  const send = useMutation({
    mutationFn: async (fields: FormData) => {
      const history = compare
        ? []
        : rounds.flatMap((r) =>
            r.answers[0]?.text
              ? [
                  { role: 'user', content: r.prompt },
                  { role: 'assistant', content: r.answers[0].text },
                ]
              : [],
          );
      const settings = {
        messages: [...history.slice(-62), { role: 'user', content: prompt }],
        max_tokens: Number(fields.get('tokens')),
        temperature: Number(fields.get('temperature')),
        top_p: Number(fields.get('topP') ?? 1),
      };
      const signature = JSON.stringify(settings);
      const retry = last?.pending === signature;
      const answers = await Promise.all(
        sessions.map(async (model, i) => {
          const accepted = retry && last.answers[i];
          if (accepted && !accepted.error) return accepted;
          try {
            const body = { session_id: model.id, ...settings };
            const receipt = await submit('playground-chat:' + prj, body, (headers) =>
              mrl().POST('/api/v1/projects/{prj}/playground/chat', {
                path: { prj },
                body,
                headers,
              }),
            );
            return { model, text: receipt.value.text, acknowledge: receipt.acknowledge };
          } catch (error) {
            return { model, text: '', error };
          }
        }),
      );
      return { prompt, answers, signature, retry };
    },
    onSuccess: ({ prompt, answers, signature, retry }) => {
      const pending = answers.some((a) => a.error) ? signature : undefined;
      const round = { prompt, answers, pending };
      setRounds((old) => [...(retry ? old.slice(0, -1) : old), round]);
      if (!pending) setPrompt((current) => (current === prompt ? '' : current));
    },
  });
  return (
    <section className={panel}>
      <div className="flex items-center justify-between gap-3">
        <h2 className="font-semibold">{compare ? 'Compare answers' : 'Chat'}</h2>
        <Button
          size="sm"
          disabled={send.isPending || !rounds.length}
          onClick={() => {
            setRounds([]);
          }}
        >
          Clear conversation
        </Button>
      </div>
      {compare && (
        <p>Each comparison sends a fresh prompt with the same settings to every model.</p>
      )}
      {rounds.map((round, i) => (
        <article key={i} className="grid gap-3 border-t border-border pt-4">
          <p className="whitespace-pre-wrap break-words font-medium">{round.prompt}</p>
          <div
            className={
              'grid gap-3 ' +
              (compare ? 'md:grid-cols-2' : '') +
              (round.answers.length === 3 ? ' xl:grid-cols-3' : '') +
              (round.answers.length === 4 ? ' xl:grid-cols-4' : '')
            }
          >
            {round.answers.map((a, n) => (
              <section
                key={a.model.id}
                className="min-w-0 rounded-md border border-border bg-bg p-4"
              >
                <h3 className="mb-2 text-sm font-semibold">
                  {n + 1} · {a.model.label}
                </h3>
                <Failure error={a.error} />
                {!a.error && (
                  <p className="whitespace-pre-wrap break-words">
                    {a.text || 'The model returned no text.'}
                  </p>
                )}
              </section>
            ))}
          </div>
          {!round.pending && round.answers.filter((a) => a.text.trim()).length >= 2 && (
            <Vote prj={prj} round={round} />
          )}
        </article>
      ))}
      <form
        className="grid gap-3"
        onSubmit={(e) => {
          e.preventDefault();
          send.mutate(new FormData(e.currentTarget));
        }}
      >
        <label>
          Prompt
          <textarea
            className={control}
            rows={4}
            value={prompt}
            required
            onChange={(e) => {
              setPrompt(e.target.value);
            }}
            placeholder="Ask a question or give the model a task."
          />
        </label>
        <div className="flex flex-wrap items-end gap-3">
          <label>
            Temperature
            <input
              type="number"
              className={control}
              name="temperature"
              required
              min={0}
              max={2}
              step={0.05}
              defaultValue={0.7}
            />
          </label>
          <label>
            Maximum new tokens
            <input
              type="number"
              className={control}
              name="tokens"
              required
              min={1}
              max={1024}
              defaultValue={128}
            />
          </label>
          {mode === 'advanced' && (
            <label>
              Top p
              <input
                type="number"
                className={control}
                name="topP"
                required
                min={0.01}
                max={1}
                step={0.01}
                defaultValue={1}
              />
            </label>
          )}
          <Button variant="primary" type="submit" disabled={!prompt.trim() || send.isPending}>
            {compare ? 'Compare' : 'Send'}
          </Button>
        </div>
        <p role="status">
          {send.isPending
            ? 'Generating answers…'
            : rounds.length
              ? `Received answers for turn ${rounds.length}.`
              : ''}
        </p>
      </form>
      <PromptSets prj={prj} prompt={prompt} sets={sets} select={setPrompt} refresh={refresh} />
    </section>
  );
}
