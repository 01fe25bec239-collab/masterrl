import { useMutation, useQuery } from '@tanstack/react-query';
import { useParams } from '@tanstack/react-router';
import { useState } from 'react';
import { Button, PageHeader } from '@mrl/ui';
import { usePrefs } from '../../app/prefs';
import { mrl, type Schemas } from '../../app/session';
import { Failure, Project, formValue, panel } from '../models/registry-ui';
import { control } from '../providers/shared';
import { Conversation } from './Conversation';
import { useServingSubmit } from './submission';

type Catalog = Schemas['PlaygroundCatalog'];
type Session = Schemas['PlaygroundSession'];

function Endpoint({ prj, id }: { prj: string; id: string }) {
  const [message, setMessage] = useState('');
  const issue = useMutation({
    gcTime: 0,
    mutationFn: () =>
      mrl().POST('/api/v1/projects/{prj}/playground/sessions/{id}/token', { path: { prj, id } }),
  });
  const access = issue.data;
  async function copy(text: string, label: string) {
    try {
      await navigator.clipboard.writeText(text);
      setMessage(label + ' copied.');
    } catch {
      setMessage('Clipboard access failed. Select the text and copy it manually.');
    }
  }
  return (
    <details className="min-w-0">
      <summary className="cursor-pointer font-medium">Use in another app</summary>
      <div className="mt-3 grid gap-3">
        <p>
          Only apps on the core machine can use this address. A new token replaces your old one.
        </p>
        <Button
          disabled={issue.isPending}
          onClick={() => {
            setMessage('');
            issue.mutate();
          }}
        >
          Create local token
        </Button>
        <Failure error={issue.error} />
        {access && (
          <>
            <code className="break-all">{access.base_url}</code>
            <div className="flex flex-wrap gap-2">
              <Button onClick={() => void copy(access.base_url, 'Endpoint')}>Copy endpoint</Button>
              <Button onClick={() => void copy(access.key, 'Token')}>Copy token</Button>
            </div>
            <details>
              <summary className="cursor-pointer">Show private token</summary>
              <code className="break-all">{access.key}</code>
            </details>
            <p>Set OPENAI_API_KEY to your token. Keep it private.</p>
            <pre className="whitespace-pre-wrap break-all rounded-md bg-bg p-3 text-xs">{`from openai import OpenAI
client = OpenAI(base_url="${access.base_url}")
print(client.chat.completions.create(
    model="${id}",
    messages=[{"role": "user", "content": "Hello"}]
).choices[0].message.content)`}</pre>
            <pre className="whitespace-pre-wrap break-all rounded-md bg-bg p-3 text-xs">{`curl ${access.base_url}/completions \\
  -H "Authorization: Bearer $OPENAI_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${id}","prompt":"Hello"}'`}</pre>
            <p role="status">{message}</p>
          </>
        )}
      </div>
    </details>
  );
}

function Share({ prj, session, refresh }: { prj: string; session: Session; refresh: () => void }) {
  const [enabled, setEnabled] = useState(session.members.length > 0);
  const save = useMutation({
    mutationFn: (members: string[]) =>
      mrl().PUT('/api/v1/projects/{prj}/playground/sessions/{id}', {
        path: { prj, id: session.id },
        body: { members, version: session.version },
      }),
    onSuccess: refresh,
  });
  return (
    <form
      className="grid gap-2"
      onSubmit={(e) => {
        e.preventDefault();
        save.mutate(
          enabled
            ? formValue(new FormData(e.currentTarget), 'members')
                .split(/[\s,]+/)
                .filter(Boolean)
            : [],
        );
      }}
    >
      <label>
        <input
          type="checkbox"
          checked={enabled}
          onChange={(e) => {
            setEnabled(e.target.checked);
          }}
        />{' '}
        Share with team members
      </label>
      {enabled && (
        <label>
          Member IDs, separated by commas
          <input
            className={control}
            name="members"
            required
            defaultValue={session.members.join(', ')}
          />
        </label>
      )}
      <Button type="submit" size="sm" disabled={save.isPending}>
        Save access
      </Button>
      {save.isSuccess && <span role="status">Access saved.</span>}
      <Failure error={save.error} />
    </form>
  );
}

function Start({
  prj,
  data,
  runId,
  started,
}: {
  prj: string;
  data: Catalog;
  runId?: string;
  started: (id: string) => void;
}) {
  const { mode } = usePrefs();
  const submit = useServingSubmit();
  const suggested = data.models.find((m) => m.run_id === runId && runId);
  const start = useMutation({
    mutationFn: async (fields: FormData) => {
      const body = {
        node_id: formValue(fields, 'node'),
        subject: formValue(fields, 'subject'),
        engine: formValue(fields, 'engine'),
        idle_minutes: Number(fields.get('idle') ?? 30),
      };
      const receipt = await submit('serve:' + prj, body, (headers) =>
        mrl().POST('/api/v1/projects/{prj}/playground/sessions', {
          path: { prj },
          headers,
          body: { ...body, id: headers['Idempotency-Key'] ?? crypto.randomUUID() },
        }),
      );
      await receipt.acknowledge?.();
      return receipt.value.id;
    },
    onSuccess: started,
  });
  const paused = data.engines.find((e) => e.unavailable);
  return (
    <form
      className={panel}
      onSubmit={(e) => {
        e.preventDefault();
        start.mutate(new FormData(e.currentTarget));
      }}
    >
      <h2 className="font-semibold">Start a model</h2>
      {runId && !suggested && (
        <p role="status">This run has no available model or checkpoint yet.</p>
      )}
      <div className="grid items-end gap-3 md:grid-cols-2 xl:grid-cols-4">
        <label>
          Model or checkpoint
          <select className={control} name="subject" required defaultValue={suggested?.id ?? ''}>
            <option value="">Choose a model</option>
            {data.models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
        </label>
        <label>
          Machine
          <select className={control} required name="node">
            {data.machines.length === 0 && <option value="">No machines online</option>}
            {data.machines.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
        </label>
        <label>
          Engine
          <select className={control} name="engine" defaultValue="hf-generate">
            {data.engines.map((e) => (
              <option key={e.id} value={e.id} disabled={!!e.unavailable}>
                {e.label}
              </option>
            ))}
          </select>
        </label>
        {mode === 'advanced' && (
          <label>
            Stop after idle minutes
            <input
              className={control}
              type="number"
              required
              name="idle"
              min={1}
              max={1440}
              defaultValue={30}
            />
          </label>
        )}
        <Button
          type="submit"
          variant="primary"
          disabled={!data.machines.length || !data.models.length || start.isPending}
        >
          {start.isPending ? 'Starting…' : 'Start serving'}
        </Button>
      </div>
      <p className="text-sm">
        CPU supports models up to 2 GiB.{' '}
        {mode === 'beginner' && 'Models stop after 30 idle minutes.'} {paused?.unavailable}
      </p>
      <Failure error={start.error} />
    </form>
  );
}

function Workspace({ prj, runId }: { prj: string; runId?: string }) {
  const [ids, setIds] = useState<string[]>([]);
  const query = useQuery({
    queryKey: ['playground', prj],
    queryFn: () => mrl().GET('/api/v1/projects/{prj}/playground', { path: { prj } }),
    refetchInterval: 3000,
  });
  const refresh = () => {
    void query.refetch();
  };
  const stop = useMutation({
    mutationFn: (id: string) =>
      mrl().DELETE('/api/v1/projects/{prj}/playground/sessions/{id}', { path: { prj, id } }),
    onSuccess: refresh,
  });
  const data = query.data;
  if (!data)
    return query.isPending ? (
      <p role="status">Finding your models…</p>
    ) : (
      <Failure error={query.error} />
    );
  const live = data.sessions.filter((s) => ['READY', 'STARTING'].includes(s.state));
  const selected = live.filter((s) => ids.includes(s.id));
  const title = (s: Session) => data.models.find((m) => m.id === s.subject)?.label ?? s.subject;
  return (
    <div className="grid gap-5">
      <Start
        prj={prj}
        runId={runId}
        data={data}
        started={(id) => {
          setIds([...selected.map((s) => s.id).slice(0, 3), id]);
          refresh();
        }}
      />
      <Failure error={query.error ?? stop.error} />
      {data.sessions.length > 0 && (
        <section className="grid gap-3">
          <h2 className="font-semibold">Choose one model to chat or up to four to compare</h2>
          <div className="grid gap-3 md:grid-cols-2">
            {data.sessions.map((s) => (
              <article key={s.id} className={panel + ' min-w-0 content-start'}>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label className="font-medium">
                    <input
                      type="checkbox"
                      checked={selected.includes(s)}
                      disabled={
                        !live.includes(s) || (!selected.includes(s) && selected.length >= 4)
                      }
                      onChange={(e) => {
                        setIds(e.target.checked ? [...ids, s.id] : ids.filter((id) => id !== s.id));
                      }}
                    />{' '}
                    {title(s)}
                  </label>
                  {s.owner && live.includes(s) && (
                    <Button
                      size="sm"
                      disabled={stop.isPending}
                      onClick={() => {
                        stop.mutate(s.id);
                      }}
                    >
                      Stop
                    </Button>
                  )}
                </div>
                <p>
                  {data.machines.find((m) => m.id === s.node_id)?.label ?? s.node_id} · {s.engine} ·{' '}
                  {s.state.toLowerCase()}
                </p>
                {s.state === 'FAILED' && (
                  <p role="alert">
                    The model stopped. Check the machine, its memory and the installed runtime.
                  </p>
                )}
                {s.warning && (
                  <p role="alert">This chat template differs from the one used in training.</p>
                )}
                {s.state === 'READY' && <Endpoint prj={prj} id={s.id} />}
                {s.state === 'READY' && s.owner && data.team && (
                  <Share key={s.version} prj={prj} session={s} refresh={refresh} />
                )}
              </article>
            ))}
          </div>
        </section>
      )}
      {selected.length > 0 && selected.every((s) => s.state === 'READY') && (
        <Conversation
          key={selected.map((s) => s.id).join(',')}
          prj={prj}
          sessions={selected.map((s) => ({ ...s, label: title(s) }))}
          sets={data.prompt_sets}
          refresh={refresh}
        />
      )}
    </div>
  );
}

export default function PlaygroundPage() {
  const runId = useParams({ strict: false, select: (params) => params.runId });
  return (
    <>
      <PageHeader
        title="Playground"
        description="Chat privately, compare answers and connect local apps."
      />
      <Project>{(prj) => <Workspace key={prj + (runId ?? '')} prj={prj} runId={runId} />}</Project>
    </>
  );
}
