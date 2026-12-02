import { submitOnce, useRegistrySubmission, withStorageLock } from './submission';
import { useMutation, useQuery } from '@tanstack/react-query';
import { useState } from 'react';
import { Button, PageHeader } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import {
  formValue,
  Project,
  Failure,
  Field,
  panel,
  linkClass,
  recordHref,
  usePages,
} from './registry-ui';
import { UploadPanel } from './UploadPanel';

type HubDraft = {
  id: string;
  body: Schemas['ImportModel'] & { source: Extract<Schemas['ImportSource'], { kind: 'hub' }> };
};
function Models({ prj }: { prj: string }) {
  const list = usePages(['models', prj], (cursor) =>
    mrl().GET('/api/v1/projects/{prj}/models', { path: { prj }, query: { cursor } }),
  );
  const draftKey = 'mrl.models.hub-import.' + prj;
  const readDrafts = () => {
    const saved = JSON.parse(localStorage.getItem(draftKey) ?? '[]') as
      HubDraft[] | HubDraft | null;
    return Array.isArray(saved) ? saved : saved ? [saved] : [];
  };
  const [drafts, setDrafts] = useState(readDrafts);
  const discard = (id: string) =>
    withStorageLock(draftKey, () => {
      const remaining = readDrafts().filter((draft) => draft.id !== id);
      if (remaining.length) localStorage.setItem(draftKey, JSON.stringify(remaining));
      else localStorage.removeItem(draftKey);
      setDrafts(remaining);
    });
  const [source, setSource] = useState('hub');
  const [files, setFiles] = useState<Record<string, string> | null>(null);
  const hub = useMutation({
    mutationFn: (query: { repo: string; revision?: string }) =>
      mrl().GET('/api/v1/projects/{prj}/models:resolve-hub', { path: { prj }, query }),
  });
  const add = useRegistrySubmission(
    async ({ body, retry }: { body: Schemas['ImportModel']; retry?: HubDraft }) => {
      const send = (input: Schemas['ImportModel'], headers: Record<string, string>) =>
        mrl().POST('/api/v1/projects/{prj}/models:import', { path: { prj }, body: input, headers });
      if (body.source.kind !== 'hub')
        return submitOnce('import:' + prj, body, (headers) => send(body, headers));
      const source = body.source;
      const saved =
        retry ??
        (await withStorageLock(draftKey, () => {
          const pending = readDrafts();
          const current = pending.find(
            (draft) => JSON.stringify(draft.body) === JSON.stringify(body),
          );
          if (current) {
            setDrafts(pending);
            return current;
          }
          const next = { id: crypto.randomUUID(), body: { ...body, source } };
          pending.push(next);
          localStorage.setItem(draftKey, JSON.stringify(pending));
          setDrafts(pending);
          return next;
        }));
      return {
        value: await send(saved.body, { 'Idempotency-Key': saved.id }),
        acknowledge: () => discard(saved.id),
      };
    },
    (v) => recordHref('model-versions', v.id),
  );
  const canImport =
    !add.isPending && (source !== 'upload' || !!files) && (source !== 'hub' || !!hub.data);
  return (
    <div className="grid gap-5">
      <details className={panel}>
        <summary className={linkClass}>Import model</summary>
        {drafts.map((draft) => (
          <div key={draft.id} className="mt-4 grid max-w-xl gap-4">
            <p className="break-all">
              {draft.body.name} · {draft.body.source.repo} · Pinned commit{' '}
              {draft.body.source.revision}
            </p>
            <Button
              disabled={add.isPending}
              onClick={() => {
                add.mutate({ body: draft.body, retry: draft });
              }}
            >
              Retry saved Hub import
            </Button>
            <Button disabled={add.isPending} onClick={() => void discard(draft.id)}>
              Discard saved import
            </Button>
          </div>
        ))}
        <form
          className="mt-4 grid max-w-xl gap-4"
          onSubmit={(e) => {
            e.preventDefault();
            if (!canImport) return;
            const data = new FormData(e.currentTarget);
            const val = (k: string) => formValue(data, k);
            const input: Schemas['ImportSource'] =
              source === 'hub' && hub.data
                ? { kind: 'hub', repo: hub.variables.repo, revision: hub.data.commit }
                : source === 'upload'
                  ? { kind: 'upload', files: files ?? {} }
                  : { kind: 'node_path', path: val('path'), node_id: val('node') || null };
            add.mutate({
              body: {
                name: val('name'),
                source: input,
                base_model_version_id: val('base') || null,
              },
            });
          }}
        >
          <Field label="Model name" name="name" />
          <label>
            Import from{' '}
            <select
              value={source}
              onChange={(e) => {
                setSource(e.target.value);
                setFiles(null);
                hub.reset();
              }}
            >
              <option value="hub">Hugging Face Hub</option>
              <option value="upload">Your files</option>
              <option value="node_path">Machine folder</option>
            </select>
          </label>
          {source === 'hub' ? (
            <div className="grid gap-4" onChange={hub.reset}>
              <Field label="Repository (owner/name)" name="repo" />
              <Field label="Revision" name="revision" initial="main" required={false} />
              <Button
                type="button"
                disabled={hub.isPending || add.isPending || !!hub.data}
                onClick={(e) => {
                  const form = e.currentTarget.form;
                  const repo = form?.elements.namedItem('repo');
                  if (!form || !(repo instanceof HTMLInputElement) || !repo.reportValidity())
                    return;
                  hub.mutate({
                    repo: repo.value.trim(),
                    revision: formValue(new FormData(form), 'revision') || undefined,
                  });
                }}
              >
                {hub.isPending ? 'Resolving revision…' : 'Resolve revision'}
              </Button>
              <Failure error={hub.error} />
              {hub.data && (
                <div className="flex flex-wrap gap-3">
                  <p className="basis-full break-all" role="status">
                    Pinned commit · {hub.data.commit}
                  </p>
                  {hub.data.card_url && (
                    <a
                      className={linkClass}
                      href={hub.data.card_url}
                      target="_blank"
                      rel="noreferrer"
                    >
                      Model card on the Hub
                    </a>
                  )}
                  {hub.data.license_url && (
                    <a
                      className={linkClass}
                      href={hub.data.license_url}
                      target="_blank"
                      rel="noreferrer"
                    >
                      License on the Hub
                    </a>
                  )}
                </div>
              )}
            </div>
          ) : source === 'upload' ? (
            <UploadPanel project={prj} onFiles={setFiles} />
          ) : (
            <>
              <Field label="Folder on the machine" name="path" />
              <Field label="Machine ID (optional)" name="node" required={false} />
            </>
          )}
          <Field label="Base version ID (for adapters)" name="base" required={false} />
          <Button variant="primary" type="submit" disabled={!canImport}>
            Start import
          </Button>
          <Failure error={add.error} />
        </form>
      </details>
      <section className={panel}>
        <h2 className="text-lg font-semibold">Models in this project</h2>
        <Failure error={list.error} />
        {list.isPending
          ? 'Loading models…'
          : list.data?.pages[0]?.items.length === 0
            ? 'No models yet. Import your first model above.'
            : null}
        {list.data?.pages
          .flatMap((page) => page.items)
          .map((model) => (
            <ModelRow key={model.id} model={model} />
          ))}
        {list.hasNextPage && <Button onClick={() => void list.fetchNextPage()}>More models</Button>}
      </section>
    </div>
  );
}
function ModelRow({ model }: { model: Schemas['ModelInfo'] }) {
  const latest = useQuery({
    queryKey: ['latest model version', model.id],
    queryFn: () =>
      mrl().GET('/api/v1/models/{mdl}/versions', {
        path: { mdl: model.id },
        query: { limit: '1' },
      }),
    staleTime: 0,
    select: (page) => page.items[0],
  });
  const version = latest.data;
  return (
    <div className="flex flex-wrap justify-between gap-2 border-t border-border py-3">
      <a className={linkClass} href={recordHref('models', model.id)}>
        {model.name}
      </a>
      {version ? (
        <span>
          Version {version.seq} · {version.kind?.replaceAll('_', ' ') ?? 'Pending'} ·{' '}
          {version.architecture ?? model.family ?? 'Unknown architecture'} ·{' '}
          {version.param_count?.toLocaleString() ?? 'Unknown'} parameters · {version.stage} ·{' '}
          {version.license.spdx ?? 'Review license'}
        </span>
      ) : (
        <span>{model.family}</span>
      )}
    </div>
  );
}

export default function ModelsPage() {
  return (
    <>
      <PageHeader
        title="Model Registry"
        description="Import models and review the versions available for training."
      />
      <Project>{(id) => <Models key={id} prj={id} />}</Project>
    </>
  );
}
