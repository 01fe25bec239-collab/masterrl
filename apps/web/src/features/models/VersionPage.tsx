import { submitOnce, useRegistrySubmission } from './submission';
import { Compatibility } from './VersionSummary';
import { lazy, Suspense, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { PageHeader, Button, HashLabel } from '@mrl/ui';
import { usePrefs } from '../../app/prefs';
import { mrl } from '../../app/session';
import { modelVersionSlots } from './model-version-slots.registry';
import { Failure, useRegistryId, recordHref, linkClass, panel } from './registry-ui';
const slots = modelVersionSlots.map((s) => ({ ...s, Component: lazy(s.load) }));
function Version({ mv }: { mv: string }) {
  const q = useQuery({
    queryKey: ['model version', mv],
    queryFn: () => mrl().GET('/api/v1/model-versions/{mv}', { path: { mv } }),
    refetchInterval: (q) => (q.state.data?.state === 'IMPORTING' ? 1500 : false),
  });
  const [accepted, setAccepted] = useState(false);
  const { mode } = usePrefs();
  const v = q.data;
  const docs = useQuery({
    queryKey: ['model source docs', mv, v?.state],
    enabled: !!v && v.state !== 'IMPORTING',
    queryFn: () => mrl().GET('/api/v1/model-versions/{mv}/source-docs', { path: { mv } }),
  });
  const action = useRegistrySubmission<{ message: string; next?: string }, string>(
    async (kind: string) => {
      if (!v) throw new Error('Choose a version first.');
      if (kind === 'license')
        await mrl().POST('/api/v1/model-versions/{mv}:acknowledge-license', {
          path: { mv },
          body: { license_sha256: v.license.sha256 },
        });
      if (kind === 'approve')
        await mrl().POST('/api/v1/model-versions/{mv}:approve-remote-code', {
          path: { mv },
          body: { revision: v.revision },
        });
      if (kind === 'merge') {
        const receipt = await submitOnce('merge:' + mv, {}, (headers) =>
          mrl().POST('/api/v1/model-versions/{mv}:merge-adapter', {
            path: { mv },
            body: {},
            headers,
          }),
        );
        return { ...receipt, value: { message: 'Merge started.', next: receipt.value.id } };
      }
      if (kind === 'export' || kind === 'export-new') {
        const body = { target: { kind: 'artifact' } };
        const receipt = await submitOnce(
          'export:' + mv,
          body,
          (headers) =>
            mrl().POST('/api/v1/model-versions/{mv}:export', { path: { mv }, body, headers }),
          kind === 'export-new' ? 'new' : 'reuse',
        );
        return { ...receipt, value: { message: 'Export started · ' + receipt.value.job_id } };
      }
      await q.refetch();
      return { value: { message: 'Change saved.' } };
    },
    (result) => (result.next ? recordHref('model-versions', result.next) : undefined),
  );
  return (
    <>
      <PageHeader
        title={v ? 'Model version ' + String(v.seq) : 'Model version'}
        description={v?.family ?? undefined}
      />
      <Failure error={q.error} />
      {q.isPending && <p>Loading version…</p>}
      {v && (
        <div className="grid gap-4">
          <section className={panel}>
            <a className={linkClass} href={recordHref('models', v.model_id)}>
              All versions
            </a>
            <a className={linkClass} href={recordHref('lineage', mv)}>
              View lineage
            </a>
            <p role="status">
              {v.state} · {v.stage}
            </p>
            {v.job_id && <p>Import job · {v.job_id}</p>}
            {v.invalid_reason && <pre>{JSON.stringify(v.invalid_reason, null, 2)}</pre>}
            {v.revision && <p>Resolved revision · {v.revision}</p>}
            <p>
              {v.kind} {v.param_count?.toLocaleString()} {v.param_count ? 'parameters' : ''}
            </p>
          </section>
          <section className={panel}>
            <h2>Training requirements</h2>
            {v.files?.some((f) => f.format === 'safetensors') && <p>Safetensors weights found</p>}
            <p>License · {v.license.spdx ?? v.license.kind ?? 'Unknown'}</p>
            <Failure error={docs.error} />
            {docs.data?.license != null && (
              <details>
                <summary>Stored license text</summary>
                <pre className="max-h-96 overflow-auto whitespace-pre-wrap">
                  {docs.data.license}
                </pre>
              </details>
            )}
            {v.license.acknowledged
              ? 'License accepted'
              : v.license.sha256 && (
                  <>
                    <HashLabel hash={v.license.sha256} />
                    <label>
                      <input
                        type="checkbox"
                        checked={accepted}
                        onChange={(e) => {
                          setAccepted(e.target.checked);
                        }}
                      />{' '}
                      I accept this license for the project
                    </label>
                    <Button
                      disabled={!accepted || action.isPending}
                      onClick={() => {
                        action.mutate('license');
                      }}
                    >
                      Acknowledge license
                    </Button>
                  </>
                )}
            {v.requires_remote_code && !v.remote_code_approved && (
              <>
                <p>This model’s files can run hidden code. Approve only if you trust the source.</p>
                {v.scope?.can_approve_remote_code && (
                  <Button
                    disabled={!v.revision || action.isPending}
                    onClick={() => {
                      action.mutate('approve');
                    }}
                  >
                    Approve code for this revision
                  </Button>
                )}
              </>
            )}
          </section>
          {docs.data?.card != null && (
            <details className={panel}>
              <summary>Stored model card</summary>
              <pre className="max-h-96 overflow-auto whitespace-pre-wrap">{docs.data.card}</pre>
            </details>
          )}
          <details className={panel}>
            <summary>Files ({v.files?.length ?? 0})</summary>
            {v.files?.map((f) => (
              <p key={f.path}>
                {f.path} · {f.format} · {f.size.toLocaleString()} bytes ·{' '}
                <HashLabel hash={f.sha256} />
              </p>
            ))}
          </details>
          <details className={panel}>
            <summary>Compatibility</summary>
            <Compatibility value={v.compatibility} />
          </details>
          {mode === 'advanced' && v.state === 'READY' && (
            <div>
              <Button
                disabled={action.isPending}
                onClick={() => {
                  action.mutate('export');
                }}
              >
                Export to artifact
              </Button>
              {action.data?.message.startsWith('Export started') && (
                <Button
                  disabled={action.isPending}
                  onClick={() => {
                    action.mutate('export-new');
                  }}
                >
                  Queue another export
                </Button>
              )}
              {v.kind === 'adapter' && (
                <Button
                  disabled={action.isPending}
                  onClick={() => {
                    action.mutate('merge');
                  }}
                >
                  Merge with base model
                </Button>
              )}
            </div>
          )}
          <Failure error={action.error} />
          <p role="status">{action.data?.message}</p>
          {slots.map(({ id, Component }) => (
            <Suspense key={id} fallback="Loading actions…">
              <Component modelVersionId={mv} />
            </Suspense>
          ))}
        </div>
      )}
    </>
  );
}
export default function VersionPage() {
  const mv = useRegistryId();
  return <Version key={mv} mv={mv} />;
}
