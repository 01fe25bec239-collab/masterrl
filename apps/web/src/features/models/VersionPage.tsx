import { Compatibility } from './VersionSummary';
import { lazy, Suspense, useState } from 'react';
import { useQuery, useMutation } from '@tanstack/react-query';
import { PageHeader, Button, HashLabel } from '@mrl/ui';
import { usePrefs } from '../../app/prefs';
import { mrl, type Schemas } from '../../app/session';
import { useMe } from '../account/sign-in';
import { useCurrentScope } from '../../app/scopes';
import { modelVersionSlots } from './model-version-slots.registry';
import { Failure, useRegistryId, recordHref, linkClass, panel } from './registry-ui';
const slots = modelVersionSlots.map((s) => ({ ...s, Component: lazy(s.load) }));
export function mayApprove(me: Schemas['Me'] | undefined, scopeIds: string[]) {
  return (
    me?.principal_kind === 'local_owner' ||
    Boolean(
      me?.roles.some(
        (r) => scopeIds.includes(r.scope_id) && ['owner', 'maintainer'].includes(r.role),
      ),
    )
  );
}
function Version({ mv }: { mv: string }) {
  const q = useQuery({
    queryKey: ['model version', mv],
    queryFn: () => mrl().GET('/api/v1/model-versions/{mv}', { path: { mv } }),
    refetchInterval: (q) => (q.state.data?.state === 'IMPORTING' ? 1500 : false),
  });
  const [accepted, setAccepted] = useState(false);
  const { mode } = usePrefs();
  const me = useMe();
  const { current } = useCurrentScope();
  const v = q.data;
  const action = useMutation({
    mutationFn: async (kind: string) => {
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
        const next = await mrl().POST('/api/v1/model-versions/{mv}:merge-adapter', {
          path: { mv },
          body: {},
        });
        window.location.hash = recordHref('model-versions', next.id);
      }
      if (kind === 'export') {
        const job = await mrl().POST('/api/v1/model-versions/{mv}:export', {
          path: { mv },
          body: { target: { kind: 'artifact' } },
        });
        return 'Export started · ' + job.job_id;
      }
      await q.refetch();
      return 'Change saved.';
    },
  });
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
                {mayApprove(me.data, [
                  current.project?.id ?? '',
                  current.workspace?.id ?? '',
                  current.org?.id ?? '',
                ]) && (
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
          <details className={panel}>
            <summary>Files ({v.files?.length ?? 0})</summary>
            {v.files?.map((f) => (
              <p key={f.path}>
                {f.path} · {f.format} · <HashLabel hash={f.sha256} />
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
          <p role="status">{action.data}</p>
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
