import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Button } from '@mrl/ui';
import { mrl } from '../../app/session';
import { useMachines } from '../machines/shared';
import { Failure } from '../models/registry-ui';

export const control = 'w-full rounded-md border border-border bg-bg px-3 py-2 text-fg';

export function useProviders(prj: string) {
  return useQuery({
    queryKey: ['providers', prj],
    queryFn: () => mrl().GET('/api/v1/projects/{prj}/providers', { path: { prj } }),
  });
}

export function MachineSelect({
  value,
  onChange,
}: {
  value: string;
  onChange: (value: string) => void;
}) {
  const machines = useMachines();
  return (
    <div className="grid gap-2">
      <label className="grid gap-1">
        Machine
        <select
          className={control}
          required
          value={value}
          onChange={(e) => {
            onChange(e.target.value);
          }}
        >
          <option value="">Choose a machine</option>
          {machines.data?.items
            .filter((node) => node.status === 'ONLINE')
            .map((node) => (
              <option key={node.id} value={node.id}>
                {node.hostname}
              </option>
            ))}
        </select>
      </label>
      {machines.data?.items.every((node) => node.status !== 'ONLINE') && (
        <p>Connect a machine to continue.</p>
      )}
      <Failure error={machines.error} />
    </div>
  );
}

export function useNotice(p: string, purpose: string) {
  return useQuery({
    queryKey: ['provider-notice', p, purpose],
    enabled: Boolean(p),
    queryFn: () =>
      mrl().GET('/api/v1/providers/{p}/notice', { path: { p }, query: { use: purpose } }),
  });
}

export function Notice({
  p,
  purpose,
  onAlternative,
}: {
  p: string;
  purpose: string;
  onAlternative?: (id: string) => void;
}) {
  const notice = useNotice(p, purpose);
  const qc = useQueryClient();
  const accept = useMutation({
    mutationFn: ({ id, version }: { id: string; version: number }) =>
      mrl().POST('/api/v1/providers/{p}/notice:acknowledge', {
        path: { p },
        body: { use: purpose, notice: id, version },
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['provider-notice', p, purpose] }),
  });
  return (
    <div className="grid gap-3">
      {notice.data?.notices.length === 0 && <p>No notice is required for this use.</p>}
      {notice.data?.notices.map(({ notice: text, acknowledged }) => (
        <div className="grid gap-2 rounded-md border border-border p-3" key={text.id}>
          <strong>{text.title}</strong>
          {acknowledged ? (
            <p>Accepted · version {text.version}</p>
          ) : (
            <>
              {text.body.map((paragraph) => (
                <p key={paragraph}>{paragraph}</p>
              ))}
              {notice.data.terms_url && (
                <a className="text-accent underline" href={notice.data.terms_url}>
                  {text.read_terms ?? 'Read terms'}
                </a>
              )}
              <div>
                <Button
                  disabled={accept.isPending}
                  onClick={() => {
                    accept.mutate({ id: text.id, version: text.version });
                  }}
                >
                  {text.accept}
                </Button>
              </div>
            </>
          )}
        </div>
      ))}
      {notice.data?.blocked && onAlternative && notice.data.alternatives.length > 0 && (
        <div className="grid gap-2">
          <p>Use a local open-weight model instead</p>
          {notice.data.alternatives.map((item) => (
            <Button
              key={item.id}
              onClick={() => {
                onAlternative(item.id);
              }}
            >
              {item.name}
            </Button>
          ))}
        </div>
      )}
      <Failure error={notice.error ?? accept.error} />
    </div>
  );
}
