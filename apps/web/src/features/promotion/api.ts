// Promotion data over the generated core client.
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { mrl, type Schemas } from '../../app/session';

export type Promotion = Schemas['Promotion'];
export type PolicySpec = Schemas['PromotionPolicySpec'];

export function usePolicy(prj: string | undefined) {
  return useQuery({
    queryKey: ['promotion-policy', prj ?? ''],
    enabled: Boolean(prj),
    queryFn: () =>
      mrl().GET('/api/v1/projects/{prj}/promotion-policy', { path: { prj: prj ?? '' } }),
  });
}

export function useSavePolicy(prj: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: PolicySpec) =>
      mrl().PUT('/api/v1/projects/{prj}/promotion-policy', { path: { prj }, body }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['promotion-policy', prj] }),
  });
}

export function useModelVersion(mv: string | undefined) {
  return useQuery({
    queryKey: ['model-version', mv ?? ''],
    enabled: Boolean(mv),
    queryFn: () => mrl().GET('/api/v1/model-versions/{mv}', { path: { mv: mv ?? '' } }),
  });
}

export function usePromotions(prj: string | undefined, mv: string | undefined) {
  return useQuery({
    queryKey: ['promotions', prj ?? '', mv ?? ''],
    enabled: Boolean(prj && mv),
    queryFn: () =>
      mrl().GET('/api/v1/projects/{prj}/promotions', {
        path: { prj: prj ?? '' },
        query: { model_version: mv, limit: '20' },
      }),
  });
}

function useRefresh(prj: string | undefined, mv: string) {
  const qc = useQueryClient();
  return async () => {
    await qc.invalidateQueries({ queryKey: ['promotions', prj ?? '', mv] });
    await qc.invalidateQueries({ queryKey: ['model-version', mv] });
  };
}

export function useRequestPromotion(prj: string | undefined, mv: string) {
  const refresh = useRefresh(prj, mv);
  return useMutation({
    mutationFn: (note: string) =>
      mrl().POST('/api/v1/model-versions/{mv}:request-promotion', {
        path: { mv },
        body: { note },
      }),
    onSettled: refresh,
  });
}

export function useDecide(prj: string | undefined, mv: string) {
  const refresh = useRefresh(prj, mv);
  return useMutation({
    mutationFn: ({ prm, approve, comment }: { prm: string; approve: boolean; comment: string }) =>
      approve
        ? mrl().POST('/api/v1/promotions/{prm}:approve', { path: { prm }, body: { comment } })
        : mrl().POST('/api/v1/promotions/{prm}:reject', { path: { prm }, body: { comment } }),
    onSettled: refresh,
  });
}

export const stageWords: Record<string, string> = {
  EXPERIMENTAL: 'Experimental',
  CANDIDATE: 'Candidate (waiting for approval)',
  APPROVED: 'Approved',
  ARCHIVED: 'Archived',
};
