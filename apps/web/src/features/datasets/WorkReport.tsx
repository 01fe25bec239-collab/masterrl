import { PreviewReport } from './Reports';
import { useQuery } from '@tanstack/react-query';
import { mrl } from '../../app/session';
import { Failure, retryableRequest } from '../models/registry-ui';
export function useWorkReport(dsv: string, job?: string) {
  return useQuery({
    queryKey: ['dataset work', dsv, job],
    enabled: !!job,
    queryFn: () =>
      mrl().GET('/api/v1/dataset-versions/{dsv}/work/{job}', { path: { dsv, job: job ?? '' } }),
    refetchInterval: (q) =>
      (q.state.error && !retryableRequest(q.state.error)) ||
      q.state.data?.report ||
      q.state.data?.failure ||
      ['COMPLETED', 'FAILED', 'CANCELLED', 'REJECTED'].includes(q.state.data?.state ?? '')
        ? false
        : 1500,
  });
}
export function WorkReport({ query }: { query: ReturnType<typeof useWorkReport> }) {
  return (
    <>
      <Failure error={query.error} />
      <p role="status">{query.data?.failure ?? query.data?.state ?? 'Waiting for the preview…'}</p>
      {query.data?.report && <PreviewReport value={query.data.report} />}
    </>
  );
}
