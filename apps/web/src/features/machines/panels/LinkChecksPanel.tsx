import { describeError } from '@mrl/api-client';
import { useQuery } from '@tanstack/react-query';
import { AsyncView } from '@mrl/ui';
import { mrl } from '../../../app/session';
import { LinkCheckResult } from '../LinkDoctor';
import type { MachinePanelProps } from '../machine-panels.registry';

/** The Link Doctor's latest check with this machine. */
export default function LinkChecksPanel({ machineId }: MachinePanelProps) {
  const checks = useQuery({
    queryKey: ['machines', machineId, 'link-checks'],
    queryFn: () => mrl().GET('/api/v1/machines/link-checks', { query: { node: machineId } }),
  });
  return (
    <AsyncView
      noun="link checks"
      status={checks.status}
      data={checks.data}
      error={describeError(checks.error)}
      onRetry={() => void checks.refetch()}
      isEmpty={(d) => d.items.length === 0}
      empty={{
        title: 'Not checked yet',
        description:
          'On the Machines page, check this machine with another one before training on both.',
      }}
    >
      {(d) => d.items[0] && <LinkCheckResult check={d.items[0]} />}
    </AsyncView>
  );
}
