import { useState } from 'react';
import { Button, PageHeader } from '@mrl/ui';
import { Failure, Project } from '../models/registry-ui';
import { useRuns } from '../runs/RunsPage';
import { CheckpointList } from './CheckpointList';

function Checkpoints({ project }: { project: string }) {
  const runs = useRuns(project);
  const [selected, select] = useState('');
  return (
    <>
      <PageHeader
        title="Checkpoints"
        description="Find saved progress and see when old checkpoints are removed."
      />
      <Failure error={runs.error} />
      <div className="flex gap-3">
        <label>
          Training run{' '}
          <select
            value={selected}
            onChange={(e) => {
              select(e.target.value);
            }}
          >
            <option value="">Choose a run</option>
            {runs.data?.pages
              .flatMap((p) => p.items)
              .map((run) => (
                <option key={run.id} value={run.id}>
                  {run.name}
                </option>
              ))}
          </select>
        </label>
        {runs.hasNextPage && <Button onClick={() => void runs.fetchNextPage()}>More runs</Button>}
      </div>
      {selected && <CheckpointList key={selected} runId={selected} retention />}
    </>
  );
}

export default function CheckpointsPage() {
  return <Project>{(project) => <Checkpoints key={project} project={project} />}</Project>;
}
