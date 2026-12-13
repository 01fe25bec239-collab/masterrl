import { useState } from 'react';
import { Button, PageHeader } from '@mrl/ui';
import { Failure, Project } from '../models/registry-ui';
import { useRuns } from '../runs/RunsPage';
import { CheckpointList } from './CheckpointList';

function Checkpoints({ project }: { project: string }) {
  const runs = useRuns(project);
  const [selected, select] = useState('');
  const runNames = new Map(runs.data?.pages.flatMap((p) => p.items.map((run) => [run.id, run.name])));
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
            <option value="">All runs</option>
            {Array.from(runNames, ([id, name]) => (
              <option key={id} value={id}>
                {name}
              </option>
            ))}
          </select>
        </label>
        {runs.hasNextPage && <Button onClick={() => void runs.fetchNextPage()}>More runs</Button>}
      </div>
      {selected ? (
        <CheckpointList key={selected} runId={selected} retention />
      ) : (
        <CheckpointList key={project} project={project} runNames={runNames} />
      )}
    </>
  );
}

export default function CheckpointsPage() {
  return <Project>{(project) => <Checkpoints key={project} project={project} />}</Project>;
}
