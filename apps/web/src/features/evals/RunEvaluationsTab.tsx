import { Link } from '@tanstack/react-router';
import { describeError } from '@mrl/api-client';
import { AsyncView, Button } from '@mrl/ui';
import type { RunTabProps } from '../runs/run-tabs.registry';
import { useEvaluations, useProjectId } from './api';
import { EvaluationTable } from './EvalLabPage';

/** The run page's Evaluations tab: the run's own evaluation, and those of its checkpoints and
 * of model versions made from them. */
export default function RunEvaluationsTab({ runId }: RunTabProps) {
  const prj = useProjectId();
  const evaluations = useEvaluations(prj, { run: runId });
  return (
    <section aria-labelledby="run-evals-title" className="flex flex-col gap-3">
      <h2 id="run-evals-title" className="text-lg font-semibold">
        Evaluations
      </h2>
      <AsyncView
        noun="this run's evaluations"
        status={evaluations.status}
        data={evaluations.data?.pages.flatMap((p) => p.items)}
        error={describeError(evaluations.error)}
        onRetry={() => void evaluations.refetch()}
        isEmpty={(items) => items.length === 0}
        empty={{
          icon: 'chart',
          title: 'Not evaluated yet',
          description: 'Evaluate a checkpoint of this run from the Evaluation Lab.',
        }}
      >
        {(items) => (
          <>
            <EvaluationTable items={items} />
            {evaluations.hasNextPage && (
              <div>
                <Button onClick={() => void evaluations.fetchNextPage()}>Load more</Button>
              </div>
            )}
          </>
        )}
      </AsyncView>
      <p>
        <Link to="/evals" className="text-accent underline">
          Open the Evaluation Lab
        </Link>
      </p>
    </section>
  );
}
