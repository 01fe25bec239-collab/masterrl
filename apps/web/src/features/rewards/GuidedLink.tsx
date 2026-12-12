import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Button } from '@mrl/ui';
import { getGoal, getRecipe } from '../../../../../guidance/build/index.js';
import { mrl, type Schemas } from '../../app/session';
import { GuidedData } from '../guided/GuidedData';
import { Failure, linkClass } from '../models/registry-ui';
import { applyGuidedPlan, object, text } from '../training/draft';
import { ModelStep } from '../training/steps';
import { RunCheck, StartRun, TrainingDraft, useTrainingDraft } from '../training/TrainingDraft';

const goal = getGoal('checkable-answers');
const recipe = getRecipe('grpo-verifiable');

/** Guided ranking has no reward field. Complete its TRL candidate before running preflight. */
export function recipeDraft(
  plan: Schemas['GuidedPlan'],
  model: string,
  dataset: string,
  version: string,
) {
  if (
    !recipe ||
    !goal?.recipes.includes(recipe.id) ||
    plan.recipe_id !== recipe.id ||
    plan.method !== recipe.method ||
    !plan.node_id ||
    !model ||
    !dataset ||
    !version
  )
    return null;
  if (!plan.submission && !plan.engine?.startsWith('trl@')) return null;
  const inputs = {
    algorithm_id: recipe.method,
    base_model_version_id: model,
    dataset_version_ids: [dataset],
    reward_version_id: version,
  };
  if (plan.submission) return { ...plan.submission, ...inputs };
  // P36 returns the selected profile's model range.
  const range = plan.model_size_billions;
  const profile = range
    ? recipe.profiles.find(
        (p) => p.model_params_b.min === range.min && p.model_params_b.max === range.max,
      )
    : recipe.profiles[0];
  if (!profile) return null;
  const { learning_rate, max_completion_length, samples_per_prompt } = recipe.defaults;
  if (!learning_rate || !max_completion_length || !samples_per_prompt) return null;
  const strategy = recipe.peft;
  return {
    ...inputs,
    name: recipe.name,
    config: {
      common: {
        engine: plan.engine ?? '',
        precision: profile.precision ?? recipe.precision,
        update_strategy: strategy,
        update: { strategy },
      },
      engine: {
        learning_rate,
        max_completion_length,
        num_generations: samples_per_prompt,
        per_device_train_batch_size: profile.per_device_batch_size,
      },
    },
    resources: {
      roles: [
        {
          role: 'trainer',
          replicas: 1,
          cpu_millis: 1000,
          mem_bytes: 2147483648,
          node_ids: [plan.node_id],
          gpu_count: 1,
          gpu: { vendor: 'nvidia' },
        },
      ],
    },
  };
}

function Guided({ version }: { version: string }) {
  const { project, draft, onChange } = useTrainingDraft();
  const [open, show] = useState(false);
  const [chosen, choose] = useState('');
  const model = text(draft.base_model_version_id);
  const dataset = text(
    Array.isArray(draft.dataset_version_ids) ? draft.dataset_version_ids[0] : undefined,
  );
  const plans = useQuery({
    queryKey: ['guided reward', project, model, dataset, version],
    enabled: open && !!model && !!dataset,
    queryFn: ({ signal }) =>
      mrl().POST('/api/v1/guided/plan', {
        signal,
        body: {
          project_id: project,
          goal_id: 'checkable-answers',
          data: { dataset_version_id: dataset },
          base_model_version_id: model,
        },
      }),
  });
  if (!goal || !recipe) return null;
  if (!open)
    return (
      <div>
        <Button
          variant="primary"
          onClick={() => {
            if (object(draft.guided).goal !== goal.id)
              onChange({ ...draft, guided: { goal: goal.id, source: 'existing' } });
            show(true);
          }}
        >
          Get better at checkable answers
        </Button>
      </div>
    );
  return (
    <section className="grid gap-4 border-t border-border pt-4">
      <h3 className="font-semibold">Guided training · {recipe.name}</h3>
      <p>{recipe.summary}</p>
      {chosen ? (
        <>
          <p>Check {chosen} with this reward version. Training can start once the check passes.</p>
          <RunCheck />
          <StartRun guided />
          <div>
            <Button
              onClick={() => {
                choose('');
              }}
            >
              Change plan
            </Button>
          </div>
        </>
      ) : (
        <>
          <ModelStep fullWeightsOnly draft={draft} onChange={onChange} level="beginner" />
          <GuidedData goal={goal} />
          <Failure error={plans.error} />
          {plans.isLoading && <p role="status">Finding plans for your machines…</p>}
          {plans.data?.plans.map((plan, i) => {
            const candidate = recipeDraft(plan, model, dataset, version);
            return (
              <div key={i} className="grid justify-items-start gap-2">
                <strong>{plan.machine}</strong>
                {candidate ? (
                  <>
                    {!plan.submission && (
                      <p>
                        The initial plan was checked without a reward. Check again with this version
                        before starting. {plan.fix}
                      </p>
                    )}
                    <p>
                      Applying this plan replaces the method, machine and reward in your training
                      draft.
                    </p>
                    <Button
                      disabled={plans.isFetching}
                      onClick={() => {
                        onChange(applyGuidedPlan(draft, candidate, false));
                        choose(plan.machine);
                      }}
                    >
                      Apply GRPO plan
                    </Button>
                  </>
                ) : (
                  <p>{plan.fix}</p>
                )}
              </div>
            );
          })}
          {plans.data?.plans.length === 0 && (
            <p>No training plans are available on your connected machines.</p>
          )}
          <a className={linkClass} href="#/runs/new">
            Use Advanced training
          </a>
        </>
      )}
    </section>
  );
}

export function GuidedLink({ project, version }: { project: string; version: string }) {
  return (
    <TrainingDraft project={project}>
      <Guided version={version} />
    </TrainingDraft>
  );
}
