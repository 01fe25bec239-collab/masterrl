import { lazy, Suspense, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Button, Dialog, PageHeader } from '@mrl/ui';
import { catalog, getGoal, getTerm } from '../../../../../guidance/build/index.js';
import { mrl, type Schemas } from '../../app/session';
import { Failure, Project, panel } from '../models/registry-ui';
import { applyGuidedPlan, object, text } from '../training/draft';
import { RunCheck, StartRun, TrainingDraft, useTrainingDraft } from '../training/TrainingDraft';
import { ModelStep } from '../training/steps';
import { GuidedData } from './GuidedData';
import { guidedRecommendationSlots, guidedRewardSlots } from './guided-slots.registry';
import { recipeDraft } from '../rewards/GuidedLink';

const slots = guidedRecommendationSlots.map((slot) => ({ id: slot.id, Page: lazy(slot.load) }));

export const verdictWords = {
  fits: '✓ Fits',
  tight: '⚠ Tight fit',
  does_not_fit: '✕ Won’t fit',
  unknown: 'Needs a check',
} as const;

function processor(plan: Schemas['GuidedPlan']) {
  const resources = object(plan.submission?.resources);
  const roles = resources.roles;
  const trainer = Array.isArray(roles) && roles.map(object).find((role) => role.role === 'trainer');
  return trainer ? (trainer.gpu_count ? 'Graphics processor' : 'Main processor') : '';
}

function Guide() {
  const { project, draft, onChange, checked } = useTrainingDraft();
  const [step, setStep] = useState(1);
  const [reward, setReward] = useState('');
  const [machinePlans, setMachinePlans] = useState<Schemas['GuidedPlan'][]>([]);
  const [changing, change] = useState(false);
  const [pendingPlan, setPendingPlan] = useState<Schemas['GuidedPlan']>();
  const heading = useRef<HTMLHeadingElement>(null);
  function go(next: number) {
    if (next === 2) setReward('');
    setStep(next);
    requestAnimationFrame(() => heading.current?.focus());
  }
  const guided = object(draft.guided);
  const goal = getGoal(text(guided.goal));
  const needsReward = guidedRewardSlots.some((slot) => slot.goalId === goal?.id);
  const dataset = text(
    Array.isArray(draft.dataset_version_ids) ? draft.dataset_version_ids[0] : undefined,
  );
  const model = text(draft.base_model_version_id);
  const parentModel = text(draft.model);
  const waitingForVersion = (needsReward || !!parentModel) && !model;
  const query = useQuery({
    queryKey: ['guided plans', project, goal?.id, dataset, parentModel, model],
    enabled: step === 3 && !!goal && !!dataset && !waitingForVersion,
    queryFn: ({ signal }) =>
      mrl().POST('/api/v1/guided/plan', {
        signal,
        body: {
          project_id: project,
          goal_id: goal?.id ?? '',
          data: { dataset_version_id: dataset },
          base_model_version_id: model || undefined,
        },
      }),
  });
  function settings(plan: Schemas['GuidedPlan']) {
    return needsReward ? recipeDraft(plan, model, dataset, reward) : plan.submission;
  }
  const options = (waitingForVersion ? [] : (query.data?.plans ?? [])).map((plan) =>
    needsReward && !plan.submission && settings(plan)
      ? {
          ...plan,
          verdict: 'unknown' as const,
          fix: 'The planner checked this machine without a reward. Check again with your selected version before starting.',
        }
      : plan,
  );
  function choose(plan: Schemas['GuidedPlan'], keepSettings: boolean) {
    const candidate = settings(plan);
    if (waitingForVersion || !candidate) return;
    onChange(applyGuidedPlan(draft, candidate, keepSettings));
    setPendingPlan(undefined);
    setMachinePlans(options.filter((item) => item.recipe_id === plan.recipe_id));
    go(4);
  }
  const title = [
    'What should your model learn?',
    'Choose examples to learn from',
    'Choose a training plan',
    'Check your machine',
    'Start training',
  ][step - 1];
  return (
    <>
      <PageHeader
        title="Guided training"
        actions={
          <a className="text-accent underline" href="#/runs/new">
            Use Advanced training
          </a>
        }
      />
      <section className={panel}>
        <h2 ref={heading} tabIndex={-1} className="text-xl font-semibold">
          {title}
        </h2>
        {step === 1 && (
          <div className="grid gap-3 md:grid-cols-2">
            {catalog.goals.map((card) => (
              <button
                key={card.id}
                type="button"
                className="grid gap-2 rounded-lg border border-border p-4 text-left hover:border-accent focus-visible:outline-2 focus-visible:outline-accent"
                onClick={() => {
                  onChange({
                    ...draft,
                    guided: {
                      ...guided,
                      goal: card.id,
                      source:
                        guided.goal === card.id ? text(guided.source) || 'existing' : 'existing',
                    },
                  });
                  go(2);
                }}
              >
                <span className="font-semibold">{card.title}</span>
                <span>{card.summary}</span>
              </button>
            ))}
          </div>
        )}
        {step === 2 && goal && (
          <>
            <GuidedData key={goal.id} goal={goal} onRewardReady={setReward} />
            <div>
              <Button
                disabled={!dataset || (needsReward && !reward)}
                onClick={() => {
                  go(3);
                }}
              >
                Find a training plan
              </Button>
            </div>
          </>
        )}
        {step === 3 && (
          <>
            {query.isFetching && <p role="status">Finding plans for your machines…</p>}
            <Failure error={waitingForVersion ? undefined : query.error} />
            {!waitingForVersion && query.isError && (
              <div>
                <Button onClick={() => void query.refetch()}>Check again</Button>
              </div>
            )}
            <details open={needsReward || undefined}>
              <summary>Choose a starting model</summary>
              <ModelStep
                fullWeightsOnly
                draft={draft}
                onChange={(next) => {
                  setPendingPlan(undefined);
                  onChange(next);
                }}
                level="beginner"
              />
            </details>
            {waitingForVersion && <p>Choose a ready model version to see plans.</p>}
            {(changing ? options : options.slice(0, 1)).map((plan, index) => (
              <article className="grid gap-2 rounded border border-border p-4" key={index}>
                <h3 className="font-semibold">{plan.title}</h3>
                <p>{plan.explanation}</p>
                <p>
                  <strong>{plan.machine}</strong> · {verdictWords[plan.verdict]}
                </p>
                {processor(plan) && <p>{processor(plan)}</p>}
                <p>{plan.fix}</p>
                {plan.model_size_billions && (
                  <p>
                    Suggested size: {plan.model_size_billions.min}–{plan.model_size_billions.max}{' '}
                    billion{' '}
                    <abbr title={getTerm('parameter')?.plain ?? 'Values the model learns'}>
                      parameters
                    </abbr>
                  </p>
                )}
                {plan.minutes && (
                  <p>
                    About {Math.ceil(plan.minutes.min)}–{Math.ceil(plan.minutes.max)} minutes
                  </p>
                )}
                {plan.download_gb && (
                  <p>
                    Setup download estimate: {plan.download_gb.min}–{plan.download_gb.max} GB
                  </p>
                )}
                {!plan.verified && <small>Hardware figures are estimates.</small>}
                {!plan.node_id && (
                  <a className="text-accent underline" href="#/machines">
                    Connect a machine
                  </a>
                )}
                {settings(plan) && (
                  <div>
                    <Button
                      onClick={() => {
                        if (draft.algorithm_id || draft.resources) setPendingPlan(plan);
                        else choose(plan, false);
                      }}
                    >
                      Use this plan
                    </Button>
                  </div>
                )}
              </article>
            ))}
            {options.length > 0 && (
              <div>
                <Button
                  variant="secondary"
                  onClick={() => {
                    change(!changing);
                  }}
                >
                  {changing ? 'Show recommendation' : 'Change plan'}
                </Button>
              </div>
            )}
            <Dialog
              open={!!pendingPlan}
              onClose={() => {
                setPendingPlan(undefined);
              }}
              title="Keep your settings or apply this plan?"
            >
              {pendingPlan && (
                <div className="grid gap-3">
                  <p>
                    {pendingPlan.title} on {pendingPlan.machine} ({processor(pendingPlan)}).
                    Applying this plan can change your method, engine, and machine settings.
                  </p>
                  <div className="flex flex-wrap gap-2">
                    <Button
                      onClick={() => {
                        choose(pendingPlan, true);
                      }}
                    >
                      Keep my settings
                    </Button>
                    <Button
                      variant="secondary"
                      onClick={() => {
                        choose(pendingPlan, false);
                      }}
                    >
                      Apply this plan
                    </Button>
                  </div>
                </div>
              )}
            </Dialog>
            {slots.map(({ id, Page }) => (
              <Suspense key={id}>
                <Page projectId={project} goalId={goal?.id ?? ''} />
              </Suspense>
            ))}
          </>
        )}
        {step === 4 && (
          <>
            {(!needsReward || !checked) && (
              <>
                <p>
                  These recommendations use the suggested settings. Check your current settings
                  below before starting.
                </p>
                <ul className="grid gap-2">
                  {machinePlans.map((plan, index) => (
                    <li key={index}>
                      <strong>
                        {verdictWords[plan.verdict]} · {plan.machine}
                      </strong>
                      <p>{plan.fix}</p>
                    </li>
                  ))}
                </ul>
              </>
            )}
            <RunCheck />
            <div>
              <Button
                onClick={() => {
                  go(5);
                }}
              >
                Review and start
              </Button>
            </div>
          </>
        )}
        {step === 5 && <StartRun guided />}
        {step > 1 && (
          <div>
            <Button
              variant="secondary"
              onClick={() => {
                setPendingPlan(undefined);
                go(step - 1);
              }}
            >
              Back
            </Button>
          </div>
        )}
      </section>
    </>
  );
}

export default function GuidedPage() {
  return (
    <Project>
      {(project) => (
        <TrainingDraft key={project} project={project}>
          <Guide />
        </TrainingDraft>
      )}
    </Project>
  );
}
