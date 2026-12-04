import { lazy, Suspense, useRef, useState } from 'react';
import { Button, LoadingState, PageHeader, Stepper } from '@mrl/ui';
import { Project } from '../models/registry-ui';
import { usePrefs } from '../../app/prefs';
import { ordered } from './draft';
import { TrainingDraft, useTrainingDraft } from './TrainingDraft';
import { wizardSteps } from './wizard-steps.registry';

const steps = ordered(wizardSteps).map((step) => ({ ...step, Page: lazy(step.load) }));

function Advanced() {
  const { draft, onChange } = useTrainingDraft();
  const { mode } = usePrefs();
  const [id, setId] = useState('model');
  const [problem, setProblem] = useState<string>();
  const [done, setDone] = useState<ReadonlySet<string>>(new Set());
  const heading = useRef<HTMLHeadingElement>(null);
  const visible = steps.filter((step) => step.appliesTo?.(draft) ?? true);
  const step = visible.find((entry) => entry.id === id) ?? visible[0];
  const index = step ? visible.indexOf(step) : -1;
  function go(next: string) {
    setId(next);
    setProblem(undefined);
    requestAnimationFrame(() => heading.current?.focus());
  }
  return (
    <>
      <PageHeader
        title="Advanced training"
        actions={
          <a className="text-accent underline" href="#/guided">
            Use Guided training
          </a>
        }
      />
      {step && (
        <section aria-label="New training run" className="grid gap-6 md:grid-cols-[14rem_1fr]">
          <Stepper
            label="Training steps"
            steps={visible.map(({ id, title }) => ({
              id,
              title,
              status: id === step.id ? 'current' : done.has(id) ? 'complete' : 'todo',
            }))}
            onSelect={go}
          />
          <div className="grid content-start gap-4">
            <h2 tabIndex={-1} ref={heading} className="text-xl font-semibold">
              {step.title}
            </h2>
            <Suspense fallback={<LoadingState label="Loading training settings" />}>
              <step.Page draft={draft} onChange={onChange} level={mode} />
            </Suspense>
            {problem && <p role="alert">{problem}</p>}
            <div className="flex gap-3">
              {index > 0 && (
                <Button
                  variant="secondary"
                  onClick={() => {
                    const previous = visible[index - 1];
                    if (previous) go(previous.id);
                  }}
                >
                  Back
                </Button>
              )}
              {index < visible.length - 1 && (
                <Button
                  onClick={() => {
                    const message = step.validate?.(draft);
                    const next = visible[index + 1];
                    if (message) setProblem(message);
                    else if (next) {
                      setDone(new Set(done).add(step.id));
                      go(next.id);
                    }
                  }}
                >
                  Next
                </Button>
              )}
            </div>
          </div>
        </section>
      )}
    </>
  );
}

export default function AdvancedPage() {
  return (
    <Project>
      {(project) => (
        <TrainingDraft key={project} project={project}>
          <Advanced />
        </TrainingDraft>
      )}
    </Project>
  );
}
