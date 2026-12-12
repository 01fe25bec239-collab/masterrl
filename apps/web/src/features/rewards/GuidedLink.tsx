import { useState } from 'react';
import { Button } from '@mrl/ui';
import { getGoal } from '../../../../../guidance/build/index.js';
import { readDraft, writeDraft, object } from '../training/draft';

/** P36 keeps the reward pin when applying a Guided plan. */
export function GuidedLink({ project, version }: { project: string; version: string }) {
  const [error, failed] = useState(false);
  const goal = getGoal('checkable-answers');
  if (!goal?.recipes.includes('grpo-verifiable')) return null;
  return (
    <div className="grid justify-items-start gap-2">
      <p>
        Use this reward in your project’s training draft. In Guided training choose “{goal.title}”
        and apply the GRPO plan.
      </p>
      <Button
        variant="primary"
        onClick={() => {
          try {
            const draft = readDraft(localStorage, project);
            writeDraft(localStorage, project, {
              ...draft,
              reward_version_id: version,
              guided: { ...object(draft.guided), goal: goal.id, source: 'existing' },
            });
            window.location.hash = '#/guided';
          } catch {
            failed(true);
          }
        }}
      >
        Get better at checkable answers
      </Button>
      {error && (
        <p role="alert">
          The training draft could not be saved. Allow local storage and try again.
        </p>
      )}
    </div>
  );
}
