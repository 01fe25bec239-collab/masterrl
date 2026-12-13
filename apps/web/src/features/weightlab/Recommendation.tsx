import { linkClass } from '../models/registry-ui';
export default function Recommendation({ goalId }: { projectId: string; goalId: string }) {
  const suggestion = /compare|reward|judge|prefer|optim/.test(goalId)
    ? 'Try the Experimenter to compare settings against your goal.'
    : /adapt|merge|style/.test(goalId)
      ? 'Try Weight Controls to adjust an adapter without retraining.'
      : 'Try the Inspector to see which weights changed during training.';
  return (
    <aside className="rounded-lg border border-border bg-surface p-4">
      <strong>Recommended</strong> · {suggestion}{' '}
      <a className={linkClass} href="#/weight-lab">
        Open Weight Lab
      </a>
    </aside>
  );
}
