import type { ComponentType } from 'react';

/** A replacement for the completed Guided run's Samples and Evaluations links. */
export interface GuidedTrySlot {
  id: string;
  load: () => Promise<{ default: ComponentType<{ runId: string }> }>;
}

/** An addition to the Guided plan screen for the current project and goal. */
export interface GuidedRecommendationSlot {
  id: string;
  load: () => Promise<{ default: ComponentType<{ projectId: string; goalId: string }> }>;
}

export const guidedTrySlots: readonly GuidedTrySlot[] = [
  // <mrl:entries P45> Try your model entries go right below this line.
  { id: 'playground', load: () => import('../playground/TryModel') },
];

export const guidedRecommendationSlots: readonly GuidedRecommendationSlot[] = [
  // <mrl:entries P49> Recommendation entries go right below this line.
  { id: 'weight-lab', load: () => import('../weightlab/Recommendation') },
];

/** Goals that need a published reward before choosing a plan. */
export const guidedRewardSlots: readonly {
  goalId: string;
  load: () => Promise<{ default: ComponentType<{ onReady: (version: string) => void }> }>;
}[] = [
  {
    goalId: 'checkable-answers',
    load: () => import('../rl/Signals').then((m) => ({ default: m.GuidedSignals })),
  },
];
