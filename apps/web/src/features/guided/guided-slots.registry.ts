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
];
