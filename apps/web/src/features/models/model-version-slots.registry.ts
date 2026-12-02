import type { ComponentType } from 'react';
/** Actions contributed to a model version by promotion and Weight Lab. */
export interface ModelVersionSlot {
  id: string;
  label: string;
  load: () => Promise<{ default: ComponentType<{ modelVersionId: string }> }>;
}
export const modelVersionSlots: readonly ModelVersionSlot[] = [
  // <mrl:entries P32>
  // <mrl:entries P49>
];
