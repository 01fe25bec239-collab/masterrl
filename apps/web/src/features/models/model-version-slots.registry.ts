import type { ComponentType } from 'react';
import type { Schemas } from '../../app/session';
/** Actions contributed to a model version by promotion and Weight Lab. */
export interface ModelVersionSlot {
  id: string;
  label: string;
  load: () => Promise<{ default: ComponentType<{ version: Schemas['ModelVersionInfo'] }> }>;
}
export const modelVersionSlots: readonly ModelVersionSlot[] = [
  // <mrl:entries P32>
  { id: 'promotion', label: 'Promotion', load: () => import('../promotion/PromotionPage') },
  // <mrl:entries P49>
  { id: 'weight-lab', label: 'Weight Lab', load: () => import('../weightlab/VersionLink') },
];
