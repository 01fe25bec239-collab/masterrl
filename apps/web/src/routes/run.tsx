import { createRoute, lazyRouteComponent } from '@tanstack/react-router';
import { rootRoute } from './__root';

export const runRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/runs/$runId',
  validateSearch: (search: Record<string, unknown>): { tab?: string; guided?: 1 } => ({
    ...(typeof search.tab === 'string' ? { tab: search.tab } : {}),
    ...(search.guided === 1 || search.guided === '1' ? { guided: 1 } : {}),
  }),
  component: lazyRouteComponent(() => import('../features/runs/RunPage')),
});
