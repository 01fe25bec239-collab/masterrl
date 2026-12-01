import {
  createHashHistory,
  createRoute,
  createRouter,
  lazyRouteComponent,
  type RouterHistory,
} from '@tanstack/react-router';
import { indexRoute } from '../routes/index';
import { runRoute } from '../routes/run';
import { rootRoute } from '../routes/__root';
import { crashReportRoute } from '../routes/settings/crash';
import { welcomeRoute } from '../routes/welcome';
import type { NavEntry } from './nav.registry';
import { type PageRoute, pageRoutes } from './routes.registry';
import { SettingsPage } from './pages';

const settingsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/settings',
  component: SettingsPage,
});

/**
 * Routes: home, settings, one per nav entry and one per page route. Hash history, because the desktop app serves
 * pages from `app://app/index.html`, where path-based URLs do not exist.
 */
export function createAppRouter(
  nav: readonly NavEntry[],
  history: RouterHistory = createHashHistory(),
  extra: readonly PageRoute[] = pageRoutes,
) {
  const pages = [...nav, ...extra].map((entry) =>
    createRoute({
      getParentRoute: () => rootRoute,
      path: entry.path,
      component: lazyRouteComponent(entry.load),
    }),
  );
  return createRouter({
    routeTree: rootRoute.addChildren([
      indexRoute,
      runRoute,
      settingsRoute,
      welcomeRoute,
      crashReportRoute,
      ...pages,
    ]),
    history,
    context: { nav },
    defaultPreload: 'intent',
  });
}

export type AppRouter = ReturnType<typeof createAppRouter>;

declare module '@tanstack/react-router' {
  interface Register {
    router: AppRouter;
  }
}
