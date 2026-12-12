import { useNavigate, useRouterState } from '@tanstack/react-router';
import { useEffect } from 'react';
import { useDesktopState } from './desktop-state';

/** Screens shown even before onboarding is finished. */
const ALWAYS_OPEN = ['/welcome', '/settings/crash/'];

/** Sends a first run (or one that stopped half-way) to the onboarding screens. */
export function FirstRunRedirect() {
  const state = useDesktopState();
  const path = useRouterState({ select: (s) => s.location.pathname });
  const navigate = useNavigate();
  const step = state.data?.onboarding.completed_at ? 'done' : state.data?.onboarding.step;

  useEffect(() => {
    if (!step) return;
    const key = 'team.pending-invite';
    if (step === 'done') {
      const pending = sessionStorage.getItem(key);
      if (path === '/' && pending?.startsWith('/team/join/')) {
        sessionStorage.removeItem(key);
        void navigate({ to: pending, replace: true });
      } else if (path.startsWith('/team/join/')) sessionStorage.removeItem(key);
      return;
    }
    if (path.startsWith('/team/join/')) sessionStorage.setItem(key, path);
    if (ALWAYS_OPEN.some((p) => path.startsWith(p))) return;
    void navigate({ to: '/welcome' });
  }, [step, path, navigate]);
  return null;
}
