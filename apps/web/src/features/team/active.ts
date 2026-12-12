import type { WorkspaceEntry } from '../workspaces/workspace-sources.registry';
import type { Schemas } from '../../app/session';

let open: Schemas['TeamIdentity'] | undefined;

export function setActive(team?: Schemas['TeamIdentity']) {
  open = team;
}

export function activeEntries(): WorkspaceEntry[] {
  return open
    ? [
        {
          id: 'active:' + open.org,
          name: open.name,
          detail: 'Viewing the team queue and GPU use as ' + open.role,
          current: true,
          address: open.address,
        },
      ]
    : [];
}
