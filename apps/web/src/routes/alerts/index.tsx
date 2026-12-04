import { PageHeader } from '@mrl/ui';
import { AlertList } from '../../features/alerts/AlertList';

/** Alerts visible to the current user, including machine and training warnings. */
export default function AlertsPage() {
  return (
    <section aria-label="Alert centre" className="flex flex-col gap-4">
      <PageHeader
        title="Alerts"
        description="Check what needs attention on your machines and training runs."
      />
      <AlertList />
    </section>
  );
}
