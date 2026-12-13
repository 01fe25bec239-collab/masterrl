import type { Schemas } from '../../app/session';
import { linkClass, recordHref } from '../models/registry-ui';
export default function VersionLink({ version }: { version: Schemas['ModelVersionInfo'] }) {
  return (
    <a className={linkClass} href={recordHref('weight-lab', version.id)}>
      Inspect weights and try changes
    </a>
  );
}
