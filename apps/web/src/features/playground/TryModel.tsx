import { linkClass, recordHref } from '../models/registry-ui';

export default function TryModel({ runId }: { runId: string }) {
  return (
    <a className={linkClass} href={recordHref('playground', runId)}>
      Try your model
    </a>
  );
}
