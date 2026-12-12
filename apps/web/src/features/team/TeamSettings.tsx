import { Link } from '@tanstack/react-router';
import { linkClass } from '../models/registry-ui';

export default function TeamSettings() {
  return (
    <Link to="/team" className={linkClass}>
      Open team settings
    </Link>
  );
}
