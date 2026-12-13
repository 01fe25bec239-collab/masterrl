import { useQuery } from '@tanstack/react-query';
import { Button, HashLabel } from '@mrl/ui';
import { mrl } from '../../../app/session';
import { control } from '../../providers/shared';
import type { WidgetProps } from '../components.registry';

async function manifest(mv: string) {
  const version = await mrl().GET('/api/v1/model-versions/{mv}', { path: { mv } });
  const files = version.files;
  if (
    version.id !== mv ||
    version.state !== 'READY' ||
    !files?.some((f) => f.path === 'preference.json')
  )
    throw new Error('Choose a ready reward model.');
  // Match P26 list_hash, including byte order for non-ASCII file names.
  const encoder = new TextEncoder();
  const lines = files.map((f) => encoder.encode(f.path + '\0' + f.sha256 + '\n'));
  lines.sort((a, b) => {
    for (let i = 0; i < Math.min(a.length, b.length); i++)
      if (a[i] !== b[i]) return (a[i] ?? 0) - (b[i] ?? 0);
    return a.length - b.length;
  });
  const bytes = new Uint8Array(lines.reduce((n, line) => n + line.length, 0));
  let offset = 0;
  for (const line of lines) {
    bytes.set(line, offset);
    offset += line.length;
  }
  const hash = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(hash), (b) => b.toString(16).padStart(2, '0')).join('');
}

export function RewardModel({ item, onChange, project }: WidgetProps) {
  const mv = typeof item.params?.model_version_id === 'string' ? item.params.model_version_id : '';
  const pin = useQuery({
    queryKey: ['reward manifest', project, mv],
    queryFn: () => manifest(mv),
    enabled: /^mv_[0-7][0-9A-HJKMNP-TV-Z]{25}$/.test(mv),
    retry: false,
  });
  const hash = pin.data;
  return (
    <>
      <label>
        Reward model version ID
        <input
          className={control}
          value={mv}
          onChange={(e) => {
            onChange({
              ...item,
              params: {
                ...item.params,
                model_version_id: e.target.value.trim(),
                manifest_sha256: '',
              },
            });
          }}
        />
      </label>
      {pin.isError && <p role="alert">Choose a ready reward model from this project.</p>}
      {hash &&
        (item.params?.manifest_sha256 === hash ? (
          <p>
            File list verified <HashLabel hash={hash} />
          </p>
        ) : (
          <Button
            type="button"
            onClick={() => {
              onChange({ ...item, params: { ...item.params, manifest_sha256: hash } });
            }}
          >
            Use this version
          </Button>
        ))}
      <label>
        Limit scores to this distance from zero
        <input
          className={control}
          type="number"
          min={0.000001}
          max={100}
          step="any"
          value={typeof item.params?.clip === 'number' ? item.params.clip : 10}
          onChange={(e) => {
            onChange({ ...item, params: { ...item.params, clip: Number(e.target.value) } });
          }}
        />
      </label>
    </>
  );
}
