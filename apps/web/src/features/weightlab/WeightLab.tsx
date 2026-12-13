import { useQuery } from '@tanstack/react-query';
import { useState } from 'react';
import { PageHeader, Button } from '@mrl/ui';
import { mrl } from '../../app/session';
import { Project, Failure, useRegistryId, linkClass } from '../models/registry-ui';
import { control } from '../providers/shared';
import Inspector from './Inspector';
import Controls from './Controls';
import Experimenter from '../experimenter/Experimenter';

export type Version = {
  id: string;
  name: string;
  seq: number;
  kind: string | null;
  base: string | null;
  stage: string;
  state: string;
};
export const label = (v: Version) => v.name + ' · v' + String(v.seq);

function Workspace({ prj, initial }: { prj: string; initial: string }) {
  const [tab, setTab] = useState('Inspector');
  const [selected, setSelected] = useState(initial);
  const versions = useQuery({
    queryKey: ['weight-lab', prj],
    queryFn: async () =>
      (await mrl().GET('/api/v1/projects/{prj}/weight-lab', { path: { prj } })) as unknown as {
        versions: Version[];
      },
    refetchInterval: 5000,
  });
  const list = versions.data?.versions ?? [];
  const ready = list.filter((v) => v.state === 'READY');
  const version = ready.find((v) => v.id === selected) ?? ready[0];
  return (
    <div className="grid min-w-0 gap-5">
      <div role="group" aria-label="Weight Lab views" className="flex flex-wrap gap-2">
        {['Inspector', 'Controls', 'Experimenter'].map((name) => (
          <Button
            key={name}
            aria-pressed={tab === name}
            onClick={() => {
              if (version) setSelected(version.id);
              setTab(name);
            }}
          >
            {name}
          </Button>
        ))}
      </div>
      <Failure error={versions.error} />
      {version && (
        <label>
          Model version
          <select
            className={control}
            value={version.id}
            onChange={(e) => {
              setSelected(e.target.value);
            }}
          >
            {ready.map((v) => (
              <option key={v.id} value={v.id}>
                {label(v)}
              </option>
            ))}
          </select>
        </label>
      )}
      {!version && versions.isSuccess && (
        <p>
          Start with a ready model.{' '}
          <a className={linkClass} href="#/models">
            Open Models
          </a>
        </p>
      )}
      {version && tab === 'Inspector' && <Inspector key={version.id} prj={prj} version={version} />}
      {version && tab === 'Controls' && (
        <Controls
          key={version.id}
          prj={prj}
          version={version}
          list={list}
          refresh={() => void versions.refetch()}
        />
      )}
      {tab === 'Experimenter' && <Experimenter prj={prj} versions={ready} selected={version} />}
    </div>
  );
}

export default function WeightLab() {
  const initial = useRegistryId();
  return (
    <>
      <PageHeader
        title="Weight Lab"
        description="Inspect a version, combine weights or compare experiments. Your originals stay unchanged."
      />
      <Project>{(prj) => <Workspace key={prj + initial} prj={prj} initial={initial} />}</Project>
    </>
  );
}
