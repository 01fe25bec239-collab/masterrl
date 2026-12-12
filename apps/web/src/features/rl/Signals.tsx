import { useEffect } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Button } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { Failure, linkClass } from '../models/registry-ui';
import { control } from '../providers/shared';
import { useRewards } from '../rewards/Studio';
import { object, text } from '../training/draft';
import { RunCheck, useTrainingDraft } from '../training/TrainingDraft';
import type { WizardStepProps } from '../training/wizard-steps.registry';

/** The selected version must still be ready and match the training method's input. */
export function acceptsDataset(
  id: string,
  data?: Pick<Schemas['DatasetVersionInfo'], 'id' | 'state' | 'schema_id'>,
) {
  return !!id && data?.id === id && data.state === 'READY' && data.schema_id === 'rl.prompt.v1';
}

export default function Signals({ draft, onChange }: WizardStepProps) {
  const { project } = useTrainingDraft();
  const rewards = useRewards(project);
  const datasets = draft.dataset_version_ids;
  const dsv = Array.isArray(datasets) && datasets.length === 1 ? text(datasets[0]) : '';
  const dataset = useQuery({
    queryKey: ['signal dataset', project, dsv],
    enabled: !!dsv,
    staleTime: 0,
    queryFn: ({ signal }) => mrl().GET('/api/v1/dataset-versions/{dsv}', { path: { dsv }, signal }),
  });
  const published =
    rewards.data?.pages.flatMap((page) =>
      page.items
        .filter((policy) => policy.project_id === project)
        .flatMap((policy) =>
          policy.versions
            .filter((version) => version.state === 'PUBLISHED')
            .map((version) => ({
              id: version.id,
              name: policy.name + ' · Version ' + String(version.version_no),
            })),
        ),
    ) ?? [];
  const selected = text(draft.reward_version_id);
  const active = published.some((v) => v.id === selected);
  const ready =
    dataset.isSuccess &&
    acceptsDataset(dsv, dataset.data) &&
    !dataset.isFetching &&
    rewards.isSuccess &&
    !rewards.isFetching;
  const guided = object(draft.guided);
  // A persisted draft may refer to a retired policy or dataset.
  const invalid =
    dataset.isError ||
    rewards.isError ||
    (dataset.isSuccess && !acceptsDataset(dsv, dataset.data)) ||
    (rewards.isSuccess && !rewards.hasNextPage && !active);
  useEffect(() => {
    if (invalid && guided.signals) onChange({ ...draft, guided: { ...guided, signals: null } });
  }, [invalid, guided, draft, onChange]);
  const choose = (id: string) => {
    onChange({
      ...draft,
      reward_version_id: id || null,
      guided: { ...guided, signals: id ? [dsv, id] : null },
    });
  };
  return (
    <div className="grid gap-3">
      <p>Give higher scores to better answers. Choose a policy that has passed its tests.</p>
      <Failure error={dataset.error ?? rewards.error} />
      {dataset.isLoading && <p role="status">Checking your dataset…</p>}
      {acceptsDataset(dsv, dataset.data) ? (
        <p>Ready · Prompt and reference answers (rl.prompt.v1)</p>
      ) : (
        !dataset.isLoading && (
          <p role="alert">
            Return to Dataset and choose one ready prompt dataset (rl.prompt.v1).{' '}
            {dataset.data && 'This version uses ' + dataset.data.schema_id + '.'}
          </p>
        )
      )}
      <label>
        Published reward version
        <select
          className={control}
          disabled={!ready}
          value={active ? selected : ''}
          onChange={(e) => {
            choose(e.target.value);
          }}
        >
          <option value="">Choose a version</option>
          {published.map((v) => (
            <option key={v.id} value={v.id}>
              {v.name}
            </option>
          ))}
        </select>
      </label>
      {rewards.hasNextPage && (
        <Button onClick={() => void rewards.fetchNextPage()}>More policies</Button>
      )}
      {selected && !active && !rewards.isFetching && (
        <p>Load more policies or choose a published version in this project.</p>
      )}
      {rewards.isSuccess && !rewards.hasNextPage && !published.length && (
        <p>Publish a policy before training.</p>
      )}
      <a href="#/rewards" className={linkClass}>
        Open Reward Studio
      </a>
      {ready && active && (
        <>
          {(!Array.isArray(guided.signals) ||
            guided.signals[0] !== dsv ||
            guided.signals[1] !== selected) && (
            <Button
              onClick={() => {
                choose(selected);
              }}
            >
              Use this version with this dataset
            </Button>
          )}
          <RunCheck />
        </>
      )}
    </div>
  );
}
