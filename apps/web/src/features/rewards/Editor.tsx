import { GuidedLink } from './GuidedLink';
import { useLayoutEffect, useRef, useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Button, type JsonObject } from '@mrl/ui';
import { ProblemError } from '@mrl/api-client';
import { mrl, type Schemas } from '../../app/session';
import { Failure, panel } from '../models/registry-ui';
import { submitReward } from './submission';
import { control, useNotice } from '../providers/shared';
import { text } from '../training/draft';
import { ArtifactField } from './ArtifactField';
import { widgetFor } from './components.registry';
import {
  addComponent,
  custom,
  customRef,
  judgeRef,
  mathRef,
  payload,
  sampleCase,
  type CatalogItem,
  type Draft,
  type TestCase,
} from './model';
import { Reports } from './Reports';

function Cases({ cases, onChange }: { cases: TestCase[]; onChange: (cases: TestCase[]) => void }) {
  return (
    <section className={panel}>
      <h2 className="text-xl font-semibold">Test cases</h2>
      <p>
        Give a known answer and the score it should earn. Use JSON for the reference, such as "5"
        for text or 5 for a number.
      </p>
      {cases.map((c, i) => {
        function change(patch: Partial<TestCase>) {
          onChange(cases.map((value, j) => (i === j ? { ...c, ...patch } : value)));
        }
        const sample = (next: JsonObject) => {
          change({ sample: { ...c.sample, ...next } });
        };
        return (
          <fieldset key={i} className="grid min-w-0 gap-3 border-t border-border pt-3">
            <legend>Case {i + 1}</legend>
            <label>
              Case name
              <input
                className={control}
                value={c.name}
                onChange={(e) => {
                  change({ name: e.target.value });
                }}
              />
            </label>
            <div className="grid gap-3 md:grid-cols-2">
              <label>
                Prompt
                <textarea
                  className={control}
                  value={text(c.sample.prompt)}
                  onChange={(e) => {
                    sample({ prompt: e.target.value });
                  }}
                />
              </label>
              <label>
                Model answer
                <textarea
                  className={control}
                  value={text(c.sample.completion)}
                  onChange={(e) => {
                    sample({ completion: e.target.value });
                  }}
                />
              </label>
              <label>
                Reference answer (JSON)
                <textarea
                  className={control}
                  value={c.reference}
                  onChange={(e) => {
                    change({ reference: e.target.value });
                  }}
                />
              </label>
              <label>
                Expected score or checks (JSON)
                <textarea
                  className={control}
                  value={c.expected}
                  onChange={(e) => {
                    change({ expected: e.target.value });
                  }}
                />
              </label>
            </div>
            <details>
              <summary>Token count and component checks</summary>
              <label>
                Answer tokens
                <input
                  type="number"
                  min="0"
                  className={control}
                  value={Number(c.sample.completion_token_count ?? 0)}
                  onChange={(e) => {
                    sample({ completion_token_count: e.target.valueAsNumber || 0 });
                  }}
                />
              </label>
              <p>
                Use null to expect a masked answer. To check a component, enter an object such as{' '}
                <code>{'{"components":{"math.verify":1}}'}</code> in the expected score field.
              </p>
            </details>
            <div>
              <Button
                onClick={() => {
                  onChange(cases.filter((_, j) => j !== i));
                }}
              >
                Remove case {i + 1}
              </Button>
            </div>
          </fieldset>
        );
      })}
      <div>
        <Button
          onClick={() => {
            onChange([...cases, { ...sampleCase(), name: 'Case ' + String(cases.length + 1) }]);
          }}
        >
          Add test case
        </Button>
      </div>
    </section>
  );
}

interface Props {
  definition: Schemas['RewardDefinition'];
  version?: Schemas['RewardVersion'];
  saved: Draft;
  catalog: CatalogItem[];
  select: (id: string) => void;
}

function invalidField(group: HTMLFieldSetElement | null) {
  return group?.querySelector<HTMLInputElement | HTMLTextAreaElement>(
    'input:invalid, textarea:invalid',
  );
}

export function Editor({ definition, version, catalog, saved, select }: Props) {
  const project = definition.project_id;
  const [draft, set] = useState(saved);
  const [choice, choose] = useState(mathRef);
  const group = useRef<HTMLFieldSetElement>(null);
  const [revision, reset] = useState(0);
  const items = draft.policy.spec.components;
  const hasCode = items.some((c) => custom(c.use));
  const update = (components: typeof items) => {
    set({
      ...draft,
      code: components.some((c) => custom(c.use)) ? draft.code : '',
      policy: { ...draft.policy, spec: { ...draft.policy.spec, components } },
    });
  };
  const [invalid, setInvalid] = useState(false);
  const contentChanged = JSON.stringify({ ...saved, notes: draft.notes }) !== JSON.stringify(draft);
  const changed = invalid || contentChanged || saved.notes !== draft.notes;
  // Removing an invalid field does not fire a change event.
  useLayoutEffect(() => {
    if (invalid) setInvalid(!!invalidField(group.current));
  }, [draft, invalid]);
  const judge = items.find((c) => c.use === judgeRef);
  const provider = text(judge?.params?.provider_id);
  const notice = useNotice(provider, 'judge_rewards');
  const query = useQueryClient();
  const entry = (ref: string) => catalog.find((c) => c.ref === ref);
  const save = useMutation({
    mutationFn: async () => {
      const body = payload(draft, catalog);
      if (judge) {
        const [providers, result] = await Promise.all([
          mrl().GET('/api/v1/projects/{prj}/providers', { path: { prj: project } }),
          notice.refetch({ throwOnError: true }),
        ]);
        if (
          !providers.items.some((p) => p.id === provider && p.project_id === project) ||
          result.data?.provider_id !== provider ||
          result.data.use !== 'judge_rewards' ||
          result.data.blocked ||
          result.data.notices.some((n) => !n.acknowledged)
        )
          throw new Error('Choose a provider in this project and accept all required notices.');
      }
      const receipt = await submitReward(
        'reward version:' + definition.id,
        body,
        (headers, client) =>
          client.POST('/api/v1/rewards/{rwd}/versions', {
            path: { rwd: definition.id },
            body,
            headers,
          }),
      );
      await receipt.acknowledge?.();
      return receipt.value;
    },
    onSettled: () => query.invalidateQueries({ queryKey: ['rewards', project] }),
  });
  const action = useMutation({
    mutationFn: async (kind: 'publish' | 'deprecate') => {
      if (!version) throw new Error('Choose a saved version first.');
      const path = { rwdv: version.id };
      const receipt = await submitReward('reward ' + kind, path, (headers, client) =>
        kind === 'publish'
          ? client.POST('/api/v1/reward-versions/{rwdv}:publish', { path, headers })
          : client.POST('/api/v1/reward-versions/{rwdv}:deprecate', { path, headers }),
      );
      await receipt.acknowledge?.();
    },
    onSettled: async () => {
      await Promise.all([
        query.invalidateQueries({ queryKey: ['rewards', project] }),
        query.invalidateQueries({ queryKey: ['reward version', version?.id] }),
      ]);
    },
  });
  const blocked =
    !!judge &&
    (!provider ||
      notice.isError ||
      notice.isFetching ||
      notice.data?.provider_id !== provider ||
      notice.data.use !== 'judge_rewards' ||
      notice.data.blocked ||
      notice.data.notices.some((n) => !n.acknowledged));
  const choices = [
    ...catalog.filter((c) => c.listed).map((c) => c.ref),
    customRef,
    ...(judge ? [] : [judgeRef]),
  ];
  const current = choices.includes(choice) ? choice : (choices[0] ?? customRef);
  const judgeError =
    save.error instanceof ProblemError &&
    save.error.problem.errors?.find((e) => e.code === 'MRL-RWD-290');
  return (
    <div className="grid min-w-0 gap-5">
      <fieldset
        disabled={save.isPending || action.isPending}
        ref={group}
        onChange={() => {
          setInvalid(!!invalidField(group.current));
        }}
        className="grid min-w-0 gap-5"
      >
        <legend className="sr-only">Edit reward policy</legend>
        <section className={panel}>
          <h2 className="text-xl font-semibold">Scoring rules</h2>
          <p>
            Each weight multiplies its component score. New policies add these scores together. New
            policies stop the batch if a score fails or times out. Saving changes creates a separate
            version.
          </p>
          {items.map((item, i) => {
            const widget = widgetFor(item.use);
            const Widget = widget.editor;
            const row = entry(item.use);
            const change = (value: typeof item) => {
              update(items.map((c, j) => (i === j ? value : c)));
            };
            return (
              <article
                key={item.id + ':' + String(revision)}
                className="grid min-w-0 gap-3 border-t border-border pt-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <h3 className="font-semibold">
                    {widget.title} · {item.id}
                  </h3>
                  <Button
                    onClick={() => {
                      update(items.filter((_, j) => i !== j));
                    }}
                  >
                    Remove {item.id}
                  </Button>
                </div>
                <p>{widget.explain(row)}</p>
                <label className="max-w-xs">
                  Weight for {item.id}
                  <input
                    className={control}
                    type="number"
                    step="any"
                    value={Number.isFinite(item.weight) ? item.weight : ''}
                    onChange={(e) => {
                      change({ ...item, weight: e.target.valueAsNumber });
                    }}
                  />
                </label>
                <Widget item={item} project={project} entry={row} onChange={change} />
              </article>
            );
          })}
          <div className="flex flex-wrap items-end gap-3">
            <label className="grow">
              Component
              <select
                className={control}
                value={current}
                onChange={(e) => {
                  choose(e.target.value);
                }}
              >
                {choices.map((ref) => (
                  <option key={ref} value={ref}>
                    {widgetFor(ref).title} · {ref}
                  </option>
                ))}
              </select>
            </label>
            <Button
              onClick={() => {
                update([...items, addComponent(items, current, entry(current)?.param_schema)]);
              }}
            >
              Add component
            </Button>
          </div>
          {hasCode && (
            <ArtifactField
              key={revision}
              code
              project={project}
              value={draft.code}
              onChange={(code) => {
                set((latest) => ({ ...latest, code }));
              }}
            />
          )}
        </section>
        <Cases
          cases={draft.cases}
          onChange={(cases) => {
            set({ ...draft, cases });
          }}
        />
        <label>
          Version notes
          <textarea
            className={control}
            value={draft.notes}
            onChange={(e) => {
              set({ ...draft, notes: e.target.value });
            }}
          />
        </label>
        {version && !contentChanged && !invalid && saved.notes !== draft.notes && (
          <p role="status">
            Notes alone cannot create a new version. Change the policy or a test case to save these
            notes.
          </p>
        )}
        {save.data && save.data.notes !== draft.notes && (
          <p role="alert">
            This version already exists with different notes. Your edits are still here. Change the
            policy or a test case to save a new version.
          </p>
        )}
        <div className="flex flex-wrap gap-3">
          <Button
            variant="primary"
            disabled={blocked || invalid || !contentChanged || !items.length}
            onClick={() => {
              const field = invalidField(group.current);
              if (field) {
                field.reportValidity();
                return;
              }
              save.mutate(undefined, {
                onSuccess: (v) => {
                  if (v.notes !== draft.notes) return;
                  if (v.id === version?.id) set(saved);
                  else select(v.id);
                },
              });
            }}
          >
            {judge ? 'Publish judge policy' : version ? 'Save new version' : 'Save version'}
          </Button>
          {changed && (
            <Button
              onClick={() => {
                save.reset();
                setInvalid(false);
                reset(revision + 1);
                set(saved);
              }}
            >
              Discard edits
            </Button>
          )}
        </div>
        {blocked && <p>Choose a judge provider and accept its notices before publishing.</p>}
        {judgeError && (
          <p role="alert">
            {judgeError.code} · {judgeError.message}
          </p>
        )}
        <Failure error={save.error} />
      </fieldset>
      {version && (
        <>
          <Reports
            version={version}
            versions={definition.versions}
            dirty={changed}
            draft={draft}
            saved={saved}
            catalog={catalog}
          />
          <section className={panel}>
            <h2 className="text-xl font-semibold">Release version {version.version_no}</h2>
            {version.state === 'DEPRECATED' ? (
              <p>This version is no longer available for new runs.</p>
            ) : version.state === 'PUBLISHED' ? (
              <>
                <p>Published · Use this version in the Signals step of Advanced training.</p>
                {items.length > 0 &&
                  items.every((c) => entry(c.use)?.kind === 'builtin') &&
                  !changed && <GuidedLink project={project} version={version.id} />}
                <details>
                  <summary>Retire this version</summary>
                  <p>New runs will no longer be able to choose it.</p>
                  <Button
                    disabled={action.isPending || changed}
                    onClick={() => {
                      action.mutate('deprecate');
                    }}
                  >
                    Deprecate version
                  </Button>
                </details>
              </>
            ) : (
              <>
                {version.publishable.reasons.map((reason) => (
                  <p key={reason}>{reason}</p>
                ))}
                <div>
                  <Button
                    variant="primary"
                    disabled={changed || !!judge || !version.publishable.ok || action.isPending}
                    onClick={() => {
                      action.mutate('publish');
                    }}
                  >
                    Publish version
                  </Button>
                </div>
              </>
            )}
            <Failure error={action.error} />
          </section>
        </>
      )}
    </div>
  );
}
