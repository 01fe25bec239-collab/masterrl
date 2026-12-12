import { lazy, Suspense, useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Button } from '@mrl/ui';
import type { Goal } from '../../../../../guidance/build/index.js';
import { mrl } from '../../app/session';
import { Failure } from '../models/registry-ui';
import { submitOnce } from '../models/submission';
import { UploadPanel, uploadFile } from '../models/UploadPanel';
import { object, text } from '../training/draft';
import { ProjectPicker } from '../training/Pickers';
import { useTrainingDraft } from '../training/TrainingDraft';
import { guidedRewardSlots } from './guided-slots.registry';

const rewards = guidedRewardSlots.map((slot) => ({ goalId: slot.goalId, Picker: lazy(slot.load) }));

const templates: Record<Goal['dataset_schema'], { schema: string; example: unknown }> = {
  chat: {
    schema: 'sft.messages.v1',
    example: {
      messages: [
        { role: 'user', content: 'When does the library open?' },
        { role: 'assistant', content: 'The library opens at 9 a.m. on weekdays.' },
      ],
    },
  },
  'question-answer': {
    schema: 'sft.prompt_completion.v1',
    example: {
      prompt: 'What can I borrow from the library?',
      completion: 'You can borrow books and audiobooks.',
    },
  },
  'preference-pairs': {
    schema: 'pref.pairwise.v1',
    example: {
      prompt: 'When do you open?',
      chosen: 'We open at 9 a.m. on weekdays.',
      rejected: 'Check later.',
    },
  },
  'prompt-with-answer': {
    schema: 'rl.prompt.v1',
    example: [
      { prompt: 'What is 2 + 3?', reference: '5' },
      { prompt: 'What is 3 + 4?', reference: '7' },
    ],
  },
  prompts: {
    schema: 'distill.v1',
    example: {
      prompt: 'Explain why the sky looks blue.',
      teacher_completion: 'Air scatters more blue light than red light.',
    },
  },
};

const sample =
  Array.from({ length: 40 }, (_, i) =>
    JSON.stringify({
      messages: [
        {
          role: 'user',
          content: 'Tell me the library shelf number for book ' + String(i + 1) + '.',
        },
        { role: 'assistant', content: 'You can find it on shelf ' + String((i % 8) + 1) + '.' },
      ],
    }),
  ).join('\n') + '\n';

export function GuidedData({
  goal,
  onRewardReady,
}: {
  goal: Goal;
  onRewardReady?: (version: string) => void;
}) {
  const { project, draft, onChange } = useTrainingDraft();
  const guided = object(draft.guided);
  const source = text(guided.source) || 'existing';
  const template = templates[goal.dataset_schema];
  const [files, setFiles] = useState<Record<string, string> | null>(null);
  const rows = Array.isArray(template.example) ? template.example : [template.example];
  const examples = rows.map((row) => JSON.stringify(row)).join('\n');
  const edited = text(guided.template);
  const current = text(
    Array.isArray(draft.dataset_version_ids) ? draft.dataset_version_ids[0] : undefined,
  );
  const save = (id: string, ready: string) => {
    onChange({ ...draft, dataset: id, dataset_version_ids: ready ? [ready] : [] });
  };

  const prepare = useMutation({
    mutationFn: async () => {
      const name =
        source === 'sample'
          ? 'Guided sample chat'
          : source === 'template'
            ? 'Guided ' + goal.dataset_schema + ' template'
            : 'Guided ' + (Object.keys(files ?? {})[0] ?? 'examples').slice(0, 100);
      const schema = source === 'sample' ? 'sft.messages.v1' : template.schema;
      const record = await submitOnce(
        'guided dataset:' + project,
        name,
        (headers) =>
          mrl().POST('/api/v1/projects/{prj}/datasets', {
            path: { prj: project },
            body: { name },
            headers,
          }),
        'reuse',
      );
      const uploads =
        source === 'upload'
          ? Object.values(files ?? {})
          : [
              await uploadFile(
                project,
                new File(
                  [source === 'sample' ? sample : edited || examples + '\n'],
                  source + '.jsonl',
                  {
                    type: 'application/json',
                  },
                ),
                () => undefined,
              ),
            ];
      const body = { source: 'upload', schema_id: schema, uploads } as const;
      const created = await submitOnce(
        'guided examples:' + record.value.id,
        body,
        (headers) =>
          mrl().POST('/api/v1/datasets/{ds}/versions', {
            path: { ds: record.value.id },
            body,
            headers,
          }),
        'reuse',
      );
      return { dataset: record.value.id, version: created.value.id };
    },
  });
  const version = prepare.data?.version ?? '';
  function invalidate(next = guided) {
    // Detach the mutation observer so an earlier upload cannot restore a version.
    prepare.reset();
    onChange({ ...draft, guided: next, dataset: '', dataset_version_ids: [] });
  }
  const status = useQuery({
    queryKey: ['guided dataset status', version],
    enabled: !!version,
    queryFn: () => mrl().GET('/api/v1/dataset-versions/{dsv}', { path: { dsv: version } }),
    refetchInterval: ({ state }) =>
      ['READY', 'INVALID', 'ARCHIVED'].includes(state.data?.state ?? '') ? false : 1000,
  });
  return (
    <div className="grid gap-4">
      <label>
        Where are your examples?{' '}
        <select
          value={source}
          disabled={prepare.isPending}
          onChange={(e) => {
            setFiles(null);
            invalidate({ ...guided, source: e.target.value });
          }}
        >
          <option value="existing">Use a dataset from this project</option>
          <option value="upload">Upload a file</option>
          {goal.dataset_schema === 'chat' && <option value="sample">Use a sample dataset</option>}
          <option value="template">I have no data</option>
        </select>
      </label>
      {source === 'existing' ? (
        <ProjectPicker
          kind="dataset"
          project={project}
          parent={text(draft.dataset)}
          value={current}
          onChange={save}
        />
      ) : (
        <>
          {source === 'sample' && <p>Practice with 40 questions and answers about a library.</p>}
          {source === 'upload' && (
            <UploadPanel
              project={project}
              onFiles={(selection) => {
                setFiles(selection);
                invalidate();
              }}
            />
          )}
          {source === 'template' && (
            <label className="grid gap-2">
              Replace the sample data with your own. Put one example on each line.
              <textarea
                rows={6}
                className="rounded border border-border bg-bg p-2 text-fg"
                value={edited || examples}
                onChange={(e) => {
                  invalidate({ ...guided, template: e.target.value });
                }}
              />
            </label>
          )}
          <div>
            <Button
              disabled={prepare.isPending || (source === 'upload' && !files)}
              onClick={() => {
                invalidate();
                prepare.mutate();
              }}
            >
              Prepare examples
            </Button>
          </div>
          {(prepare.isPending ||
            (version &&
              !status.error &&
              !['READY', 'INVALID', 'ARCHIVED'].includes(status.data?.state ?? ''))) && (
            <p role="status">Checking your examples…</p>
          )}
          {status.data?.state === 'INVALID' && (
            <p role="alert">
              The app could not read these examples. Follow the format in the template and prepare
              them again.
            </p>
          )}
          {prepare.data && status.data?.state === 'READY' && !current && (
            <div>
              <Button
                onClick={() => {
                  save(prepare.data.dataset, version);
                }}
              >
                Use these examples
              </Button>
            </div>
          )}
          {current && <p role="status">Your examples are ready.</p>}
          <Failure error={prepare.error ?? status.error} />
        </>
      )}
      {onRewardReady &&
        rewards
          .filter((slot) => slot.goalId === goal.id)
          .map(({ goalId, Picker }) => (
            <Suspense key={goalId}>
              <Picker onReady={onRewardReady} />
            </Suspense>
          ))}
    </div>
  );
}
