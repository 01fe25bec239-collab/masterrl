import { useId, useState } from 'react';
import { describeError, ProblemError } from '@mrl/api-client';
import { Button, FileUploader, PlainError, Wizard } from '@mrl/ui';
import { usePrefs } from '../../app/prefs';
import { projectUploadTransport } from '../../lib/uploads';
import { Field } from '../evals/parts';
import {
  previewReport,
  useCreateVersion,
  usePreview,
  useStartPreview,
  type BenchmarkSpec,
} from './api';

type Kind = 'hf' | 'file' | 'lmeval_yaml' | 'folder';

const kindWords: Record<Kind, string> = {
  hf: 'A Hugging Face dataset at a fixed commit',
  file: 'Files (CSV, JSONL, JSON, Parquet)',
  lmeval_yaml: 'An lm-evaluation-harness task file',
  folder: 'A folder with benchmark.yaml',
};

const BUILT_IN = [
  'exact_match',
  'contains',
  'normalized_match',
  'token_f1',
  'rouge_l',
  'bleu',
  'pass_at_k',
];

function cell(v: unknown): string {
  if (v === null || v === undefined) return '';
  return typeof v === 'string' ? v : JSON.stringify(v);
}

/** A table of preview rows. */
function RowsTable({ caption, rows }: { caption: string; rows: Record<string, unknown>[] }) {
  const columns = [...new Set(rows.flatMap((r) => Object.keys(r)))];
  return (
    // Scrolls with the keyboard too (focusable region).
    <div
      role="region"
      aria-label={caption}
      // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- a scrolling region must take focus so the keyboard can scroll it (axe scrollable-region-focusable)
      tabIndex={0}
      className="max-h-80 overflow-auto rounded-md border border-border"
    >
      <table className="w-full text-left text-sm">
        <caption className="p-2 text-left text-fg-muted">{caption}</caption>
        <thead>
          <tr className="border-b border-border">
            {columns.map((c) => (
              <th key={c} scope="col" className="px-2 py-1">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            // Preview rows have no ids of their own; their order is fixed.
            <tr key={i} className="border-b border-border align-top">
              {columns.map((c) => (
                <td key={c} className="max-w-xs truncate px-2 py-1" title={cell(r[c])}>
                  {cell(r[c])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Add a version to a benchmark: where the rows come from, how columns map to items (with a
 * 10-row preview), and how answers are scored. */
export function VersionWizard({
  prj,
  bm,
  onDone,
}: {
  prj: string;
  bm: string;
  onDone: () => void;
}) {
  const { mode } = usePrefs();
  const [kind, setKind] = useState<Kind>('hf');
  const [repo, setRepo] = useState('');
  const [revision, setRevision] = useState('');
  const [split, setSplit] = useState('');
  const [yaml, setYaml] = useState('');
  const [uploads, setUploads] = useState(new Map<File, string | null>());
  const [input, setInput] = useState('');
  const [reference, setReference] = useState('');
  const [choices, setChoices] = useState('');
  const [meta, setMeta] = useState('');
  const [metrics, setMetrics] = useState<string[]>(['exact_match']);
  const [script, setScript] = useState<{ file: File; id?: string }>();
  const [reward, setReward] = useState('');
  const [previewJob, setPreviewJob] = useState<string | undefined>();
  const ids = {
    kind: useId(),
    repo: useId(),
    revision: useId(),
    split: useId(),
    yaml: useId(),
    input: useId(),
    reference: useId(),
    choices: useId(),
    meta: useId(),
    reward: useId(),
  };
  const start = useStartPreview(prj);
  const preview = usePreview(previewJob);
  const report = previewReport(preview.data);
  const create = useCreateVersion(bm);
  const fields = create.error instanceof ProblemError ? create.error.fieldErrors() : {};
  const createError = create.isError ? describeError(create.error) : null;
  const previewError = start.isError ? describeError(start.error) : null;

  const uploadIds = Array.from(uploads.values()).filter((id) => id !== null);
  const usesUploads = kind === 'file' || kind === 'folder';
  const uploadProblem = () => {
    if (!usesUploads) return null;
    if (uploadIds.length !== uploads.size) return 'Finish or cancel the remaining uploads.';
    if (uploadIds.length === 0) return 'Upload at least one file.';
    if (
      kind === 'folder' &&
      !Array.from(uploads.keys()).some((file) => file.name === 'benchmark.yaml')
    )
      return 'Include benchmark.yaml with the data files.';
    return null;
  };
  const source = (): BenchmarkSpec['source'] => {
    switch (kind) {
      case 'hf':
        return {
          kind: 'hf',
          repo: repo.trim(),
          revision: revision.trim(),
          split: split.trim() || null,
        };
      case 'lmeval_yaml':
        return { kind: 'lmeval_yaml', yaml, revision: revision.trim() };
      case 'file':
        return { kind: 'file', upload_ids: uploadIds };
      case 'folder':
        return { kind: 'folder', upload_ids: uploadIds };
    }
  };
  const mapping = () =>
    input.trim()
      ? {
          input: input.trim(),
          ...(reference.trim() ? { reference: reference.trim() } : {}),
          ...(choices.trim() ? { choices: choices.trim() } : {}),
          ...(meta.trim()
            ? {
                meta: meta
                  .split(',')
                  .map((name) => name.trim())
                  .filter(Boolean),
              }
            : {}),
        }
      : null;
  const brings = kind === 'folder' || kind === 'lmeval_yaml';
  const scoringMetrics = () =>
    metrics.map((m) =>
      m === 'reward'
        ? // Metric options are free-form JSON (the generated type can't say which keys).
          {
            name: 'reward',
            params: { reward_version_id: reward.trim() } as unknown as Record<string, never>,
          }
        : { name: m },
    );
  const spec = (): BenchmarkSpec => ({
    source: source(),
    ...(mapping() ? { mapping: mapping() } : {}),
    ...(brings && metrics.length === 0
      ? {}
      : {
          scoring: {
            metrics: scoringMetrics(),
            ...(kind !== 'folder' && metrics.includes('script') && script?.id
              ? { script_upload_id: script.id }
              : {}),
          },
        }),
  });

  const toggle = (m: string) => {
    setMetrics((cur) => (cur.includes(m) ? cur.filter((x) => x !== m) : [...cur, m]));
  };
  const pinned = /^[0-9a-f]{40}$/.test(revision.trim());

  return (
    <Wizard
      title="New benchmark version"
      finishLabel={create.isPending ? 'Saving…' : 'Import and check'}
      onCancel={onDone}
      onFinish={() => {
        create.mutate(spec(), { onSuccess: onDone });
      }}
      steps={[
        {
          id: 'source',
          title: 'Where the rows come from',
          keepMounted: true,
          validate: () => {
            if ((kind === 'hf' || kind === 'lmeval_yaml') && !pinned)
              return 'Give the full 40-character commit, so the rows never change under you.';
            if (kind === 'hf' && !/^[\w.-]+\/[\w.-]+$/.test(repo.trim()))
              return 'Give the dataset as owner/name.';
            if (kind === 'lmeval_yaml' && yaml.trim() === '') return 'Paste the task file.';
            return uploadProblem();
          },
          render: () => (
            <div className="flex flex-col gap-3">
              <fieldset className="flex flex-col gap-1">
                <legend className="mb-1 font-medium">Source</legend>
                {(Object.keys(kindWords) as Kind[])
                  .filter((k) => mode === 'advanced' || k === 'hf' || k === 'file')
                  .map((k) => (
                    <label key={k} className="flex items-center gap-2">
                      <input
                        type="radio"
                        name={ids.kind}
                        checked={kind === k}
                        onChange={() => {
                          setKind(k);
                          setMetrics(k === 'folder' || k === 'lmeval_yaml' ? [] : ['exact_match']);
                        }}
                      />
                      {kindWords[k]}
                    </label>
                  ))}
              </fieldset>
              {kind === 'hf' && (
                <>
                  <Field
                    id={ids.repo}
                    label="Dataset"
                    value={repo}
                    onChange={setRepo}
                    placeholder="owner/name"
                  />
                  <Field
                    id={ids.split}
                    label="Split (optional)"
                    value={split}
                    onChange={setSplit}
                    placeholder="test"
                  />
                </>
              )}
              {kind === 'lmeval_yaml' && (
                <div className="flex flex-col gap-1">
                  <label htmlFor={ids.yaml} className="font-medium">
                    Task file (plain fields only)
                  </label>
                  <textarea
                    id={ids.yaml}
                    rows={8}
                    className="rounded-md border border-border bg-bg px-3 py-2 font-mono text-sm"
                    value={yaml}
                    onChange={(e) => {
                      setYaml(e.target.value);
                    }}
                  />
                </div>
              )}
              {(kind === 'hf' || kind === 'lmeval_yaml') && (
                <Field
                  id={ids.revision}
                  label="Commit"
                  value={revision}
                  onChange={setRevision}
                  placeholder="40 hex characters"
                  hint="A branch or tag could change; a commit never does."
                />
              )}
              <div hidden={!usesUploads}>
                <FileUploader
                  transport={projectUploadTransport(prj)}
                  hint={
                    kind === 'folder' ? 'Select benchmark.yaml and the files it uses.' : undefined
                  }
                  onAdded={(file) => {
                    setUploads((current) => new Map(current).set(file, null));
                  }}
                  onUploaded={(file, id) => {
                    setUploads((current) => new Map(current).set(file, id));
                  }}
                  onRemoved={(file) => {
                    setUploads(
                      (current) => new Map([...current].filter(([item]) => item !== file)),
                    );
                  }}
                />
              </div>
            </div>
          ),
        },
        {
          id: 'mapping',
          title: 'Columns to items',
          validate: () => (brings || input.trim() ? null : 'Pick the column with the prompt.'),
          render: () => (
            <div className="flex flex-col gap-3">
              <p>
                Each row becomes one test item. Name a column, or write a template like{' '}
                <code>{'Question: {{question}}'}</code>.
                {brings &&
                  ' This source can bring its own mapping; leave the fields empty to use it.'}
              </p>
              <Field
                id={ids.input}
                label="Prompt"
                value={input}
                onChange={setInput}
                placeholder="question"
              />
              <Field
                id={ids.reference}
                label="Expected answer (optional)"
                value={reference}
                onChange={setReference}
                placeholder="answer"
              />
              {mode === 'advanced' && (
                <Field
                  id={ids.choices}
                  label="Choices (multiple choice, optional)"
                  value={choices}
                  onChange={setChoices}
                  placeholder="options"
                />
              )}
              <Field
                id={ids.meta}
                label="Metadata columns (optional)"
                value={meta}
                onChange={setMeta}
                placeholder="level, topic"
              />
              <div>
                <Button
                  disabled={start.isPending}
                  onClick={() => {
                    start.mutate(
                      { source: source(), ...(mapping() ? { mapping: mapping() } : {}) },
                      {
                        onSuccess: (p) => {
                          setPreviewJob(p.id);
                        },
                      },
                    );
                  }}
                >
                  {start.isPending || (previewJob && !report && !preview.data?.failure)
                    ? 'Reading the first rows…'
                    : 'Preview 10 rows'}
                </Button>
              </div>
              {previewError && (
                <PlainError
                  headingLevel={3}
                  code={previewError.code}
                  detail={previewError.detail}
                />
              )}
              {preview.data?.failure && (
                <p role="alert">The preview failed: {preview.data.failure}</p>
              )}
              {report && (
                <div className="flex flex-col gap-3" aria-live="polite">
                  {report.suggested && !input && (
                    <p>
                      Suggested: prompt <code>{report.suggested.input}</code>
                      {report.suggested.reference && (
                        <>
                          , answer <code>{report.suggested.reference}</code>
                        </>
                      )}
                      .{' '}
                      <Button
                        size="sm"
                        onClick={() => {
                          setInput(report.suggested?.input ?? '');
                          setReference(report.suggested?.reference ?? '');
                        }}
                      >
                        Use it
                      </Button>
                    </p>
                  )}
                  {report.rows && (
                    <RowsTable
                      caption="The first rows as they are"
                      rows={report.rows.slice(0, 10)}
                    />
                  )}
                  {report.mapped && report.mapped.length > 0 && (
                    <RowsTable
                      caption="The same rows as test items"
                      rows={report.mapped
                        .slice(0, 10)
                        .map((m) =>
                          m.record
                            ? { row: m.row, ...m.record }
                            : { row: m.row, problem: m.problem },
                        )}
                    />
                  )}
                </div>
              )}
            </div>
          ),
        },
        {
          id: 'scoring',
          title: 'How answers are scored',
          keepMounted: true,
          validate: () => {
            const problem = uploadProblem();
            if (problem) return problem;
            if (!brings && metrics.length === 0) return 'Pick at least one way to score.';
            if (metrics.includes('reward') && !reward.trim().startsWith('rwdv_'))
              return 'Give the reward version, rwdv_….';
            if (metrics.includes('script') && kind !== 'folder' && !script?.id)
              return 'Upload and finish your score.py.';
            return null;
          },
          render: () => (
            <div className="flex flex-col gap-3">
              <fieldset className="flex flex-col gap-1">
                <legend className="mb-1 font-medium">Metrics</legend>
                {BUILT_IN.map((m) => (
                  <label key={m} className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={metrics.includes(m)}
                      onChange={() => {
                        toggle(m);
                      }}
                    />
                    {m}
                  </label>
                ))}
                <label className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={metrics.includes('script')}
                    onChange={() => {
                      toggle('script');
                    }}
                  />
                  Your own scoring script (runs in the sandbox; Linux machines only)
                </label>
                <label className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={metrics.includes('reward')}
                    onChange={() => {
                      toggle('reward');
                    }}
                  />
                  A published reward version
                </label>
                <label className="flex items-center gap-2 text-fg-muted">
                  <input type="checkbox" disabled aria-describedby={`${ids.reward}-judge`} />A judge
                  model
                </label>
                <span id={`${ids.reward}-judge`} className="text-sm text-fg-muted">
                  Judge metrics need a connected model provider, which isn&apos;t available yet.
                </span>
              </fieldset>
              <div hidden={!metrics.includes('script') || kind === 'folder'}>
                <FileUploader
                  transport={projectUploadTransport(prj)}
                  accept=".py"
                  multiple={false}
                  label="Upload score.py"
                  hint="It defines score(prediction, reference, item) and returns a number from 0 to 1."
                  onAdded={(file) => {
                    setScript({ file });
                  }}
                  onUploaded={(file, id) => {
                    setScript((current) => (current?.file === file ? { file, id } : current));
                  }}
                  onRemoved={(file) => {
                    setScript((current) => (current?.file === file ? undefined : current));
                  }}
                />
                {fields['/scoring/script_upload_id'] && (
                  <p role="alert">{fields['/scoring/script_upload_id']}</p>
                )}
              </div>
              {metrics.includes('reward') && (
                <Field
                  id={ids.reward}
                  label="Reward version"
                  value={reward}
                  onChange={setReward}
                  placeholder="rwdv_…"
                />
              )}
              <p className="text-sm text-fg-muted">
                After the import, 5 items are scored with their expected answers as a check, and the
                items are compared with your training data to flag overlap.
              </p>
              {createError && (
                <PlainError
                  headingLevel={3}
                  code={createError.code}
                  detail={Object.values(fields)[0] ?? createError.detail}
                  traceId={createError.traceId}
                />
              )}
            </div>
          ),
        },
      ]}
    />
  );
}
