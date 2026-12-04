import { createContext, useContext, useState, type ReactNode } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Button, type JsonObject } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { Failure, recordHref } from '../models/registry-ui';
import { submitOnce, useRegistrySubmission } from '../models/submission';
import { readDraft, submission, writeDraft } from './draft';

const DraftContext = createContext<{
  project: string;
  draft: JsonObject;
  onChange: (next: JsonObject) => void;
} | null>(null);

export function TrainingDraft({ project, children }: { project: string; children: ReactNode }) {
  const [draft, setDraft] = useState(() => readDraft(localStorage, project));
  return (
    <DraftContext.Provider
      value={{
        project,
        draft,
        onChange: (next) => {
          setDraft(next);
          try {
            writeDraft(localStorage, project, next);
          } catch {
            // Keep editing in this tab if the browser has no storage available.
          }
        },
      }}
    >
      {children}
    </DraftContext.Provider>
  );
}

export function useTrainingDraft() {
  const context = useContext(DraftContext);
  if (!context) throw new Error('Open a project to edit training settings.');
  return context;
}

const checkKey = (project: string, body: Schemas['RunSubmission'] | null) => [
  'training settings check',
  project,
  body ? { ...body, name: undefined } : null,
];

export function RunCheck() {
  const { project, draft } = useTrainingDraft();
  const body = submission(draft);
  const query = useQueryClient();
  const validation = useMutation({
    mutationFn: async (settings: Schemas['RunSubmission']) =>
      query.query({
        queryKey: checkKey(project, settings),
        queryFn: () =>
          mrl().POST('/api/v1/projects/{prj}/runs:validate', {
            path: { prj: project },
            body: settings,
          }),
        staleTime: 0,
        retry: false,
      }),
  });
  const result = query.getQueryData<Schemas['ValidateResponse']>(checkKey(project, body));
  const estimate = result?.estimate;
  return (
    <div className="grid gap-3">
      <div>
        <Button
          disabled={!body || validation.isPending}
          onClick={() => {
            if (body) validation.mutate(body);
          }}
        >
          Check settings
        </Button>
      </div>
      {validation.isPending && <p role="status">Checking training on your machine…</p>}
      <Failure error={validation.error} />
      {result && (
        <>
          <p role="status">
            {result.ok ? 'These settings can start.' : 'Fix these settings before starting.'}
          </p>
          {result.preflight && <p>{result.preflight.message}</p>}
          {result.issues.length > 0 && (
            <ul className="list-disc pl-5">
              {result.issues.map((issue, i) => (
                <li key={i}>
                  {issue.message} {issue.hint}
                </li>
              ))}
            </ul>
          )}
          {estimate?.wall_seconds && (
            <p>
              About {Math.ceil(estimate.wall_seconds.lo / 60)}–
              {Math.ceil(estimate.wall_seconds.hi / 60)} minutes
            </p>
          )}
          {estimate?.per_gpu_memory_gib && (
            <p>
              Estimated memory per device: {estimate.per_gpu_memory_gib.expected.toFixed(1)} GiB
            </p>
          )}
        </>
      )}
    </div>
  );
}

export function StartRun({ guided = false }: { guided?: boolean }) {
  const { project, draft } = useTrainingDraft();
  const body = submission(draft);
  const query = useQueryClient();
  const checked = query.getQueryData<Schemas['ValidateResponse']>(checkKey(project, body));
  const start = useRegistrySubmission(
    (run: Schemas['RunSubmission']) =>
      submitOnce('training:' + project, run, (headers) =>
        mrl().POST('/api/v1/projects/{prj}/runs', { path: { prj: project }, body: run, headers }),
      ),
    (run) => recordHref('runs', run.id) + '/dashboard' + (guided ? '?guided=1' : ''),
  );
  return (
    <div className="grid gap-3">
      {body && (
        <dl>
          <dt className="font-medium">Run name</dt>
          <dd>{body.name}</dd>
          <dt className="font-medium">Training method</dt>
          <dd>{body.algorithm_id}</dd>
          {!guided && (
            <>
              <dt className="font-medium">Model version</dt>
              <dd>{body.base_model_version_id}</dd>
            </>
          )}
        </dl>
      )}
      <Failure error={start.error} />
      <div>
        <Button
          disabled={!checked?.ok || start.isPending}
          onClick={() => {
            if (body && checked?.ok) start.mutate({ ...body, config: checked.resolved_config });
          }}
        >
          {start.isPending ? 'Starting…' : 'Start training'}
        </Button>
      </div>
      {!checked?.ok && <p>Check these settings before starting.</p>}
    </div>
  );
}
