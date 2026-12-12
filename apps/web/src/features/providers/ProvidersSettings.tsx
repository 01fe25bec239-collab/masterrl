import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { Button } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { Failure, Field, Project, formValue, panel } from '../models/registry-ui';
import { submitOnce, useRegistrySubmission } from '../models/submission';
import { MachineSelect, Notice, control, useProviders } from './shared';

const choices = [
  ['local', 'Local model server'],
  ['openai_compatible', 'OpenAI-compatible API'],
  ['anthropic', 'Anthropic'],
  ['gemini', 'Gemini'],
  ['masterrl_model', 'MasterRL model version'],
  ['custom_command', 'Custom command'],
] as const;

const limitFields = [
  ['requests_per_minute', 'Requests per minute', 60, 10000],
  ['max_concurrency', 'Simultaneous requests', 4, 64],
  ['timeout_seconds', 'Seconds per request', 60, 600],
] as const;
const prices = [
  ['max_spend_usd_per_job', 'Job budget (USD)'],
  ['price_in_per_mtok', 'Input price per million tokens (USD)'],
  ['price_out_per_mtok', 'Output price per million tokens (USD)'],
] as const;

function ProviderForm({
  prj,
  item,
  commands,
}: {
  prj: string;
  item?: Schemas['Provider'];
  commands: boolean;
}) {
  const [kind, setKind] = useState(item?.kind ?? 'local');
  const qc = useQueryClient();
  const save = useMutation({
    mutationFn: (body: Schemas['ProviderInput']) =>
      item
        ? mrl().PUT('/api/v1/providers/{p}', { path: { p: item.id }, body })
        : mrl().POST('/api/v1/projects/{prj}/providers', { path: { prj }, body }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['providers', prj] }),
  });
  const remove = useMutation({
    mutationFn: (p: string) => mrl().DELETE('/api/v1/providers/{p}', { path: { p } }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['providers', prj] }),
  });
  const [confirm, setConfirm] = useState(false);
  return (
    <form
      className="grid gap-3"
      onSubmit={(e) => {
        e.preventDefault();
        const fields = new FormData(e.currentTarget);
        const value = (name: string) => formValue(fields, name);
        const limits = {
          requests_per_minute: Number(value('requests_per_minute')),
          max_concurrency: Number(value('max_concurrency')),
          timeout_seconds: Number(value('timeout_seconds')),
          cache: fields.has('cache'),
          max_spend_usd_per_job: value('max_spend_usd_per_job')
            ? Number(value('max_spend_usd_per_job'))
            : null,
          price_in_per_mtok: value('price_in_per_mtok') ? Number(value('price_in_per_mtok')) : null,
          price_out_per_mtok: value('price_out_per_mtok')
            ? Number(value('price_out_per_mtok'))
            : null,
        };
        save.mutate({
          name: value('name'),
          display_name: value('display_name') || undefined,
          kind,
          model: value('model'),
          base_url: value('base_url') || undefined,
          server: value('server') || undefined,
          model_version_id: value('model_version_id') || undefined,
          secret_id: value('secret_id') || undefined,
          terms_url: value('terms_url') || undefined,
          open_weight: fields.has('open_weight'),
          limits,
          ...(kind === 'custom_command'
            ? {
                command: {
                  program: value('program'),
                  args: value('args').split('\n').filter(Boolean),
                  network: fields.has('network'),
                  read_paths: value('read_paths').split('\n').filter(Boolean),
                  timeout_seconds: item?.command?.timeout_seconds ?? limits.timeout_seconds,
                  output_limit_bytes: item?.command?.output_limit_bytes ?? 1048576,
                },
              }
            : {}),
        });
      }}
    >
      <Field label="Provider name" name="name" initial={item?.name} />
      <Field
        label="Display name"
        name="display_name"
        initial={item?.display_name ?? undefined}
        required={false}
      />
      <label className="grid gap-1">
        Provider type
        <select
          className={control}
          value={kind}
          onChange={(e) => {
            setKind(e.target.value);
          }}
        >
          {choices.map(([value, label]) => (
            <option key={value} value={value} disabled={value === 'custom_command' && !commands}>
              {label}
            </option>
          ))}
        </select>
      </label>
      {!commands && kind === 'custom_command' && (
        <p>Command providers need a Solo Linux core with bubblewrap.</p>
      )}
      {kind === 'local' && (
        <label className="grid gap-1">
          Local server
          <select className={control} name="server" defaultValue={item?.server ?? 'ollama'}>
            {['ollama', 'lm_studio', 'vllm', 'llama_cpp', 'mlx'].map((server) => (
              <option key={server}>{server}</option>
            ))}
          </select>
        </label>
      )}
      {kind === 'masterrl_model' && (
        <>
          <Field
            label="Ready model version ID"
            name="model_version_id"
            initial={item?.model_version_id ?? undefined}
          />
          <p>
            Supply an OpenAI-compatible endpoint. The check reports whether that endpoint answers.
          </p>
        </>
      )}
      {kind === 'custom_command' ? (
        <>
          <Field label="Program path" name="program" initial={item?.command?.program} />
          <label className="grid gap-1">
            Arguments, one per line{' '}
            <textarea
              className={control}
              name="args"
              defaultValue={item?.command?.args?.join('\n')}
            />
          </label>
          <label className="grid gap-1">
            Extra read-only folders, one per line{' '}
            <textarea
              className={control}
              name="read_paths"
              defaultValue={item?.command?.read_paths?.join('\n')}
            />
          </label>
          <label>
            <input type="checkbox" name="network" defaultChecked={item?.command?.network} /> Allow
            network access
          </label>
        </>
      ) : (
        <Field
          label="Endpoint URL"
          name="base_url"
          initial={item?.base_url ?? undefined}
          required={kind === 'openai_compatible' || kind === 'masterrl_model'}
        />
      )}
      <Field
        label="Model name"
        name="model"
        initial={item?.model}
        required={kind !== 'custom_command'}
      />
      <Field
        label="API key secret ID"
        name="secret_id"
        initial={item?.secret_id ?? undefined}
        required={false}
      />
      <Field
        label="Terms URL"
        name="terms_url"
        initial={item?.terms_url ?? undefined}
        required={false}
      />
      <label>
        <input
          key={kind}
          type="checkbox"
          name="open_weight"
          defaultChecked={
            item?.kind === kind ? item.open_weight : kind === 'local' || kind === 'masterrl_model'
          }
        />{' '}
        Open weights on infrastructure you control
      </label>
      <details>
        <summary className="cursor-pointer font-medium">Request and spending limits</summary>
        <div className="mt-3 grid gap-2 sm:grid-cols-2">
          {limitFields.map(([key, label, fallback, max]) => (
            <label className="grid gap-1" key={key}>
              {label}
              <input
                className={control}
                name={key}
                type="number"
                min={1}
                max={max}
                required
                defaultValue={item?.limits[key] ?? fallback}
              />
            </label>
          ))}
          {prices.map(([key, label]) => (
            <label className="grid gap-1" key={key}>
              {label}
              <input
                className={control}
                name={key}
                type="number"
                min={0}
                step="any"
                defaultValue={item?.limits[key] ?? undefined}
              />
            </label>
          ))}
          <label>
            <input type="checkbox" name="cache" defaultChecked={item?.limits.cache ?? true} /> Cache
            identical calls
          </label>
        </div>
      </details>
      <div className="flex flex-wrap gap-2">
        <Button type="submit" variant="primary" disabled={save.isPending}>
          Save provider
        </Button>
        {item &&
          (confirm ? (
            <>
              <Button
                disabled={remove.isPending}
                onClick={() => {
                  remove.mutate(item.id);
                }}
              >
                Confirm removal
              </Button>
              <Button
                onClick={() => {
                  setConfirm(false);
                }}
              >
                Keep provider
              </Button>
            </>
          ) : (
            <Button
              onClick={() => {
                setConfirm(true);
              }}
            >
              Remove provider
            </Button>
          ))}
      </div>
      {save.isSuccess && <p role="status">Provider saved.</p>}
      <Failure error={save.error ?? remove.error} />
    </form>
  );
}

function Check({ item }: { item: Schemas['Provider'] }) {
  const [node, setNode] = useState('');
  const isCommand = item.kind === 'custom_command';
  const test = useRegistrySubmission((body: { node_id?: string }) =>
    submitOnce(`provider-test:${item.id}`, body, (headers) =>
      mrl().POST('/api/v1/providers/{p}:test', { path: { p: item.id }, body, headers }),
    ),
  );
  const result = test.data;
  const id = result && 'job_id' in result ? result.job_id : '';
  const job = useQuery({
    queryKey: ['provider-test', id],
    enabled: Boolean(id),
    queryFn: () => mrl().GET('/api/v1/jobs/{job}', { path: { job: id } }),
    refetchInterval: (q) => (q.state.data?.finished_at ? false : 1500),
  });
  return (
    <div className="grid gap-3">
      {!isCommand && <MachineSelect value={node} onChange={setNode} />}
      <div>
        <Button
          disabled={
            test.isPending ||
            (Boolean(id) && !job.data?.finished_at && !job.isError) ||
            (!isCommand && !node)
          }
          onClick={() => {
            test.mutate(isCommand ? {} : { node_id: node });
          }}
        >
          Test connection
        </Button>
      </div>
      {id && (
        <p role="status">
          {job.data?.state === 'SUCCEEDED'
            ? 'The provider answered on the selected machine.'
            : job.data?.finished_at
              ? 'The connection check failed on the selected machine.'
              : 'Waiting for the selected machine to run the check…'}
        </p>
      )}
      {typeof job.data?.state_reason?.message === 'string' && (
        <p>{job.data.state_reason.message}</p>
      )}
      {result && 'steps' in result && (
        <ul>
          {result.steps.map((step) => (
            <li key={step.step}>{step.detail}</li>
          ))}
        </ul>
      )}
      <Failure error={test.error ?? job.error} />
    </div>
  );
}

function ProviderCard({
  item,
  prj,
  commands,
}: {
  item: Schemas['Provider'];
  prj: string;
  commands: boolean;
}) {
  const [purpose, setPurpose] = useState('ai_labels');
  return (
    <article className={panel}>
      <div>
        <h3 className="font-semibold">{item.display_name ?? item.name}</h3>
        <p className="break-words text-muted">
          {item.model} {item.base_url && `· ${item.base_url}`}
        </p>
      </div>
      <Check item={item} />
      <details>
        <summary className="cursor-pointer font-medium">Terms and acknowledgements</summary>
        <label className="my-3 grid gap-1">
          Use
          <select
            className={control}
            value={purpose}
            onChange={(e) => {
              setPurpose(e.target.value);
            }}
          >
            <option value="ai_labels">AI labels</option>
            <option value="teacher_outputs">Teacher outputs</option>
            <option value="synthetic_data">Synthetic data</option>
            <option value="judge_rewards">Judge rewards</option>
          </select>
        </label>
        <Notice p={item.id} purpose={purpose} />
      </details>
      <details>
        <summary className="cursor-pointer font-medium">Edit provider</summary>
        <div className="mt-3">
          <ProviderForm prj={prj} item={item} commands={commands} />
        </div>
      </details>
    </article>
  );
}

function Providers({ prj }: { prj: string }) {
  const list = useProviders(prj);
  const commands = list.data?.commands_available ?? false;
  return (
    <div className="grid gap-4">
      <details className={panel}>
        <summary className="cursor-pointer font-medium">Add provider</summary>
        <div className="mt-3">
          <ProviderForm prj={prj} commands={commands} />
        </div>
      </details>
      <Failure error={list.error} />
      {list.isPending && <p role="status">Loading providers…</p>}
      {list.data?.items.length === 0 && <p>No providers in this project yet.</p>}
      {list.data?.items.map((item) => (
        <ProviderCard prj={prj} item={item} key={item.id} commands={commands} />
      ))}
    </div>
  );
}

export default function ProvidersSettings() {
  return <Project>{(prj) => <Providers key={prj} prj={prj} />}</Project>;
}
