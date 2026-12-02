import { submitOnce, useRegistrySubmission } from '../models/submission';
import { ValidationReport, Statistics } from './Reports';
import { WorkReport, useWorkReport } from './WorkReport';
import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { PageHeader, Button } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import {
  Failure,
  Field,
  formValue,
  useRegistryId,
  recordHref,
  linkClass,
  panel,
} from '../models/registry-ui';
import { Records } from './Records';
import { Transform } from './Transform';
function Version({ dsv }: { dsv: string }) {
  const [tab, setTab] = useState('Browse');
  const [tokenizerSource, setTokenizerSource] = useState('model');
  const q = useQuery({
    queryKey: ['dataset version', dsv],
    queryFn: () => mrl().GET('/api/v1/dataset-versions/{dsv}', { path: { dsv } }),
    refetchInterval: (q) =>
      ['INGESTING', 'VALIDATING'].includes(q.state.data?.state ?? '') ? 1500 : false,
  });
  const v = q.data;
  const info = useQuery({
    queryKey: ['dataset', v?.dataset_id],
    enabled: !!v,
    queryFn: () => mrl().GET('/api/v1/datasets/{ds}', { path: { ds: v?.dataset_id ?? '' } }),
  });
  const validation = useQuery({
    queryKey: ['validation', dsv, v?.state],
    enabled: tab === 'Validation',
    queryFn: () => mrl().GET('/api/v1/dataset-versions/{dsv}/validation', { path: { dsv } }),
  });
  const stats = useQuery({
    queryKey: ['stats', dsv, v?.state],
    enabled: tab === 'Statistics',
    queryFn: () => mrl().GET('/api/v1/dataset-versions/{dsv}/stats', { path: { dsv } }),
  });
  const tokenize = useRegistrySubmission(
    ({ body, fresh }: { body: Schemas['DatasetTokenizeRequest']; fresh: boolean }) =>
      submitOnce(
        'tokenize:' + dsv,
        body,
        (headers) =>
          mrl().POST('/api/v1/dataset-versions/{dsv}:tokenize-preview', {
            path: { dsv },
            body,
            headers,
          }),
        fresh ? 'new' : 'reuse',
      ),
  );
  const report = useWorkReport(dsv, tokenize.data?.job_id);
  return (
    <>
      <PageHeader
        title={v ? 'Dataset version ' + String(v.seq) : 'Dataset version'}
        description={v?.schema_id}
      />
      <Failure error={q.error ?? info.error} />
      {q.isPending && <p>Loading version…</p>}
      {v && (
        <div className="grid gap-4">
          <div className={panel}>
            <a href={recordHref('datasets', v.dataset_id)} className={linkClass}>
              All dataset versions
            </a>
            <a className={linkClass} href={recordHref('lineage', dsv)}>
              View lineage
            </a>
            <p role="status">
              {v.state} · {v.row_count?.toLocaleString() ?? 'Pending'} records
            </p>
            {v.state_reason && <pre>{JSON.stringify(v.state_reason, null, 2)}</pre>}
            {info.data?.sensitivity === 'restricted-pii' && (
              <p>Restricted personal data. Handle individual records with care.</p>
            )}
            {v.source_kind === 'hub' && <p>Source · {JSON.stringify(v.source_ref)}</p>}
          </div>
          <div className="flex flex-wrap gap-2">
            {['Browse', 'Validation', 'Statistics', 'Tokenization', 'Transform'].map((t) => (
              <Button
                key={t}
                aria-pressed={t === tab}
                onClick={() => {
                  setTab(t);
                }}
              >
                {t}
              </Button>
            ))}
          </div>
          <section className={panel}>
            <h2>{tab}</h2>
            {tab === 'Validation' || tab === 'Statistics' ? (
              <>
                <Failure error={tab === 'Validation' ? validation.error : stats.error} />
                {tab === 'Validation' ? (
                  <ValidationReport value={validation.data?.report} />
                ) : (
                  <Statistics value={stats.data} splits={v.splits} />
                )}
              </>
            ) : v.state !== 'READY' ? (
              <p>This version must be ready first.</p>
            ) : tab === 'Browse' ? (
              <Records id={dsv} />
            ) : tab === 'Transform' ? (
              <Transform id={dsv} ds={v.dataset_id} schema={v.schema_id} />
            ) : (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  const id = formValue(new FormData(e.currentTarget), 'tokenizer');
                  if (!id) return;
                  const submitter = e.nativeEvent.submitter;
                  tokenize.mutate({
                    body:
                      tokenizerSource === 'model'
                        ? { model_version_id: id }
                        : { tokenizer_artifact_id: id },
                    fresh: submitter instanceof HTMLButtonElement && submitter.value === 'new',
                  });
                }}
              >
                <label>
                  Tokenizer source{' '}
                  <select
                    value={tokenizerSource}
                    onChange={(e) => {
                      setTokenizerSource(e.target.value);
                    }}
                  >
                    <option value="model">Model version</option>
                    <option value="artifact">Tokenizer artifact</option>
                  </select>
                </label>
                <Field
                  key={tokenizerSource}
                  name="tokenizer"
                  label={
                    tokenizerSource === 'model' ? 'Ready model version ID' : 'Tokenizer artifact ID'
                  }
                />
                <Button type="submit" disabled={tokenize.isPending}>
                  Preview tokens
                </Button>
                {tokenize.data && (
                  <Button type="submit" value="new" disabled={tokenize.isPending}>
                    Queue another token preview
                  </Button>
                )}
                <Failure error={tokenize.error} />
                {tokenize.data && <WorkReport query={report} />}
              </form>
            )}
          </section>
        </div>
      )}
    </>
  );
}
export default function VersionPage() {
  const id = useRegistryId();
  return <Version key={id} dsv={id} />;
}
