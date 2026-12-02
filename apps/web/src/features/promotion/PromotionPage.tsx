import { Link, useParams } from '@tanstack/react-router';
import { useId, useState } from 'react';
import { describeError } from '@mrl/api-client';
import { AsyncView, Button, KeyValueList, PageHeader, PlainError, formatDateTime } from '@mrl/ui';
import { useProjectId } from '../evals/api';
import { StateBadge } from '../evals/parts';
import {
  stageWords,
  useDecide,
  useModelVersion,
  usePromotions,
  useRequestPromotion,
  type Promotion,
} from './api';

function Gates({ p }: { p: Promotion }) {
  return (
    <table className="w-full text-left">
      <caption className="sr-only">Each gate and whether it is met</caption>
      <thead>
        <tr className="border-b border-border">
          <th scope="col" className="py-2 pr-4">
            Gate
          </th>
          <th scope="col" className="py-2 pr-4">
            Result
          </th>
          <th scope="col" className="py-2 pr-4">
            Met?
          </th>
        </tr>
      </thead>
      <tbody>
        {p.gates.map((g) => (
          <tr
            key={`${g.suite_id}-${g.task}-${g.metric}`}
            className="border-b border-border align-top"
          >
            <th scope="row" className="py-2 pr-4 font-normal">
              {g.task} · {g.metric}
              {g.evaluation_id && (
                <Link
                  to={`/evals/${g.evaluation_id}`}
                  className="block text-sm text-accent underline"
                >
                  The evaluation used
                </Link>
              )}
            </th>
            <td className="py-2 pr-4">
              {g.value !== null && g.value !== undefined ? g.value.toFixed(3) : '—'}
              {g.ci && (
                <span className="block text-sm text-fg-muted">
                  95% interval {g.ci[0]?.toFixed(3)} to {g.ci[1]?.toFixed(3)}
                </span>
              )}
              {g.delta && (
                <span className="block text-sm text-fg-muted">
                  Change from baseline {g.delta[0]?.toFixed(3)} ({g.delta[1]?.toFixed(3)} to{' '}
                  {g.delta[2]?.toFixed(3)})
                </span>
              )}
              {!g.independent && (
                <span className="block text-sm">
                  Scores with a reward this model was trained on.
                </span>
              )}
            </td>
            <td className="py-2 pr-4">
              <span className="font-medium">{g.passed ? 'Yes' : 'No'}</span>
              <span className="block text-sm text-fg-muted">{g.reason}</span>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Decide({ prj, mv, p }: { prj: string | undefined; mv: string; p: Promotion }) {
  const decide = useDecide(prj, mv);
  const [comment, setComment] = useState('');
  const id = useId();
  const error = decide.isError ? describeError(decide.error) : null;
  return (
    <div className="flex flex-col gap-2">
      <label htmlFor={id} className="font-medium">
        Comment (optional)
      </label>
      <textarea
        id={id}
        rows={2}
        maxLength={2000}
        className="max-w-xl rounded-md border border-border bg-bg px-3 py-2"
        value={comment}
        onChange={(e) => {
          setComment(e.target.value);
        }}
      />
      <div className="flex gap-2">
        <Button
          variant="primary"
          disabled={decide.isPending}
          onClick={() => {
            decide.mutate({ prm: p.id, approve: true, comment });
          }}
        >
          Approve
        </Button>
        <Button
          disabled={decide.isPending}
          onClick={() => {
            decide.mutate({ prm: p.id, approve: false, comment });
          }}
        >
          Reject
        </Button>
      </div>
      {error && (
        <PlainError
          headingLevel={3}
          code={error.code}
          detail={error.detail}
          traceId={error.traceId}
        />
      )}
    </div>
  );
}

function Request({ prj, mv }: { prj: string | undefined; mv: string }) {
  const request = useRequestPromotion(prj, mv);
  const [note, setNote] = useState('');
  const id = useId();
  const error = request.isError ? describeError(request.error) : null;
  return (
    <form
      aria-label="Ask for promotion"
      className="flex max-w-xl flex-col gap-2"
      onSubmit={(e) => {
        e.preventDefault();
        request.mutate(note);
      }}
    >
      <label htmlFor={id} className="font-medium">
        Why this version (optional)
      </label>
      <textarea
        id={id}
        rows={2}
        maxLength={2000}
        className="rounded-md border border-border bg-bg px-3 py-2"
        value={note}
        onChange={(e) => {
          setNote(e.target.value);
        }}
      />
      <div>
        <Button type="submit" variant="primary" disabled={request.isPending}>
          {request.isPending ? 'Checking the gates…' : 'Ask for promotion'}
        </Button>
      </div>
      {error && (
        <PlainError
          headingLevel={3}
          code={error.code}
          detail={error.detail}
          traceId={error.traceId}
        />
      )}
    </form>
  );
}

/** Promotion of one model version: its stage, the gates and the approvals (a standalone page
 * until the model version page has a slot for it). */
export default function PromotionPage() {
  const mv =
    useParams({ strict: false, select: (p: Record<string, string>) => p.modelVersionId }) ?? '';
  const prj = useProjectId();
  const version = useModelVersion(mv);
  const promotions = usePromotions(prj, mv);
  return (
    <>
      <PageHeader
        title="Promotion"
        description="A model version moves to Approved only through the project's gates and someone's approval."
      />
      <AsyncView
        noun="the model version"
        status={version.status}
        data={version.data}
        error={describeError(version.error)}
        onRetry={() => void version.refetch()}
        empty={{ title: '', description: '' }}
      >
        {(v) => {
          const all = promotions.data?.items ?? [];
          const open = all.find((p) => p.state === 'REQUESTED');
          const latest = all[0];
          return (
            <div className="flex flex-col gap-6">
              <KeyValueList
                items={[
                  { key: 'Model version', value: `${v.id} (version ${String(v.seq)})` },
                  { key: 'Stage', value: stageWords[v.stage] ?? v.stage },
                ]}
              />
              {latest && (
                <section aria-labelledby="latest-title" className="flex flex-col gap-3">
                  <h2 id="latest-title" className="text-lg font-semibold">
                    Latest request
                  </h2>
                  <span className="flex flex-wrap items-center gap-2">
                    <StateBadge state={latest.state} />
                    <span className="text-sm text-fg-muted">
                      asked by {latest.requested_by} on{' '}
                      {formatDateTime(new Date(latest.requested_at))}
                      {' · '}
                      {latest.approvals.filter((a) => a.decision === 'APPROVE').length} of{' '}
                      {latest.approvals_needed} approvals
                    </span>
                  </span>
                  {latest.reason && <p>{latest.reason}</p>}
                  {latest.note && <p className="italic">“{latest.note}”</p>}
                  <Gates p={latest} />
                  {latest.approvals.length > 0 && (
                    <ul aria-label="Decisions" className="flex flex-col gap-1 text-sm">
                      {latest.approvals.map((a) => (
                        <li key={a.approver}>
                          {a.decision === 'APPROVE' ? 'Approved' : 'Rejected'} by {a.approver}
                          {a.comment ? `: ${a.comment}` : ''}
                        </li>
                      ))}
                    </ul>
                  )}
                  {open && <Decide prj={prj} mv={mv} p={open} />}
                </section>
              )}
              {!open && v.stage !== 'APPROVED' && v.stage !== 'ARCHIVED' && (
                <Request prj={prj} mv={mv} />
              )}
            </div>
          );
        }}
      </AsyncView>
    </>
  );
}
