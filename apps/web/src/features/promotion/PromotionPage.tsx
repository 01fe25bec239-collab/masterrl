import { Link } from '@tanstack/react-router';
import { useId, useState } from 'react';
import { describeError } from '@mrl/api-client';
import { Button, KeyValueList, PlainError, formatDateTime } from '@mrl/ui';
import type { Schemas } from '../../app/session';
import { StateBadge } from '../evals/parts';
import { stageWords, useDecide, usePromotions, useRequestPromotion, type Promotion } from './api';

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

/** The promotion stage, gates and approvals for the open model version. */
export default function PromotionPage({ version: v }: { version: Schemas['ModelVersionInfo'] }) {
  const mv = v.id;
  const prj = v.scope?.project_id;
  const promotions = usePromotions(prj, mv);
  if (!prj || v.state !== 'READY') return null;
  const all = promotions.data?.items ?? [];
  const open = all.find((p) => p.state === 'REQUESTED');
  const latest = all[0];
  const error = promotions.isError ? describeError(promotions.error) : null;
  return (
    <section id="promotion" aria-labelledby="promotion-title" className="flex flex-col gap-6">
      <h2 id="promotion-title">Promotion</h2>
      {error && (
        <PlainError
          headingLevel={3}
          code={error.code}
          detail={error.detail}
          traceId={error.traceId}
        />
      )}
      <KeyValueList
        items={[
          { key: 'Model version', value: `${v.id} (version ${String(v.seq)})` },
          { key: 'Stage', value: stageWords[v.stage] ?? v.stage },
        ]}
      />
      {latest && (
        <section aria-labelledby="latest-title" className="flex flex-col gap-3">
          <h3 id="latest-title" className="text-lg font-semibold">
            Latest request
          </h3>
          <span className="flex flex-wrap items-center gap-2">
            <StateBadge state={latest.state} />
            <span className="text-sm text-fg-muted">
              asked by {latest.requested_by} on {formatDateTime(new Date(latest.requested_at))}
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
      {promotions.isSuccess && !open && v.stage !== 'APPROVED' && v.stage !== 'ARCHIVED' && (
        <Request prj={prj} mv={mv} />
      )}
    </section>
  );
}
