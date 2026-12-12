import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useEffect, useEffectEvent, useRef, useState } from 'react';
import { Button } from '@mrl/ui';
import { mrl, type Schemas } from '../../app/session';
import { Failure, panel } from '../models/registry-ui';
import { submitOnce } from '../models/submission';
import { control } from '../providers/shared';

type Item = Schemas['FeedbackItem'];
type Value = NonNullable<Schemas['FeedbackRecordInput']['value']>;

export function Answers({ item }: { item: Item }) {
  return (
    <div className="grid gap-3">
      <div className="rounded-md bg-bg p-3">
        <strong>Prompt</strong>
        <p className="whitespace-pre-wrap break-words">{item.prompt}</p>
      </div>
      <div className={item.kind === 'pairwise' ? 'grid gap-3 sm:grid-cols-2' : 'grid gap-3'}>
        {(item.kind === 'pairwise'
          ? [
              ['Left answer', item.left],
              ['Right answer', item.right],
            ]
          : [['Answer', item.response]]
        ).map(([label, text]) => (
          <div className="min-w-0 rounded-md border border-border p-3" key={label}>
            <strong>{label}</strong>
            <p className="whitespace-pre-wrap break-words">{text}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

export function LabelButtons({
  item,
  disabled,
  save,
  shortcuts = true,
}: {
  item: Item;
  disabled: boolean;
  shortcuts?: boolean;
  save: (value: Value) => void;
}) {
  const [text, setText] = useState('');
  const shortcut = useEffectEvent((e: KeyboardEvent) => {
    if (
      !shortcuts ||
      disabled ||
      item.kind !== 'pairwise' ||
      !e.altKey ||
      e.ctrlKey ||
      e.metaKey ||
      e.repeat
    )
      return;
    const keys: Record<string, string> = {
      ArrowLeft: 'left',
      ArrowRight: 'right',
      ArrowDown: 'tie',
    };
    const pick = keys[e.key];
    if (pick) {
      e.preventDefault();
      save({ choice: pick });
    }
  });
  useEffect(() => {
    window.addEventListener('keydown', shortcut);
    return () => {
      window.removeEventListener('keydown', shortcut);
    };
  }, []);
  if (item.kind === 'pairwise')
    return (
      <div className="flex flex-wrap gap-2">
        <Button
          disabled={disabled}
          aria-keyshortcuts={shortcuts ? 'Alt+ArrowLeft' : undefined}
          onClick={() => {
            save({ choice: 'left' });
          }}
        >
          Left is better
        </Button>
        <Button
          disabled={disabled}
          aria-keyshortcuts={shortcuts ? 'Alt+ArrowRight' : undefined}
          onClick={() => {
            save({ choice: 'right' });
          }}
        >
          Right is better
        </Button>
        <Button
          disabled={disabled}
          aria-keyshortcuts={shortcuts ? 'Alt+ArrowDown' : undefined}
          onClick={() => {
            save({ choice: 'tie' });
          }}
        >
          Tie
        </Button>
      </div>
    );
  if (item.kind === 'thumbs')
    return (
      <div className="flex flex-wrap gap-2">
        <Button
          disabled={disabled}
          onClick={() => {
            save({ thumb: 'up' });
          }}
        >
          Thumbs up
        </Button>
        <Button
          disabled={disabled}
          onClick={() => {
            save({ thumb: 'down' });
          }}
        >
          Thumbs down
        </Button>
      </div>
    );
  if (item.kind === 'rating')
    return (
      <div className="flex flex-wrap gap-2" role="group" aria-label="Rating">
        {Array.from(
          { length: item.scale_max - item.scale_min + 1 },
          (_, i) => item.scale_min + i,
        ).map((rating) => (
          <Button
            disabled={disabled}
            key={rating}
            onClick={() => {
              save({ rating });
            }}
          >
            {rating}
          </Button>
        ))}
      </div>
    );
  return (
    <div className="grid gap-2">
      <label className="grid gap-1">
        Corrected answer
        <textarea
          className={control}
          value={text}
          onChange={(e) => {
            setText(e.target.value);
          }}
        />
      </label>
      <div>
        <Button
          disabled={disabled || !text.trim()}
          onClick={() => {
            save({ text });
          }}
        >
          Save correction
        </Button>
      </div>
    </div>
  );
}

export default function Annotate({ task }: { task: Schemas['FeedbackTask'] }) {
  const qc = useQueryClient();
  const [item, setItem] = useState<Item>();
  const [empty, setEmpty] = useState(false);
  const [receipt, setReceipt] = useState<Schemas['FeedbackRecordReceipt']>();
  const [reason, setReason] = useState('');
  const [elapsed, setElapsed] = useState(0);
  const started = useRef(0);
  useEffect(() => {
    if (!item || receipt) return;
    const timer = window.setInterval(() => {
      setElapsed(Math.floor((performance.now() - started.current) / 1000));
    }, 1000);
    return () => {
      window.clearInterval(timer);
    };
  }, [item, receipt]);
  const heading = useRef<HTMLHeadingElement>(null);
  const next = useMutation({
    mutationFn: async () => {
      const current = await mrl().POST('/api/v1/feedback/tasks/{ft}/next-item', {
        path: { ft: task.id },
      });
      if (current && !current.lease_id) {
        throw new Error('This item has no active assignment. Ask for the next item.');
      }
      return { current, receivedAt: performance.now() };
    },
    onSuccess: ({ current, receivedAt }) => {
      if (current?.id !== item?.id || current?.lease_id !== item?.lease_id) {
        started.current = receivedAt;
        setElapsed(0);
        setReason('');
        save.reset();
      }
      setReceipt(undefined);
      setItem(current ?? undefined);
      setEmpty(!current);
      heading.current?.focus();
    },
  });
  const save = useMutation({
    mutationFn: (body: Schemas['FeedbackRecordInput']) =>
      submitOnce(`feedback-record:${item?.id}`, body, (headers) =>
        mrl().POST('/api/v1/feedback/items/{fi}/records', {
          path: { fi: item?.id ?? '' },
          body: { ...body, client_key: headers['Idempotency-Key'] },
        }),
      ),
    onSuccess: (result) => {
      setReceipt(result.value);
      void result.acknowledge?.();
      void qc.invalidateQueries({ queryKey: ['feedback-task', task.id] });
      void qc.invalidateQueries({ queryKey: ['feedback-agreement', task.id] });
    },
  });
  const submit = (answer: Pick<Schemas['FeedbackRecordInput'], 'value' | 'skip_reason'>) => {
    if (!item?.lease_id) return;
    const time_ms = Math.min(2147483647, Math.round(performance.now() - started.current));
    save.mutate({
      ...answer,
      lease_id: item.lease_id,
      time_ms,
      ...(receipt ? { supersedes_id: receipt.id } : {}),
    });
  };
  const guidelines = item?.guidelines ?? task.guidelines;
  return (
    <section className={panel} aria-labelledby="annotate-title">
      <h2 className="font-semibold" id="annotate-title" ref={heading} tabIndex={-1}>
        Annotate
      </h2>
      {guidelines && <p className="whitespace-pre-wrap break-words">{guidelines}</p>}
      {item && (
        <>
          <p className="text-sm text-muted" role="timer">
            Elapsed time · {elapsed} s
          </p>
          <Answers item={item} />
          {item.kind === 'pairwise' && (
            <p className="text-sm text-muted">Keyboard shortcuts · Alt + Left, Right or Down</p>
          )}
          <LabelButtons
            key={item.lease_id}
            item={item}
            disabled={save.isPending || next.isPending}
            save={(value) => {
              submit({ value });
            }}
          />
          <label className="grid gap-1">
            Reason for skipping
            <input
              className={control}
              maxLength={200}
              value={reason}
              onChange={(e) => {
                setReason(e.target.value);
              }}
            />
          </label>
          <div>
            <Button
              disabled={save.isPending || next.isPending || !reason.trim()}
              onClick={() => {
                submit({ skip_reason: reason.trim() });
              }}
            >
              Skip item
            </Button>
          </div>
        </>
      )}
      {receipt && <p role="status">{receipt.skipped ? 'Item skipped.' : 'Label saved.'}</p>}
      {save.isError && (
        <div>
          <Button
            onClick={() => {
              save.mutate(save.variables);
            }}
          >
            Retry submission
          </Button>
        </div>
      )}
      {empty && <p role="status">There are no more items assigned to you.</p>}
      <div>
        <Button
          variant="primary"
          disabled={next.isPending || save.isPending}
          onClick={() => {
            next.mutate();
          }}
        >
          {item || empty ? 'Next item' : 'Get an item'}
        </Button>
      </div>
      <Failure error={next.error ?? save.error} />
    </section>
  );
}
