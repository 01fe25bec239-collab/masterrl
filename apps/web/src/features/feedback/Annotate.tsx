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
  const heading = useRef<HTMLHeadingElement>(null);
  const next = useMutation({
    mutationFn: () =>
      mrl().POST('/api/v1/feedback/tasks/{ft}/next-item', { path: { ft: task.id } }),
    onSuccess: (current) => {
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
  const submit = (answer: Schemas['FeedbackRecordInput']) => {
    save.mutate({ ...answer, ...(receipt ? { supersedes_id: receipt.id } : {}) });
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
          <Answers item={item} />
          {item.kind === 'pairwise' && (
            <p className="text-sm text-muted">Keyboard shortcuts · Alt + Left, Right or Down</p>
          )}
          <LabelButtons
            key={item.id}
            item={item}
            disabled={save.isPending || next.isPending}
            save={(value) => {
              submit({ value });
            }}
          />
          <div>
            <Button
              disabled={save.isPending || next.isPending}
              onClick={() => {
                submit({ skip_reason: 'Skipped by reviewer' });
              }}
            >
              Skip item
            </Button>
          </div>
        </>
      )}
      {receipt && <p role="status">Label saved.</p>}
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
