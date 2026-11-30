import { describeError } from '@mrl/api-client';
import { useQuery } from '@tanstack/react-query';
import { Suspense, lazy, useMemo } from 'react';
import { AsyncView, LoadingState, MaturityBadge, PageHeader, type Maturity } from '@mrl/ui';
import { visibleFor } from '../../app/pages';
import { usePrefs } from '../../app/prefs';
import { mrl, type Schemas } from '../../app/session';
import { enginesSlots } from './engines-slots.registry';

const statusWords: Record<string, string> = {
  PENDING_APPROVAL: 'Waiting for approval',
  PROBING: 'Being checked',
  ENABLED: 'Ready',
  DISABLED: 'Turned off',
  REVOKED: 'Withdrawn',
};

const hardwareWords: Record<string, string> = {
  cpu: 'CPU',
  nvidia: 'NVIDIA GPU',
  amd: 'AMD GPU',
  apple: 'Apple silicon',
};

function hw(h: string) {
  return hardwareWords[h] ?? h;
}

function Methods({ items, hardware }: { items: Schemas['CapabilityItem'][]; hardware: string[] }) {
  return (
    <ul aria-label="Training methods" className="flex flex-col gap-2">
      {items.map((c) => (
        <li
          key={`${c.engine}-${c.version}-${c.algorithm}`}
          className="rounded-md border border-border p-3"
        >
          <p className="flex flex-wrap items-center gap-2 font-medium">
            {c.display_name}
            <MaturityBadge level={c.maturity as Maturity} />
            <span className="text-sm font-normal text-fg-muted">
              {c.engine} {c.version}
            </span>
          </p>
          {c.runnable ? (
            <p>
              Probed on connected hardware:{' '}
              {c.enabled_hardware
                .filter((h) => hardware.includes(h))
                .map(hw)
                .join(', ') || 'none yet'}
              . Compatibility with your settings is estimated until a machine checks them.
            </p>
          ) : (
            <ul className="ml-5 list-disc">
              {c.problems.map((p) => (
                <li key={`${p.code}-${p.path ?? ''}`}>
                  {p.message} {p.hint}
                </li>
              ))}
            </ul>
          )}
        </li>
      ))}
    </ul>
  );
}

/** The engines installed, their versions and checks, and which methods can run on your machines. */
export default function EnginesPage() {
  const { mode } = usePrefs();
  const engines = useQuery({ queryKey: ['engines'], queryFn: () => mrl().GET('/api/v1/engines') });
  const capabilities = useQuery({
    queryKey: ['capabilities'],
    queryFn: () => mrl().GET('/api/v1/capabilities'),
  });
  const slots = useMemo(
    () =>
      visibleFor(enginesSlots, mode)
        .toSorted((a, b) => a.order - b.order)
        .map((s) => ({ ...s, Slot: lazy(s.load) })),
    [mode],
  );
  return (
    <>
      <PageHeader
        title="Engines"
        description="What trains your models, and what it can do on your machines."
      />
      <section aria-labelledby="cap-h" className="mb-6">
        <h2 id="cap-h" className="mb-2 text-lg font-semibold">
          What you can train
        </h2>
        <AsyncView
          noun="training methods"
          status={capabilities.status}
          data={capabilities.data}
          error={describeError(capabilities.error)}
          onRetry={() => void capabilities.refetch()}
          isEmpty={(c) => c.items.length === 0}
          empty={{
            title: 'No methods yet',
            description: 'Methods show here once an engine is ready.',
          }}
        >
          {(c) => (
            <>
              <p className="mb-2">
                Your machines:{' '}
                {c.hardware.length > 0 ? c.hardware.map(hw).join(', ') : 'none connected'}.
              </p>
              <Methods
                hardware={c.hardware}
                items={mode === 'advanced' ? c.items : c.items.filter((i) => i.runnable)}
              />
            </>
          )}
        </AsyncView>
      </section>
      <section aria-labelledby="eng-h" className="mb-6">
        <h2 id="eng-h" className="mb-2 text-lg font-semibold">
          Engines
        </h2>
        <AsyncView
          noun="engines"
          status={engines.status}
          data={engines.data}
          error={describeError(engines.error)}
          onRetry={() => void engines.refetch()}
          isEmpty={(e) => e.items.length === 0}
          empty={{
            title: 'No engines',
            description: 'The app adds its own engines when it starts.',
          }}
        >
          {(e) => (
            <ul aria-label="Engines" className="flex flex-col gap-2">
              {e.items.map((engine) => (
                <li key={engine.name} className="rounded-md border border-border p-3">
                  <p className="font-medium">{engine.display_name}</p>
                  {engine.description && <p>{engine.description}</p>}
                  <ul className="ml-5 list-disc">
                    {engine.versions.map((v) => (
                      <li key={v.version}>
                        {v.version}: {statusWords[v.status] ?? v.status}
                        {Object.keys(v.hardware).length > 0 &&
                          ` · ${Object.entries(v.hardware)
                            .map(([h, s]) => `${hw(h)} ${s === 'ENABLED' ? 'passed' : 'failed'}`)
                            .join(', ')}`}
                        {mode === 'advanced' &&
                          v.algorithms.length > 0 &&
                          ` · ${v.algorithms.join(', ')}`}
                      </li>
                    ))}
                  </ul>
                </li>
              ))}
            </ul>
          )}
        </AsyncView>
      </section>
      {slots.map(({ id, title, Slot }) => (
        <section key={id} aria-labelledby={`${id}-h`} className="mb-6">
          <h2 id={`${id}-h`} className="mb-2 text-lg font-semibold">
            {title}
          </h2>
          <Suspense fallback={<LoadingState label={`Loading ${title}`} />}>
            <Slot />
          </Suspense>
        </section>
      ))}
    </>
  );
}
