import { useEffect, useMemo, useState } from 'react';
import { GpuGauge, LiveMetricsStore, SseParser, TimeSeriesChart } from '@mrl/ui';
import { mrl, type Schemas } from '../../../app/session';
import type { MachinePanelProps } from '../machine-panels.registry';
import { gb } from '../shared';

type Sample = Schemas['MachineLiveSample'];

const RETRY_MS = 5000;

/** Follows `GET /machines/{node}/live`, reconnecting after a drop. */
function useLiveSamples(machineId: string, onSample: (s: Sample) => void) {
  const [state, setState] = useState<'connecting' | 'live' | 'ended' | 'retrying'>('connecting');
  useEffect(() => {
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const open = async () => {
      try {
        const res = await mrl().stream(`/api/v1/machines/${machineId}/live`, {
          signal: abort.signal,
        });
        abort.signal.throwIfAborted();
        if (res.status === 404) {
          setState('ended');
          return;
        }
        if (!res.ok || !res.body) throw new Error(`status ${res.status.toString()}`);
        setState('live');
        const last = { removed: false };
        const parser = new SseParser((e) => {
          if (abort.signal.aborted || e.type !== 'sample' || !e.json) return;
          const sample = e.json as Sample;
          last.removed = sample.status === 'DECOMMISSIONED';
          onSample(sample);
        });
        const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          parser.push(value);
        }
        if (last.removed) {
          if (!abort.signal.aborted) setState('ended');
          return;
        }
      } catch {
        // A broken connection follows the same retry path as a clean close.
      }
      if (abort.signal.aborted) return;
      setState('retrying');
      timer = setTimeout(() => void open(), RETRY_MS);
    };
    void open();
    return () => {
      abort.abort();
      if (timer) clearTimeout(timer);
    };
  }, [machineId, onSample]);
  return state;
}

/** Live GPU and memory charts for the machine. */
export default function LivePanel({ machineId }: MachinePanelProps) {
  const store = useMemo(() => new LiveMetricsStore(1800), []);
  const [last, setLast] = useState<Sample | null>(null);
  const onSample = useMemo(
    () => (s: Sample) => {
      const x = (s.at ? Date.parse(s.at) : Date.now()) / 1000;
      for (const g of s.gpus) {
        if (g.utilization_percent !== null && g.utilization_percent !== undefined)
          store.appendPoints(`gpu${g.index.toString()}-busy`, [[x, g.utilization_percent]]);
        if (
          g.memory_used_bytes !== null &&
          g.memory_used_bytes !== undefined &&
          g.memory_total_bytes > 0
        )
          store.appendPoints(`gpu${g.index.toString()}-mem`, [
            [x, (100 * g.memory_used_bytes) / g.memory_total_bytes],
          ]);
      }
      if (s.ram_used_bytes !== null && s.ram_used_bytes !== undefined && s.ram_total_bytes)
        store.appendPoints('ram', [[x, (100 * s.ram_used_bytes) / s.ram_total_bytes]]);
      setLast(s);
    },
    [store],
  );
  const state = useLiveSamples(machineId, onSample);
  const memoryLabel = last?.unified_memory ? 'Unified memory (shared with the GPU)' : 'Memory';
  const series = [
    ...(last?.gpus ?? []).flatMap((g) => [
      {
        id: `gpu${g.index.toString()}-busy`,
        label: `GPU ${g.index.toString()} busy`,
        rank: g.index,
      },
      {
        id: `gpu${g.index.toString()}-mem`,
        label: `GPU ${g.index.toString()} memory`,
        rank: g.index,
      },
    ]),
    { id: 'ram', label: memoryLabel },
  ];
  return (
    <div className="flex flex-col gap-3">
      <p role="status" className="text-sm text-fg-muted">
        {state === 'live'
          ? 'Live'
          : state === 'retrying'
            ? 'Reconnecting…'
            : state === 'ended'
              ? 'This machine was removed.'
              : 'Connecting…'}
      </p>
      {last && (
        <div className="flex flex-wrap gap-3">
          {last.gpus.map((g) => (
            <GpuGauge
              key={g.index}
              name={`GPU ${g.index.toString()}: ${g.model}`}
              utilizationPct={g.utilization_percent ?? 0}
              memoryUsedGb={(g.memory_used_bytes ?? 0) / 2 ** 30}
              memoryTotalGb={g.memory_total_bytes / 2 ** 30}
              temperatureC={g.temperature_c ?? undefined}
            />
          ))}
          <p>
            {memoryLabel}: {gb(last.ram_used_bytes)} of {gb(last.ram_total_bytes)}
            {last.memory_pressure ? ` · pressure ${last.memory_pressure}` : ''}
          </p>
        </div>
      )}
      <TimeSeriesChart title="Use over time" series={series} store={store} xLabel="Time" unit="%" />
    </div>
  );
}
