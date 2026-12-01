import { Graph } from './Graph';
export default function RunLineage({ runId }: { runId: string }) {
  return <Graph id={runId} />;
}
