import { readFileSync } from 'node:fs';
export function getStaticPaths() {
  return ['sft.prompt_completion.v1', 'rl.prompt.v1'].map((example) => ({ params: { example } }));
}
export function GET({ params }) {
  return new Response(readFileSync('../examples/guided/' + params.example + '.jsonl'));
}
