import type { Schemas } from '../../app/session';

type Candidate = { text: string; model: { id: string; subject: string } };

export function pairwiseTask(key: string) {
  return { name: 'playground-' + key, kind: 'pairwise' };
}

export function comparison(me: Schemas['Me'], prompt: string, winner: Candidate, other: Candidate) {
  const principal =
    me.principal_kind === 'local_owner' ? 'local-owner' : (me.token_id ?? me.user?.id);
  if (!principal) throw new Error('Sign in before saving feedback.');
  return {
    prompt,
    response_a: winner.text,
    response_b: other.text,
    origin: {
      made_by: principal,
      preferred: 'a',
      model_a: winner.model.subject,
      model_b: other.model.subject,
      session_a: winner.model.id,
      session_b: other.model.id,
    },
  };
}
