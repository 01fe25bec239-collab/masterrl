import { control } from '../../providers/shared';

export function ModelScores() {
  return (
    <label>
      Reward model scores
      <textarea name="rm" className={control} required rows={4} />
      <small>Subtract the model score for B from its score for A.</small>
    </label>
  );
}
