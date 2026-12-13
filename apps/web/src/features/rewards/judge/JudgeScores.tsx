import { control } from '../../providers/shared';

export function JudgeScores() {
  return (
    <label>
      Judge scores
      <textarea name="judge" className={control} required rows={4} />
      <small>
        Use the same weighted rubric for both answers. This page makes no provider calls.
      </small>
    </label>
  );
}
