import { useState } from 'react';
import { control } from '../providers/shared';
const key = 'mrl.weightlab.mode';
export function defaultMode() {
  try {
    return localStorage.getItem(key) === 'ask_every_time' ? 'ask_every_time' : 'auto_review';
  } catch {
    return 'auto_review';
  }
}
export default function Settings() {
  const [mode, setMode] = useState(defaultMode);
  return (
    <label>
      Approval mode
      <select
        className={control}
        value={mode}
        onChange={(e) => {
          setMode(e.target.value);
          localStorage.setItem(key, e.target.value);
        }}
      >
        <option value="auto_review">Auto-review</option>
        <option value="ask_every_time">Ask every time</option>
      </select>
      Full permission is available only when starting an individual session.
    </label>
  );
}
