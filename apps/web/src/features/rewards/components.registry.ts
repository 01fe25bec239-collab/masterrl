import type { ComponentType } from 'react';
import type { CatalogItem, Component } from './model';
import { custom, judgeRef } from './model';
import { Builtin, Python, Rubric } from './Widgets';
import { RewardModel } from './rm/RewardModel';

/** P46 widgets edit one policy component. The caller owns its ID and weight. */
export interface WidgetProps {
  project: string;
  item: Component;
  entry?: CatalogItem;
  onChange: (item: Component) => void;
}

export interface ComponentWidget {
  title: string;
  editor: ComponentType<WidgetProps>;
  explain: (entry?: CatalogItem) => string;
}

function builtin(title: string, description?: string): ComponentWidget {
  return { title, editor: Builtin, explain: (entry) => description ?? entry?.description ?? title };
}

/** Keyed by versioned reward reference. New server components also work with SchemaForm. */
export const widgets: Readonly<Record<string, ComponentWidget>> = {
  'builtin/math.verify@1': builtin(
    'Math answer',
    'Gives +1 when the final answer matches the reference.',
  ),
  'builtin/math.numeric_close@1': builtin('Number within tolerance'),
  'builtin/text.exact_match@1': builtin('Exact text match'),
  'builtin/text.contains@1': builtin('Required words'),
  'builtin/text.regex@1': builtin('Text pattern'),
  'builtin/format.regex_full@1': builtin('Whole answer pattern'),
  'builtin/format.json_schema@1': builtin('JSON format'),
  'builtin/format.think_answer_tags@1': builtin('Reasoning and answer tags'),
  'builtin/lang.match@1': builtin('Writing system'),
  'builtin/length.target_band@1': builtin('Target length'),
  'builtin/length.soft_overlong@1': builtin('Long answer penalty'),
  'builtin/length.penalty_linear@1': builtin('Linear length penalty'),
  'builtin/code.compiles@1': builtin('Python compilation'),
  'builtin/code.unit_tests@1': builtin('Python tests'),
  python: {
    title: 'Custom Python',
    editor: Python,
    explain: () => 'Runs your own component in the Linux reward sandbox.',
  },
  [judgeRef]: {
    title: 'AI judge',
    editor: Rubric,
    explain: () =>
      'Describe what a good answer must do. The server currently refuses judge policies.',
  },
  // <mrl:entries P46> P46 entries go right below this line.
  'builtin/learned_rm@1': {
    title: 'Reward model',
    editor: RewardModel,
    explain: () => 'Choose a merged reward model from this project.',
  },
  ...({
    [judgeRef]: {
      title: 'AI judge',
      editor: Rubric,
      explain: () =>
        'Choose a provider and weight each criterion. Review the notice before sending answers.',
    },
  } as Record<string, ComponentWidget>),
};

export const widgetFor = (ref: string): ComponentWidget =>
  widgets[custom(ref) ? 'python' : ref] ?? builtin(ref);
