# P38 laptop acceptance

Run after DG-20 selects the rollout image and hardware profiles and A1 lands
the shared launch and telemetry wiring. Use a solo core and enroll both
laptops. Put the solo core URL, launch secret and test database connection in
the shell environment as `MRL_SERVER`, `MRL_LAUNCH_SECRET` and
`DATABASE_URL`. Keep those values out of results files.

## Submit the workload

Upload two disjoint sets of at least 20 short `rl.prompt.v1` examples. Give
each an arithmetic prompt and its expected answer in `reference`. Publish a
reward with `builtin/math.verify@1` and `answer_extractor: last_number`. Keep
the base model, exact prompts, evaluation policy, maximum generation length,
step budget and pass thresholds fixed across comparisons. Prepare separate
run JSON files for the two rollout modes. Each file uses
`algorithm_id: grpo`, `base_model_version_id`, `reward_version_id`,
`dataset_version_ids`, and the roles selected for that mode. Put the trial
seed in `config.common.seed` and the mode in `config.rollout.mode`.

```sh
mrl runs submit --project "$MRL_M2_PROJECT" --file colocate.json
mrl runs submit --project "$MRL_M2_PROJECT" --file server.json
```

For RL-3, submit three seeds per mode. For RL-4, repeat the colocated run with
a reward of `builtin/text.regex@1` with pattern `^` (always matches), and
then with the math reward and a seeded permutation of the training references.
Use the original references when scoring these controls. For RL-5, set
`config.engine.save_steps` so a checkpoint commits well before the run ends.
Pause after that commit, resume inside the same run, and keep the checkpoint
manifest from the resumed attempt's input. A retry after a trainer interruption
can also test in-place recovery from that checkpoint.

For each RL-6 case start a separate server-mode run. Wait for the collector
to record the active transfer, then stop the rollout process on laptop B or
unplug its Ethernet link. Record the UTC time immediately before the physical
action as `fault_at` in the case evidence. Keep the trainer and collector
clocks synchronized. Restore the peer only after capturing the fault.
If the version finished before the fault, repeat the case and keep the new
observation. After the run ends, collect its history.

```sh
uv run --locked python tests/gpu/m2/collect_run.py "$RUN_ID" \
  --wait-transfer --output transfer.json
uv run --locked python tests/gpu/m2/collect_run.py "$RUN_ID" --output history.json
```

The second command retrieves all pages of attempts, checkpoints, policies and
rollout batches. It writes evidence only if the database invariants pass.
Use it for ordinary and resumed runs too.

## Score and check the evidence

Stage the original model and the files from the final committed checkpoint on
a machine with the pinned TRL Python environment. Score the training and
held-out prompts separately with the same original reward policy JSON. The
command returns paired scores in input order and KL on the base completions.

```sh
"$TRL_PYTHON" tests/gpu/m2/score_toy.py "$BASE" "$CHECKPOINT" \
  held-out.jsonl original-policy.json --max-tokens "$MAX_TOKENS" > held-out-scores.json
```

Assemble one session JSON file with these fields:

- `behavior.colocate` and `behavior.server` have `min_gain`, `max_steps`, and
  `runs` containing the recorded `seed`, `steps`, and the score files under
  `rewards` and `held_out`.
- `null` has `max_kl`, `max_abs_gain`, and entries `constant` and `shuffled`
  with `held_out_kl` and the original-policy scores under `rewards`.
- `sync.colocate` and `sync.server` each contain a collector's history.
- `resume` contains the resumed run's history plus `resume_manifest` from
  its committed checkpoint input.
- `faults.kill_rollout` and `faults.unplug_ethernet` each contain the run's
  history plus `transfer_observation` from its live collector and the UTC
  `fault_at` timestamp (RFC 3339).

```sh
MRL_M2_GPU_RESULTS=/path/to/session.json uv run --locked pytest -q -s tests/gpu/m2
```

Run the complete workload twice. Record the numeric results and the commit
used for each session in the local P38 handoff.
