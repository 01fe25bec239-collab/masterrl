# P38 laptop acceptance

Run after the rollout image and hardware profile are selected. Use the same toy
dataset, pinned reward, held-out prompts, and run budgets across the paired
comparisons. Record the minimum effect, the null tolerance and the maximum step
budget before starting. Gather at least 20 paired scores per seed and use three
seeds for each rollout mode. Run the complete workload twice.

On laptop A, run the constant and shuffled reward controls, a normal training
run, and a stop followed by resume from a committed checkpoint. On A and B with
Ethernet, run a two-role training job. In separate runs, stop the rollout
process on B during a transfer and unplug Ethernet during a transfer. Record
the interrupted policy number before recovering the peer. Run `just invariants`
after each case.

Collect these values in a JSON file for each session:

- `behavior.colocate` and `behavior.server`: `min_gain`, `max_steps`, and
  `runs` containing `seed`, `steps`, `rewards: {before, after}` and
  `held_out: {before, after}`. Values in each pair are arrays in identical prompt order.
- `null`: `max_kl`, `max_abs_gain`, and `constant` and `shuffled` with
  `held_out_kl` and `rewards: {before, after}`.
- `sync.colocate` and `sync.server`: `policy_versions` and `rollout_batches`
  from all pages of the run's history endpoints, plus `invariants` from the
  invariant checker.
- `resume`: the history above, `checkpoint` with `state`, `step`, and
  `policy_version`, plus `last_version_before_restart`, `first_recovered_policy`
  from policy history and `resumed_final_step`.
- `faults.kill_rollout` and `faults.unplug_ethernet`: the history above and
  `interrupted_policy_version`, `recovered`, and either `first_recovered_policy`
  or the terminal `failure` with `class` and `sub_code`.

```sh
MRL_M2_GPU_RESULTS=/path/to/session.json uv run --locked pytest -q -s tests/gpu/m2
```
