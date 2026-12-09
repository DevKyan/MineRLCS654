# Known limitations

[← Back to README](../README.md)

**Results**

- No episode obtained a diamond (0 of 210 in the final run). Depth is known only from blocks dug,
  because the observations carry no height.
- The macro PPO gain in find iron rests on one trained policy and 100 paired seeds, so its intervals
  are wide (RESULTS.md, section 2). From the find iron start on held-out seeds, no find iron policy
  (BC, macro PPO, DQfD) was clearly better than random macro actions; those CSVs are not in this
  repository.
- Deaths rise as more episodes reach find iron (37.1% in the final run), and the policies have no
  hazard awareness beyond the macro hazard guard.
- Comparisons across controller versions are descriptive: controller and harness changed together,
  and the runs were on different dates.

**Reproducibility**

- Several numbers in the report cannot be recomputed from this repository: the controller fix
  ablation, the BC changes, PPO chop, DQfD Treechop, PPO 500k, and the bootstrap intervals.
  [RESULTS.md](RESULTS.md) gives the source of every number.
- Not every model can be retrained from this repository. The find iron macro PPO trainer
  (`train-ppo-iron`) is kept only as a snapshot for reading (`ppo/`), and the find iron DQfD tooling
  and its adapters are not included, so the DQfD find iron policy cannot be run. BC training
  (`staged_agent/bc-training/`), chop PPO training (`run_agent.py train-ppo`) and the DQfD Treechop
  agent (`dqfd_treechop/`) are included.
- BC policies sample their actions, so re-running a seed gives a similar episode, not the same one.