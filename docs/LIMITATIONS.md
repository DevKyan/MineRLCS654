# Known limitations

[← Back to README](../README.md)

**Results**

- No episode obtained a diamond (0 of 210 in the final run). Depth is known only from blocks dug,
  because the observations carry no height.
- The macro PPO gain in find iron rests on one trained policy and 100 paired seeds, so its intervals
  are wide. It appears with the relaxed chop target off (seeds 600–699). With it on, as in the final
  run, BC matched PPO on seeds 600–699 (3 iron ore 11 vs 11), and on seeds 800–1009 PPO is ahead
  but both paired intervals include zero (RESULTS.md, sections 1, 2 and 4). The 800–1009 BC run
  is a CSV reconstructed from its log (see EVAL_PROTOCOL.md).
  From the find iron start on held-out seeds, no find iron policy
  (BC, macro PPO, DQfD) was clearly better than random macro actions (seeds 200–249, dqfd/results_iron/report_D.md; per-seed CSVs not in this repository).
- Deaths rise as more episodes reach find iron (37.1% in the final run), and the policies have no
  hazard awareness beyond the macro hazard guard.
- Comparisons across controller versions are descriptive: controller and harness changed together,
  and the runs were on different dates.

**Reproducibility**

- Several numbers in the report cannot be recomputed from this repository: the controller fix
  ablation, the BC changes, PPO chop, DQfD Treechop, PPO 500k.
  [RESULTS.md](RESULTS.md) gives the source of every number.
- Not every model can be retrained from this repository. The find iron macro PPO trainer
  (`train-ppo-iron`) is kept only as a snapshot for reading (`ppo/`), and the find iron DQfD tooling,
  its adapters and its weights are not included, so the DQfD find iron policy cannot be run. Its
  weights (Config D final) also did not meet their pre-set validity gate (`dqfd/results_iron/report_D.md`). BC training
  (`staged_agent/bc-training/`), chop PPO training (`run_agent.py train-ppo`) and the DQfD Treechop
  agent (`dqfd_treechop/`) are included.
- BC policies sample their actions, so re-running a seed gives a similar episode, not the same one.
