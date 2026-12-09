# Evaluation protocol

[← Back to README](../README.md)

How every reported run was set up. The written plans for each comparison (hypothesis, arms, seeds,
report command) are in the lab notebook, which is not in this repository.

## Environment and episode

- `MineRLObtainDiamond-v0`, 64x64 POV, MineRL 0.4.4, Python 3.7 env `minerl-2021-py37`
  (`environment-py37.yml`). Run from `staged_agent/` with `python run_agent.py test ...`.
- 18,000-step episodes. Step budget per visit to a learned subtask: chop 4,000, find iron 8,000,
  find diamond 12,000. A subtask change must hold for 5 steps before control switches
  (`HANDOFF_CONFIRM_STEPS`); a scripted subtask gets 2 tries (`MAX_CONTROLLER_FAILS`).
- Start: `--start spawn` (whole pipeline, the normal empty start) or the test starts
  `--start find_iron` / `--start find_diamond` (`start_envs.py`).
- Chop target 6 logs (`--chop-logs 6`). The relaxed chop target (5 logs from chop step 2,500, 4 from
  3,500) is on in the Original, final and DQfD find iron runs and in the two relax runs, and off in the
  four find iron x controller cells.
- BC sampling temperature 1.0 for every BC policy.

## Seeds

Every evaluation uses fixed world seeds, the same worlds for every policy it compares, so comparisons
are paired by seed. A seed range is shared only by runs that are compared with each other, or by
successive versions of the same controller; training uses its own range.

| seeds | use |
|---|---|
| 0–29 | development: choosing the find iron PPO checkpoint |
| 0–209 | Original run (K1); the controller fix ablation, one run per fix (K2 to K3) |
| 100–149, 200–249 | find iron policies from the find iron start; 200–249 also every find iron DQfD configuration |
| 300–349, 400–449 | other find iron evaluations |
| 500–599 | an earlier end-to-end run with macro PPO find iron (not reported) |
| 600–699 | find iron policy x controller cells and the relaxed chop target runs |
| 800–1009 | the final run and the DQfD and BC find iron runs on the same seeds |
| 9000+ | smoke tests only, never reported |
| 10000+ | training |

## Rules

- The plan for each comparison (arms, metrics, seeds, chunking, report command) was written before its
  first episode. No re-runs, no added seeds, no tuning on evaluation seeds.
- Exception: the BC find iron run on seeds 800–1009 lost its results CSV in a crash.
  `final210_bc_reconstructed.csv` was rebuilt from that run's log for seeds 800–1007; seeds
  1008–1009 come from a separate run (`final210_bc_tail.csv`, full columns). In that run seed 1008
  collected 5 logs and still used up its chop budget, which the relaxed chop target would have
  prevented, so it likely ran with the target off. Neither seed got past chop, and leaving both out
  (seeds 800–1007) does not change the paired comparison with macro PPO. The reconstructed file has
  no per-item columns, so this run is compared on stages, end reasons and deaths only (`paired_210.py`).
- Runs go in chunks of 25–50 seeds. A crashed chunk is retried once and its partial output set aside; a
  chunk that fails twice is reported with the episodes it has.
- Report scripts are written before the run; later changes to them only affect formatting.

## Metrics and statistics

- Shares of episodes that reach each stage, collect 1 or 3 iron ore, make an iron pickaxe, obtain a
  diamond, or die, with 95% Wilson intervals (`final210_report.py`).
- Differences between policies: paired bootstrap over seeds, 20,000 resamples, reported as a 95%
  interval and P(difference ≤ 0).
- Find iron rates: iron ore and blocks mined per 1,000 find iron steps, all episodes pooled
  (`compare_results.py`).
- Deaths are reported but not compared when the policies differ in how they handle hazards.

Metric definitions (for example "3 iron ore in find iron" vs "3 iron ore (episode)") are in
[NAMING.md](NAMING.md). The design and confounds of the find iron x controller comparison are in
[RESULTS_2x2.md](RESULTS_2x2.md).