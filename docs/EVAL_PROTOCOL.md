# Evaluation protocol (condensed)

Condensed from the results log `staged_agent/RESULTS.md` and the lab notebook's COMPARE_PLAN.md and NOTES_IRON.md (all kept
privately, not in this repository; excerpts with sha256 in [PREREGISTRATION.md](PREREGISTRATION.md)). The queue and report
scripts and the comparison arms named below are kept privately too; the reported numbers come from them. Those files are the record; where they differ from this summary, they win.
The pre-registrations in them were written before the runs they describe and are not edited
afterwards (`NOTES_IRON.md` is append-only).

## Environment and episode

- `MineRLObtainDiamond-v0`, 64x64 POV, MineRL 0.4.4 (2021 competition build, Python 3.7 env
  `minerl-2021-py37`). Run from `staged_agent/` with `python run_agent.py test ...`.
- 18,000-step episodes. Learned-stage budgets per visit: chop 4,000, find_iron 8,000,
  find_diamond 12,000. `HANDOFF_CONFIRM_STEPS` 5, `MAX_CONTROLLER_FAILS` 2.
- `--start spawn` (whole pipeline) or `--start find_iron` / `find_diamond` (starting inventory from
  `start_envs.py`; the controller digs and crafts before handing over).
- Chop target `--chop-logs 6`. In harness v3, `CHOP_LOGS_RELAX = [(2500, 5), (3500, 4)]` is the
  default (5 logs accepted from chop step 2,500, 4 from 3,500). The 2x2 and cmp600 cells turn it
  off (see `COMPARE_PLAN.md`).
- BC sampling temperature 1.0 (applies to every BC policy in the run).

## Seeds

Every evaluation uses fixed world seeds, the same worlds for every arm, so arms are paired by seed.
Seed ranges are never reused for a new question:

| seeds | use |
|---|---|
| 0–29 | development / checkpoint choice (find_iron PPO) |
| 0–209 | original full210 baseline (`ppo_attempt` recipe) |
| 100–149, 200–249 | held-out find_iron evaluations; 200–249 also every DQfD config |
| 300–349, 400–449 | other evaluations (see `staged_agent/RESULTS.md`, kept privately) |
| 500–599 | entry D, end-to-end with PPO 200k find_iron |
| 600–699 | controller comparison (cmp600) and the 2x2 |
| 800–1009 | entry G, final 210-episode run; also the DQfD final 210 |
| 9000+ | smoke tests only, never reported |
| 10000+ | training |

## Pre-registration rules

- Hypothesis, arms, metrics, seeds, chunking and the report command are written before the first
  episode. No re-runs, no added seeds, no tuning on evaluation seeds.
- Runs go in chunks (25–50 seeds). A crashed chunk is retried once; the partial output is kept
  aside and not used. A chunk that fails twice is reported with the episodes it has.
- Model files are checked by sha256 and code by md5 before every chunk (logged by the queue
  scripts `staged_agent/scripts/queue_*.sh`, kept privately).
- Report scripts are written before the run; changes after the run are display-only and noted.

## Metrics and statistics

- Per-run shares (reached find_iron, ≥ 1 / 3 iron ore, iron pickaxe, reached find_diamond,
  diamond, deaths) with **95% Wilson intervals**.
- Arm differences: **paired bootstrap over seeds, 20,000 resamples**, reported as
  a 95% interval and P(difference ≤ 0) (RNG seed 0 in the DQfD reports).
- find_iron rates: iron ore per 1,000 find_iron steps (all episodes pooled) and per episode.
  The DQfD primary metric is the share of episodes with ≥ 1 iron ore gained during find_iron.
- Deaths are reported, not compared, when arms differ in hazard handling.

## DQfD validity gate (NOTES_IRON.md, amended 2026-11-28 before any DQfD evaluation)

Play before find_iron is scripted. A seed passes if its `stage_entered_at` for get_stone,
craft_stone and find_iron is within ±3 steps of at least one baseline CSV. The gate is met if
≥ 45 of 50 seeds pass and the non-reaching seeds are exactly the baselines' 10. It does not block
the report; each comparison is labelled "gate met" / "gate NOT met".

## 2x2 comparison (find_iron weights x controller), seeds 600–699

Cells: {PPO 200k, BC `iron_all.pth`} x {K2 = v2 controller (team bbba99f, `compare/arm_v2`),
K3 = team controller 6205f14 (`compare/arm_v3k`; for PPO, `staged_agent/` itself)}. Everything else
is held equal (chop `bc_all_s2_e6.pth`, chop relax off, budgets as above, `--find-diamond none`).
Run with `staged_agent/scripts/queue_cmp2x2.sh` and report with
`staged_agent/scripts/compare_2x2.py` (both kept privately, with the arms); the report is
[RESULTS_2x2.md](RESULTS_2x2.md). Contrasts are weights at K2, weights at K3, controller at
PPO, controller at BC, and the interaction. Stated confounds: harness and controller change
together between columns, the cells ran on different dates, and the PPO column was seen before
the BC row was pre-registered.
