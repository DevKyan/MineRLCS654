# Results

[← Back to README](../README.md)

This file follows the Results section of the report, in the same order and with the same names.
Each section ends with its source: the command that recomputes the numbers (run from
`staged_agent/`, standard library only), or a note when the CSVs or scripts are not in this
repository. Run names and CSV names are mapped in [NAMING.md](NAMING.md).

## 1. Full pipeline (report: *Share of episodes reaching each stage*)

The key rows are in the [README](../README.md#headline-result). The full stage-by-stage counts,
end reasons and mining rates for every CSV are in [RESULTS_stages.md](RESULTS_stages.md).

| run | seeds | CSV |
|---|---|---|
| Original (K1, BC find iron) | 0–209 | `baselines/full210/results.csv` |
| Final, macro PPO find iron (K3) | 800–1009 | `results/final210.csv` |
| DQfD find iron (K3) | 800–1009 | `results/final210_dqfd.csv` |
| BC find iron (K3) | 800–1009 | `results/final210_bc_reconstructed.csv` (reconstructed from the run's log) |

On seeds 800–1009, paired by seed, macro PPO collected 3 iron
ore in 29 episodes against 20 for BC (+4.3 points, 95% bootstrap interval −1.9 to +10.0) and made
an iron pickaxe in 24 against 18 (+2.9 points, −2.9 to +8.6). Both intervals include zero, so in
the final configuration macro PPO is ahead of BC but not clearly better. This matches seeds 600–699
with the relaxed chop target on, where the two were level (3 iron ore in find iron 11 vs 11); the
larger gap there with the target off (17 vs 3) does not carry over to the final configuration.
The BC column comes from a CSV reconstructed from the run's log
(`staged_agent/results/final210_bc_reconstructed.csv`): it has every episode's stages, end reason
and reward but not the per-item columns, so its "3 iron ore" is "reached craft iron" (the same
count in every full CSV here). Recomputed by
`python scripts/paired_210.py results/final210_bc_reconstructed.csv results/final210.csv`
(from `staged_agent/`).

**Source:** recomputed by

    python scripts/final210_report.py results/final210.csv --baseline baselines/full210/results.csv
    python scripts/final210_report.py results/final210_dqfd.csv
    python scripts/paired_210.py results/final210_bc_reconstructed.csv results/final210.csv
    python compare_results.py results/final210.csv results/final210_dqfd.csv baselines/full210/results.csv

## 2. Find iron policies (report: *Find iron policy inside the full agent*)

Same controller (K3), same chop stage, same 100 seeds (600–699), relaxed chop target off.

| | BC `iron_all` | Macro PPO 200k |
|---|---|---|
| Reached find iron | 45 | 50 |
| ≥ 1 iron ore in find iron | 16 | 27 |
| 3 iron ore in find iron | 3 | 17 |
| Iron pickaxe | 3 | 12 |
| Iron ore / 1,000 find iron steps | 0.06 | 0.17 |
| Blocks mined / 1,000 find iron steps | 17.1 | 23.1 |

Paired differences, PPO − BC (95% bootstrap interval over seeds): 3 iron ore +14 points (+6 to +22),
iron pickaxe +9 points (+2 to +17). With the earlier controller (K2) the differences point the same
way but their intervals include zero: 3 iron ore +4 points (−2 to +10), iron pickaxe +3 (−3 to +10).
With the relaxed chop target on (section 4), the gap closes: 3 iron ore in find iron 11 for PPO and
11 for BC, iron pickaxe 10 and 7. The PPO advantage is measured only with the target off.

**Source:** counts and rates recomputed by
`python scripts/iron_counts.py results/cmpbc600_v3.csv results/cmp600_v3.csv` and
`python compare_results.py results/cmpbc600_v3.csv results/cmp600_v3.csv` (K2 cells:
`cmpbc600_v2.csv`, `cmp600_v2.csv`). The intervals are recomputed by `scripts/compare_2x2.py` (needs
numpy; command and full output in [RESULTS_2x2.md](RESULTS_2x2.md)).

## 3. Macro PPO against DQfD (210 episodes, seeds 800–1009)

| | DQfD | Macro PPO 200k |
|---|---|---|
| Reached find iron | 124 | 127 |
| 3 iron ore (episode) | 6 (2.9%, 1.3–6.1%) | 29 (13.8%, 9.8–19.1%) |
| Iron pickaxe | 5 (2.4%) | 24 (11.4%) |
| Find iron ended by budget used up | 110 of 124 | 32 of 127 |
| Died in find iron | 6 | 37 |

The two runs used the same seeds but ran on different dates. The DQfD weights (Config D final) did not
meet their pre-set validity gate on seeds 200–249: on 1 of 50 seeds (240) the scripted play before
find iron differed from the baseline runs (`dqfd/results_iron/report_D.md`), so the DQfD evaluation
code may not reproduce the scripted subtasks exactly.

**Source:** recomputed by `python scripts/final210_report.py results/final210.csv` and
`python scripts/final210_report.py results/final210_dqfd.csv` (95% Wilson intervals; end reasons in
the "How episodes ended" section).

## 4. Other PPO variants

**Relaxed chop target** (the chop target drops from six logs to five at chop step 2,500 and to four
at 3,500), K3 cells, seeds 600–699, paired with the cells of section 2:

| | PPO off → on | BC off → on |
|---|---|---|
| Chop success (reached craft wood) | 53 → 60 | 51 → 63 |
| Reached find iron | 50 → 55 | 45 → 55 |
| 3 iron ore in find iron | 17 → 11 | 3 → 11 |
| Iron pickaxe | 12 → 10 | 3 → 7 |

Read across the "on" values, the two policies end level: reached find iron 55 and 55, 3 iron ore in
find iron 11 and 11, iron pickaxe 10 and 7. The relaxed target lets more BC episodes reach find iron
with enough wood, which closes most of the gap of section 2. The final run uses the relaxed target.

Paired over the same 100 seeds, BC − PPO with the target on: 3 iron ore in find iron +0.00 (−0.09, +0.09), iron pickaxe −0.03 (−0.11, +0.05). The target helped BC more than PPO on 3 iron ore (interaction +0.14, 95% interval +0.02 to +0.26). Recomputed by
python scripts/compare_2x2.py --ppo-v2 results/cmp600_v3.csv --ppo-v3 results/relax600_ppo_k3.csv --bc-v2 results/cmpbc600_v3.csv --bc-v3 results/relax600_bc_k3.csv (here "v2" = off, "v3" = on; read the "K3" and "interaction" columns).

**Source:** counts recomputed by `python scripts/iron_counts.py results/cmp600_v3.csv
results/relax600_ppo_k3.csv results/cmpbc600_v3.csv results/relax600_bc_k3.csv`. The intervals are
recomputed by `scripts/compare_relax.py` (needs numpy; command and full output in
[RESULTS_relax.md](RESULTS_relax.md)).

**PPO 500k and longer training episodes** did not pass the selection rule fixed in advance, so the
final agent uses the 200k policy.

**Source:** not in this repository (lab notebook).

## 5. Scripted controller (report: *Controller fixes added one at a time*)

One run per added fix on seeds 0–209. Get stone reached stone in 69% of digs with K2 and 96% with
all fixes, and get stone failures fell from 31 to 0.

**Source:** the per-fix CSVs are not in this repository. The mock tests that check each fix's logic
run with `python -B tests/run_tests.py` (74 checks).

## 6. Behavioral cloning, PPO chop and DQfD Treechop

The report's tables *Behavioral cloning changes tested in the game*, the PPO chop table and *Episode
returns over 20 evaluation episodes per DQfD Treechop experiment* come from runs whose CSVs are not
in this repository. The code is here: BC training in `staged_agent/bc-training/`, chop PPO in
`run_agent.py train-ppo` and `ppo/`, DQfD Treechop in `dqfd_treechop/`.

The find iron DQfD configurations evaluated on seeds 200–249 are in `dqfd/results_iron/report_*.md`.

**Source:** archived output; the per-seed CSVs and report scripts are not in this repository.

## Raw script output

- [RESULTS_stages.md](RESULTS_stages.md): `compare_results.py` on every CSV in `staged_agent/results/` (recomputable)
- [RESULTS_2x2.md](RESULTS_2x2.md): all four cells of the find iron × controller comparison (counts recomputable, intervals not)
- [RESULTS_relax.md](RESULTS_relax.md): the relaxed chop target ablation (counts recomputable, intervals not)