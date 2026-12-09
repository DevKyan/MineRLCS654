# staged_agent/results

Whole-pipeline results, one row per episode. Each file merges the chunks of one run (header once,
then the chunks' rows in order, unchanged); the chunk files are not in this repository. Column
meanings are in [../README.md](../README.md#results-csv); run names match the report and
[docs/NAMING.md](../../docs/NAMING.md).

| File | Run (report name) | Seeds | Controller | Find iron policy | Relaxed chop target |
|---|---|---|---|---|---|
| `final210.csv` | Final (macro PPO find iron) | 800–1009 | K3 | macro PPO 200k | on |
| `final210_dqfd.csv` | DQfD find iron | 800–1009 | K3 | DQfD (Config D final) | on |
| `final210_bc_reconstructed.csv` | BC find iron, reconstructed from the run's log (seed, reward, steps, end reason, stages, descent; no per-item columns; `source` says which run) |
| `final210_bc_tail.csv` | BC find iron, seeds 1008–1009 only: the source of those two rows above (full columns; likely relaxed chop target off, see docs/EVAL_PROTOCOL.md) | 1008–1009 | K3 | BC `iron_all` | likely off | 800–1009 | K3 | BC `iron_all` | on |
| `cmp600_v3.csv` | Find iron policy inside the full agent: macro PPO | 600–699 | K3 | macro PPO 200k | off |
| `cmpbc600_v3.csv` | Find iron policy inside the full agent: BC | 600–699 | K3 | BC `iron_all` | off |
| `cmp600_v2.csv` | the same with the earlier controller: macro PPO | 600–699 | K2 | macro PPO 200k | off |
| `cmpbc600_v2.csv` | the same with the earlier controller: BC | 600–699 | K2 | BC `iron_all` | off |
| `relax600_ppo_k3.csv` | Relaxed chop target: macro PPO | 600–699 | K3 | macro PPO 200k | on |
| `relax600_bc_k3.csv` | Relaxed chop target: BC | 600–699 | K3 | BC `iron_all` | on |

The Original run (K1, seeds 0–209) is in `../baselines/full210/results.csv`. Every run uses
`bc_all_s2_e6.pth` for chop; the 800–1009 runs also use `diamond_all.pth` for find diamond, and the
600–699 runs have no find diamond policy.

Recompute from `staged_agent/` (standard library only):

    python scripts/final210_report.py results/final210.csv --baseline baselines/full210/results.csv
    python scripts/iron_counts.py results/*.csv
    python compare_results.py results/*.csv

Reports: [docs/RESULTS.md](../../docs/RESULTS.md) and its appendices.