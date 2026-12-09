# staged_agent/results

Whole-pipeline results, one row per episode (columns: seed, reward, steps, end reason, furthest stage, inventory,
per-stage details). Each file is the merged output of several chunked runs: the header once, then the chunks'
rows in order, unchanged. The chunk files themselves are not in this repository.

| File | What | Episodes | Seeds | Chop relax |
|---|---|---|---|---|
| `final210.csv` | Full pipeline, entry G (headline result) | 210 | 800–1009 | on |
| `final210_dqfd.csv` | Same pipeline with the DQfD find_iron policy | 210 | 800–1009 | on |
| `cmp600_v2.csv` | 2x2 cell: PPO 200k x controller K2 | 100 | 600–699 | off |
| `cmpbc600_v2.csv` | 2x2 cell: BC iron_all x controller K2 | 100 | 600–699 | off |
| `cmp600_v3.csv` | 2x2 cell: PPO 200k x controller K3 | 100 | 600–699 | off |
| `cmpbc600_v3.csv` | 2x2 cell: BC iron_all x controller K3 | 100 | 600–699 | off |
| `relax600_ppo_k3.csv` | PPO x K3 re-run with chop relax on | 100 | 600–699 | on |
| `relax600_bc_k3.csv` | BC x K3 re-run with chop relax on | 100 | 600–699 | on |

Reports: [docs/RESULTS.md](../../docs/RESULTS.md), [docs/RESULTS_2x2.md](../../docs/RESULTS_2x2.md),
[docs/RESULTS_relax.md](../../docs/RESULTS_relax.md). To reproduce the headline numbers, from `staged_agent/`:

    python scripts/final210_report.py results/final210.csv

K0–K3 and the weights are explained in [docs/NAMING.md](../../docs/NAMING.md).
