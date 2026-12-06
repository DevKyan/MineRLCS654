# Controller and weight naming

[← Back to README](../README.md)

K3 is the controller in `staged_agent/controllers.py`. The code of K1 (`run_full210.sh`), K2 and the frozen K3
arm (`staged_agent/compare/`) is kept privately with the other experiment scripts; the comparison numbers
come from it.

| label | controller code | where |
|---|---|---|
| **K0** | fixed 2,000-step lumberjack phase, then the upstream 806-action sequence (ends with attack x600); no cobblestone target. The team's standalone variant mines 12 cobblestone (`mine_stone` `target_cobblestone=12`) under a 5,200-step cap. Verified: upstream `TREECHOP_STEPS` 2000 at `RL_plus_script.py:31` / `BC_plus_script.py:27`, `get_action_sequence()` at `RL_plus_script.py:188–218` (`attack` x600 at line 215) and `BC_plus_script.py:261–291` (via `git show 1a8adb9^:standalone/<file>`); standalone `controllers.py:153`; cap `evaluation.py:26–33` = min(`MAX_TEST_EPISODE_LEN` 18,000, `TREECHOP_STEPS` 4,000 + 1,200) with `run_agent.py:51–52` | upstream scripts in git history (`git show 1a8adb9^:standalone/RL_plus_script.py`); team variant `standalone/controllers.py` |
| **K1** | original full210 controller (v1 harness) | `origin/ppo_attempt` (7790cab), `staged_agent/controllers.py` there; run by `staged_agent/run_full210.sh` (kept privately) |
| **K2** | team controller as cloned at **bbba99f** (v2 harness) | `staged_agent/compare/arm_v2/` (kept privately) |
| **K3** | latest team controller **6205f14** + v3 harness (dig to bedrock, water checks, table placement fixes) | `staged_agent/controllers.py`, `staged_agent/compare/arm_v3k/` (kept privately) |

| weights | stage | spec |
|---|---|---|
| `bc_all_s2_e6.pth` | chop (BC, 6 epochs, all sources) | `bc:models/bc_all_s2_e6.pth` |
| `chop_all.pth` | chop (team BC, 3 epochs) | `bc:models/chop_all.pth` |
| `iron_ppo_final.zip` | find_iron, macro PPO 200k ("PPO 200k") | `macro:models/iron_ppo/iron_ppo/iron_ppo_final.zip` |
| `iron_all_bright.pth` | BC encoder used to initialise PPO 200k before training (brightened POV) | not loaded at evaluation (`macro_agent.py` loads only the PPO zip, which contains the trained encoder); not needed to run, not in this repository |
| `iron_all.pth` | find_iron BC | `bc:models/iron_all.pth` |
| `diamond_all.pth` | find_diamond BC (team) | `bc:models/diamond_all.pth` |
| `ppo_diamond_wood.zip` | chop PPO (ppo_attempt branch) | `ppo:models/ppo_diamond_wood.zip` (not in this repository; see `weights/MANIFEST.md`) |
