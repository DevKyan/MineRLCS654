# Known limitations

[← Back to README](../README.md)

- Diamond 0/210 in the final run. Depth is known only from blocks dug, because observations carry
  no height.
- find_iron is close to random-macro level on held-out seeds. The gate result on seeds 0–29 did not hold up.
- Deaths rise as more episodes reach find_iron (37% in entry G), and the policies have no hazard
  awareness beyond the macro hazard guard.
- DQfD cannot run from a fresh clone. The DQfD tooling (`dqfd/` package, scripts and tests, and the
  adapters `staged_agent/dqfd_agent.py`, `run_dqfd.py`, `iron_pin.py`) is kept privately, and it builds on the
  teammate's chop DQfD agent folder (`DQfD_agent.py`, `dqn_model.py`, `action_maps.py`), work in progress that
  is not included. Only the DQfD reports (`dqfd/results_iron/report_*.md`) and the DQfD final 210 CSV are here.
- The comparisons across harness versions are confounded: harness and controller change together, and
  the runs were on different dates (see `COMPARE_PLAN.md`, lab notebook, kept privately).
