#!/usr/bin/env bash
# Full BC run: checks -> data -> training -> evaluation -> comparison.
#
#   bash scripts/full_bc_run.sh                 # 50 evaluation episodes per policy
#   EPISODES=10 bash scripts/full_bc_run.sh     # quicker first look
#
# Safe to rerun after an interruption: caches are reused, training resumes from
# checkpoints, and evaluations that already have EPISODES rows are skipped.
set -euo pipefail
export PYTHONUNBUFFERED=1   # print progress immediately, even through tee
cd "$(dirname "$0")/.."

EPISODES="${EPISODES:-50}"
BC=bc-training
OUT="$BC/outputs/bc"
step() { echo; echo "=== $*"; }

step "1/7 environment check (starts Minecraft once to measure speed and seeding)"
python check_env.py --launch

step "2/7 logic tests (mock environment)"
python tests/run_tests.py

step "3/7 how much each dataset gives each stage (read only)"
(cd "$BC" && python baselines_2021/bc_data.py --stage chop treechop diamond ironpickaxe --stats)
(cd "$BC" && python baselines_2021/bc_data.py --stage find_iron diamond ironpickaxe --stats)

step "4/7 build stage caches (sources already cached are skipped)"
(cd "$BC" && python baselines_2021/bc_data.py --stage chop treechop diamond ironpickaxe)
(cd "$BC" && python baselines_2021/bc_data.py --stage find_iron diamond ironpickaxe)

step "5/7 train BC: chop on Treechop only, chop on all sources (same updates), find_iron"
(cd "$BC" && python baselines_2021/train_bc.py --stage chop --name chop_treechop --data treechop)
UPDATES=$(python -c "import json; print(json.loads(open('$OUT/chop/chop_treechop/metrics.jsonl').read().splitlines()[-1])['updates'])")
echo "chop_treechop trained for $UPDATES updates; training chop_all for the same number"
(cd "$BC" && python baselines_2021/train_bc.py --stage chop --name chop_all --data all --max-updates "$UPDATES")
(cd "$BC" && python baselines_2021/train_bc.py --stage find_iron --name iron_all)

step "6/7 evaluate on the same $EPISODES seeds (same find_iron policy for all three)"
IRON="bc:$OUT/find_iron/iron_all/model.pth"
python run_agent.py test --skip-existing --episodes "$EPISODES" --name stock_bc \
    --chop bc:../standalone/another_potato.pth --find-iron "$IRON"
python run_agent.py test --skip-existing --episodes "$EPISODES" --name chop_treechop \
    --chop "bc:$OUT/chop/chop_treechop/model.pth" --find-iron "$IRON"
python run_agent.py test --skip-existing --episodes "$EPISODES" --name chop_all \
    --chop "bc:$OUT/chop/chop_all/model.pth" --find-iron "$IRON"

step "7/7 comparison"
python compare_results.py results/stock_bc.csv results/chop_treechop.csv results/chop_all.csv | tee results/comparison.txt
