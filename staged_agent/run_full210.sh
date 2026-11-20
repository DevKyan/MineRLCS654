#!/bin/bash
# 210-episode evaluation (seeds 0-209) in four chunks: BC chop (bc_all_s2_e6) + BC find_iron (iron_all).
# Each chunk is retried once if its CSV is incomplete. Make sure no other Minecraft job is running first.
cd "$(dirname "$0")"
mkdir -p results
SECONDS=0
ls models/bc_all_s2_e6.pth models/iron_all.pth || { echo "missing model"; exit 1; }

run_chunk () {   # name seed_start n
  local name=$1 start=$2 n=$3
  for attempt in 1 2; do
    python run_agent.py test --name $name --chop bc:models/bc_all_s2_e6.pth \
      --find-iron bc:models/iron_all.pth --episodes $n --seed-start $start 2>&1 | tee results/$name.log
    if [ -s results/$name.csv ] && [ $(wc -l < results/$name.csv) -gt $n ]; then break; fi
    sleep 10
  done
  echo "[$(date '+%F %T')] $name done at $(( SECONDS/60 )) min" | tee -a results/timing.log
}
run_chunk full210_a 0   50
run_chunk full210_b 50  50
run_chunk full210_c 100 50
run_chunk full210_d 150 60
echo "[$(date '+%F %T')] FULL210 DONE in $(( SECONDS/60 )) min" | tee -a results/timing.log
