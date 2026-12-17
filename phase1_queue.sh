#!/bin/bash
# Phase 1 queue (PHASE1_PLAN.md): single arms two at a time, then the combined arm if two or more are kept.
cd "$(dirname "$0")"
mkdir -p out/phase1/logs
Q=out/phase1/queue.log
run() { xargs -P 2 -L 1 sh -c 'n=$(echo "$0 $*" | tr " " _); python3 -W ignore phase1.py "$0" "$@" > out/phase1/logs/$n.log 2>&1; echo "$0 $* exit $?" >> out/phase1/queue.log'; }
train_jobs() { for a in "$@"; do for k in 0 1 2 3 4; do for s in 11 17 31; do echo "train $a $k $s"; done; done; done; }
nohup ./phase1_scorer.sh > /dev/null 2>&1 &
{ train_jobs listwise ep80 w128; for k in 0 1 2 3 4; do echo "rows $k"; done; train_jobs list256 list512; } | run
echo "single arms trained" >> $Q
for a in listwise ep80 w128 list256 list512; do while [ ! -f out/phase1/scored_$a.done ]; do sleep 60; done; done
python3 -W ignore phase1_report.py decide > out/phase1/logs/decide.log 2>&1; echo "decide exit $?" >> $Q
python3 -W ignore phase1_report.py coverage > out/phase1/logs/coverage.log 2>&1; echo "coverage exit $?" >> $Q
if python3 -c "import json,sys; sys.exit(0 if json.load(open('out/phase1/combined_config.json'))['run'] else 1)"; then
  train_jobs combined | run
  printf "score combined 11\nscore combined 17\nscore combined 31\n" | run
  python3 -W ignore phase1_report.py arm combined > out/phase1/logs/report_combined.log 2>&1; echo "report combined exit $?" >> $Q
fi
python3 -W ignore phase1_report.py epochs > out/phase1/logs/epochs.log 2>&1; echo "epochs exit $?" >> $Q
echo done >> $Q
