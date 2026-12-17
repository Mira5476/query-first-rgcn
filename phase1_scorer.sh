#!/bin/bash
# Scores and reports each single arm as soon as its 15 runs have finished.
cd "$(dirname "$0")"
for a in listwise ep80 w128 list256 list512; do
  while [ "$(ls out/phase1/${a}_fold*_seed*.json 2>/dev/null | wc -l)" -lt 15 ]; do sleep 60; done
  for s in 11 17 31; do
    python3 -W ignore phase1.py score $a $s > out/phase1/logs/score_${a}_$s.log 2>&1; echo "score $a $s exit $?" >> out/phase1/queue.log
  done
  python3 -W ignore phase1_report.py arm $a > out/phase1/logs/report_$a.log 2>&1; echo "report $a exit $?" >> out/phase1/queue.log
  touch out/phase1/scored_$a.done
done
