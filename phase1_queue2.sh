#!/bin/bash
# Phase 1, continued: the list512 runs were killed for memory when two ran beside the scorer
# (exit 137; logs in out/phase1/logs/killed_oom). As PHASE1_PLAN.md provides, list512 now runs one at a time.
cd "$(dirname "$0")"
Q=out/phase1/queue.log
echo "restart: list512 one run at a time" >> $Q
for k in 0 1 2 3 4; do for s in 11 17 31; do echo "train list512 $k $s"; done; done \
  | xargs -P 1 -L 1 sh -c 'n=$(echo "$0 $*" | tr " " _); python3 -W ignore phase1.py "$0" "$@" > out/phase1/logs/$n.log 2>&1; echo "$0 $* exit $?" >> out/phase1/queue.log'
echo "single arms trained" >> $Q
for a in listwise ep80 w128 list256 list512; do while [ ! -f out/phase1/scored_$a.done ]; do sleep 60; done; done
python3 -W ignore phase1_report.py decide > out/phase1/logs/decide.log 2>&1; echo "decide exit $?" >> $Q
python3 -W ignore phase1_report.py coverage > out/phase1/logs/coverage.log 2>&1; echo "coverage exit $?" >> $Q
if python3 -c "import json,sys; sys.exit(0 if json.load(open('out/phase1/combined_config.json'))['run'] else 1)"; then
  for k in 0 1 2 3 4; do for s in 11 17 31; do echo "train combined $k $s"; done; done \
    | xargs -P 1 -L 1 sh -c 'n=$(echo "$0 $*" | tr " " _); python3 -W ignore phase1.py "$0" "$@" > out/phase1/logs/$n.log 2>&1; echo "$0 $* exit $?" >> out/phase1/queue.log'
  for s in 11 17 31; do python3 -W ignore phase1.py score combined $s > out/phase1/logs/score_combined_$s.log 2>&1; echo "score combined $s exit $?" >> $Q; done
  python3 -W ignore phase1_report.py arm combined > out/phase1/logs/report_combined.log 2>&1; echo "report combined exit $?" >> $Q
fi
python3 -W ignore phase1_report.py epochs > out/phase1/logs/epochs.log 2>&1; echo "epochs exit $?" >> $Q
echo done >> $Q
