#!/bin/bash
cd "$(dirname "$0")"
mkdir -p out/phase0
for d in 0 1 2; do for k in 0 1 2 3 4; do for f in 100 75 50 25; do echo "$k $f $d"; done; done; done \
  | xargs -P 2 -L 1 sh -c 'python3 -W ignore phase0.py curve $0 $1 $2 >> out/phase0/curve.log 2>&1; echo "run $0 $1 $2 exit $?" >> out/phase0/queue.log'
python3 -W ignore phase0.py report_curve > out/phase0/report.log 2>&1
echo "report exit $?" >> out/phase0/queue.log
echo done >> out/phase0/queue.log
