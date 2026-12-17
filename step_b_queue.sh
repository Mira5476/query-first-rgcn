#!/bin/bash
cd "$(dirname "$0")"
mkdir -p out/qf/step_b
for a in qf_sum qf_40; do for s in 11 17 31; do for k in 0 1 2 3 4; do echo "$a $k $s"; done; done; done \
  | xargs -P 2 -L 1 sh -c 'python3 -W ignore qf2.py train $0 $1 $2 > out/qf/step_b/train_$0_fold$1_seed$2.log 2>&1; echo "trained $0 $1 $2 exit $?" >> out/qf/step_b/queue.log'
for a in qf_sum qf_40; do for s in 11 17 31; do echo "$a $s"; done; done \
  | xargs -P 2 -L 1 sh -c 'python3 -W ignore qf2.py score $0 $1 > out/qf/step_b/score_$0_seed$1.log 2>&1; echo "scored $0 $1 exit $?" >> out/qf/step_b/queue.log'
echo done >> out/qf/step_b/queue.log
