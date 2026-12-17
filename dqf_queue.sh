#!/bin/bash
# Waits for the phenotype queue, then trains step C (one at a time) and runs the three-round inference.
cd "$(dirname "$0")"
true
mkdir -p out/qf/dqf
for s in 11 17 31; do for k in 0 1 2 3 4; do echo "$k $s"; done; done \
  | xargs -P 2 -L 1 sh -c 'python3 -W ignore dqf.py train $0 $1 > out/qf/dqf/train_fold$0_seed$1.log 2>&1; echo "trained $0 $1 exit $?" >> out/qf/dqf/queue.log'
for a in dqf dqf_hard qfsum_rounds; do for s in 11 17 31; do echo "$a $s"; done; done \
  | xargs -P 2 -L 1 sh -c 'python3 -W ignore dqf.py infer $0 $1 > out/qf/dqf/infer_$0_seed$1.log 2>&1; echo "inferred $0 $1 exit $?" >> out/qf/dqf/queue.log'
echo done >> out/qf/dqf/queue.log
