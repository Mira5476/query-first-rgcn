#!/bin/bash
cd "$(dirname "$0")"
mkdir -p out/qf/step_b40
for s in 11 17 31; do for k in 0 1 2 3 4; do echo "$k $s"; done; done \
  | xargs -P 2 -L 1 sh -c 'python3 -W ignore qf3.py train $0 $1 > out/qf/step_b40/train_fold$0_seed$1.log 2>&1; echo "trained $0 $1 exit $?" >> out/qf/step_b40/queue.log'
printf "11\n17\n31\n" | xargs -P 2 -I{} sh -c 'python3 -W ignore qf3.py score {} > out/qf/step_b40/score_seed{}.log 2>&1; echo "scored {} exit $?" >> out/qf/step_b40/queue.log'
echo done >> out/qf/step_b40/queue.log
