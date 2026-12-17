#!/bin/bash
# Wait for the cached rows, rescore the earlier R-GCN on the lists, train all 45 runs two at a time, then score.
cd "$(dirname "$0")"
while [ $(ls out/qf/rows_fold*.pkl 2>/dev/null | wc -l) -lt 5 ] || pgrep -f "qf.py rows" > /dev/null; do sleep 15; done
python3 -W ignore qf.py rescore_rgcn 11 > out/qf/rescore_rgcn.log 2>&1
echo "rescored" >> out/qf/queue.log
for s in 11 17 31; do for a in qf qf_text qf_text_shuffled; do for k in 0 1 2 3 4; do echo "$a $k $s"; done; done; done \
  | xargs -P 2 -L 1 sh -c 'python3 -W ignore qf.py train $0 $1 $2 > out/qf/train_$0_fold$1_seed$2.log 2>&1; echo "trained $0 $1 $2 exit $?" >> out/qf/queue.log'
for s in 11 17 31; do for a in qf qf_text qf_text_shuffled; do echo "$a $s"; done; done \
  | xargs -P 2 -L 1 sh -c 'python3 -W ignore qf.py score $0 $1 > out/qf/score_$0_seed$1.log 2>&1; echo "scored $0 $1 exit $?" >> out/qf/queue.log'
echo done >> out/qf/queue.log
