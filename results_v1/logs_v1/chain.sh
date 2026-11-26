#!/bin/bash
# Waits for q1 part (a), then launches q2 + q3 in parallel, then q4 after q3.
cd /DATA/p25_aniruddha/ml3
PY=/DATA/p25_aniruddha/miniconda3/envs/ml3/bin/python
echo "$(date +%T) waiting for q1(a) (results/shared/meta_cnn_matched_perm.json)"
while [ ! -f results/shared/meta_cnn_matched_perm.json ]; do sleep 30; done
sleep 60   # let q1 finish writing its part-(a) files
echo "$(date +%T) q1(a) done -> starting q2 (GPU1) and q3 (GPU2)"
tmux new-session -d -s q2 -c "$PWD" "CUDA_VISIBLE_DEVICES=1 $PY q2.py --mode full 2>&1 | tee logs/q2.log; echo \"exit \${PIPESTATUS[0]}\" >> logs/q2.log; exec bash"
tmux new-session -d -s q3 -c "$PWD" "CUDA_VISIBLE_DEVICES=2 $PY q3.py --mode full 2>&1 | tee logs/q3.log; echo \"exit \${PIPESTATUS[0]}\" >> logs/q3.log; tmux wait-for -S q3done; exec bash"
tmux wait-for q3done
echo "$(date +%T) q3 finished: $(tail -1 logs/q3.log)"
if [ -f results/shared/features_q4.npz ]; then
  echo "$(date +%T) starting q4 (GPU3)"
  tmux new-session -d -s q4 -c "$PWD" "CUDA_VISIBLE_DEVICES=3 $PY q4.py --mode full 2>&1 | tee logs/q4.log; echo \"exit \${PIPESTATUS[0]}\" >> logs/q4.log; exec bash"
else
  echo "$(date +%T) features_q4.npz missing -> q4 NOT started, check logs/q3.log"
fi
