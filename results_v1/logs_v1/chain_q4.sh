#!/bin/bash
cd /DATA/p25_aniruddha/ml3
echo "$(date +%T) waiting for q3 to finish"
tmux wait-for q3done
echo "$(date +%T) q3 finished: $(tail -1 logs/q3.log)"
if [ -f results/shared/features_q4.npz ]; then
  echo "$(date +%T) starting q4 (GPU3)"
  tmux new-session -d -s q4 -c "$PWD" "CUDA_VISIBLE_DEVICES=3 /DATA/p25_aniruddha/miniconda3/envs/ml3/bin/python -u q4.py --mode full 2>&1 | tee logs/q4.log; echo \"exit \${PIPESTATUS[0]}\" >> logs/q4.log; exec bash"
else
  echo "$(date +%T) features_q4.npz missing -> q4 NOT started"
fi
