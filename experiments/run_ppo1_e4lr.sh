#!/bin/bash
# PPO 1(태희) ① E4 학습률: A s0,1 / B s0,2 / C s1. 5개 동시, 끝나면 evaluate(--stoch).
# 실행: 저장소 루트에서 nohup caffeinate -i bash experiments/run_ppo1_e4lr.sh > results/e4lr_ppo1.log 2>&1 &
# (macOS, 가상환경 .venv). 2026-11-17 19:25~20:11에 이 내용으로 실행. 경로만 저장소 기준으로 바꿈.
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
mkdir -p results/rl_ppo/logs
PPO="python3 -W ignore experiments/ppo_sb3.py --iters 1000 --decay_iters 600 --lr_floor 0.1 --min_iters 600 --patience 15 --min_delta 0.01 --wait_init_rate_h 0.3 --ent 0.003 --ent_end 0 --wait_min 40"
L=results/rl_ppo/logs
echo "시작 $(date)"
for s in 0 1; do $PPO --patience 0 --suffix _e4lrA --seed $s > $L/up_lt_e4lrA_s$s.log 2>&1 & done
for s in 0 2; do $PPO --lr_floor 1.0 --patience 0 --suffix _e4lrB --seed $s > $L/up_lt_e4lrB_s$s.log 2>&1 & done
$PPO --decay_iters 1000 --lr_floor 0 --patience 0 --suffix _e4lrC --seed 1 > $L/up_lt_e4lrC_s1.log 2>&1 &
wait
echo "학습 끝 $(date)"
for t in A B C; do
  python3 -W ignore experiments/evaluate.py --kind ppo --stoch --wait_min 40 --models "results/rl_ppo/ppo_up_lt_e4lr${t}_s?.pt"
done
echo "E4LR PPO1 끝 $(date)"
