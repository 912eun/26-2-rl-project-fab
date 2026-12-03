#!/bin/bash
# PPO 1(태희) ② E1b γ: γ0.8 s0,1,2 / γ0.95 s3,4. 5개 동시, 끝나면 evaluate(--stoch).
# 실행: 저장소 루트에서 nohup caffeinate -i bash experiments/run_ppo1_e1b.sh > results/e1b_ppo1.log 2>&1 &
# (macOS, 가상환경 .venv). 2026-11-18 21:21~21:52에 이 내용으로 실행. 경로만 저장소 기준으로 바꿈.
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
mkdir -p results/rl_ppo/logs
PPO="python3 -W ignore experiments/ppo_sb3.py --iters 1000 --decay_iters 600 --lr_floor 0.1 --min_iters 600 --patience 15 --min_delta 0.01 --wait_init_rate_h 0.3 --ent 0.003 --ent_end 0 --wait_min 40"
L=results/rl_ppo/logs
echo "시작 $(date)"
for s in 0 1 2; do $PPO --gamma_h 0.8 --suffix _e1bg08 --seed $s > $L/up_lt_e1bg08_s$s.log 2>&1 & done
for s in 3 4; do $PPO --gamma_h 0.95 --suffix _e1bg095 --seed $s > $L/up_lt_e1bg095_s$s.log 2>&1 & done
wait
echo "학습 끝 $(date)"
python3 -W ignore experiments/evaluate.py --kind ppo --stoch --wait_min 40 --models "results/rl_ppo/ppo_up_lt_e1bg08_s?.pt"
python3 -W ignore experiments/evaluate.py --kind ppo --stoch --wait_min 40 --models "results/rl_ppo/ppo_up_lt_e1bg095_s?.pt"
echo "E1B PPO1 끝 $(date)"
