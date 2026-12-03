#!/bin/bash
# PPO 1(태희) ① E4 학습률: A s0,1 / B s0,2 / C s1. 5개 동시, 끝나면 evaluate(--stoch).
# 실행: 저장소 루트에서 nohup caffeinate -i bash experiments/run_ppo1_e4lr.sh > results/e4lr_ppo1.log 2>&1 &
# (macOS, 가상환경 .venv). 2026-11-17 19:25~20:11에 이 명령·옵션·시드로 실행.
# 실제 실행본과 다른 점(2026-12, 다시 돌릴 때 팀원 결과를 덮어쓰지 않게):
#   - 경로를 저장소 기준으로
#   - result json과 .pt가 이미 있으면 그 학습은 건너뜀 (실행 당시에는 항상 학습)
#   - 평가 대상을 내 시드로 명시 (실행 당시에는 s? 전체. 지금은 PPO 2 시드도 저장소에 있어 같이 평가되므로)
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
mkdir -p results/rl_ppo/logs
PPO="python3 -W ignore experiments/ppo_sb3.py --iters 1000 --decay_iters 600 --lr_floor 0.1 --min_iters 600 --patience 15 --min_delta 0.01 --wait_init_rate_h 0.3 --ent 0.003 --ent_end 0 --wait_min 40"
L=results/rl_ppo/logs

# run <이름> <옵션...>: 결과가 있으면 건너뛰고, 없으면 학습
run() {
  local name=$1; shift
  if [ -f "results/rl_ppo/result_$name.json" ] && [ -f "results/rl_ppo/ppo_$name.pt" ]; then
    echo "  skip $name (결과 있음)"; return
  fi
  $PPO "$@" > "$L/$name.log" 2>&1
}

echo "시작 $(date)"
for s in 0 1; do run up_lt_e4lrA_s$s --patience 0 --suffix _e4lrA --seed $s & done
for s in 0 2; do run up_lt_e4lrB_s$s --lr_floor 1.0 --patience 0 --suffix _e4lrB --seed $s & done
run up_lt_e4lrC_s1 --decay_iters 1000 --lr_floor 0 --patience 0 --suffix _e4lrC --seed 1 &
wait
echo "학습 끝 $(date)"
E="python3 -W ignore experiments/evaluate.py --kind ppo --stoch --wait_min 40 --models"
$E "results/rl_ppo/ppo_up_lt_e4lrA_s[01].pt"
$E "results/rl_ppo/ppo_up_lt_e4lrB_s[02].pt"
$E "results/rl_ppo/ppo_up_lt_e4lrC_s1.pt"
echo "E4LR PPO1 끝 $(date)"
