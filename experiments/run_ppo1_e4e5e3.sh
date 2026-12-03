#!/bin/bash
# PPO 1(태희) ③ E4 나머지·E5 + ④ E3. 11개를 5개씩 동시(끝나는 대로 다음 시작), 끝나면 evaluate(--stoch).
#   ③ ent 0.001 s0,1 / ent 0.01 s2 / 앞 공정 없음 s0,1 / 탐색 기준점 없음 s2
#   ④ E3 최종 설정 s10~14
# 실행: 저장소 루트에서 nohup caffeinate -i bash experiments/run_ppo1_e4e5e3.sh > results/e345_ppo1.log 2>&1 &
# (macOS, 가상환경 .venv). 2026-11-19 22:21~23:30에 이 내용으로 실행.
# 바꾼 것: 경로를 저장소 기준으로, 작업 목록(당시 별도 파일 jobs_e345.txt)을 이 스크립트 안으로.
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
mkdir -p results/rl_ppo/logs
export PPO="python3 -W ignore experiments/ppo_sb3.py --iters 1000 --decay_iters 600 --lr_floor 0.1 --min_iters 600 --patience 15 --min_delta 0.01 --wait_init_rate_h 0.3 --ent 0.003 --ent_end 0 --wait_min 40"
# 형식: 덧붙일 옵션|로그 이름
JOBS='--wait_init_rate_h -1 --suffix _e5x --seed 2|up_lt_e5x_s2
--ent 0.001 --suffix _e4e0001 --seed 0|up_lt_e4e0001_s0
--ent 0.001 --suffix _e4e0001 --seed 1|up_lt_e4e0001_s1
--ent 0.01 --suffix _e4e001 --seed 2|up_lt_e4e001_s2
--no_upstream --suffix _e5 --seed 0|noup_lt_e5_s0
--no_upstream --suffix _e5 --seed 1|noup_lt_e5_s1
--suffix _e3 --seed 10|up_lt_e3_s10
--suffix _e3 --seed 11|up_lt_e3_s11
--suffix _e3 --seed 12|up_lt_e3_s12
--suffix _e3 --seed 13|up_lt_e3_s13
--suffix _e3 --seed 14|up_lt_e3_s14'
echo "시작 $(date)"
printf '%s\n' "$JOBS" | tr '\n' '\0' | xargs -0 -P 5 -I{} bash -c 'opt="${1%%|*}"; name="${1##*|}"; echo "  start $name $(date +%H:%M)"; $PPO $opt > results/rl_ppo/logs/$name.log 2>&1; echo "  done  $name $(date +%H:%M)"' _ {}
echo "학습 끝 $(date)"
E="python3 -W ignore experiments/evaluate.py --kind ppo --stoch --wait_min 40 --models"
$E "results/rl_ppo/ppo_up_lt_e4e0001_s?.pt"
$E "results/rl_ppo/ppo_up_lt_e4e001_s?.pt"
$E "results/rl_ppo/ppo_noup_lt_e5_s?.pt"
$E "results/rl_ppo/ppo_up_lt_e5x_s?.pt"
$E "results/rl_ppo/ppo_up_lt_e3_s1?.pt"
echo "E345 PPO1 끝 $(date)"
