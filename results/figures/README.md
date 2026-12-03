# 보고서용 그림

모두 PNG(`plot_results.py`·`plot_ppo_diag.py`는 160 dpi, `plot_dqn.py`·`plot_env.py`는 250 dpi). 다시 만들기:

```
python3 experiments/plot_results.py    # e3_*, e6_*
python3 experiments/plot_ppo_diag.py   # ppo_diag
python3 experiments/plot_dqn.py        # dqn_*, e1_curves (약 20초)
python3 experiments/plot_env.py        # env_* (보정 재계산으로 몇 분)
python3 experiments/plot_ppo.py        # setup_*, e1_wait_length, ppo_hparams, e3_curves (170 dpi)
```

Windows에서는 한글 출력 때문에 `PYTHONUTF8=1`을 먼저 설정한다. `plot_dqn.py`·`plot_env.py`의 그림 크기는 슬라이드에 넣는 크기와 같아서, 그림 속 글자 크기가 슬라이드 글자 크기와 맞는다.

| 파일 | 내용 | 데이터 |
|---|---|---|
| `e3_test_vs_cov.png` | E3 시험: 장비군별·전체 lot당 지연의 cov 대비(%). 학습 시드 10개씩 점, 평균(◆)과 t 95% 구간. DQN 전체 −13.0%, PPO −5.7% | `results/eval/*_e3_s*.json` (analyze.py와 같은 계산) |
| `e6_implant_wait.png` | E6 공장 검증: implant 장비 앞 대기의 cov 대비(%). 왼쪽 = 한 장비군에만 RL(주 결과), 오른쪽 = 세 장비군 동시(보조). 공장 시드 4·5·6 점, ◆ 평균 | `results/implant_setup/SMT2020_HVLM_fifo_{covfb,rl_*_e3_*}_Demand_730d_s{4,5,6}` (fab_report.py와 같은 계산) |
| `e6_ontime_vs_ct.png` | E6 27회 실행의 공장 평균 CT(일반 lot)와 납기 준수율. 상관 −0.83, CT 1일당 약 −6.7%p. 준수율 변화는 implant보다 공장 전체 CT 흔들림을 따라감 | 위와 같음 |
| `ppo_diag.png` | PPO 학습 진단 지표(10장 24쪽): 엔트로피, 근사 KL, clip fraction, value 손실, explained variance, 학습 보상. 최종 설정 시드 0·1 | `results/rl_ppo/result_up_lt_e1w40diag_s{0,1}.json` |
| `dqn_select.png` | DQN 설정 고르기(E4 학습률 일정, E1b 할인 γ). 위 = 검증 점수, 아래 = 시험 cov 대비(%). 시드별 점, ◆ 평균, 굵은 ◆ = 최종 설정 | `results/rl_dqn/result_up_{e1w40,e4lrdec,e1bg08,e1bg095}_s*.json`, `results/eval/dqn_dqn_*` |
| `dqn_sens.png` | DQN 민감도(E4): n-step 시간 0.25·0.5·1h, 교체 탐색률 0.3·0.6·1.2/h | `results/rl_dqn/result_up_{e1w40,e4n025,e4n1,e4x03,e4x12}_s*.json`, `results/eval/dqn_dqn_*` |
| `dqn_ablation.png` | DQN 구성 요소 제거(E5): 앞 공정 정보, n-step, 탐색 기준점 | `results/rl_dqn/result_{up_e1w40,noup_e5,up_e5n0,up_e5x}_s*.json`, `results/eval/dqn_dqn_*` |
| `dqn_learning.png` | DQN E3 학습 과정(시드 10~19): 검증 점수(전체·장비군별), 학습 보상, TD loss, ε, 기다리기 비율. 선 = 평균, 띠 = 최소~최대 | `results/rl_dqn/result_up_e3_s{10..19}.json`의 `log` |
| `dqn_compare.png` | E3 시험 lot당 지연 D: 무작위, lssu, cov, PPO, DQN | `results/eval/{random_random,dqn_dqn_up_e3,ppo_ppo_up_lt_e3}_s*.json`, `results/eval/rules.json` |
| `e1_curves.png` | E1 기다리기 길이별 학습 곡선(DQN·PPO, 학습 시드 5개 평균). step 축과 시뮬레이션 날수 축 | `results/rl_{dqn,ppo}/result_*_e1{ev,w5,w10,w20,w40,w80}_s*.json`의 `log` |
| `env_arrivals.png` | Implant_128에 100일째 6시간 동안 도착한 lot(가스별 색) | `data/records/HVLM_lssu_240d_s1/events_v2.csv.gz` |
| `env_calib.png` | 공장과 재생 환경 비교: 평균 대기, 규칙을 바꿨을 때의 대기 변화(lssu 대비) | `data/records/`, `data/fab_reference/` (`calibration/diagnose.py`, `check_fidelity.py`와 같은 계산) |
| `env_values.json` | `env_*.png`에 쓴 값 | 위와 같음 |
| `setup_data_split.png` | 데이터 분할: 학습(기록 시드 1) / 검증(시드 7) / 시험(시드 2·3 × 고장 1~5) / 공장 검증(공장 시드 4~6) | 구성도 (데이터 안 읽음) |
| `setup_pipeline.png` | 실험 순서 E1 → E4 ① → E1b ② → E4·E5 ③ → E3 ④ → E6 | 구성도 (데이터 안 읽음) |
| `e1_wait_length.png` | E1 기다리기 길이별 검증 점수(학습 중 최고값), DQN·PPO 시드 0~4 점, ◆ 평균, 굵은 ◆ = 40분 | `results/rl_{dqn,ppo}/result_*_e1{ev,w5,w10,w20,w40,w80}_s*.json` |
| `ppo_hparams.png` | PPO 설정 비교(학습률 일정, γ, 엔트로피, 구성 요소 제거). 위 = 검증 점수(학습률 A·B는 `judge.py`의 `:es`), 아래 = 시험 cov 대비(%) | `results/rl_ppo/result_*_{e1w40,e4lr*,e1bg*,e4e*,e5*}_s*.json`, `results/eval/` |
| `e3_curves.png` | E3 검증 점수 학습 곡선, PPO·DQN 시드 10~19. 점 = 시드별 최고 시점(시험에 쓴 모델) | `results/rl_{ppo,dqn}/result_*_e3_s*.json` |

색: DQN 파랑, PPO 주황, cov 회색 (모든 그림 같음).
