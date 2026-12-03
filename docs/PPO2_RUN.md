# PPO 2 실행

영은 담당 실험의 학습과 시험 평가를 `experiments/run_ppo2.py`로 실행한다. 조건·시드 배분은 [실험 계획](EXPERIMENT_PLAN.md)의 5-1절을 따른다.

| 단계 | 조건과 학습 시드 | 실행 수 |
|---|---|---:|
| ① 학습률 | A s2, B s1, C s0·2 | 4 |
| ② 할인율 | γ 0.8 s3·4, γ 0.95 s0·1·2 | 5 |
| ③ E4·E5 | ent 0.001 s2, ent 0.01 s0·1, 앞 공정 없음 s2, 탐색 기준점 없음 s0·1 | 6 |
| ④ E3 | 최종 설정 s15~19 | 5 |

기다리기는 40분이다. ② 이후 학습률 일정은 A, ③·④ 할인율은 γ 0.9로 고정돼 있다. 이는 [검증 판정](STATUS.md)에서 유지된 설정이다. γ 0.9 비교 기준은 기존 `e1w40` s0~4를 재사용한다. 새로운 설정을 탐색하는 자동 판정 파이프라인은 아니다.

저장소 README의 환경·데이터 준비를 먼저 완료하고, 의존성이 설치된 Python으로 저장소 루트에서 실행한다. Python 표준 라이브러리만으로 명령 미리보기를 사용할 수 있다.

```bash
# ① 명령 확인 → 학습 → 확률 정책 시험 평가
python3 experiments/run_ppo2.py 1 --dry-run
python3 experiments/run_ppo2.py 1
python3 experiments/run_ppo2.py 1 --mode eval

# ②~④도 단계 번호를 바꿔 실행
python3 experiments/run_ppo2.py 2
python3 experiments/run_ppo2.py 2 --mode eval
python3 experiments/run_ppo2.py 3
python3 experiments/run_ppo2.py 3 --mode eval
python3 experiments/run_ppo2.py 4
python3 experiments/run_ppo2.py 4 --mode eval
```

③ 평가에는 `e1w40` s0~4의 argmax 평가도 포함된다. 해당 체크포인트 5개가 필요하며 결과에 `_argmax` 태그를 붙인다. 나머지 평가는 `--stoch`를 사용한다. 다른 담당자의 시드는 실행하지 않는다.

학습은 기본 4개씩 병렬 실행한다. 메모리가 부족하면 `--jobs 1` 또는 `--jobs 2`를 사용한다. 시험 평가는 모델별 순차 실행이며 `--workers`로 모델 내부 평가 프로세스 수를 조절한다(기본 8).

완료된 `result_*.json`과 `ppo_*.pt`가 모두 있으면 학습을 건너뛴다. 중단된 실행은 처음부터 다시 시작하며 같은 이름의 로그·중간 산출물을 덮어쓴다. 재학습하려면 기존 결과와 모델을 별도로 보관한 뒤 실행한다. 시험 평가는 같은 이름의 평가 JSON을 덮어쓴다. 학습 로그는 `results/rl_ppo/logs/`, 모델·학습 결과는 `results/rl_ppo/`, 시험 결과는 `results/eval/`에 저장된다. 하위 명령이 실패하면 실행기도 실패 코드로 종료한다.

모든 담당자의 결과가 모인 뒤 검증 판정과 표 생성을 수행한다.

```bash
python3 experiments/judge.py --alg ppo --base e4lrA:es --cands e4lrB:es e4lrC
python3 experiments/judge.py --alg ppo --base e1w40 --cands e1bg08 e1bg095
python3 experiments/analyze.py --help
```
