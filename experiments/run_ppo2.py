"""PPO 2(영은) ①~④ 학습·시험 실행. 사용법: docs/PPO2_RUN.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
COMMON = shlex.split(
    "--iters 1000 --decay_iters 600 --lr_floor 0.1 --min_iters 600 "
    "--patience 15 --min_delta 0.01 --wait_init_rate_h 0.3 "
    "--ent 0.003 --ent_end 0 --wait_min 40 --gamma_h 0.9"
)
# (태그, 시드, 공통 설정 뒤에 적용할 옵션)
STAGES = {
    "1": [("e4lrA", 2, "--patience 0"),
          ("e4lrB", 1, "--lr_floor 1.0 --patience 0"),
          ("e4lrC", 0, "--decay_iters 1000 --lr_floor 0 --patience 0"),
          ("e4lrC", 2, "--decay_iters 1000 --lr_floor 0 --patience 0")],
    "2": [("e1bg08", s, "--gamma_h 0.8") for s in (3, 4)]
         + [("e1bg095", s, "--gamma_h 0.95") for s in (0, 1, 2)],
    "3": [("e4e0001", 2, "--ent 0.001"),
          ("e4e001", 0, "--ent 0.01"), ("e4e001", 1, "--ent 0.01"),
          ("e5", 2, "--no_upstream"),
          ("e5x", 0, "--wait_init_rate_h -1"),
          ("e5x", 1, "--wait_init_rate_h -1")],
    "4": [("e3", s, "") for s in range(15, 20)],
}


def model_name(job):
    tag, seed, options = job
    state = "noup" if "--no_upstream" in options else "up"
    return f"{state}_lt_{tag}_s{seed}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--mode", choices=("train", "eval"), default="train")
    p.add_argument("--jobs", type=int, default=4, help="동시 학습 수 (기본 4)")
    p.add_argument("--workers", type=int, default=8, help="시험 평가 프로세스 수")
    p.add_argument("--dry-run", action="store_true", help="명령만 출력")
    a = p.parse_args()
    if a.jobs < 1 or a.workers < 1:
        p.error("--jobs와 --workers는 1 이상이어야 합니다")

    def execute(cmd, log=None):
        print(shlex.join(cmd), flush=True)
        if a.dry_run:
            return
        if log:
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("w") as out:
                subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, check=True)
        else:
            subprocess.run(cmd, cwd=ROOT, check=True)

    def train(job):
        tag, seed, options = job
        name = model_name(job)
        folder = ROOT / "results/rl_ppo"
        # 완료 결과와 최고 체크포인트가 모두 있으면 재사용한다.
        if (folder / f"result_{name}.json").exists() and (folder / f"ppo_{name}.pt").exists() and not a.dry_run:
            print(f"skip {name} (result + checkpoint)", flush=True)
            return
        cmd = [sys.executable, "-u", "experiments/ppo_sb3.py", *COMMON,
               *shlex.split(options), "--suffix", f"_{tag}", "--seed", str(seed)]
        execute(cmd, folder / "logs" / f"{name}.log")

    def evaluate(job, argmax=False):
        model = f"results/rl_ppo/ppo_{model_name(job)}.pt"
        if not a.dry_run and not (ROOT / model).is_file():
            raise FileNotFoundError(model)
        cmd = [sys.executable, "experiments/evaluate.py", "--kind", "ppo",
               "--models", model, "--wait_min", "40", "--workers", str(a.workers)]
        cmd += ["--tag", "_argmax"] if argmax else ["--stoch"]
        execute(cmd)

    if a.mode == "train":
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(train, STAGES[a.stage]))
    else:
        # rules.json을 공유하므로 모델별 평가는 순차 실행한다.
        for job in STAGES[a.stage]:
            evaluate(job)
        if a.stage == "3":
            for seed in range(5):
                evaluate(("e1w40", seed, ""), argmax=True)


if __name__ == "__main__":
    main()
