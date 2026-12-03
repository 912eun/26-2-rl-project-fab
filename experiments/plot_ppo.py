"""발표용 그림 (태희 파트: 실험 셋업, PPO 결과). 값은 결과 json에서 직접 읽고, 계산은 analyze.py·judge.py를 그대로 쓴다.

  setup_data_split.png  데이터 분할: 학습 / 검증 / 시험 / 공장 검증 (구성도, 데이터 안 읽음)
  setup_pipeline.png    실험 순서 E1 → E4 ① → E1b ② → E4·E5 ③ → E3 ④ → E6 (구성도)
  e1_wait_length.png    E1 기다리기 길이별 검증 점수, DQN·PPO 시드 0~4
  ppo_hparams.png       PPO 설정 비교(학습률 일정, γ, 엔트로피, 구성 요소 제거): 위 검증, 아래 시험 cov 대비
  e3_curves.png         E3 검증 점수 학습 곡선, PPO·DQN 시드 10~19

학습률 일정 A·B는 judge.py의 ':es'(1000회 곡선에 조기 종료 규칙을 적용한 시점까지의 최고값)로 그린다.
발표 슬라이드(2026-11)에 넣은 그림과 같은 코드. 출력 위치만 results/figures/로 바꿨다.

사용: python3 experiments/plot_ppo.py [--out 폴더]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
_argv, sys.argv = sys.argv, sys.argv[:1]
import analyze as A  # noqa: E402
import judge as J  # noqa: E402
sys.argv = _argv

OUT = ROOT / "results/figures"
C = {"DQN": "#2a78d6", "PPO": "#eb6834", "cov": "#8a8984"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
plt.rcParams.update({
    "font.family": "Apple SD Gothic Neo", "axes.unicode_minus": False,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 13, "axes.titleweight": "bold", "font.size": 11,
    "figure.facecolor": SURF, "axes.facecolor": SURF,
})


# ---------- 결과 그림 공통 ----------
def style(ax, zero=False):
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    if zero:
        ax.axhline(0, color=INK2, lw=1)


def tci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return x.mean(), 0
    return x.mean(), stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def dots(ax, xc, vals, color, fmt="{:.3f}", label=None, ci=False, hl=False):
    vals = np.asarray(vals, float)
    jit = np.linspace(-0.08, 0.08, len(vals)) if len(vals) > 1 else [0]
    ax.scatter(xc + jit, vals, s=30, color=color, alpha=0.45, lw=0, zorder=2)
    m, h = tci(vals)
    if ci and len(vals) > 2:
        ax.errorbar(xc, m, yerr=h, fmt="none", ecolor=color, elinewidth=2, capsize=4, zorder=3)
    ax.scatter([xc], [m], s=90, marker="D", color=color, edgecolor=INK if hl else SURF, lw=1.8 if hl else 1.5,
               zorder=4, label=label)
    ax.annotate(fmt.format(m), (xc + 0.16, m), va="center", fontsize=10, color=INK,
                fontweight="bold" if hl else "normal")


def val(alg, tag):
    """학습 중 검증 최고값(best_val), 시드 순서."""
    base = ROOT / ("results/rl_ppo/result_" if alg == "ppo" else "results/rl_dqn/result_")
    pre = "" if "noup" in tag else ("up_lt_" if alg == "ppo" else "up_")
    out = {}
    for f in sorted(base.parent.glob(base.name + pre + tag + "_s*.json")):
        out[int(re.search(r"_s(\d+)\.json$", f.name).group(1))] = json.loads(f.read_text())["best_val"]
    return [out[k] for k in sorted(out)]


def val_es(tag):
    """PPO 1000회 곡선에 조기 종료 규칙을 적용했을 때의 최고값 (judge.py ':es')."""
    out = []
    for f in sorted((ROOT / "results/rl_ppo").glob(f"result_up_lt_{tag}_s*.json")):
        out.append(J.es_best(json.loads(f.read_text())["log"])[1])
    return out


RULES, RUNS = A.load()


def test(group, fam=None):
    """시험: 시드별 cov 대비(%) (analyze.per_seed와 같은 계산)."""
    stems = sorted(s for s in RUNS if A.group_of(s) == group)
    return [100 * A.per_seed(RUNS[s], RULES, fam)["ratio_cov"] for s in stems]


# 1. E1 기다리기 길이
def fig_e1():
    L = [("e1ev", "다음 사건"), ("e1w5", "5분"), ("e1w10", "10분"), ("e1w20", "20분"), ("e1w40", "40분"), ("e1w80", "80분")]
    fig, ax = plt.subplots(figsize=(11, 5.2), constrained_layout=True)
    for j, (t, _) in enumerate(L):
        for k, alg in enumerate(["DQN", "PPO"]):
            dots(ax, j + (k - 0.5) * 0.36, val(alg.lower(), t), C[alg], label=f"{alg} (시드 5개)" if j == 0 else None,
                 hl=(t == "e1w40"))
    ax.axvspan(3.5, 4.5, color="#f3f2ee", zorder=0)
    ax.text(4, 0.995, "선택: 40분", ha="center", va="top", fontsize=11, color=INK, fontweight="bold")
    ax.set_xticks(range(len(L)), [n for _, n in L])
    ax.set_xlabel("RL이 '기다리기'를 고른 뒤 다음 결정까지의 시간")
    ax.set_ylabel("검증 점수 (cov = 1, 낮을수록 좋음)")
    style(ax)
    ax.legend(frameon=False, loc="lower left", ncol=2)
    ax.set_title("E1 기다리기 길이: 학습 시드 0~4 점, ◆ 평균 (검증 기록 시드 7)", loc="left")
    fig.savefig(OUT / "e1_wait_length.png", dpi=170)
    plt.close(fig)


# 2. PPO 하이퍼파라미터 비교 (검증 + 시험)
def fig_hp():
    base40 = val("ppo", "e1w40")
    panels = [
        ("학습률 일정 (E4)", [("A 감소→10%\n(기본)", val_es("e4lrA"), "ppo_ppo_up_lt_e4lrA", True),
                         ("B 고정", val_es("e4lrB"), "ppo_ppo_up_lt_e4lrB", False),
                         ("C 0까지 감소", val("ppo", "e4lrC"), "ppo_ppo_up_lt_e4lrC", False)]),
        ("할인율 γ /시간 (E1b)", [("0.8", val("ppo", "e1bg08"), "ppo_ppo_up_lt_e1bg08", False),
                              ("0.9\n(기본)", base40, "ppo_ppo_up_lt_e1w40", True),
                              ("0.95", val("ppo", "e1bg095"), "ppo_ppo_up_lt_e1bg095", False)]),
        ("엔트로피 계수 (E4)", [("0.001", val("ppo", "e4e0001"), "ppo_ppo_up_lt_e4e0001", False),
                           ("0.003\n(기본)", base40, "ppo_ppo_up_lt_e1w40", True),
                           ("0.01", val("ppo", "e4e001"), "ppo_ppo_up_lt_e4e001", False)]),
        ("구성 요소 제거 (E5)", [("기본", base40, "ppo_ppo_up_lt_e1w40", True),
                            ("앞 공정\n정보 없음", val("ppo", "noup_lt_e5"), "ppo_ppo_noup_lt_e5", False),
                            ("탐색\n기준점 없음", val("ppo", "e5x"), "ppo_ppo_up_lt_e5x", False)]),
    ]
    fig, axs = plt.subplots(2, 4, figsize=(16, 7.6), constrained_layout=True, sharey="row")
    for i, (title, items) in enumerate(panels):
        for j, (name, v, g, hl) in enumerate(items):
            dots(axs[0, i], j, v, C["PPO"], hl=hl)
            dots(axs[1, i], j, test(g), C["PPO"], fmt="{:+.1f}%", hl=hl)
        for r in range(2):
            axs[r, i].set_xticks(range(len(items)), [n for n, *_ in items])
            axs[r, i].set_xlim(-0.5, len(items) - 0.3)
            style(axs[r, i], zero=(r == 1))
        axs[0, i].set_title(title, loc="left")
    axs[0, 0].set_ylabel("검증 점수 (cov = 1)\n낮을수록 좋음")
    axs[1, 0].set_ylabel("시험: lot당 지연\ncov 대비 (%)  ← 좋음")
    fig.suptitle("PPO 설정 비교: 한 번에 하나만 바꿈 (기다리기 40분). 점 = 학습 시드, ◆ 평균, 굵은 ◆ = 최종 설정",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(OUT / "ppo_hparams.png", dpi=170)
    plt.close(fig)


# 3. E3 학습 곡선 (검증 점수, 시드 10개)
def fig_curves():
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.2), constrained_layout=True, sharey=True)
    for ax, alg, xkey, xs in [(axs[0], "PPO", "it", 1), (axs[1], "DQN", "step", 1e6)]:
        d = "rl_ppo" if alg == "PPO" else "rl_dqn"
        pat = "result_up_lt_e3_s*.json" if alg == "PPO" else "result_up_e3_s*.json"
        for f in sorted((ROOT / "results" / d).glob(pat)):
            r = json.loads(f.read_text())
            pts = [(e[xkey] / xs, e["val"]) for e in r["log"] if "val" in e]
            x, y = zip(*pts)
            ax.plot(x, y, color=C[alg], alpha=0.35, lw=1.2)
            b = min(pts, key=lambda p: p[1])
            ax.scatter([b[0]], [b[1]], color=C[alg], s=26, zorder=3)
        ax.axhline(1, color=C["cov"], lw=1.2, ls="--")
        ax.text(ax.get_xlim()[1], 1.0, " cov", va="center", color=INK2, fontsize=10)
        style(ax)
        ax.set_title(f"{alg} E3 (학습 시드 10~19)", loc="left")
        ax.set_xlabel("학습 반복 (rollout, 1회 = 2,048 step)" if alg == "PPO" else "환경 step (백만)")
    axs[0].set_ylabel("검증 점수 (cov = 1, 낮을수록 좋음)")
    axs[0].set_ylim(0.75, 1.5)
    fig.suptitle("검증 점수 학습 곡선. 점 = 시드별 최고 시점(이 모델을 시험에 사용)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.savefig(OUT / "e3_curves.png", dpi=170)
    plt.close(fig)


# ---------- 구성도 (데이터를 읽지 않음) ----------
def box(ax, x, y, w, h, fc, ec, title, lines, tsize=15, lsize=12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015", fc=fc, ec=ec, lw=1.4))
    ax.text(x + 0.015, y + h - 0.035, title, fontsize=tsize, fontweight="bold", color=INK, va="top")
    ax.text(x + 0.015, y + h - (0.11 if "\n" not in title else 0.32), "\n".join(lines), fontsize=lsize, color=INK2,
            va="top", linespacing=1.6)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.4))


# 4. 데이터 분할
def fig_data_split():
    fig, ax = plt.subplots(figsize=(16, 4.6))
    fig.patch.set_facecolor(SURF)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1)
    ax.axis("off")
    cols = [
        ("학습", "#e7f0fb", "#2a78d6", ["공장 기록 시드 1 (240일)", "14일 구간을 무작위로 잘라", "환경 8개 병렬로 재생", "", "cov 규칙 튜닝에도 사용"]),
        ("검증 (설정·모델 선택)", "#fdf0e9", "#eb6834", ["공장 기록 시드 7 (새로 생성)", "14일 구간 6개 × 장비군 3", "= 18개 구간", "학습 중 주기적으로 평가해", "최고 시점 모델 저장"]),
        ("시험 (보고 전용)", "#eef5ea", "#4c8b3a", ["공장 기록 시드 2·3", "× 고장 난수 시드 1~5", "= 장비군당 시나리오 10개", "60~220일 도착 lot 측정", "설정 선택에 쓰지 않음"]),
        ("전체 공장 검증 (E6)", "#f1f0ec", "#8a8984", ["SMT2020 HVLM 시뮬레이터", "공장 시드 4·5·6", "730일 실행, 2년째 통계", "RL을 실제 공장에 넣어", "다른 공정 영향까지 확인"]),
    ]
    w, gap = 0.225, 0.033
    for i, (t, fc, ec, ls) in enumerate(cols):
        x = 0.01 + i * (w + gap)
        box(ax, x, 0.2, w, 0.78, fc, ec, t, ls)
        if i < 3:
            arrow(ax, x + w + 0.003, 0.59, x + w + gap - 0.003, 0.59)
    ax.text(0.01, 0.04, "학습 시드: 설정 고르기 0~4 (E1·E4·E1b·E5),  최종 결과 10~19 (E3)  →  설정을 고른 시드와 보고하는 시드를 분리",
            fontsize=13, color=INK, fontweight="bold")
    fig.savefig(OUT / "setup_data_split.png", dpi=170, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


# 5. 실험 순서
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(16, 3.6))
    fig.patch.set_facecolor(SURF)
    ax.set_xlim(-0.005, 1.005)
    ax.set_ylim(0, 1)
    ax.axis("off")
    steps = [
        ("E1", "기다리기 길이", ["다음 사건, 5·10·20·", "40·80분 → 40분"]),
        ("E4 ①", "학습률 일정", ["DQN 고정/감소", "PPO A/B/C → 기본 유지"]),
        ("E1b ②", "할인율 γ", ["0.8 / 0.9 / 0.95", "→ 0.9 유지"]),
        ("E4·E5 ③", "민감도·제거 실험", ["엔트로피, n-step, 탐색률", "앞 공정 정보, 탐색 기준점"]),
        ("E3 ④", "최종 결과", ["학습 시드 10개씩", "시험 평균·95% 구간"]),
        ("E6", "공장 검증", ["검증 1등 모델", "공장 시드 4~6"]),
    ]
    w, gap = 0.148, 0.018
    for i, (k, t, ls) in enumerate(steps):
        x = 0.005 + i * (w + gap)
        fc = "#fdf0e9" if i < 4 else "#e7f0fb"
        box(ax, x, 0.2, w, 0.78, fc, "#c9c7c1", f"{k}\n{t}", ls, tsize=13, lsize=11.5)
        if i < 5:
            arrow(ax, x + w + 0.002, 0.59, x + w + gap - 0.002, 0.59)
    ax.text(0.005, 0.03, "설정 고르기(검증 점수로만 판정, 시드 3~5개)  →  최종 설정 고정 후 보고",
            fontsize=13, color=INK, fontweight="bold")
    fig.savefig(OUT / "setup_pipeline.png", dpi=170, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=None, help="그림을 저장할 폴더 (기본 results/figures)")
    a = p.parse_args()
    if a.out:
        OUT = Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    fig_data_split()
    fig_pipeline()
    fig_e1()
    fig_hp()
    fig_curves()
    print(f"저장: {OUT}")
