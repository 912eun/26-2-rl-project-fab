"""보고서용 DQN 그림. 값은 결과 json에서 직접 읽는다 (손으로 입력하지 않음).

  dqn_select.png      설정 고르기: 학습률 일정, 할인 γ (위 검증 점수, 아래 시험 cov 대비)
  dqn_sens.png        민감도: n-step 시간, 교체 탐색률
  dqn_ablation.png    구성 요소 제거
  dqn_learning.png    E3 10개 시드의 학습 과정과 진단 지표
  dqn_compare.png     시험: 무작위, lssu, cov, PPO, DQN
  e1_curves.png       E1 길이별 학습 곡선 (step 축, 시뮬레이션 날수 축)

그림 크기는 슬라이드에 넣는 크기(pt)와 같게 만들어서, 그림 속 글자 크기가 슬라이드의 글자 크기와 같다.

사용: python experiments/plot_dqn.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402

OUT = ROOT / "results/figures"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FONT = "Malgun Gothic" if sys.platform == "win32" else "Apple SD Gothic Neo"
plt.rcParams.update({
    "font.family": [FONT, "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 12,
    "axes.edgecolor": "#c9c8c3", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white",
})
RULES, RUNS = A.load()


def result(alg, cond, seed):
    pre = {"dqn": "rl_dqn/result_", "ppo": "rl_ppo/result_"}[alg]
    return json.loads((ROOT / f"results/{pre}{cond}_s{seed}.json").read_text())


def seeds_of(cond):
    d = ROOT / "results/rl_dqn"
    return sorted(int(p.stem.rsplit("_s", 1)[1]) for p in d.glob(f"result_{cond}_s*.json"))


def val_test(cond):
    """DQN 조건 하나의 (시드별 검증 점수, 시드별 시험 cov 대비 %)."""
    ss = seeds_of(cond)
    val = [result("dqn", cond, s)["best_val"] for s in ss]
    test = [100 * A.per_seed(RUNS[f"dqn_dqn_{cond}_s{s}"], RULES)["ratio_cov"] for s in ss]
    return val, test


def new_fig(w_pt, h_pt, *args, **kw):
    return plt.subplots(*args, figsize=(w_pt / 72, h_pt / 72), layout="constrained", **kw)


def save(fig, name):
    fig.savefig(OUT / name, dpi=250)
    plt.close(fig)
    print(OUT / name)


def tidy(ax, grid="y"):
    ax.grid(True, axis=grid, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def dot_panel(ax, items, idx, fmt):
    """items: [(라벨, 조건, 최종 설정인가)]. idx 0 = 검증, 1 = 시험."""
    for x, (_, cond, final) in enumerate(items):
        vals = np.asarray(val_test(cond)[idx])
        jit = np.linspace(-0.13, 0.13, len(vals))
        ax.scatter(x + jit - 0.12, vals, s=20, color=BLUE, alpha=0.45, lw=0, zorder=2)
        ax.scatter([x - 0.12], [vals.mean()], s=75, marker="D", color=BLUE,
                   edgecolor=INK if final else "white", lw=2 if final else 1, zorder=4)
        ax.annotate(fmt(vals.mean()), (x + 0.06, vals.mean()), va="center", fontsize=11,
                    color=INK, fontweight="bold" if final else "normal")
    ax.set_xlim(-0.5, len(items) - 0.4)
    ax.set_xticks(range(len(items)), [i[0] for i in items])
    tidy(ax)


def two_row(groups, name, w, h):
    """groups: [(제목, items)]. 위 = 검증 점수, 아래 = 시험 cov 대비."""
    fig, axes = new_fig(w, h, 2, len(groups), sharey="row", squeeze=False,
                        gridspec_kw=dict(width_ratios=[len(g[1]) for g in groups]))
    allv = [v for _, it in groups for _, c, _ in it for v in val_test(c)[0]]
    allt = [v for _, it in groups for _, c, _ in it for v in val_test(c)[1]]
    for j, (title, items) in enumerate(groups):
        dot_panel(axes[0, j], items, 0, lambda v: f"{v:.3f}")
        dot_panel(axes[1, j], items, 1, lambda v: f"{v:+.1f}%".replace("-", "−"))
        axes[0, j].set_title(title)
        axes[0, j].set_xticklabels([])
        axes[1, j].axhline(0, color=GRAY, lw=1.2, ls="--")
    axes[0, 0].set_ylim(min(allv) - 0.012, max(allv) + 0.012)
    axes[1, 0].set_ylim(min(allt) - 2, max(max(allt) + 2, 1.5))
    axes[0, 0].set_ylabel("검증 점수 (낮을수록 좋음)")
    axes[1, 0].set_ylabel("시험, cov 대비 % (음수가 좋음)")
    save(fig, name)


def fig_select():
    two_row([("학습률 일정", [("고정\n(최종)", "up_e1w40", True), ("감소", "up_e4lrdec", False)]),
             ("할인 γ (시간당)", [("0.8", "up_e1bg08", False), ("0.9\n(최종)", "up_e1w40", True), ("0.95", "up_e1bg095", False)])],
            "dqn_select.png", 520, 415)


def fig_sens():
    two_row([("n-step 시간", [("0.25h", "up_e4n025", False), ("0.5h\n(최종)", "up_e1w40", True), ("1h", "up_e4n1", False)]),
             ("교체 탐색률 (/시간)", [("0.3", "up_e4x03", False), ("0.6\n(최종)", "up_e1w40", True), ("1.2", "up_e4x12", False)])],
            "dqn_sens.png", 520, 415)


def fig_ablation():
    two_row([("구성 요소를 하나씩 제거", [("기준\n(최종)", "up_e1w40", True), ("앞 공정\n정보 없음", "noup_e5", False),
                                 ("n-step\n없음", "up_e5n0", False), ("탐색 기준점\n없음", "up_e5x", False)])],
            "dqn_ablation.png", 520, 415)


def band(ax, x, ys, color, label=None):
    ys = np.asarray(ys, float)
    ax.fill_between(x, np.nanmin(ys, 0), np.nanmax(ys, 0), color=color, alpha=0.18, lw=0)
    ax.plot(x, np.nanmean(ys, 0), color=color, lw=1.8, label=label)


def fig_learning():
    logs = [result("dqn", "up_e3", s)["log"] for s in range(10, 20)]
    x = np.array([r["step"] for r in logs[0]]) / 1e6
    assert all(len(l) == len(x) for l in logs)

    def col(fn):
        return [[np.nan if fn(r) is None else fn(r) for r in l] for l in logs]

    fig, axes = new_fig(900, 350, 2, 3, sharex=True)
    ax = axes[0, 0]
    band(ax, x, col(lambda r: r["val"]), BLUE)
    ax.axhline(0.976, color=GRAY, ls="--", lw=1.2)
    ax.text(1.2, 0.99, "cov 0.976", ha="right", va="bottom", fontsize=11, color=INK2)
    ax.set_ylim(0.76, 1.3)
    ax.set_title("검증 점수 (전체)")
    ax = axes[0, 1]
    for fam, c, ls in (("Implant_128", "#86b6ef", "-"), ("Implant_132", "#2a78d6", "--"), ("Implant_91", "#0d366b", "-")):
        ax.plot(x, np.mean(col(lambda r: r["val_fam"][fam]), 0), color=c, ls=ls, lw=1.8, label=fam.split("_")[1])
    ax.set_ylim(0.76, 1.3)
    ax.set_title("검증 점수 (장비군별 평균)")
    ax.legend(frameon=False, ncol=3, fontsize=11)
    for ax, key, title in ((axes[0, 2], "mean_r", "학습 보상 (step당)"), (axes[1, 0], "loss", "TD loss (Huber)"),
                           (axes[1, 1], "eps", "탐색 확률 ε"), (axes[1, 2], "wait_share", "기다리기 비율 (학습 중)")):
        band(ax, x, col(lambda r: r[key]), BLUE)
        ax.set_title(title)
    for ax in axes.flat:
        tidy(ax)
    for ax in axes[1]:
        ax.set_xlabel("환경 step (백만)")
    save(fig, "dqn_learning.png")


def fig_compare():
    def seeds(group):
        return [100 * A.per_seed(RUNS[s], RULES)["ratio_cov"] for s in sorted(RUNS) if A.group_of(s) == group]

    rows = A.scen_rows(RUNS["dqn_dqn_up_e3_s10"], RULES)
    lssu = 100 * np.mean([r[2] / r[1] - 1 for r in rows])
    data = [("무작위", np.mean(seeds("random_random")), "#c9c8c3", None),
            ("lssu\n(공장 기본)", lssu, "#c9c8c3", None),
            ("cov\n(비교 기준)", 0.0, GRAY, None),
            ("PPO", None, ORANGE, seeds("ppo_ppo_up_lt_e3")),
            ("DQN", None, BLUE, seeds("dqn_dqn_up_e3"))]
    fig, ax = new_fig(520, 300)
    for i, (name, v, c, vs) in enumerate(data):
        h = None
        if vs is not None:
            v, lo, hi = A.tci(vs)
            h = [[v - lo], [hi - v]]
        ax.barh(i, v, color=c, height=0.62)
        if h:
            ax.errorbar(v, i, xerr=h, fmt="none", ecolor=INK, capsize=4, lw=1.4)
        text = "0%" if v == 0 else f"{v:+.1f}%".replace("-", "−")
        right = max(v, 0) + 2
        ax.text(right, i, text, va="center", fontsize=12, color=INK, fontweight="bold" if name == "DQN" else "normal")
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(data)), [d[0] for d in data])
    ax.invert_yaxis()
    ax.set_xlim(-22, 108)
    ax.set_xlabel("시험 lot당 지연 D, cov 대비 % (음수가 좋음)")
    tidy(ax, "x")
    save(fig, "dqn_compare.png")


def fig_e1_curves():
    waits = [("ev", "다음 사건"), ("w5", "5분"), ("w10", "10분"), ("w20", "20분"), ("w40", "40분"), ("w80", "80분")]
    ramps = {"dqn": ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#0d366b", "#000f2e"],
             "ppo": ["#f9cbb7", "#f5a888", "#f08a62", "#eb6834", "#a8401a", "#4f1a06"]}
    fig, axes = new_fig(900, 370, 2, 2, sharey=True)
    for i, alg in enumerate(("dqn", "ppo")):
        for k, (w, label) in enumerate(waits):
            cond = f"{'up' if alg == 'dqn' else 'up_lt'}_e1{w}"
            curves = []
            for s in range(5):
                rows = [r for r in result(alg, cond, s)["log"] if "val" in r]
                step = [r["step"] if alg == "dqn" else (r["it"] + 1) * 2048 for r in rows]
                curves.append((np.array(step) / 1e6, np.array([r["sim_days"] for r in rows]), np.array([r["val"] for r in rows])))
            n = min(len(c[2]) for c in curves)  # 조기 종료로 길이가 달라, 5개 시드가 모두 있는 구간만 평균
            val = np.mean([c[2][:n] for c in curves], 0)
            for j in range(2):
                xs = np.mean([c[j][:n] for c in curves], 0)
                lw = 2.4 if w == "w40" else 1.4
                axes[i, j].plot(xs, val, color=ramps[alg][k], lw=lw, label=label)
        for j in range(2):
            tidy(axes[i, j])
            axes[i, j].set_ylim(0.76, 1.3)
        axes[i, 0].set_ylabel(f"{alg.upper()} 검증 점수")
        axes[i, 1].legend(frameon=False, ncol=3, fontsize=11, loc="upper right")
    axes[0, 0].set_title("환경 step 축")
    axes[0, 1].set_title("시뮬레이션 날수 축")
    axes[1, 0].set_xlabel("환경 step (백만)")
    axes[1, 1].set_xlabel("학습에서 경험한 시뮬레이션 날수 (환경 합)")
    save(fig, "e1_curves.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_select, fig_sens, fig_ablation, fig_learning, fig_compare, fig_e1_curves):
        f()
