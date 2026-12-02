"""보고서의 환경·데이터셋 설명 그림. 값은 공장 기록과 보정 스크립트에서 직접 계산한다.

  env_arrivals.png  Implant_128의 가스별 lot 도착 시각 (실제 기록 6시간)
  env_calib.png     공장과 재생 환경 비교: 평균 대기, 규칙을 바꿨을 때의 대기 변화
  env_values.json   위 그림에 쓴 값

사용: python experiments/plot_env.py   (보정 재계산에 몇 분 걸린다)
"""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "calibration"))
import implant_env as E  # noqa: E402
import diagnose as D  # noqa: E402
import check_fidelity as CF  # noqa: E402

OUT = ROOT / "results/figures"
FAMS = list(E.FAMILIES)
INK, INK2, GRID, GRAY, BLUE = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984", "#2a78d6"
GAS = ["#2a78d6", "#1baf7a", "#eda100"]
FAMC = {"Implant_128": "#2a78d6", "Implant_132": "#1baf7a", "Implant_91": "#eda100"}
FAMM = {"Implant_128": "o", "Implant_132": "s", "Implant_91": "^"}
FONT = "Malgun Gothic" if sys.platform == "win32" else "Apple SD Gothic Neo"
plt.rcParams.update({
    "font.family": [FONT, "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 12,
    "axes.edgecolor": "#c9c8c3", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white",
})
DAY0, HOURS = 100, 6


def arrivals_window(family="Implant_128"):
    """100일째 0시부터 6시간 동안 도착한 lot: {가스 이름: [분]}."""
    t0, t1 = DAY0 * 86400, DAY0 * 86400 + HOURS * 3600
    out = {}
    with E.open_record(E.record_path(1, "events_v2.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["kind"] == "arrive" and r["family"] == family and t0 <= float(r["t"]) < t1:
                out.setdefault(r["setup"], []).append((float(r["t"]) - t0) / 60)
    return {k: out[k] for k in sorted(out)}


def calibration():
    """calibration/diagnose.py --fab_downs 와 check_fidelity.py 와 같은 계산."""
    seeds, gap = (1, 2, 3), 12 * 3600
    jobs = [(k, f, s, 0 if k == "fab" else 1, gap, k == "rep") for k in ("fab", "rep") for f in FAMS for s in seeds]
    with ProcessPoolExecutor(8) as ex:
        res = {}
        for (kind, fam, *_), m in ex.map(D.job, jobs):
            res.setdefault((kind, fam), []).append(m["wait_h"])
        wait = {f: {k: float(np.mean(res[(k, f)])) for k in ("fab", "rep")} for f in FAMS}
        sims = range(1, 11)
        jobs = [(f, s, r, ss, gap) for f in FAMS for s in seeds for r in CF.RULES for ss in sims]
        rep = {}
        for (f, s, r, _, _), w, _sr in ex.map(CF.job, jobs):
            rep.setdefault((f, r), []).append(w)
    fab = CF.fab_values()
    change = []
    for f in FAMS:
        base_f = np.mean([fab[(f, "lssu", s)][0] for s in seeds])
        base_r = np.mean(rep[(f, "lssu")])
        for rule in CF.RULES[1:]:
            change.append(dict(fam=f, rule=rule,
                               fab=float(100 * (np.mean([fab[(f, rule, s)][0] for s in seeds]) / base_f - 1)),
                               rep=float(100 * (np.mean(rep[(f, rule)]) / base_r - 1))))
    return wait, change


def fig_arrivals(arr):
    fig, ax = plt.subplots(figsize=(860 / 72, 190 / 72), layout="constrained")
    for i, (_, ts) in enumerate(arr.items()):
        ax.vlines(ts, i - 0.36, i + 0.36, color=GAS[i], lw=2)
    ax.set_yticks(range(len(arr)), [f"가스 {i + 1}  ({len(v)}개)" for i, v in enumerate(arr.values())])
    ax.invert_yaxis()
    ax.set_xlim(0, HOURS * 60)
    ax.set_xticks(range(0, HOURS * 60 + 1, 60), [f"{h}시간" for h in range(HOURS + 1)])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(OUT / "env_arrivals.png", dpi=250)
    plt.close(fig)


def fig_calib(wait, change):
    fig, (a, b) = plt.subplots(1, 2, figsize=(880 / 72, 300 / 72), layout="constrained",
                               gridspec_kw=dict(width_ratios=[1.15, 1]))
    for i, f in enumerate(FAMS):
        fa, re_ = wait[f]["fab"], wait[f]["rep"]
        a.bar(i - 0.19, fa, 0.36, color=GRAY, label="공장 시뮬레이터" if i == 0 else None)
        a.bar(i + 0.19, re_, 0.36, color=BLUE, label="우리 재생 환경" if i == 0 else None)
        a.text(i - 0.19, fa + 0.06, f"{fa:.2f}", ha="center", color=INK, fontsize=12)
        a.text(i + 0.19, re_ + 0.06, f"{re_:.2f}", ha="center", color=INK, fontsize=12)
    a.set_xticks(range(3), [f"장비군 {f.split('_')[1]}" for f in FAMS])
    a.set_ylim(0, 4.8)
    a.set_ylabel("lot 평균 대기 (시간)")
    a.set_title("① 같은 조건에서 대기 시간이 비슷한가")
    a.legend(frameon=False, loc="upper left")
    a.grid(True, axis="y", color=GRID)
    a.set_axisbelow(True)
    a.spines[["top", "right"]].set_visible(False)
    lo, hi = -58, 4
    b.plot([lo, hi], [lo, hi], color=GRAY, lw=1.2, ls="--")
    b.fill_between([lo, hi], [lo - 5, hi - 5], [lo + 5, hi + 5], color=GRID, alpha=0.6, lw=0)
    for f in FAMS:
        pts = [c for c in change if c["fam"] == f]
        b.scatter([c["fab"] for c in pts], [c["rep"] for c in pts], s=70, color=FAMC[f], marker=FAMM[f],
                  edgecolor="white", lw=1, label=f.split("_")[1], zorder=3)
    b.set_xlim(lo, hi)
    b.set_ylim(lo, hi)
    b.set_xlabel("공장에서의 대기 변화 (%)")
    b.set_ylabel("재생 환경에서의 변화 (%)")
    b.set_title("② 규칙을 바꾸면 똑같이 반응하는가")
    b.legend(frameon=False, loc="upper left", title="장비군")
    b.text(hi - 1, lo + 3, "점선 = 완전히 같음\n회색 띠 = ±5%p", ha="right", va="bottom", color=INK2, fontsize=11)
    b.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "env_calib.png", dpi=250)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    arr = arrivals_window()
    fig_arrivals(arr)
    wait, change = calibration()
    fig_calib(wait, change)
    worst = max(change, key=lambda c: abs(c["rep"] - c["fab"]))
    values = dict(arrivals={k: len(v) for k, v in arr.items()}, wait=wait, change=change,
                  max_gap_pp=abs(worst["rep"] - worst["fab"]))
    (OUT / "env_values.json").write_text(json.dumps(values, indent=1))
    print(json.dumps(values, indent=1))


if __name__ == "__main__":
    main()
