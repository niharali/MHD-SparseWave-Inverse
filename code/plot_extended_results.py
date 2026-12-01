"""Draw five Extended Data figures from the study runner's numeric outputs."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

OUT = Path(__file__).resolve().parents[1] / "results"
BLUE, ORANGE, TEAL = "#225881", "#a14b29", "#007b6c"
BUDGETS = (1, 2, 4, 6)


def rows(name):
    with (OUT / name).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def write_figure(fig, number):
    stem = OUT / f"extended_data_fig_{number}"
    fig.savefig(stem.with_suffix(".png"), dpi=320)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def interpolation():
    matched = {21: {}, 41: {}}
    for row in rows("forward_interpolation_errors.csv"):
        error = float(row["noise_units_2pct"])
        if np.isfinite(error):
            matched[int(row["n"])][(int(row["case_id"]), float(row["k"]))] = error
    common = sorted(matched[21].keys() & matched[41].keys())
    fig, ax = plt.subplots()
    for n, color, style in ((21, ORANGE, "--"), (41, BLUE, "-")):
        v = np.sort([matched[n][key] for key in common])
        ax.step(v, 100 * np.arange(1, len(v) + 1) / len(v), where="post",
                color=color, ls=style, label=f"{n} × {n} lookup grid")
        print(f"ED1 n={n}, common={len(v)}, median={np.median(v):.6f}, p90={np.quantile(v,.9):.6f}")
    ax.set(xscale="log", ylim=(0, 103), ylabel="Cumulative observations (%)",
           xlabel="Complex interpolation error / component noise s.d.")
    ax.legend(loc="upper left")
    write_figure(fig, 1)


def design_scores():
    records = rows("design_scores.csv")
    fig, ax = plt.subplots()
    for x, b in enumerate(BUDGETS):
        scores = np.sort([float(r["median_logdet"]) for r in records if int(r["budget"]) == b])
        offset = np.linspace(-.16, .16, len(scores)) if len(scores) > 1 else np.zeros(1)
        ax.scatter(x + offset, scores, color="#8298a8", s=23, label="Candidate subset" if x == 0 else None)
        ax.scatter(x + offset[-1], scores[-1], s=60, color=ORANGE, marker="D",
                   label="Selected subset" if x == 0 else None, zorder=4)
        print(f"ED2 B={b} subsets={len(scores)} span={np.ptp(scores):.3f}")
    ax.set(xticks=range(4), xticklabels=BUDGETS, xlim=(-.42, 3.45),
           xlabel="Number of complex frequencies", ylabel="Median log determinant")
    ax.legend(loc="lower right")
    write_figure(fig, 2)


def detection_error():
    data = json.loads((OUT / "two_point_limit.json").read_text())
    rec = next(r for r in data["results"] if r["method"] == "cheb" and r["n"] == 128)
    noise = np.linspace(.25, 5, 241)
    error = lambda pct: 100 * ndtr(-rec["distance"] * data["noise"] / (2 * (pct / 100)))
    fig, ax = plt.subplots()
    ax.plot(noise, error(noise), color=BLUE)
    for pct in (1, 2, 5):
        level = error(pct)
        ax.scatter(pct, level, color=ORANGE, zorder=4)
        ax.annotate(f"{level:.1f}%", (pct, level), xytext=(-5, 7), textcoords="offset points",
                    ha="right" if pct == 5 else "left")
        print(f"ED3 noise={pct}% optimal error={level:.4f}%")
    ax.axhline(50, ls=":", color="#555b61", lw=1)
    ax.text(.32, 50.8, "Equal-prior guessing", color="#46545f", fontsize=8)
    ax.set(xlabel="Component noise fraction (%)", ylabel="Optimal binary error (%)",
           xlim=(.2, 5.15), ylim=(-1, 56))
    write_figure(fig, 3)


def interval_coverage():
    selected = [r for r in rows("inverse_summary.csv") if r["profile"] == "tanh"
                and r["design"] == "D-optimal" and r["method"] == "posterior mean"
                and float(r["noise"]) > 0]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.2, 2.65))
    for ax, p, title in zip(axes, ("m", "d"), ("a   Squared field", "b   Thickness")):
        ax.axhline(90, color="#68727a", ls=":", lw=1.1)
        for noise, color, marker in ((.01, ORANGE, "^"), (.02, BLUE, "o"), (.05, TEAL, "s")):
            group = sorted((r for r in selected if float(r["noise"]) == noise), key=lambda r: int(r["budget"]))
            xx = [int(r["budget"]) for r in group]
            assert tuple(xx) == BUDGETS
            yy = [100 * float(r[f"coverage90_{p}"]) for r in group]
            ax.plot(xx, yy, color=color, marker=marker, label=f"{100*noise:.0f}%")
            print(f"ED4 {p} noise={noise} coverage={np.round(yy,1)}")
        ax.set(xticks=BUDGETS, xlabel="Frequency count", ylim=(81, 92))
        ax.set_title(title, loc="left", fontsize=9)
    axes[0].set_ylabel("Marginal coverage (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), title="Component noise", ncol=3,
               loc="outside lower center", frameon=False)
    write_figure(fig, 4)


def model_uncertainty():
    data = rows("profile_uncertainty_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.65))
    names = ("tanh", "erf", "algebraic")
    methods = (("fixed tanh", ORANGE, "s"), ("known profile", BLUE, "^"), ("three-profile mixture", TEAL, "o"))
    for ax, field, factor, title in zip(axes, ("cover_d", "width_d"), (100, 1),
                                        ("a   Marginal coverage", "b   Median interval width")):
        for i, (method, color, marker) in enumerate(methods):
            grouped = {r["profile"]: r for r in data if r["method"] == method}
            ax.scatter(np.arange(3) + (i - 1) * .15, [factor * float(grouped[s][field]) for s in names],
                       color=color, marker=marker, s=28, label=method)
        ax.set(xticks=range(3), xticklabels=("Tanh", "Erf", "Algebraic"), xlim=(-.40, 2.40), xlabel="Generating profile")
        ax.set_title(title, loc="left", fontsize=9)
    axes[0].axhline(90, color="#68727a", ls=":", lw=1.1)
    axes[0].set(ylabel="Coverage for thickness (%)", ylim=(48, 95))
    axes[1].set(ylabel="Thickness interval width", ylim=(.04, .105))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    write_figure(fig, 5)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8.5, "axes.spines.right": False, "axes.spines.top": False,
                         "axes.labelcolor": "#273844", "axes.edgecolor": "#77858e",
                         "legend.frameon": False, "figure.figsize": (6.2, 2.5),
                         "figure.constrained_layout.use": True, "pdf.fonttype": 42})
    interpolation()
    design_scores()
    detection_error()
    interval_coverage()
    model_uncertainty()
