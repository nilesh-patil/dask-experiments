"""Build every figure the two writeups use, from the saved results.

    PYTHONPATH=. python figures/make_figures.py

Reads data/features.csv, results/timings.json, results/rf_metrics.json and
a few raw light-curve files; writes png files into figures/.
"""

import os
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lightcurves.io import read_light_curve

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "savefig.dpi": 140,
    "savefig.bbox": "tight",
})

DATA = "data/lightcurves"
OUT = "figures"
PRETTY = {
    "rr_lyrae_ab": "RR Lyrae ab",
    "rr_lyrae_c": "RR Lyrae c",
    "eclipsing_contact": "Eclipsing (contact)",
    "eclipsing_algol": "Eclipsing (Algol)",
    "delta_scuti": "Delta Scuti",
}
COLORS = {
    "rr_lyrae_ab": "#3b6fb6",
    "rr_lyrae_c": "#6fa8dc",
    "eclipsing_contact": "#5a9e6f",
    "eclipsing_algol": "#c1666b",
    "delta_scuti": "#d49a35",
}
ORDER = ["rr_lyrae_ab", "rr_lyrae_c", "eclipsing_contact",
         "eclipsing_algol", "delta_scuti"]


def _one_per_class(feat):
    """Pick a representative star_id for each class (highest LS power, so a
    clean example)."""
    picks = {}
    for cls, g in feat.groupby("label"):
        picks[cls] = g.sort_values("ls_power", ascending=False).index[0]
    return picks


def fig_lightcurve_example(feat):
    """One RR Lyrae: raw on the left, phase-folded on the right."""
    sid = _one_per_class(feat)["rr_lyrae_ab"]
    period = feat.loc[sid, "period"]
    t, m, e = read_light_curve(os.path.join(DATA, sid + ".csv"))

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax[0].errorbar(t, m, yerr=e, fmt=".", ms=4, color=COLORS["rr_lyrae_ab"],
                   ecolor="0.7", elinewidth=0.6, capsize=0)
    ax[0].set_xlabel("time (days)")
    ax[0].set_ylabel("magnitude")
    ax[0].set_title("raw light curve")
    ax[0].invert_yaxis()

    phase = (t / period) % 1.0
    order = np.argsort(phase)
    ax[1].errorbar(phase[order], m[order], yerr=e[order], fmt=".", ms=4,
                   color=COLORS["rr_lyrae_ab"], ecolor="0.7", elinewidth=0.6)
    ax[1].set_xlabel("phase")
    ax[1].set_title("folded at P = %.3f d" % period)
    ax[1].invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "lightcurve_example.png"))
    plt.close(fig)


def fig_classes_folded(feat):
    """One folded curve per class, small multiples."""
    picks = _one_per_class(feat)
    fig, axes = plt.subplots(1, 5, figsize=(14, 2.9))
    for ax, cls in zip(axes, ORDER):
        sid = picks[cls]
        period = feat.loc[sid, "period"]
        t, m, _ = read_light_curve(os.path.join(DATA, sid + ".csv"))
        phase = (t / period) % 1.0
        ax.scatter(phase, m, s=6, color=COLORS[cls])
        ax.invert_yaxis()
        ax.set_title(PRETTY[cls], fontsize=11)
        ax.set_xlabel("phase")
    axes[0].set_ylabel("magnitude")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "classes_folded.png"))
    plt.close(fig)


def fig_speedup(timings):
    labels = ["serial\n1 core", "threads\n8 workers", "distributed\n8 processes"]
    secs = [timings["serial_sec"], timings["threads_sec"],
            timings["distributed_sec"]]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    bars = ax.bar(labels, secs, color=["#8a8d91", "#3b6fb6", "#c1666b"], width=0.6)
    ax.set_ylabel("wall time (s)")
    ax.set_title("feature extraction over %d light curves" % timings["n_stars"])
    for b, s in zip(bars, secs):
        ax.text(b.get_x() + b.get_width() / 2, s, "%.0fs" % s,
                ha="center", va="bottom", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "speedup.png"))
    plt.close(fig)


def fig_feature_space(feat):
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for cls in ORDER:
        g = feat[feat["label"] == cls]
        ax.scatter(g["period"], g["skew"], s=7, alpha=0.5,
                   color=COLORS[cls], label=PRETTY[cls])
    ax.set_xscale("log")
    ax.set_xlabel("recovered period (days)")
    ax.set_ylabel("skew of magnitudes")
    ax.set_title("period and skew, the two features the forest leans on")
    ax.legend(fontsize=9, markerscale=1.6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "feature_space.png"))
    plt.close(fig)


def fig_period_recovery(feat):
    """My Lomb-Scargle period against the catalogue period - a check that
    the expensive step actually works, and where it aliases."""
    cat = feat["catalog_period"].values
    rec = feat["period"].values
    within = float(np.mean(np.abs(rec - cat) / cat < 0.02))
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.scatter(cat, rec, s=6, alpha=0.3, color="#3b6fb6")
    lo, hi = 0.08, 50.0
    line = np.array([lo, hi])
    ax.plot(line, line, "-", color="0.4", lw=1.0, label="1:1")
    ax.plot(line, 2 * line, "--", color="0.6", lw=0.9, label="2x and 1/2x")
    ax.plot(line, 0.5 * line, "--", color="0.6", lw=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("catalogue period (days)")
    ax.set_ylabel("my Lomb-Scargle period (days)")
    ax.set_title("period recovery: %.0f%% within 2%% of catalogue" % (within * 100))
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "period_recovery.png"))
    plt.close(fig)


def fig_confusion(metrics):
    cm = np.array(metrics["confusion_matrix"], dtype=float)
    labels = [PRETTY[c] for c in metrics["labels"]]
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, "%d" % cm[i, j], ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=10)
    ax.set_title("test accuracy %.1f%%" % (metrics["test_accuracy"] * 100))
    ax.grid(False)
    fig.colorbar(im, fraction=0.046, pad=0.04, label="row-normalised")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "confusion_matrix.png"))
    plt.close(fig)


def fig_hyperband_tournament(history):
    """Every model Hyperband tried: validation score against epochs, with
    the culled models stopping short and the survivors running to the end."""
    import collections
    traj = collections.defaultdict(list)
    for h in history:
        traj[h["model_id"]].append((h["partial_fit_calls"], h["score"]))
    maxcalls = max(h["partial_fit_calls"] for h in history)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for pts in traj.values():
        pts = sorted(pts)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        survived = max(xs) >= maxcalls * 0.9
        ax.plot(xs, ys, "-o", ms=2.5,
                lw=1.6 if survived else 0.7,
                alpha=0.9 if survived else 0.3,
                color="#3b6fb6" if survived else "#8a8d91")
    ax.set_xlabel("epochs trained (partial_fit calls)")
    ax.set_ylabel("validation accuracy")
    ax.set_title("every model Hyperband tried, and where it stopped")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "hyperband_tournament.png"))
    plt.close(fig)


def fig_search_compute(m):
    labels = ["random search\n(train all to the end)", "Hyperband\n(stop the losers)"]
    calls = [m["brute_force"]["partial_fit_calls"], m["hyperband"]["partial_fit_calls"]]
    accs = [m["brute_force"]["test_acc"], m["hyperband"]["test_acc"]]
    fig, ax = plt.subplots(figsize=(5.8, 4.3))
    bars = ax.bar(labels, calls, color=["#8a8d91", "#3b6fb6"], width=0.6)
    ax.set_ylabel("total training passes (partial_fit calls)")
    ax.set_title("same %d configs, %.1fx less compute" %
                 (m["brute_force"]["n_configs"], m["compute_ratio"]))
    for b, c, a in zip(bars, calls, accs):
        ax.text(b.get_x() + b.get_width() / 2, c, "%d passes\n%.1f%% test" % (c, a * 100),
                ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, max(calls) * 1.22)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "search_compute.png"))
    plt.close(fig)


def fig_search_scaling(m):
    sw = m["worker_sweep_sec"]
    xs = sorted(int(k) for k in sw)
    ys = [sw[str(x)] for x in xs]
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.plot(xs, ys, "o-", color="#3b6fb6", lw=2, ms=7)
    ax.set_xlabel("workers")
    ax.set_ylabel("Hyperband wall time (s)")
    ax.set_xticks(xs)
    ax.set_title("the search scales until it runs out of models to run")
    for x, y in zip(xs, ys):
        ax.annotate("%.1fs" % y, (x, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "search_scaling.png"))
    plt.close(fig)


def fig_search_speedup(metrics):
    labels = ["serial\n1 core", "dask cluster\n8 workers"]
    secs = [metrics["serial_search_sec"], metrics["dask_search_sec"]]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    bars = ax.bar(labels, secs, color=["#8a8d91", "#3b6fb6"], width=0.55)
    ax.set_ylabel("grid-search wall time (s)")
    ax.set_title("120 fits: serial vs the Dask cluster")
    for b, s in zip(bars, secs):
        ax.text(b.get_x() + b.get_width() / 2, s, "%.0fs" % s,
                ha="center", va="bottom", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "search_speedup.png"))
    plt.close(fig)


def fig_importances(metrics):
    imp = pd.Series(metrics["feature_importances"]).sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.barh(imp.index, imp.values, color="#3b6fb6")
    ax.set_xlabel("random-forest importance")
    ax.set_title("what the forest leans on")
    ax.grid(axis="y", alpha=0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "feature_importances.png"))
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    feat = pd.read_csv("data/features.csv").set_index("star_id")
    timings = json.load(open("results/timings.json"))

    fig_lightcurve_example(feat)
    fig_classes_folded(feat)
    fig_speedup(timings)
    fig_feature_space(feat)
    fig_period_recovery(feat)

    if os.path.exists("results/rf_metrics.json"):
        metrics = json.load(open("results/rf_metrics.json"))
        fig_confusion(metrics)
        fig_importances(metrics)
        fig_search_speedup(metrics)

    if os.path.exists("results/search_metrics.json"):
        sm = json.load(open("results/search_metrics.json"))
        fig_search_compute(sm)
        fig_search_scaling(sm)
        fig_hyperband_tournament(json.load(open("results/hyperband_history.json")))
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
