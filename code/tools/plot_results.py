"""Create publication-style figures from the saved, completed experiment.

Run with --stable-only while models are still training.  This mode reads only
the hydraulic/network artifacts and historical class coverage, never model
selection, predictions, or provisional validation/test metrics.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "dl_p1_mpl"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leakml import paths  # noqa: E402
rel = paths.relative
NAVY = "#193248"
TEAL = "#07888B"
ORANGE = "#D89232"
MUTED = "#6E7F8E"
GRID = "#E4EAF0"
GRAY = "#AAB3BC"
CLUSTER_COLORS = [
    "#91999F", "#2878A6", "#C58B2D", "#008B84", "#B45E82",
    "#69843D", "#7756A3", "#B75B39", "#4A9AAE", "#6F748C",
]
MODEL_LABELS = {
    "raw_1h": "Raw pressure, 1 h",
    "residual_1h": "Residual pressure, 1 h",
    "residual_6h": "Residual pressure, 6 h",
    "residual_24h": "Residual pressure, 24 h",
    "residual_6h_aux": "Residual 6 h + auxiliary signals",
    "residual_6h_aux_15m": "Auxiliary + weighted 15 min",
    "residual_6h_augmented": "Residual 6 h + synthetic training",
    "logistic_and_cosine_baseline": "Logistic + cosine baseline",
}


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.labelsize": 10, "axes.labelcolor": NAVY,
        "axes.edgecolor": GRID, "axes.titlecolor": NAVY,
        "xtick.color": MUTED, "ytick.color": NAVY,
        "text.color": NAVY, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "svg.fonttype": "none",
    })


def _save(fig, out: Path, name: str, dpi: int, formats):
    out.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        fig.savefig(out / f"{name}.{extension}", dpi=dpi, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Created {name}", flush=True)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def plot_network(out, dpi, formats):
    nodes = pd.read_csv(paths.PROBLEM / "network_nodes.csv").set_index("node_id")
    pipes = pd.read_csv(paths.PROBLEM / "network_pipes.csv")
    with np.load(paths.SIGNATURES, allow_pickle=False) as z:
        sensor_names = z["sensors"].astype(str)
    points = nodes[["x", "y"]]
    segments = np.asarray([
        [points.loc[row.start_node].to_numpy(), points.loc[row.end_node].to_numpy()]
        for row in pipes.itertuples(index=False)
    ])
    k = int(pipes.cluster.max()) + 1
    colors = [CLUSTER_COLORS[int(c) % len(CLUSTER_COLORS)] for c in pipes.cluster]
    fig, ax = plt.subplots(figsize=(11.3, 8.0))
    ax.add_collection(LineCollection(segments, colors=colors, linewidths=1.15, alpha=0.92))
    xy = points.loc[sensor_names]
    ax.scatter(xy.x, xy.y, s=28, marker="o", facecolors="white", edgecolors=NAVY,
               linewidths=1.1, zorder=4)
    ax.autoscale()
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.045)
    ax.set_xlabel("Model x coordinate (m)")
    ax.set_ylabel("Model y coordinate (m)")
    ax.set_title("L-Town hydraulic response clusters", loc="left", pad=15)
    sizes = pipes.cluster.value_counts()
    handles = [Line2D([0], [0], color=CLUSTER_COLORS[c], linewidth=3,
                      label=f"C{c}: {sizes.get(c, 0)} pipes") for c in range(k)]
    handles.append(Line2D([0], [0], linestyle="none", marker="o", markerfacecolor="white",
                          markeredgecolor=NAVY, label=f"Pressure sensors ({len(sensor_names)})"))
    ax.legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              borderaxespad=0, labelspacing=0.9, title="Fixed class mapping")
    fig.text(0.10, 0.025,
             "905 pipes. Colors group similar sensor responses, so a class can span separate areas.\n"
             "C0 contains p227 and p235, whose pressure signatures are numerically null.",
             fontsize=9, color=MUTED)
    fig.subplots_adjust(left=0.10, right=0.75, bottom=0.15, top=0.92)
    _save(fig, out, "network_clusters", dpi, formats)


def plot_cluster_coverage(out, dpi, formats):
    frame = pd.read_csv(paths.PROBLEM / "cluster_summary.csv").sort_values("cluster")
    k = len(frame)
    y = np.arange(k)
    event_columns = ["train_event_count", "development_event_count", "test_event_count"]
    counts = frame[event_columns].to_numpy(dtype=int)
    labels = [f"C{c}" + ("  (no observed event)" if counts[i].sum() == 0 else "")
              for i, c in enumerate(frame.cluster)]
    fig, (ax, heat) = plt.subplots(1, 2, figsize=(11.4, 6.2), gridspec_kw={"width_ratios": [1.35, 1]})
    ax.barh(y, frame.n_pipes, color=[CLUSTER_COLORS[c] for c in frame.cluster], height=0.68)
    for row, n in enumerate(frame.n_pipes):
        ax.text(n + 4, row, f"{n}", va="center", fontsize=10)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(frame.n_pipes) * 1.16)
    ax.set_xlabel("Number of pipes")
    ax.set_title("Physical search-space size", loc="left")
    ax.grid(axis="x")
    cmap = LinearSegmentedColormap.from_list("coverage", ["#F2F5F8", "#8FC9CA", TEAL])
    heat.imshow(counts, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0,
                vmax=max(int(counts.max()), 1))
    heat.set_xticks(range(3), ["Train", "Development", "Holdout"])
    heat.set_yticks(y, [f"C{c}" for c in frame.cluster])
    heat.tick_params(axis="both", length=0)
    for i in range(k):
        for j in range(3):
            heat.text(j, i, str(counts[i, j]), ha="center", va="center", fontsize=12,
                      color="white" if counts[i, j] >= counts.max() * .65 and counts[i, j] else NAVY)
    heat.set_title("Historical leak events", loc="left")
    fig.suptitle("Cluster sizes and historical class coverage", x=0.04, y=0.98,
                 ha="left", fontsize=15, fontweight="bold", color=NAVY)
    fig.text(0.04, 0.035,
             "Event counts are descriptive. Clusters were chosen from simulation signatures before this coverage analysis.\n"
             "C6 has no training event. C0 has no observed event in the supplied year.", fontsize=9, color=MUTED)
    fig.subplots_adjust(left=0.20, right=0.97, bottom=0.16, top=0.86, wspace=0.38)
    _save(fig, out, "cluster_coverage", dpi, formats)


def plot_comparison(out, dpi, formats):
    frame = pd.read_csv(paths.METHODS / "comparison.csv")
    final = _read_json(paths.HOLDOUT / "final_summary.json")
    detector_dev = final["development_metrics"]
    holdout = final["holdout_metrics"]
    protocol = _read_json(paths.METHODS / "protocol.json")
    expected = {config["name"] for config in protocol["configs"]}
    expected.add("logistic_and_cosine_baseline")
    if set(frame.name) != expected or frame.name.duplicated().any():
        raise ValueError("Expected one completed row per protocol design and baseline")
    # Only the detector was retrained for the 15-minute challenger.
    challenger = protocol["detector_challenger"]["name"]
    frame.loc[len(frame), ["name", "auroc"]] = [
        challenger, final["alarm_policy"]["challenger_development_auroc"]
    ]
    labels = [MODEL_LABELS.get(n, n) for n in frame.name]
    y = np.arange(len(frame))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.0), sharey=True)
    for ax, key, title, choice in zip(
        axes, ["auroc", "oracle_search_effort"],
        ["Detection AUROC", "Oracle-alarm search effort"],
        [final["selected_detector"], final["selected_localizer"]],
    ):
        scored = frame if key == "auroc" else frame[frame.name != challenger]
        colors = [TEAL if name == choice else (GRAY if name == "logistic_and_cosine_baseline" else "#A2C7CF")
                  for name in scored.name]
        bars = ax.barh(scored.index, scored[key], color=colors, height=0.65)
        if key == "oracle_search_effort":
            ax.text(0.02, y[-1], "Detector only", color=MUTED, va="center", fontsize=9)
        for bar, name, value in zip(bars, scored.name, scored[key]):
            if name == choice:
                bar.set_edgecolor(NAVY)
                bar.set_linewidth(1.6)
            if not np.isfinite(value):
                raise ValueError(f"Non-finite completed model metric: {name}/{key}")
            ax.text(value + 0.012, bar.get_y() + bar.get_height()/2,
                    f"{value:.3f}", ha="left", va="center", fontsize=9)
        ax.set_xlim(0, 1.1)
        ax.set_xticks(np.arange(0, 1.01, .2))
        ax.grid(axis="x")
        ax.set_title(title, loc="left", pad=12)
        ax.set_xlabel("Higher is better" if key == "auroc" else "Fraction of 905 pipes; lower is better")
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    fig.suptitle("Model comparison on the development period", x=0.04, y=0.98,
                 ha="left", fontsize=15, fontweight="bold")
    fig.text(0.04, 0.025,
             "16 Jun–09 Sep 2018. Outlined bars identify the selected detector and localizer.\n"
             "Oracle alarms bypass detection. Localization scores average the three development leak events equally.\n"
             f"Selected detector false-alarm days: development {detector_dev['false_alarm_days']}/{detector_dev['eligible_days']}, "
             f"holdout {holdout['false_alarm_days']}/{holdout['eligible_days']} eligible days. The 24-hour post-repair exclusion applies.",
             fontsize=9, color=MUTED)
    fig.subplots_adjust(left=0.28, right=0.97, bottom=0.22, top=0.85, wspace=0.22)
    _save(fig, out, "model_comparison", dpi, formats)


def plot_learning_curves(out, dpi, formats):
    selection = _read_json(paths.SELECTION)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9))
    for ax, component in zip(axes, ["detector", "localizer"]):
        name = selection[component]
        payload = _read_json(paths.candidate_dir(name) / "development.json")
        info = payload[component]
        trace = pd.DataFrame(info["trace"])
        ax.plot(trace.epoch, trace.training_loss, color=TEAL, linewidth=1.9,
                label="Training objective")
        ax.plot(trace.epoch, trace.validation_log_loss, color=ORANGE, linewidth=1.8,
                label="Development log loss")
        ax.axvline(info["selected_epoch"], color=NAVY, linestyle=":", linewidth=1.3,
                   label=f"Selected epoch {info['selected_epoch']}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"{component.capitalize()}: {MODEL_LABELS.get(name, name)}", loc="left", fontsize=10.5)
        ax.grid(axis="y")
        ax.set_xlim(0.5, max(int(trace.epoch.max()), 2) + 0.5)
        ax.legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Learning curves of the selected MLPs", x=0.045, y=0.98,
                 ha="left", fontsize=15, fontweight="bold")
    fig.text(0.045, 0.035,
             "Training objectives include class weighting and regularization; development losses can use different weights.\n"
             "The detector epoch follows development AUROC. The localizer epoch follows development log loss.",
             fontsize=9, color=MUTED)
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.20, top=0.83, wspace=0.27)
    _save(fig, out, "learning_curves", dpi, formats)


def plot_holdout_timeline(out, dpi, formats):
    protocol = _read_json(paths.METHODS / "protocol.json")
    start, end = pd.Timestamp(protocol["holdout_score_start"]), pd.Timestamp(protocol["holdout_end"])
    pred = pd.read_csv(paths.HOLDOUT / "predictions_2018.csv", index_col=0, parse_dates=True).loc[start:end]
    truth = pd.read_csv(paths.DATA / "labels.csv", index_col=0, parse_dates=True).loc[start:end]
    if not pred.index.equals(truth.index):
        raise ValueError("Timeline predictions and labels do not align")
    p_mean = pred.p_leak.resample("1D").mean()
    p_max = pred.p_leak.resample("1D").max()
    active_fraction = truth.leak_active.resample("1D").mean()
    alarm_fraction = pred.alarm.resample("1D").mean()
    fig, axes = plt.subplots(3, 1, figsize=(12.3, 7.0), sharex=True,
                             gridspec_kw={"height_ratios": [1.5, 1, 1]})
    day_centers = p_mean.index + pd.Timedelta(hours=12)
    axes[0].plot(day_centers, p_mean, color=TEAL, linewidth=1.6, label="Daily mean probability")
    axes[0].plot(day_centers, p_max, color=TEAL, alpha=.55, linestyle="--", linewidth=.9,
                 label="Daily maximum probability")
    axes[0].set_ylabel("Leak probability")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    day_edges = active_fraction.index.append(pd.DatetimeIndex([active_fraction.index[-1] + pd.Timedelta(days=1)]))
    axes[1].fill_between(day_edges, 0, np.r_[active_fraction, active_fraction.iloc[-1]],
                         step="post", color=NAVY, alpha=.82)
    axes[1].set_ylabel("True leak\nfraction of day")
    axes[2].fill_between(day_edges, 0, np.r_[alarm_fraction, alarm_fraction.iloc[-1]],
                         step="post", color=ORANGE, alpha=.82)
    axes[2].set_ylabel("Alarm\nfraction of day")
    for ax in axes:
        ax.set_ylim(-0.03, 1.07)
        ax.set_yticks([0, .5, 1])
        ax.grid(axis="y")
    axes[2].xaxis.set_major_locator(mdates.MonthLocator())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[2].xaxis.set_minor_locator(mdates.WeekdayLocator(interval=2))
    axes[2].set_xlim(start, end)
    fig.suptitle("Frozen-model behavior during the chronological holdout", x=0.045, y=0.98,
                 ha="left", fontsize=15, fontweight="bold")
    fig.text(0.045, 0.025,
             "11 Sep–31 Dec 2018. Display uses daily aggregation of the original five-minute series.\n"
             "True leak = official leak_active label. Alarm = frozen threshold, smoothing, and persistence rule. Aggregation is for display only.",
             fontsize=9, color=MUTED)
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.16, top=0.91, hspace=0.15)
    _save(fig, out, "holdout_timeline", dpi, formats)


def plot_event_search_effort(out, dpi, formats):
    events = pd.read_csv(paths.HOLDOUT / "test_events.csv", parse_dates=["start", "end"]).sort_values("start")
    sizes = pd.read_csv(paths.CLUSTERS).cluster.value_counts()
    n_pipes = int(sizes.sum())
    lower_bound = events.cluster.map(sizes) / n_pipes
    if events.empty or not np.isfinite(events.search_effort).all():
        raise ValueError("Complete per-event test metrics are required")
    y = np.arange(len(events))
    labels = [f"{row.leak_id}   {row.pipe_id}   C{row.cluster}" for row in events.itertuples(index=False)]
    fig, ax = plt.subplots(figsize=(12.0, 6.0))
    detected = events.detected.astype(str).str.lower().isin(["true", "1"])
    ax.barh(y, events.search_effort, color=np.where(detected, TEAL, GRAY), height=.65,
            label="Estimated search effort")
    ax.scatter(lower_bound, y, s=48, marker="D", facecolors="white", edgecolors=NAVY,
               linewidths=1.4, zorder=4, label="Perfect-ranking lower bound")
    for i, row in enumerate(events.itertuples(index=False)):
        value = float(row.search_effort)
        # Labels sit beyond short bars so the lower-bound marker cannot cover them.
        label_x = value - .015 if value >= .90 else value + .014
        ax.text(label_x, i, f"{value:.1%}",
                va="center", ha="right" if value >= .90 else "left",
                color="white" if value >= .90 else NAVY, fontsize=9, fontweight="bold")
        ax.text(1.02, i, f"{float(row.top1_accuracy):.1%}", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=10)
    ax.text(1.02, 1.035, "Top-1", transform=ax.transAxes, ha="left", fontsize=10, fontweight="bold")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xticks(np.arange(0, 1.01, .2))
    ax.set_xlabel(f"Fraction of {n_pipes} pipes through the true cluster (lower is better)")
    ax.grid(axis="x")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2)
    fig.suptitle("Estimated search effort for the recorded holdout leak intervals", x=0.045, y=0.98,
                 ha="left", fontsize=15, fontweight="bold")
    fig.text(0.045, 0.025,
             "Diamond = true-cluster size / 905. Eventwise lower bounds may not be jointly attainable when leaks overlap.\n"
             "Scores average alarm timestamps within each event. A missed event receives search effort 1 and Top-1 0.",
             fontsize=9, color=MUTED)
    fig.subplots_adjust(left=.19, right=.87, bottom=.24, top=.86)
    _save(fig, out, "event_search_effort", dpi, formats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--stable-only", action="store_true",
                        help="render the network and cluster coverage figures after simulation")
    subset.add_argument("--event-only", action="store_true",
                        help="render the holdout event figure from the published tables")
    subset.add_argument("--published-only", action="store_true",
                        help="render both study figures using only the published tables")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--formats", nargs="+", default=["png", "svg"], choices=["png", "svg", "pdf"])
    args = parser.parse_args()
    out = args.output or paths.FIGURES
    setup_style()
    if args.published_only:
        plot_comparison(out, args.dpi, args.formats)
    if args.event_only or args.published_only:
        plot_event_search_effort(out, args.dpi, args.formats)
        return
    plot_network(out, args.dpi, args.formats)
    plot_cluster_coverage(out, args.dpi, args.formats)
    if not args.stable_only:
        plot_comparison(out, args.dpi, args.formats)
        plot_learning_curves(out, args.dpi, args.formats)
        plot_holdout_timeline(out, args.dpi, args.formats)
        plot_event_search_effort(out, args.dpi, args.formats)
    source_manifest = {
        "network_clusters": [rel(paths.PROBLEM / "network_nodes.csv"), rel(paths.PROBLEM / "network_pipes.csv"), rel(paths.SIGNATURES)],
        "cluster_coverage": [rel(paths.PROBLEM / "cluster_summary.csv")],
    }
    if not args.stable_only:
        selection = _read_json(paths.SELECTION)
        source_manifest.update({
            "model_comparison": [rel(paths.METHODS / "comparison.csv"),
                                 rel(paths.METHODS / "protocol.json"), rel(paths.HOLDOUT / "final_summary.json")],
            "learning_curves": [rel(paths.SELECTION)] + sorted({
                rel(paths.candidate_dir(selection[component]) / "development.json") for component in ["detector", "localizer"]
            }),
            "holdout_timeline": [rel(paths.METHODS / "protocol.json"), rel(paths.HOLDOUT / "predictions_2018.csv"), rel(paths.DATA / "labels.csv")],
            "event_search_effort": [rel(paths.HOLDOUT / "test_events.csv"), rel(paths.CLUSTERS)],
        })
    out.mkdir(parents=True, exist_ok=True)
    (out / "figure_sources.json").write_text(json.dumps(source_manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
