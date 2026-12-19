#!/usr/bin/env python3
"""Direct transfer check: measured leak effect versus the simulated pipe signature.

For every recorded leak the measured pressure change is the mean, over the
event's full-size timestamps during which it is the only active leak, of the
sensor pressure minus the hour-of-day mean of leak-free readings within 45 days
of the event. Its cosine similarity with the simulated mean signature of the
same pipe answers the guide's question "which pipes are consistent with the
model?", and ranking the measured change against the cluster centroids shows
how far a purely physics-based lookup would get. The observed amplitude is also
compared with the diameter-squared scaling rule. Truth files are used here on
purpose: this is a diagnostic, not part of inference.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from leakml import paths  # noqa: E402
from leakml.hydraulics import REFERENCE_DIAMETER_M  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(paths.DATA), type=Path)
    parser.add_argument("--threshold", default=0.5, type=float,
                        help="cosine similarity at or above which a leak counts as consistent")
    parser.add_argument("--window-days", default=45, type=int)
    args = parser.parse_args()

    with np.load(paths.SIGNATURES, allow_pickle=False) as sig:
        pipes = sig["pipe_ids"].astype(str)
        sensors = list(sig["sensors"].astype(str))
        mean_sig = sig["pressure_mean"].astype(float)
        cluster_ids = sig["cluster_ids"].astype(int)
        reference_diameter = float(sig.get("reference_diameter_m", REFERENCE_DIAMETER_M))
    pressure = pd.read_csv(args.data / "pressures_m.csv", index_col=0, parse_dates=True)[sensors]
    labels = pd.read_csv(args.data / "labels.csv", index_col=0, parse_dates=True)
    leaks = pd.read_csv(args.data / "leaks.csv", parse_dates=["start", "peak", "end"])
    clusters = pd.read_csv(paths.CLUSTERS).set_index("pipe_id")["cluster"]
    k = int(clusters.max()) + 1
    norms = np.linalg.norm(mean_sig, axis=1, keepdims=True)
    unit = np.divide(mean_sig, norms, out=np.zeros_like(mean_sig), where=norms > 1e-12)
    centroids = np.vstack([unit[cluster_ids == c].mean(axis=0) for c in range(k)])
    centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)

    index = pressure.index
    healthy = labels["leak_active"].eq(0).to_numpy()
    single = labels["n_active"].eq(1).to_numpy()
    hours = index.hour.to_numpy()
    rows = []
    for event in leaks.itertuples(index=False):
        full_start = event.peak if event.type == "incipient" else event.start
        in_event = (index >= full_start) & (index <= event.end)
        alone = in_event & single
        used = alone if alone.sum() >= 12 else in_event
        window = (index >= event.start - pd.Timedelta(days=args.window_days)) & \
                 (index <= event.end + pd.Timedelta(days=args.window_days))
        reference = pressure.loc[healthy & window]
        hourly = reference.groupby(reference.index.hour).mean()
        if len(hourly) < 24:
            all_healthy = pressure.loc[healthy]
            hourly = all_healthy.groupby(all_healthy.index.hour).mean()
        change = (pressure.loc[used].to_numpy() - hourly.reindex(hours[used]).to_numpy()).mean(axis=0)
        i = int(np.flatnonzero(pipes == event.pipe_id)[0])
        signature = mean_sig[i]
        change_norm, sig_norm = float(np.linalg.norm(change)), float(np.linalg.norm(signature))
        cosine_pipe = float(change @ signature / max(change_norm * sig_norm, 1e-12))
        cosine_clusters = centroids @ change / max(change_norm, 1e-12)
        order = np.argsort(-cosine_clusters, kind="stable")
        true_cluster = int(clusters[event.pipe_id])
        expected_scale = (event.diameter_m / reference_diameter) ** 2
        rows.append({
            "leak_id": event.leak_id, "pipe_id": event.pipe_id, "cluster": true_cluster,
            "type": event.type, "diameter_m": event.diameter_m,
            "rows_used": int(used.sum()), "only_active_leak_rows": bool(alone.sum() >= 12),
            "measured_change_norm_m": change_norm, "simulated_signature_norm_m": sig_norm,
            "amplitude_ratio_vs_diameter_rule": change_norm / max(sig_norm * expected_scale, 1e-12),
            "cosine_pipe_signature": cosine_pipe,
            "cosine_true_cluster_centroid": float(cosine_clusters[true_cluster]),
            "best_cluster_by_cosine": int(order[0]),
            "rank_true_cluster_by_cosine": int(np.flatnonzero(order == true_cluster)[0]) + 1,
        })
    table = pd.DataFrame(rows)
    table.to_csv(paths.ASSUMPTION / "signature_consistency.csv", index=False)
    consistent = table["cosine_pipe_signature"] >= args.threshold
    summary = {
        "threshold": args.threshold, "window_days": args.window_days,
        "events": int(len(table)), "consistent_events": int(consistent.sum()),
        "inconsistent_event_ids": table.loc[~consistent, "leak_id"].tolist(),
        "median_cosine_pipe_signature": float(table["cosine_pipe_signature"].median()),
        "min_cosine_pipe_signature": float(table["cosine_pipe_signature"].min()),
        "true_cluster_ranked_first": int((table["rank_true_cluster_by_cosine"] == 1).sum()),
        "true_cluster_ranked_top3": int((table["rank_true_cluster_by_cosine"] <= 3).sum()),
        "median_amplitude_ratio_vs_diameter_rule": float(table["amplitude_ratio_vs_diameter_rule"].median()),
        "events_with_overlap_only_rows": table.loc[~table["only_active_leak_rows"], "leak_id"].tolist(),
        "method": "mean(pressure - hour-of-day healthy mean within window) over full-size, single-leak timestamps; "
                  "cosine with simulated mean signature of the recorded pipe",
    }
    (paths.ASSUMPTION / "signature_consistency.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
