#!/usr/bin/env python3
"""Audit the course data without fitting a classifier or altering source files."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leakml.data import SIGNAL_FILES, TEST_BOUNDARY, TRAIN_END, UNITS, load_data  # noqa: E402
from leakml import paths  # noqa: E402


def split_of(timestamp) -> str:
    return "train" if timestamp < TRAIN_END else "dev" if timestamp < TEST_BOUNDARY else "test"


def interval_counts(index, events, inclusive_end):
    changes = np.zeros(len(index) + 1, dtype=np.int64)
    for event in events.itertuples():
        lo = index.searchsorted(event.start, side="left")
        hi = index.searchsorted(event.end, side="right" if inclusive_end else "left")
        changes[lo] += 1
        changes[hi] -= 1
    return np.cumsum(changes[:-1])


def audit(input_dir: str | Path, output_dir: str | Path) -> dict:
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    data_dir = input_dir / "historical_2018" if (input_dir / "historical_2018").is_dir() else input_dir
    data = load_data(input_dir, training=True)
    idx, labels, events = data["pressures"].index, data["labels"], data["leaks"].copy()
    dt = float((idx[1] - idx[0]).total_seconds())
    observed_counts = labels["n_active"].to_numpy(dtype=int)
    inclusive = interval_counts(idx, events, True)
    exclusive = interval_counts(idx, events, False)
    inclusive_mismatch = int(np.sum(inclusive != observed_counts))
    exclusive_mismatch = int(np.sum(exclusive != observed_counts))
    endpoint = "inclusive" if inclusive_mismatch <= exclusive_mismatch else "exclusive"
    selected_counts = inclusive if endpoint == "inclusive" else exclusive
    summed_flows = data["leak_flows"].sum(axis=1).to_numpy()
    total_diff = np.abs(summed_flows - labels["total_leak_m3h"].to_numpy())
    # Both component and total flows are rounded to 0.01 m3/h in the source.
    rounding_tolerance = 0.005 * (data["leak_flows"].shape[1] + 1) + 1e-9
    tables = {}
    for key in list(SIGNAL_FILES) + ["labels", "leak_flows"]:
        frame = data[key]
        tables[key] = {
            "rows": int(len(frame)), "value_columns": int(frame.shape[1]),
            "column_order": list(frame.columns), "missing_values": int(frame.isna().sum().sum()),
            "non_finite_values": int((~np.isfinite(frame.to_numpy(dtype=float))).sum()),
            "duplicate_timestamps": int(frame.index.duplicated().sum()),
            "sorted": bool(frame.index.is_monotonic_increasing),
            "exactly_aligned_with_pressures": bool(frame.index.equals(idx)),
            "unit": UNITS.get(key, "mixed; see column names"),
        }
    month_rows = []
    for month, month_labels in labels.groupby(labels.index.to_period("M")):
        event_starts = events[events["start"].dt.to_period("M") == month]
        month_rows.append({
            "month": str(month), "rows": len(month_labels),
            "leak_rows": int(month_labels.leak_active.sum()),
            "leak_prevalence": float(month_labels.leak_active.mean()),
            "overlap_rows": int((month_labels.n_active > 1).sum()),
            "max_active": int(month_labels.n_active.max()),
            "event_starts": int(len(event_starts)), "starting_events": event_starts.leak_id.tolist(),
        })
    events["duration_hours"] = (events.end - events.start).dt.total_seconds() / 3600.0
    events["split"] = events.start.map(split_of)
    events["crosses_split_boundary"] = events.start.map(split_of) != events.end.map(split_of)
    events["interval_end_convention"] = endpoint
    event_sample_counts, event_overlap_counts = [], []
    for event in events.itertuples():
        lo = idx.searchsorted(event.start, side="left")
        hi = idx.searchsorted(event.end, side="right" if endpoint == "inclusive" else "left")
        event_sample_counts.append(int(hi - lo))
        event_overlap_counts.append(int((selected_counts[lo:hi] > 1).sum()))
    events["active_samples"] = event_sample_counts
    events["overlap_samples"] = event_overlap_counts
    split_rows = {}
    masks = {"train": idx < TRAIN_END, "dev": (idx >= TRAIN_END) & (idx < TEST_BOUNDARY),
             "test": idx >= TEST_BOUNDARY}
    for name, mask in masks.items():
        subset = labels.loc[mask]
        split_events = events[events["split"] == name]
        split_rows[name] = {
            "first_timestamp": subset.index[0].isoformat(), "last_timestamp": subset.index[-1].isoformat(),
            "rows": len(subset), "normal_rows": int((subset.leak_active == 0).sum()),
            "leak_rows": int(subset.leak_active.sum()), "leak_prevalence": float(subset.leak_active.mean()),
            "overlap_rows": int((subset.n_active > 1).sum()),
            "event_count": len(split_events), "event_ids": split_events.leak_id.tolist(),
            "pipe_ids": split_events.pipe_id.tolist(),
        }
    source_files = []
    source_paths = list(data_dir.glob("*.csv"))
    use_project_data = input_dir.resolve() in (paths.INPUT, paths.DATA)
    if use_project_data:
        network = paths.NETWORK_MODEL
    else:
        network = input_dir / "network" / "L-TOWN_Model.inp"
        if not network.exists():
            network = data_dir.parent / "network" / "L-TOWN_Model.inp"
    if network.exists():
        source_paths.append(network)
    for path in sorted(source_paths):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        file_name = path.relative_to(input_dir).as_posix() if path.is_relative_to(input_dir) else path.name
        if use_project_data and path == network:
            file_name = paths.relative(network)
        source_files.append({"file": file_name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "source_files": source_files,
        "time_axis": {"start": idx[0].isoformat(), "end": idx[-1].isoformat(), "rows": len(idx),
                      "cadence_seconds": dt, "timezone": str(idx.tz) if idx.tz else "unspecified/naive in source",
                      "missing_grid_timestamps": int(len(pd.date_range(idx[0], idx[-1], freq=pd.Timedelta(seconds=dt))) - len(idx))},
        "tables": tables, "units": UNITS,
        "overall": {"event_count": len(events), "event_types": {str(k): int(v) for k, v in events.type.value_counts().items()},
                    "leak_prevalence": float(labels.leak_active.mean()),
                    "active_count_distribution": {str(k): int(v) for k, v in labels.n_active.value_counts().sort_index().items()},
                    "overlap_hours": float((labels.n_active > 1).sum() * dt / 3600)},
        "consistency": {
            "inclusive_event_end_count_mismatch_rows": inclusive_mismatch,
            "exclusive_event_end_count_mismatch_rows": exclusive_mismatch,
            "best_matching_event_end_convention": endpoint,
            "event_interval_vs_leak_active_mismatch_rows": int(np.sum((selected_counts > 0) != labels.leak_active.to_numpy(bool))),
            "n_active_vs_leak_active_mismatch_rows": int(np.sum((observed_counts > 0) != labels.leak_active.to_numpy(bool))),
            "invalid_event_time_order": int((~((events.start <= events.peak) & (events.peak <= events.end))).sum()),
            "event_pipes_missing_from_leak_flow_columns": sorted(set(events.pipe_id) - set(data["leak_flows"].columns)),
            "leak_flow_columns_without_events": sorted(set(data["leak_flows"].columns) - set(events.pipe_id)),
            "total_flow_max_abs_difference_m3h": float(total_diff.max()),
            "total_flow_mean_abs_difference_m3h": float(total_diff.mean()),
            "total_flow_rounding_tolerance_m3h": rounding_tolerance,
            "total_flow_mismatch_beyond_rounding_rows": int(np.sum(total_diff > rounding_tolerance)),
            "events_crossing_split_boundaries": events.loc[events.crosses_split_boundary, "leak_id"].tolist(),
        },
        "monthly": month_rows,
        "split_rule": {
            "train": f"timestamp < {TRAIN_END.date()}",
            "dev": f"{TRAIN_END.date()} <= timestamp < {TEST_BOUNDARY.date()}",
            "test": f"timestamp >= {TEST_BOUNDARY.date()}",
        },
        "splits": split_rows,
        "decisions": [
            "Original files are read only; no missing values are imputed and no rows/columns are silently reordered.",
            "Signals are validated for equal sorted regular datetime indices and finite numeric values.",
            "The time axis is not assigned an invented timezone.",
            "Labels, event metadata and per-pipe leak flows are truth-only inputs, excluded from inference features.",
            "AMR demand is converted from L/h to m3/h where used as a model feature.",
            "Train/dev/test are chronological with no event crossing either proposed boundary.",
            "Fixed split boundaries were chosen using event timing to keep events intact; held-out signal performance was not used.",
            "This structural audit does not establish real-world provenance, physical-model accuracy or generalization.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "data_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    events.to_csv(output_dir / "events.csv", index=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=paths.INPUT, type=Path)
    parser.add_argument("--output", default=paths.PROBLEM, type=Path)
    args = parser.parse_args()
    report = audit(args.input, args.output)
    print(json.dumps({"rows": report["time_axis"]["rows"], "overall": report["overall"],
                      "consistency": report["consistency"], "splits": report["splits"]}, indent=2))


if __name__ == "__main__":
    main()
