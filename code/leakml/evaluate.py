"""Local evaluation of the DL_P1 assignment, with explicit scoring conventions.

The brief does not specify how to aggregate ranked search effort over time inside
an event.  We average over that event's alarm timestamps, then weight all events
equally.  This is our documented local interpretation, not a claim to reproduce
an unavailable instructor scoring script exactly.

Bounds are inclusive.  Row metrics use every scored timestamp.  Event metrics
include only events whose *entire* start--end interval is inside the scoring
bounds; boundary-truncated events are reported as excluded.  Overlapping events
are scored separately, as required by the brief, but are not independent.

False-alarm eligibility means no active leak and no repair in the preceding
24 hours, including both endpoints of [repair, repair + 24 hours].  A day with
at least one eligible reading enters the denominator; it enters the numerator
if at least one of those eligible readings has an alarm.  Thus partly eligible
calendar days count as one day.  This convention is also documented explicitly
because the brief does not spell out partial-day handling.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


EVENT_COLUMNS = [
    "leak_id", "pipe_id", "cluster", "type", "start", "end",
    "n_timesteps", "alarm_timesteps", "detected", "first_alarm",
    "delay_hours", "search_effort", "top1_accuracy",
]


def _time_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Copy and validate a frame without silently dropping duplicate readings."""
    out = frame.copy()
    if "Timestamp" in out.columns:
        out = out.set_index("Timestamp")
    if not isinstance(out.index, pd.DatetimeIndex):
        if isinstance(out.index, pd.RangeIndex):
            raise ValueError(f"{name} needs a DatetimeIndex or Timestamp column")
        out.index = pd.to_datetime(out.index, errors="raise")
    if out.index.hasnans or out.index.has_duplicates:
        raise ValueError(f"{name} timestamps must be nonmissing and unique")
    return out.sort_index()


def _score_frames(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    start: Any = None,
    end: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    predictions = _time_frame(predictions_df, "predictions")
    labels = _time_frame(labels_df, "labels")
    if predictions.empty:
        raise ValueError("No predictions supplied")
    lower = pd.Timestamp(start) if start is not None else predictions.index.min()
    upper = pd.Timestamp(end) if end is not None else predictions.index.max()
    if lower > upper:
        raise ValueError("Scoring start must not follow scoring end")
    predictions = predictions.loc[
        (predictions.index >= lower) & (predictions.index <= upper)
    ]
    labels = labels.loc[(labels.index >= lower) & (labels.index <= upper)]
    if predictions.empty:
        raise ValueError("No predictions inside scoring bounds")
    if not predictions.index.equals(labels.index):
        raise ValueError(
            "Predictions and labels must cover exactly the same timestamps "
            "inside the scoring interval; missing predictions are not discarded"
        )
    missing = {"p_leak", "alarm"} - set(predictions.columns)
    if missing or "leak_active" not in labels:
        raise ValueError(f"Missing required prediction/label columns: {missing}")
    scores = predictions["p_leak"].to_numpy(dtype=float)
    alarm = predictions["alarm"].to_numpy(dtype=float)
    truth = labels["leak_active"].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("p_leak must be finite and between zero and one")
    if not np.isin(alarm, [0, 1]).all():
        raise ValueError("alarm must contain only zero or one")
    if not np.isin(truth, [0, 1]).all():
        raise ValueError("leak_active must contain only zero or one")
    # Keep the validated numeric values. In Python, even the string "0" is truthy.
    predictions = predictions.assign(alarm=alarm.astype(bool))
    labels = labels.assign(leak_active=truth.astype(int))
    return predictions, labels, lower, upper


def _cluster_metadata(clusters_df: pd.DataFrame):
    clusters = clusters_df.copy()
    if "pipe_id" not in clusters and clusters.index.name == "pipe_id":
        clusters = clusters.reset_index()
    if not {"pipe_id", "cluster"}.issubset(clusters.columns):
        raise ValueError("clusters must have pipe_id and cluster columns")
    if clusters.empty or clusters["pipe_id"].isna().any():
        raise ValueError("clusters must contain nonmissing pipe IDs")
    clusters["pipe_id"] = clusters["pipe_id"].astype(str)
    if clusters["pipe_id"].duplicated().any():
        raise ValueError("Each pipe must have exactly one cluster assignment")
    values = pd.to_numeric(clusters["cluster"], errors="raise").to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Cluster IDs must be finite nonnegative integers")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError("Cluster IDs must be integers")
    clusters["cluster"] = values.astype(int)
    ids = np.sort(clusters["cluster"].unique())
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError("Cluster IDs must be contiguous from zero")
    sizes = clusters.groupby("cluster").size().reindex(ids).to_numpy(int)
    mapping = clusters.set_index("pipe_id")["cluster"].to_dict()
    return mapping, sizes


def _event_table(leaks_df: pd.DataFrame) -> pd.DataFrame:
    events = leaks_df.copy()
    required = {"pipe_id", "start", "end"}
    if not required.issubset(events):
        raise ValueError(f"Leak metadata needs columns {sorted(required)}")
    events["start"] = pd.to_datetime(events["start"], errors="raise")
    events["end"] = pd.to_datetime(events["end"], errors="raise")
    if events[["start", "end"]].isna().any().any():
        raise ValueError("Leak event boundaries cannot be missing")
    if (events["start"] > events["end"]).any():
        raise ValueError("A leak starts after it ends")
    if "leak_id" not in events:
        events["leak_id"] = events.index.astype(str)
    if events["leak_id"].duplicated().any():
        raise ValueError("Leak IDs must be unique")
    if "type" not in events:
        events["type"] = "unspecified"
    events["pipe_id"] = events["pipe_id"].astype(str)
    return events.sort_values(["start", "leak_id"])


def evaluate_predictions(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    leaks_df: pd.DataFrame,
    clusters_df: pd.DataFrame,
    start: Any = None,
    end: Any = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Return assignment metrics and one diagnostic row per complete event.

    ``predictions_df`` has timestamp index and p_leak, alarm, c0, ..., c{K-1}.
    At non-alarm rows cluster values may be NaN.  At alarm rows they must form a
    probability distribution.  ``labels_df`` needs leak_active.  ``leaks_df``
    uses the provided start/end/pipe_id metadata. ``clusters_df`` has pipe_id and
    cluster.  Equal-probability ranks are resolved by increasing cluster ID.

    The search-effort denominator is the number of pipes in clusters_df (905
    for the supplied assignment).  Single-class AUROC and zero-positive AP are
    returned as None rather than a misleading numeric score.
    """
    predictions, labels, lower, upper = _score_frames(
        predictions_df, labels_df, start, end
    )
    pipe_cluster, cluster_sizes = _cluster_metadata(clusters_df)
    events = _event_table(leaks_df)
    unknown = set(events["pipe_id"]) - set(pipe_cluster)
    if unknown:
        raise ValueError(f"Leak pipes absent from clusters: {sorted(unknown)}")
    cluster_columns = [f"c{k}" for k in range(len(cluster_sizes))]
    missing = set(cluster_columns) - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing cluster probability columns: {sorted(missing)}")

    y = labels["leak_active"].to_numpy(dtype=int)
    p = predictions["p_leak"].to_numpy(dtype=float)
    alarm = predictions["alarm"].to_numpy(dtype=bool)
    index = predictions.index

    alarm_prob = predictions.loc[alarm, cluster_columns].to_numpy(dtype=float)
    if (
        not np.isfinite(alarm_prob).all()
        or (alarm_prob < 0).any()
        or not np.allclose(alarm_prob.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6)
    ):
        raise ValueError("At alarm rows cluster probabilities must sum to one")
    ranked = np.argsort(-alarm_prob, axis=1, kind="stable")
    cumulative = np.cumsum(cluster_sizes[ranked], axis=1) / cluster_sizes.sum()
    ranked_effort = np.empty_like(alarm_prob)
    np.put_along_axis(ranked_effort, ranked, cumulative, axis=1)
    row_effort = np.full((len(predictions), len(cluster_sizes)), np.nan)
    row_effort[alarm] = ranked_effort
    first_cluster = np.full(len(predictions), -1, dtype=int)
    first_cluster[alarm] = ranked[:, 0]

    # Use all repairs, including repairs before this scoring interval.
    eligible = y == 0
    for repair in events["end"]:
        eligible &= ~(
            (index >= repair) & (index <= repair + pd.Timedelta(hours=24))
        )
    eligible_daily = pd.Series(alarm[eligible], index=index[eligible].normalize())
    daily_alarms = eligible_daily.groupby(level=0).any()
    eligible_days = int(len(daily_alarms))
    false_alarm_days = int(daily_alarms.sum())

    # Actual observed extent also matters if bounds extend beyond predictions.
    observed_lower = max(lower, index.min())
    observed_upper = min(upper, index.max())
    complete = (events["start"] >= observed_lower) & (
        events["end"] <= observed_upper
    )
    intersects = (events["end"] >= observed_lower) & (
        events["start"] <= observed_upper
    )
    boundary_excluded = events.loc[intersects & ~complete, "leak_id"].astype(str)
    rows: list[dict[str, Any]] = []
    for event in events.loc[complete].itertuples(index=False):
        active = (index >= event.start) & (index <= event.end)
        event_alarm = active & alarm
        positions = np.flatnonzero(event_alarm)
        cluster = int(pipe_cluster[event.pipe_id])
        detected = bool(len(positions))
        first = index[positions[0]] if detected else pd.NaT
        delay = (
            float((first - event.start).total_seconds() / 3600)
            if detected else float("nan")
        )
        effort = float(row_effort[event_alarm, cluster].mean()) if detected else 1.0
        top1 = float((first_cluster[event_alarm] == cluster).mean()) if detected else 0.0
        rows.append({
            "leak_id": str(event.leak_id),
            "pipe_id": event.pipe_id,
            "cluster": cluster,
            "type": event.type,
            "start": event.start,
            "end": event.end,
            "n_timesteps": int(active.sum()),
            "alarm_timesteps": int(event_alarm.sum()),
            "detected": detected,
            "first_alarm": first,
            "delay_hours": delay,
            "search_effort": effort,
            "top1_accuracy": top1,
        })
    per_event = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    total = len(per_event)
    detected = int(per_event["detected"].sum()) if total else 0
    delays = per_event["delay_hours"].dropna().to_numpy(float)
    metrics: dict[str, Any] = {
        "score_start": str(observed_lower),
        "score_end": str(observed_upper),
        "n_timesteps": int(len(predictions)),
        "positive_fraction": float(y.mean()),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "average_precision": float(average_precision_score(y, p)) if y.any() else None,
        "events_total": int(total),
        "events_detected": detected,
        "event_detection_rate": float(detected / total) if total else None,
        "median_detection_delay_hours": float(np.median(delays)) if len(delays) else None,
        "false_alarm_days": false_alarm_days,
        "eligible_days": eligible_days,
        "eligible_timesteps": int(eligible.sum()),
        "false_alarm_days_per_30": (
            float(30 * false_alarm_days / eligible_days) if eligible_days else None
        ),
        "search_effort": float(per_event["search_effort"].mean()) if total else None,
        "top1_accuracy": float(per_event["top1_accuracy"].mean()) if total else None,
        "boundary_events_excluded": boundary_excluded.tolist(),
        "protocol": {
            "event_policy": "fully_observed_start_and_end_within_inclusive_bounds",
            "search_effort": "mean_alarm_timestamps_then_equal_event_mean",
            "missed_event": "search_effort_1_top1_0",
            "rank_ties": "ascending_cluster_id",
            "false_alarm_denominator": "days_with_at_least_one_eligible_timestep",
            "repair_exclusion": "inclusive_[repair,repair+24h]",
            "row_metrics": "all_scored_timestamps_including_overlapping_leaks",
            "overlap": "events_scored_separately_not_statistically_independent",
            "grader": "documented_local_interpretation_instructor_code_unavailable",
        },
    }
    return metrics, per_event


def _percentile_interval(values: list[float], confidence: float, method: str):
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"low": None, "high": None, "valid_replicates": 0, "method": method}
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(array, [tail, 1.0 - tail])
    return {
        "low": float(low), "high": float(high),
        "valid_replicates": int(len(array)), "method": method,
    }


def bootstrap_intervals(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    per_event_df: pd.DataFrame,
    start: Any = None,
    end: Any = None,
    n_bootstrap: int = 200,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Conditional percentile intervals; these are not future-year guarantees.

    AUROC/AP resample whole calendar days, preserving within-day dependence but
    not longer event dependence. Event metrics resample whole event rows. The
    latter does not preserve correlation between overlapping events; both small
    event counts and overlap can make the intervals optimistic. These estimates
    condition on the already fitted model and do not include selection or model
    retraining uncertainty. Invalid single-class AUROC replicates are omitted
    and their valid count is reported.
    """
    if n_bootstrap < 1 or not 0 < confidence < 1:
        raise ValueError("Need n_bootstrap >= 1 and confidence strictly in (0,1)")
    predictions, labels, _, _ = _score_frames(
        predictions_df, labels_df, start, end
    )
    y = labels["leak_active"].to_numpy(dtype=int)
    p = predictions["p_leak"].to_numpy(dtype=float)
    day_codes, dates = pd.factorize(predictions.index.normalize(), sort=True)
    blocks = [np.flatnonzero(day_codes == i) for i in range(len(dates))]
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {
        key: [] for key in [
            "auroc", "average_precision", "search_effort", "top1_accuracy",
            "event_detection_rate", "median_detection_delay_hours",
        ]
    }
    event_count = len(per_event_df)
    for _ in range(n_bootstrap):
        sampled_days = rng.integers(0, len(blocks), size=len(blocks))
        positions = np.concatenate([blocks[i] for i in sampled_days])
        boot_y, boot_p = y[positions], p[positions]
        if len(np.unique(boot_y)) == 2:
            values["auroc"].append(float(roc_auc_score(boot_y, boot_p)))
        if boot_y.any():
            values["average_precision"].append(
                float(average_precision_score(boot_y, boot_p))
            )
        if event_count:
            sample = per_event_df.iloc[rng.integers(0, event_count, size=event_count)]
            values["search_effort"].append(float(sample["search_effort"].mean()))
            values["top1_accuracy"].append(float(sample["top1_accuracy"].mean()))
            values["event_detection_rate"].append(float(sample["detected"].mean()))
            delay = sample["delay_hours"].dropna()
            if len(delay):
                values["median_detection_delay_hours"].append(float(delay.median()))
    result: dict[str, Any] = {
        "confidence_level": float(confidence),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "n_calendar_days": int(len(blocks)),
        "n_events": int(event_count),
        "notes": [
            "Conditional on fixed predictions; no model-retraining/selection uncertainty.",
            "Day blocks preserve within-day dependence, not dependence across leak days.",
            "Event resampling does not preserve correlation between overlapping events.",
            "Few events and connected overlapping episodes can make intervals optimistic.",
            "These intervals describe resampling variability on the local test split.",
        ],
    }
    for key, samples in values.items():
        method = "calendar_day_block_percentile" if key in {
            "auroc", "average_precision"
        } else "event_row_percentile_overlap_dependence_not_preserved"
        result[key] = _percentile_interval(samples, confidence, method)
    return result


def detection_count_forecast(detected: int, total: int, future_events: int = 20,
                             confidence: float = 0.95) -> dict[str, Any]:
    """Exact binomial (Clopper-Pearson) bounds on the per-event detection rate.

    Scaling the rate bounds by the number of comparable events gives a
    confidence interval for the expected count, E[X] = n p. A realized count
    also varies from trial to trial. Overlapping events can share alarms,
    which weakens the independent-trials assumption.
    With every event detected the lower bound equals ``(alpha/2)**(1/total)``.
    """
    from scipy.stats import beta

    if total < 1 or not 0 <= detected <= total:
        raise ValueError("Need 0 <= detected <= total and total >= 1")
    if not 0 < confidence < 1 or future_events < 1:
        raise ValueError("Need confidence in (0,1) and future_events >= 1")
    alpha = 1.0 - confidence
    low = float(beta.ppf(alpha / 2, detected, total - detected + 1)) if detected > 0 else 0.0
    high = float(beta.ppf(1 - alpha / 2, detected + 1, total - detected)) if detected < total else 1.0
    return {
        "detected": int(detected), "total": int(total),
        "point_rate": detected / total,
        "rate_interval": [low, high],
        "confidence_level": float(confidence),
        "method": "Clopper-Pearson exact binomial, two-sided",
        "rule_of_three_lower_rate": max(0.0, 1.0 - 3.0 / total) if detected == total else None,
        "future_events": int(future_events),
        "expected_detected": future_events * detected / total,
        "detected_interval": [future_events * low, future_events * high],
        "interval_target": "Expected detections across the specified number of comparable events",
        "caveat": "The binomial model assumes independent events with a common detection probability. "
                  "Overlapping events can share alarms, so nominal confidence coverage may fail.",
    }
