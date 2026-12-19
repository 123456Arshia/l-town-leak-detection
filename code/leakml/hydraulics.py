"""Hydraulic leak signatures and simulation-only clustering for L-Town.

The supplied EPANET model is used for pressure *differences*, not as a
calibrated prediction of the absolute measured pressure.  Every simulation
starts from a fresh network object.  EPANET files are isolated per job.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .data import TEST_BOUNDARY, TRAIN_END


INFLOWS = ("PUMP_1", "p227", "p235")
REFERENCE_DIAMETER_M = 0.015


def _atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        temporary = Path(f.name)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def simulate_hourly(model_path, sensors, leak_node=None,
                    diameter_m=REFERENCE_DIAMETER_M, midpoint_pipe=None):
    """Return second-day hourly pressure (m), inflows (m3/hour), and tank level (m).

    48 h at 15-minute reporting resolution includes a final endpoint.  The
    selected half-open interval is [24 h, 48 h), exactly 96 observations.
    """
    import wntr

    wn = wntr.network.WaterNetworkModel(str(model_path))
    wn.options.time.duration = 48 * 3600
    wn.options.time.hydraulic_timestep = 900
    wn.options.time.report_timestep = 900
    if midpoint_pipe is not None:
        leak_node = "DL_P1_midpoint"
        wn = wntr.morph.split_pipe(
            wn, midpoint_pipe, "DL_P1_split_segment", leak_node,
            split_at_point=0.5, return_copy=True,
        )
    if leak_node is not None:
        area = np.pi * (float(diameter_m) / 2.0) ** 2
        wn.get_node(leak_node).emitter_coefficient = 0.75 * area * np.sqrt(2 * 9.81)
    with tempfile.TemporaryDirectory(prefix="dl_p1_epanet_") as work:
        # Native EPANET can create extra scratch files in the process cwd,
        # independently of file_prefix. Jobs run in separate processes, so
        # isolate their cwd as well and restore it even if simulation fails.
        previous_directory = Path.cwd()
        try:
            os.chdir(work)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = wntr.sim.EpanetSimulator(wn).run_sim(
                    file_prefix=str(Path(work) / "simulation"),
                    version=2.2, convergence_error=True,
                )
        finally:
            os.chdir(previous_directory)
        warning_text = [str(w.message) for w in caught]
    pressure = result.node["pressure"].loc[:, list(sensors)]
    flow = result.link["flowrate"].loc[:, list(INFLOWS)] * 3600.0
    level = result.node["pressure"].loc[:, ["T1"]]
    expected = np.arange(24 * 3600, 48 * 3600, 900)
    if not set(expected).issubset(set(pressure.index)):
        raise RuntimeError("Hydraulic simulation did not return the complete second day")
    p = pressure.loc[expected].to_numpy(dtype=float).reshape(24, 4, len(sensors)).mean(axis=1)
    q = flow.loc[expected].to_numpy(dtype=float).reshape(24, 4, len(INFLOWS)).mean(axis=1)
    level = level.loc[expected].to_numpy(dtype=float).reshape(24, 4, 1).mean(axis=1)
    if p.shape != (24, len(sensors)) or q.shape != (24, 3):
        raise RuntimeError("Unexpected hydraulic output dimensions")
    if not np.isfinite(p).all() or not np.isfinite(q).all() or not np.isfinite(level).all():
        raise RuntimeError("Non-finite hydraulic result")
    return p, q, level, warning_text


def _node_job(job):
    model_path, sensors, node = job
    p, q, level, warning_text = simulate_hourly(model_path, sensors, leak_node=node)
    return node, p, q, level, warning_text


def _load_simulation_inputs(input_root):
    import wntr
    from . import paths

    if input_root is None:
        model_path, data_dir = paths.NETWORK_MODEL, paths.DATA
    else:
        input_root = Path(input_root).resolve()
        model_path = input_root / "network" / "L-TOWN_Model.inp"
        data_dir = input_root / "historical_2018"
    sensors = tuple(pd.read_csv(data_dir / "pressures_m.csv", nrows=0).columns[1:])
    if len(sensors) != 33:
        raise ValueError(f"Expected 33 pressure sensors, found {len(sensors)}")
    wn = wntr.network.WaterNetworkModel(str(model_path))
    if len(wn.junction_name_list) != 782 or len(wn.pipe_name_list) != 905:
        raise ValueError("Unexpected network size")
    fingerprint = hashlib.sha256(model_path.read_bytes() + json.dumps({
        "sensors": sensors, "diameter": REFERENCE_DIAMETER_M,
        "duration": 172800, "step": 900, "wntr": wntr.__version__,
        "second_day_interval": "[86400,172800)", "cache_schema": 2,
    }, sort_keys=True).encode()).hexdigest()
    return model_path, data_dir, sensors, wn, fingerprint


def _read_simulation_cache(cache_path, fingerprint):
    if not cache_path.exists():
        return None, {}, {}
    with np.load(cache_path, allow_pickle=False) as cache:
        if str(cache["fingerprint"].item()) != fingerprint:
            return None, {}, {}
        baseline = (cache["baseline_pressure"], cache["baseline_flow"], cache["baseline_level"])
        pressure, flow, level = cache["node_pressure"], cache["node_flow"], cache["node_level"]
        completed = dict(zip(cache["node_ids"].tolist(), zip(pressure, flow, level)))
        # Existing caches have the simulation arrays but may predate run metadata.
        metadata = json.loads(str(cache["run_metadata"].item())) if "run_metadata" in cache.files else {}
    return baseline, completed, metadata


def run_junction_simulations(input_root=None, workers=2):
    """Validate the hydraulic inputs and cache the baseline and junction runs."""
    from . import paths

    started = time.perf_counter()
    model_path, _, sensors, network, fingerprint = _load_simulation_inputs(input_root)
    nodes = list(network.junction_name_list)
    cache_path = paths.NODE_CACHE
    baseline, completed, previous_run = _read_simulation_cache(cache_path, fingerprint)
    print(f"Loaded {len(completed)} cached junction simulations", flush=True)
    warnings_by_node = previous_run.get("warnings_by_simulation", {})
    if baseline is None:
        p0, q0, level0, notes = simulate_hourly(model_path, sensors)
        baseline = (p0, q0, level0)
        if notes:
            warnings_by_node["baseline"] = notes
    pending = [node for node in nodes if node not in completed]

    def checkpoint():
        done = [n for n in nodes if n in completed]
        metadata = {
            "junctions_computed_this_run": len(done) - (len(nodes) - len(pending)),
            "warnings_by_simulation": warnings_by_node,
            "wall_time_seconds": time.perf_counter() - started,
        }
        _atomic_npz(
            cache_path, fingerprint=np.array(fingerprint), node_ids=np.array(done),
            baseline_pressure=baseline[0], baseline_flow=baseline[1], baseline_level=baseline[2],
            node_pressure=np.stack([completed[n][0] for n in done]) if done else np.empty((0, 24, len(sensors))),
            node_flow=np.stack([completed[n][1] for n in done]) if done else np.empty((0, 24, len(INFLOWS))),
            node_level=np.stack([completed[n][2] for n in done]) if done else np.empty((0, 24, 1)),
            run_metadata=np.array(json.dumps(metadata)),
        )

    if pending:
        checkpoint()
        with ProcessPoolExecutor(max_workers=max(1, int(workers))) as pool:
            jobs = [pool.submit(_node_job, (str(model_path), sensors, node)) for node in pending]
            try:
                for future in as_completed(jobs):
                    node, p, q, level, notes = future.result()
                    completed[node] = (p, q, level)
                    if notes:
                        warnings_by_node[node] = notes
                    if len(completed) % 50 == 0:
                        checkpoint()
                        print(f"Simulated {len(completed)}/{len(nodes)} junctions "
                              f"({time.perf_counter()-started:.1f}s)", flush=True)
            finally:
                checkpoint()
    missing = sorted(set(nodes) - set(completed))
    if missing:
        raise RuntimeError(f"No results for {len(missing)} junctions: {missing[:5]}")
    print(f"Simulation cache ready: {len(completed)} junctions ({len(pending)} simulated this run).", flush=True)


def _noise_from_training(data_dir, sensors):
    """Estimate local sensor fluctuation from adjacent leak-free training rows.

    MAD(first differences)/0.67449/sqrt(2) estimates a per-reading noise
    scale under independent local fluctuations.
    """
    pressure = pd.read_csv(Path(data_dir) / "pressures_m.csv", index_col=0, parse_dates=True)
    labels = pd.read_csv(Path(data_dir) / "labels.csv", index_col=0, parse_dates=True)
    normal = (labels.leak_active.eq(0) & (labels.index < TRAIN_END))
    contiguous = pressure.index.to_series().diff().eq(pd.Timedelta(minutes=5))
    valid = normal & normal.shift(1, fill_value=False) & contiguous
    differences = pressure.loc[:, list(sensors)].diff().loc[valid].to_numpy()
    if len(differences) < 100:
        raise ValueError("Insufficient leak-free training pairs for the noise estimate")
    med = np.median(differences, axis=0)
    mad = np.median(np.abs(differences - med), axis=0)
    raw_sigma = mad / (0.6744897501960817 * np.sqrt(2.0))
    sigma = np.maximum(raw_sigma, 0.001)
    return sigma, int(valid.sum()), raw_sigma


def _pipe_signatures(network, pipes, completed, baseline):
    """Approximate each pipe's hourly leak effect from its junction endpoints."""
    p0, q0, level0 = baseline
    pressure_hourly, flow_hourly, level_hourly, one_endpoint = [], [], [], []
    for pipe_id in pipes:
        pipe = network.get_link(pipe_id)
        endpoints = [n for n in [pipe.start_node_name, pipe.end_node_name] if n in completed]
        if not endpoints:
            raise RuntimeError(f"Pipe {pipe_id} has no junction endpoint; direct midpoint simulation is required")
        if len(endpoints) == 1:
            one_endpoint.append(pipe_id)
        pressure_hourly.append(np.mean([completed[n][0] - p0 for n in endpoints], axis=0))
        flow_hourly.append(np.mean([completed[n][1] - q0 for n in endpoints], axis=0))
        level_hourly.append(np.mean([completed[n][2] - level0 for n in endpoints], axis=0))
    pressure_hourly = np.asarray(pressure_hourly, dtype=np.float32)
    flow_hourly = np.asarray(flow_hourly, dtype=np.float32)
    level_hourly = np.asarray(level_hourly, dtype=np.float32)
    return pressure_hourly, flow_hourly, level_hourly, one_endpoint


def _select_clusters(pressure_mean):
    """Choose a partition using only simulated pressure signatures."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    norms = np.linalg.norm(pressure_mean, axis=1)
    numerical_null = norms <= 1e-5
    informative = ~numerical_null
    directions = pressure_mean[informative] / norms[informative, None]
    k_rows, clusterings = [], {}
    reserve = int(numerical_null.any())
    for k in [10, 15, 20]:
        km = KMeans(n_clusters=k-reserve, random_state=42, n_init=10).fit(directions)
        labels = np.zeros(len(pressure_mean), dtype=int)
        labels[informative] = km.labels_ + reserve
        silhouette = float(silhouette_score(directions, km.labels_, metric="euclidean"))
        centers = km.cluster_centers_
        center_norms = np.linalg.norm(centers, axis=1)
        normalized_centers = centers / np.maximum(center_norms[:, None], 1e-12)
        similarities = normalized_centers @ normalized_centers.T
        np.fill_diagonal(similarities, -np.inf)
        sizes = np.bincount(labels, minlength=k)
        k_rows.append({"K": k, "silhouette_nonnull": silhouette,
                       "smallest_cluster": int(sizes.min()), "largest_cluster": int(sizes.max()),
                       "max_between_centroid_cosine": float(np.max(similarities)),
                       "reserved_null_cluster": reserve})
        clusterings[k] = labels
    # No historic event labels, held-out pressures, or task scores enter this choice.
    best = max(k_rows, key=lambda row: (row["silhouette_nonnull"], -row["K"]))
    k = int(best["K"])
    return k, clusterings[k], k_rows, norms, numerical_null


def cluster_pipes(input_root=None, diagnostic_simulations=True):
    """Read completed junction runs, derive pipe signatures, and select clusters."""
    import wntr
    from . import paths

    started = time.perf_counter()
    model_path, data_dir, sensors, wn, fingerprint = _load_simulation_inputs(input_root)
    nodes, pipes = list(wn.junction_name_list), list(wn.pipe_name_list)
    baseline, completed, run = _read_simulation_cache(paths.NODE_CACHE, fingerprint)
    if baseline is None or not set(nodes).issubset(completed):
        raise ValueError(
            "No complete matching hydraulic simulation cache. "
            "Run 02_simulate_hydraulic_network.py with the same inputs first."
        )
    p0, q0, level0 = baseline
    results_dir = paths.PROBLEM
    results_dir.mkdir(parents=True, exist_ok=True)

    pressure_hourly, flow_hourly, level_hourly, one_endpoint = _pipe_signatures(wn, pipes, completed, baseline)
    pressure_mean = pressure_hourly.mean(axis=1)
    k, chosen, k_rows, norms, numerical_null = _select_clusters(pressure_mean)
    clusters = pd.DataFrame({"pipe_id": pipes, "cluster": chosen})
    clusters.to_csv(paths.CLUSTERS, index=False)
    # Exact supplied coordinates support a reproducible cluster-map figure.
    pd.DataFrame([
        {"node_id": name, "x": node.coordinates[0], "y": node.coordinates[1],
         "node_type": node.node_type}
        for name, node in wn.nodes()
    ]).to_csv(results_dir / "network_nodes.csv", index=False)
    pd.DataFrame([
        {"pipe_id": name, "start_node": wn.get_link(name).start_node_name,
         "end_node": wn.get_link(name).end_node_name, "cluster": int(chosen[i])}
        for i, name in enumerate(pipes)
    ]).to_csv(results_dir / "network_pipes.csv", index=False)
    pd.DataFrame(k_rows).to_csv(results_dir / "clustering_candidates.csv", index=False)
    sigma, noise_pairs, raw_sigma = _noise_from_training(data_dir, sensors)
    sensor_snr = np.abs(pressure_mean) / sigma[None, :]
    # Max SNR asks whether even the best sensor exceeds one local-noise SD.
    max_snr = sensor_snr.max(axis=1)
    diagnostics = clusters.assign(
        signature_norm_m=norms,
        max_abs_mean_pressure_change_m=np.abs(pressure_mean).max(axis=1),
        mean_extra_inflow_m3h=flow_hourly.sum(axis=2).mean(axis=1),
        numerical_null=numerical_null,
        max_sensor_snr=max_snr,
        below_one_local_noise_sd=max_snr < 1.0,
    )
    diagnostics.to_csv(results_dir / "pipe_observability.csv", index=False)
    _atomic_npz(paths.SIGNATURES, pipe_ids=np.array(pipes), sensors=np.array(sensors),
                inflows=np.array(INFLOWS), pressure_hourly=pressure_hourly,
                flow_hourly=flow_hourly, level_hourly=level_hourly, pressure_mean=pressure_mean,
                cluster_ids=chosen, reference_diameter_m=np.array(REFERENCE_DIAMETER_M),
                noise_sigma_m=sigma.astype(np.float32),
                baseline_pressure_hourly=p0.astype(np.float32),
                baseline_flow_hourly=q0.astype(np.float32), baseline_level_hourly=level0.astype(np.float32))
    cluster_summary = diagnostics.groupby("cluster").agg(
        n_pipes=("pipe_id", "size"), numerical_null_pipes=("numerical_null", "sum"),
        below_noise_pipes=("below_one_local_noise_sd", "sum"),
        median_max_sensor_snr=("max_sensor_snr", "median"),
    )
    # Historical class coverage is descriptive and is computed after K is frozen.
    events = pd.read_csv(data_dir / "leaks.csv", parse_dates=["start", "peak", "end"])
    events = events.merge(clusters, on="pipe_id", how="left", validate="many_to_one")
    if events.cluster.isna().any():
        raise ValueError("Historical event pipe not present in cluster mapping")
    events["split"] = np.select(
        [events.start < TRAIN_END, events.start < TEST_BOUNDARY],
        ["train", "development"], default="test")
    coverage = pd.crosstab(events.cluster, events.split).reindex(range(k), fill_value=0)
    for split in ["train", "development", "test"]:
        cluster_summary[f"{split}_event_count"] = coverage.get(split, pd.Series(0, index=range(k)))
    cluster_summary.to_csv(results_dir / "cluster_summary.csv")
    events.to_csv(results_dir / "events_with_clusters.csv", index=False)

    diameter_checks, midpoint_checks = [], []
    if diagnostic_simulations:
        reference = completed["n500"][0] - p0
        for diameter in [0.009, 0.024]:
            actual_p, _, _, notes = simulate_hourly(model_path, sensors, "n500", diameter)
            actual = actual_p - p0
            approximation = reference * (diameter / REFERENCE_DIAMETER_M) ** 2
            diameter_checks.append({"node": "n500", "diameter_m": diameter,
                "pressure_scaling_relative_l2_error": float(np.linalg.norm(actual-approximation)/max(np.linalg.norm(actual),1e-12)),
                "warnings": notes})
        for i in [100, 450, 800]:
            pipe_id = pipes[i]
            actual_p, _, _, notes = simulate_hourly(model_path, sensors, midpoint_pipe=pipe_id)
            actual = actual_p - p0
            approximation = pressure_hourly[i]
            a, b = actual.mean(axis=0), approximation.mean(axis=0)
            midpoint_checks.append({"pipe_id": pipe_id,
                "relative_l2_error": float(np.linalg.norm(actual-approximation)/max(np.linalg.norm(actual),1e-12)),
                "mean_signature_cosine": float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12)),
                "warnings": notes})
    summary = {
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "cache_fingerprint": fingerprint, "wntr_version": wntr.__version__,
        "n_junctions": len(nodes), "n_pipes": len(pipes), "n_sensors": len(sensors),
        "junctions_computed_this_run": run.get("junctions_computed_this_run", 0),
        "duration_hours": 48, "hydraulic_step_seconds": 900,
        "retained_interval_seconds": [86400, 172800], "retained_interval_end_exclusive": True,
        "reference_diameter_m": REFERENCE_DIAMETER_M,
        "discharge_coefficient": 0.75,
        "signature_definition": "leak pressure minus no-leak pressure, second-day hourly mean",
        "pipe_approximation": "mean of available junction endpoint signatures",
        "one_junction_endpoint_pipes": one_endpoint,
        "selected_K": k, "selection_rule": "highest simulation-only non-null silhouette, then smaller K",
        "clustering_candidates": k_rows,
        "numerical_null_threshold_l2_m": 1e-5,
        "numerical_null_pipe_count": int(numerical_null.sum()),
        "numerical_null_cluster_id": 0 if numerical_null.any() else None,
        "below_one_local_noise_sd_pipe_count": int((max_snr < 1.0).sum()),
        "noise_estimator": "MAD adjacent 5-minute pressure differences / 0.67449 / sqrt(2), floor 0.001 m",
        "noise_training_end_exclusive": str(TRAIN_END.date()), "noise_leak_free_adjacent_pairs": noise_pairs,
        "noise_sigma_m_median": float(np.median(sigma)),
        "noise_sigma_floor_sensor_count": int((raw_sigma < 0.001).sum()),
        "real_event_coverage_clusters": int(events.cluster.nunique()),
        "no_real_event_clusters": [int(c) for c in sorted(set(range(k))-set(events.cluster))],
        "diameter_scaling_checks": diameter_checks,
        "endpoint_approximation_checks": midpoint_checks,
        "warnings_by_simulation": run.get("warnings_by_simulation", {}),
        "wall_time_seconds": run.get("wall_time_seconds", 0.0) + time.perf_counter() - started,
        "limits": [
            "One simulated second day approximates a network with weekly demand patterns.",
            "Endpoint averaging approximates a midpoint leak and can be inaccurate for individual pipes.",
            "Numerically null pressure signatures do not establish that all other sensor channels are uninformative.",
            "Local-noise screening is descriptive and does not measure a trained detector's sensitivity.",
            "The provided network differs from the process generating the historical measurements.",
        ],
    }
    (results_dir / "hydraulic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"selected_K": k, "numerical_null_pipes": int(numerical_null.sum()),
                      "wall_time_seconds": summary["wall_time_seconds"]}), flush=True)
    return summary
