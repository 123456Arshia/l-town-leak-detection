"""Hydraulic-difference augmentation on measured, training-only healthy windows."""
from __future__ import annotations

import numpy as np


def generate_synthetic(data, builder, train_mask, signatures, clusters,
                       n_segments=240, seed=2026):
    rng = np.random.default_rng(seed)
    idx = data['pressures'].index
    healthy = np.asarray(train_mask) & data['labels']['leak_active'].eq(0).to_numpy()
    length = 72 * 12
    sums = np.r_[0, np.cumsum(healthy)]
    starts = np.flatnonzero(sums[length:] - sums[:-length] == length)
    if len(starts) == 0:
        raise ValueError('No 72-hour fully healthy training window for augmentation')
    pipe_ids = list(signatures['pipe_ids'].astype(str))
    mapping = clusters.set_index('pipe_id')['cluster'].to_dict()
    classes = sorted(set(mapping.values()))
    by_class = {k: [i for i, p in enumerate(pipe_ids) if mapping[p] == k] for k in classes}
    pressure = signatures['pressure_hourly']
    flow = signatures.get('flow_hourly')
    level = signatures.get('level_hourly')
    Xs, ys, cs = [], [], []
    manifest = []
    for n in range(n_segments):
        k = classes[n % len(classes)]
        pipe_ix = int(rng.choice(by_class[k]))
        s = int(rng.choice(starts))
        segment = {key: data[key].iloc[s:s+length].copy()
                   for key in ('pressures', 'flows', 'levels', 'demands')}
        hour = segment['pressures'].index.hour.to_numpy()
        diameter = float(rng.uniform(0.0085, 0.024))
        onset = 24 * 12 + int(rng.integers(0, 6 * 12))
        progressive = bool(rng.random() < 0.35)
        ramp_steps = int(rng.integers(6 * 12, 36 * 12)) if progressive else 1
        # At exact progressive onset the effect can be zero, but the event label
        # is already active, matching the official metadata convention.
        ramp = np.clip((np.arange(length) - onset + (0 if progressive else 1)) / ramp_steps, 0, 1)
        amplitude = ramp * (diameter / 0.015) ** 2
        segment['pressures'] += amplitude[:, None] * pressure[pipe_ix, hour, :]
        if flow is not None:
            segment['flows'] += amplitude[:, None] * flow[pipe_ix, hour, :]
        if level is not None:
            segment['levels'] += amplitude[:, None] * level[pipe_ix, hour, :]
        # A full 24-hour causal context precedes every retained synthetic row.
        take = np.arange(24 * 12, length, 12)
        Xs.append(builder.transform(segment)[take])
        active = take >= onset
        ys.append(active.astype(int))
        cs.append(np.where(active, k, -1))
        manifest.append({'background_start': str(idx[s]), 'background_end': str(idx[s+length-1]),
                         'pipe_id': pipe_ids[pipe_ix], 'cluster': int(k),
                         'diameter_m': diameter, 'progressive': progressive,
                         'onset_steps': onset, 'ramp_steps': ramp_steps})
    return (np.concatenate(Xs), np.concatenate(ys), np.concatenate(cs),
            {'seed': seed, 'segments': n_segments, 'healthy_candidate_starts': len(starts),
             'retained_rows': int(sum(len(x) for x in Xs)),
             'uses_measured_leak_examples': False,
             'diameter_rule': '(D/0.015)^2, approximate',
             'background_max_timestamp': str(idx[np.flatnonzero(train_mask)[-1]]),
             'scenarios': manifest})
