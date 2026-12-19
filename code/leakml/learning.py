"""Fully connected MLPs, chronological model selection, and causal alarms."""
from __future__ import annotations

import copy
import time
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier


OPERATING_ALARM_GRID = {
    'thresholds': (0.95, 0.96, 0.97, 0.98, 0.99),
    'smooth_steps': (6, 12, 24, 36),
    'persistence_steps': (3, 6, 12, 18, 24),
}
MAX_EVENT_DELAY_INCREASE_HOURS = 1.0
MAX_ACTIVE_RECALL_LOSS = 0.05


def class_weights(y, n_classes, base=None):
    y = np.asarray(y, dtype=int)
    w = np.ones(len(y), dtype=float) if base is None else np.asarray(base, dtype=float).copy()
    totals = np.bincount(y, weights=w, minlength=n_classes)
    present = totals > 0
    factors = np.zeros(n_classes)
    factors[present] = totals.sum() / (present.sum() * totals[present])
    w *= factors[y]
    return w / w.mean()


def new_mlp(seed=42, hidden=(64, 32)):
    return MLPClassifier(hidden_layer_sizes=hidden, activation='relu', solver='adam',
                         alpha=1e-3, batch_size=256, learning_rate_init=1e-3,
                         max_iter=1, shuffle=True, early_stopping=False,
                         random_state=seed, tol=0.0)


def fit_mlp(X, y, weights, n_classes, X_val=None, y_val=None, val_weights=None,
            max_epochs=60, patience=10, fixed_epochs=None, seed=42):
    model = new_mlp(seed)
    classes = np.arange(n_classes)
    best, best_score, best_epoch, stale = None, -np.inf, 0, 0
    trace = []
    tic = time.perf_counter()
    epochs = fixed_epochs if fixed_epochs is not None else max_epochs
    for epoch in range(1, int(epochs) + 1):
        model.partial_fit(X, y, classes=classes, sample_weight=weights)
        row = {'epoch': epoch, 'training_loss': float(model.loss_)}
        if X_val is not None and len(X_val):
            pv = model.predict_proba(X_val)
            loss = log_loss(y_val, pv, labels=classes, sample_weight=val_weights)
            row['validation_log_loss'] = float(loss)
            if n_classes == 2 and len(np.unique(y_val)) == 2:
                score = roc_auc_score(y_val, pv[:, 1])
                row['validation_auroc'] = float(score)
            else:
                score = -loss
            if score > best_score + 1e-5:
                best_score, best_epoch, stale = float(score), epoch, 0
                best = copy.deepcopy(model)
            else:
                stale += 1
        trace.append(row)
        if fixed_epochs is None and epoch >= 12 and stale >= patience:
            break
    if best is not None and fixed_epochs is None:
        model = best
    else:
        best_epoch = len(trace)
    return model, {'epochs_run': len(trace), 'selected_epoch': best_epoch,
                   'training_seconds': time.perf_counter() - tic,
                   'parameter_count': sum(a.size for a in model.coefs_ + model.intercepts_),
                   'hidden_layers': list(model.hidden_layer_sizes), 'trace': trace}


def alarm_from_proba(p, threshold, smooth_steps=3, persistence_steps=3):
    s = pd.Series(np.asarray(p, dtype=float)).rolling(smooth_steps, min_periods=1).mean()
    above = s.ge(threshold).astype(int)
    return (above.rolling(persistence_steps, min_periods=persistence_steps).sum()
            .eq(persistence_steps).to_numpy(dtype=np.int8))


def choose_alarm(p, y, score_mask=None):
    """Select on development data only using timestep balanced accuracy."""
    y = np.asarray(y, dtype=bool)
    score_mask = np.ones(len(y), dtype=bool) if score_mask is None else np.asarray(score_mask, dtype=bool)
    if score_mask.shape != y.shape or not score_mask.any():
        raise ValueError('Alarm-selection mask must select aligned development rows')
    y = y[score_mask]
    if not y.any() or y.all():
        raise ValueError('Development data must contain both detection classes')
    choices = []
    for smooth in (3, 12):
        for persist in (3, 12):
            for threshold in np.arange(0.05, 1.0, 0.05):
                a = alarm_from_proba(p, threshold, smooth, persist).astype(bool)[score_mask]
                tpr, tnr = a[y].mean(), (~a[~y]).mean()
                choices.append({'threshold': float(round(threshold, 2)),
                                'smooth_steps': smooth, 'persistence_steps': persist,
                                'balanced_accuracy': float((tpr + tnr) / 2),
                                'tpr': float(tpr), 'tnr': float(tnr)})
    # Fixed tie-breaking: specificity, then shorter persistence and smoothing.
    best = max(choices, key=lambda r: (r['balanced_accuracy'], r['tnr'],
                                      -r['persistence_steps'], -r['smooth_steps']))
    return best, choices


def choose_operating_alarm(p, labels, events, score_mask, reference_rule, reference_p=None):
    """Compare causal alarm rules on one development interval against a fixed reference."""
    index = labels.index
    score_mask = np.asarray(score_mask, dtype=bool)
    active = labels['leak_active'].eq(1).to_numpy()
    if len(p) != len(index) or score_mask.shape != active.shape or not score_mask.any():
        raise ValueError('Operating alarm needs aligned probabilities, labels and a scoring interval')
    start, end = index[score_mask][[0, -1]]
    eligible = score_mask & ~active
    event_rows = {}
    for event in events.itertuples(index=False):
        eligible &= ~((index >= event.end) & (index <= event.end + pd.Timedelta(hours=24)))
        if event.start >= start and event.end <= end:
            event_rows[str(event.leak_id)] = np.flatnonzero(
                score_mask & (index >= event.start) & (index <= event.end)
            ), event.start
    day_codes = pd.factorize(index[eligible].normalize())[0]
    positive = score_mask & active
    negative = score_mask & ~active
    if not event_rows or not eligible.any() or not positive.any():
        raise ValueError('Operating alarm needs complete events and eligible negative exposure')

    def measure(scores, threshold, smooth_steps, persistence_steps):
        alarm = alarm_from_proba(scores, threshold, smooth_steps, persistence_steps).astype(bool)
        tpr, tnr = float(alarm[positive].mean()), float((~alarm[negative]).mean())
        delays = {}
        for event_id, (rows, onset) in event_rows.items():
            hits = rows[alarm[rows]]
            delays[event_id] = (index[hits[0]] - onset).total_seconds() / 3600 if len(hits) else None
        observed_delays = [delay for delay in delays.values() if delay is not None]
        return {
            'threshold': threshold, 'smooth_steps': smooth_steps, 'persistence_steps': persistence_steps,
            'tpr': tpr, 'tnr': tnr, 'balanced_accuracy': (tpr + tnr) / 2,
            'false_alarm_days': int(len(np.unique(day_codes[alarm[eligible]]))),
            'eligible_days': int(len(np.unique(day_codes))),
            'false_alarm_timesteps': int(alarm[eligible].sum()),
            'eligible_timesteps': int(eligible.sum()),
            'events_detected': len(observed_delays), 'events_total': len(delays),
            'median_detection_delay_hours': float(np.median(observed_delays)) if observed_delays else None,
            'event_delay_hours': delays,
        }

    rule = {key: reference_rule[key] for key in ('threshold', 'smooth_steps', 'persistence_steps')}
    if reference_p is not None and len(reference_p) != len(index):
        raise ValueError('Reference probabilities must align with the scoring interval')
    reference = measure(p if reference_p is None else reference_p, **rule)
    choices = []
    for threshold in OPERATING_ALARM_GRID['thresholds']:
        for smooth in OPERATING_ALARM_GRID['smooth_steps']:
            for persist in OPERATING_ALARM_GRID['persistence_steps']:
                row = measure(p, threshold, smooth, persist)
                delays = row['event_delay_hours']
                row['feasible'] = (
                    row['tpr'] >= reference['tpr'] - MAX_ACTIVE_RECALL_LOSS
                    and all(
                        delay is None or (
                            delays[event_id] is not None
                            and delays[event_id] <= delay + MAX_EVENT_DELAY_INCREASE_HOURS
                        )
                        for event_id, delay in reference['event_delay_hours'].items()
                    )
                )
                choices.append(row)
    best = min((row for row in choices if row['feasible']), default=None, key=lambda row: (
        row['false_alarm_days'], -row['tpr'], row['false_alarm_timesteps'],
        row['smooth_steps'] + row['persistence_steps'], row['smooth_steps'], row['threshold'],
    ))
    if reference_p is None and (best is None or best['false_alarm_days'] >= reference['false_alarm_days']):
        best = {**reference, 'feasible': True}
    return best, reference, choices


def localization_examples(X, data, clusters, row_mask):
    """One target row per active event, including zero-flow progressive onsets.

    Activity follows inclusive start/end metadata, which matches the official
    leak_active/n_active labels. Recorded leak flow can remain zero for hours
    after a progressive onset, so flow > 0 is not an activity label.

    Inverse-concurrency weights downweight overlapping timestamps within each
    event; per-event normalization then gives every retained event equal total
    weight. Training class balancing is applied separately by the caller.
    """
    idx = data['pressures'].index
    mapping = clusters.set_index('pipe_id')['cluster'].to_dict()
    events = data['leaks'].reset_index(drop=True)
    if events.empty:
        return np.empty((0, X.shape[1]), dtype=np.float32), np.array([], dtype=int), np.array([])
    active = np.column_stack([
        (idx >= pd.Timestamp(event.start)) & (idx <= pd.Timestamp(event.end))
        for event in events.itertuples(index=False)
    ])
    n_active = np.maximum(active.sum(axis=1), 1)
    rows, targets, event_weights = [], [], []
    for j, event in enumerate(events.itertuples(index=False)):
        pipe = str(event.pipe_id)
        keep = np.asarray(row_mask) & active[:, j]
        ids = np.flatnonzero(keep)
        if not len(ids):
            continue
        rows.append(ids)
        targets.append(np.full(len(ids), mapping[pipe], dtype=int))
        w = 1 / n_active[ids].astype(float)
        event_weights.append(w / w.sum())
    if not rows:
        return np.empty((0, X.shape[1]), dtype=np.float32), np.array([], dtype=int), np.array([])
    ids = np.concatenate(rows)
    weights = np.concatenate(event_weights)
    weights /= weights.mean()
    return X[ids], np.concatenate(targets), weights


def predict_probabilities(model, X, batch_size=8192):
    return np.concatenate([model.predict_proba(X[i:i+batch_size])
                           for i in range(0, len(X), batch_size)], axis=0)
