"""CPU inference: python code/predict.py <evaluation_folder> <output_csv>.

The folder must hold pressures_m.csv, flows_m3h.csv, levels_m.csv and
demands_Lh.csv (directly or under historical_2018/). Label files are never
opened. Two input problems are repaired instead of aborting, and every repair
is printed in the JSON summary and warned about on stderr:

* sensor columns in a different order than at training time are reordered
  by name (names must still match exactly);
* missing or non-finite sensor values are filled from earlier readings.
  Leading gaps use the saved healthy training medians when available.

Irregular cadence, missing timestamps, or missing/renamed sensors still stop
the program with an explicit error. Pass --strict to disable the repairs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from leakml.data import conform_columns, load_data
from leakml.paths import MODEL
from leakml.learning import alarm_from_proba, predict_probabilities


def prediction_frame(index, p_leak, cluster_probabilities, rule, *, oracle=False):
    """Format predictions or an oracle-alarm comparison for scoring."""
    alarm = np.ones(len(p_leak), dtype=np.int8) if oracle else alarm_from_proba(
        p_leak, rule['threshold'], rule['smooth_steps'], rule['persistence_steps']
    )
    out = pd.DataFrame({'p_leak': p_leak, 'alarm': alarm}, index=index)
    for cluster in range(cluster_probabilities.shape[1]):
        out[f'c{cluster}'] = cluster_probabilities[:, cluster]
    out.index.name = 'Timestamp'
    return out


def predict(data, bundle, repair_log=None, *, strict=False):
    detector = bundle['detector']
    localizer = bundle['localizer']
    data = conform_columns(data, detector['builder'].input_columns_, repair_log, strict=strict)
    Xd = detector['scaler'].transform(detector['builder'].transform(data)).astype(np.float32)
    p = predict_probabilities(detector['model'], Xd)[:, 1]
    Xl = localizer['scaler'].transform(localizer['builder'].transform(data)).astype(np.float32)
    c = predict_probabilities(localizer['model'], Xl)
    if c.shape[1] != bundle['K']:
        raise ValueError('Localizer output does not match saved cluster count')
    # Probabilities on non-alarm rows are permitted and facilitate diagnostics.
    return prediction_frame(data['pressures'].index, p, c, bundle['alarm'])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('evaluation_folder')
    ap.add_argument('output_csv')
    ap.add_argument('--model', default=str(MODEL))
    ap.add_argument('--strict', action='store_true',
                    help='abort on any missing value or reordered column instead of repairing')
    args = ap.parse_args()
    tic = time.perf_counter()
    repairs = None if args.strict else []
    with threadpool_limits(limits=2):
        bundle = joblib.load(args.model)
        defaults = getattr(bundle['detector']['builder'], 'imputation_values_', None)
        data = load_data(args.evaluation_folder, repair_log=repairs, imputation_values=defaults)
        out = predict(data, bundle, repairs, strict=args.strict)
    dest = Path(args.output_csv)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, float_format='%.9g')
    print(json.dumps({'rows': len(out), 'clusters': bundle['K'],
                      'elapsed_seconds': round(time.perf_counter()-tic, 3),
                      'output': str(dest), 'input_repairs': repairs or []}))
