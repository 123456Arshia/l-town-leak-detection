"""Train and select leak models after the pipe clusters are available.

Fit the feature builders, compare candidates and a baseline on the
development period, then freeze the selected models and score the holdout.
Finish with the separate synthetic-only transfer experiment.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy.special import softmax
from threadpoolctl import threadpool_limits

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leakml import paths  # noqa: E402
from leakml.data import DEV_START, SIGNAL_FILES, TEST_BOUNDARY, TEST_START, TRAIN_END, FeatureBuilder, load_data
from leakml.augment import generate_synthetic
from leakml.learning import (class_weights, fit_mlp, choose_alarm,
                             choose_operating_alarm, OPERATING_ALARM_GRID,
                             MAX_EVENT_DELAY_INCREASE_HOURS, MAX_ACTIVE_RECALL_LOSS,
                             localization_examples, predict_probabilities)
from leakml.evaluate import evaluate_predictions, bootstrap_intervals
from leakml.predictor import predict, prediction_frame

CONFIGS = [
    dict(name='raw_1h', window_hours=1, mode='raw', auxiliary=False, augment=False),
    dict(name='residual_1h', window_hours=1, mode='residual', auxiliary=False, augment=False),
    dict(name='residual_6h', window_hours=6, mode='residual', auxiliary=False, augment=False),
    dict(name='residual_24h', window_hours=24, mode='residual', auxiliary=False, augment=False),
    dict(name='residual_6h_aux', window_hours=6, mode='residual', auxiliary=True, augment=False),
    dict(name='residual_6h_augmented', window_hours=6, mode='residual', auxiliary=False, augment=True),
]
INCUMBENT_DETECTOR = 'residual_6h_aux'
CHALLENGER = 'residual_6h_aux_15m'
INCUMBENT_ALARM = {'threshold': 0.95, 'smooth_steps': 12, 'persistence_steps': 12}
MAX_CHALLENGER_AUROC_LOSS = 0.02
CHALLENGER_STRIDE_MINUTES = 15
HEALTHY_PUMP_ON_MIN_M3H = 1.0
HEALTHY_HIGH_INFLOW_QUANTILE = 0.75
HEALTHY_PUMP_ON_WEIGHT = 2.0
HEALTHY_HIGH_INFLOW_WEIGHT = 3.0
TRANSFER_EPOCHS = 40
TRANSFER_MIN_TOP1 = 0.50
TRANSFER_MAX_SEARCH_EFFORT = 0.50


def save_json(path, value):
    def clean(x):
        if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)): return [clean(v) for v in x]
        if isinstance(x, np.ndarray): return clean(x.tolist())
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, (np.floating, float)): return float(x) if np.isfinite(x) else None
        if isinstance(x, (np.bool_,)): return bool(x)
        if isinstance(x, (pd.Timestamp, Path)): return str(x)
        return x
    Path(path).write_text(json.dumps(clean(value), ensure_ascii=False, indent=2))


def train_detector_challenger(data, train, dev_rows, y, incumbent, args):
    """Fit a denser detector with extra weight on healthy high-flow regimes."""
    idx = data['pressures'].index
    samples = train & (idx.minute % CHALLENGER_STRIDE_MINUTES == 0)
    builder = incumbent['builder']
    X = builder.transform(data)
    scaler = StandardScaler().fit(X[samples])
    Z = scaler.transform(X).astype(np.float32)
    pump_on = data['flows']['PUMP_1'].to_numpy() > HEALTHY_PUMP_ON_MIN_M3H
    inlet = data['flows'][['p227', 'p235']].sum(axis=1).to_numpy()
    healthy_on = samples & (y == 0) & pump_on
    cutoff = float(np.quantile(inlet[healthy_on], HEALTHY_HIGH_INFLOW_QUANTILE))
    healthy_high = healthy_on & (inlet >= cutoff)
    weights = np.ones(len(idx))
    weights[healthy_on] = HEALTHY_PUMP_ON_WEIGHT
    weights[healthy_high] = HEALTHY_HIGH_INFLOW_WEIGHT
    yd = y[samples]
    model, info = fit_mlp(Z[samples], yd, class_weights(yd, 2, weights[samples]), 2,
                          Z[dev_rows], y[dev_rows], max_epochs=args.epochs)
    sampling = {
        'stride_minutes': CHALLENGER_STRIDE_MINUTES, 'fit_rows': int(samples.sum()),
        'fit_positive_rows': int(yd.sum()), 'fit_healthy_rows': int((yd == 0).sum()),
        'healthy_pump_on_rows': int(healthy_on.sum()), 'healthy_high_inflow_rows': int(healthy_high.sum()),
        'pump_on_min_m3h': HEALTHY_PUMP_ON_MIN_M3H, 'healthy_high_inflow_cutoff_m3h': cutoff,
        'healthy_high_inflow_quantile': HEALTHY_HIGH_INFLOW_QUANTILE,
        'healthy_pump_on_weight': HEALTHY_PUMP_ON_WEIGHT, 'healthy_high_inflow_weight': HEALTHY_HIGH_INFLOW_WEIGHT,
        'weighting': 'Apply exposure weights to healthy fit rows, then balance total active and healthy weights.',
    }
    candidate = {'config': {**incumbent['config'], 'name': CHALLENGER},
                 'builder': builder, 'scaler': scaler, 'detector': model,
                 'detector_info': info, 'sampling': sampling}
    p = predict_probabilities(model, Z)[:, 1]
    return candidate, p


def run_synthetic_transfer(data, signatures, clusters, cluster_count, segments, alarm, hypothesis):
    """Test whether synthetic examples can teach localization on measured leaks."""
    index = data['pressures'].index
    training = np.asarray(index < TRAIN_END)
    builder = FeatureBuilder(6, 'residual', False).fit(data, training)
    features, _, synthetic_clusters, manifest = generate_synthetic(
        data, builder, training, signatures, clusters, n_segments=segments, seed=2027
    )
    scaler = StandardScaler().fit(features)
    active = synthetic_clusters >= 0
    scaled = scaler.transform(features).astype(np.float32)
    targets = synthetic_clusters[active]
    model, info = fit_mlp(
        scaled[active], targets, class_weights(targets, cluster_count), cluster_count,
        fixed_epochs=TRANSFER_EPOCHS, seed=43,
    )
    full_year = scaler.transform(builder.transform(data)).astype(np.float32)
    cluster_probabilities = predict_probabilities(model, full_year)
    predictions = prediction_frame(
        index, np.full(len(index), 0.5), cluster_probabilities, alarm, oracle=True
    )
    all_events_metrics, event_scores = evaluate_predictions(
        predictions, data['labels'], data['leaks'], clusters, start=index[0], end=index[-1]
    )
    holdout_metrics, _ = evaluate_predictions(
        predictions, data['labels'], data['leaks'], clusters, start=TEST_START, end=index[-1]
    )
    passed = bool(
        all_events_metrics['top1_accuracy'] >= TRANSFER_MIN_TOP1
        and all_events_metrics['search_effort'] <= TRANSFER_MAX_SEARCH_EFFORT
    )
    save_json(paths.ASSUMPTION / 'synthetic_only_metrics.json', {
        'hypothesis': hypothesis, 'passed': passed,
        'all_20_event_oracle': all_events_metrics, 'holdout_8_event_oracle': holdout_metrics,
        'note': 'Only localization fields have meaning here; alarm=1 uses oracle leak times. No measured positive-leak examples or location labels entered localizer fitting or epoch selection. Normal baseline and background selection used training-period healthy labels.',
        'training': info,
    })
    event_scores.to_csv(paths.ASSUMPTION / 'synthetic_only_events.csv', index=False)
    save_json(paths.ASSUMPTION / 'synthetic_only_manifest.json', manifest)
    joblib.dump({'builder': builder, 'scaler': scaler, 'model': model}, paths.SYNTHETIC_ONLY_MODEL, compress=3)
    return passed, all_events_metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', default=str(paths.INPUT))
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--synthetic-segments', type=int, default=240)
    args = ap.parse_args()
    paths.ensure_layout()
    start_clock = time.perf_counter()

    # Load the full year for eventual scoring. Build fit and development views
    # that stop before the holdout boundary.
    year_data = load_data(args.data, training=True)
    year_index = year_data['pressures'].index
    dev_end = year_index[year_index < TEST_BOUNDARY][-1]
    end = year_index[-1]
    data = {key: frame.loc[:dev_end] for key, frame in year_data.items() if key != 'leaks'}
    data['leaks'] = year_data['leaks'].loc[year_data['leaks']['start'] <= dev_end]
    idx = data['pressures'].index
    y = data['labels']['leak_active'].to_numpy(dtype=int)
    clusters = pd.read_csv(paths.CLUSTERS)
    K = int(clusters.cluster.max()) + 1
    with np.load(paths.SIGNATURES, allow_pickle=False) as source:
        signatures = {k: source[k] for k in source.files}
    train = np.asarray(idx < TRAIN_END)
    dev = np.asarray((idx >= DEV_START) & (idx < TEST_BOUNDARY))
    hourly = np.asarray(idx.minute == 0)
    train_rows, dev_rows = train & hourly, dev & hourly

    # Record the protocol before fitting models or scoring either period.
    protocol = {
        'train_end_exclusive': str(TRAIN_END), 'development_score_start': str(DEV_START),
        'development_end_inclusive': str(dev_end), 'holdout_score_start': str(TEST_START),
        'holdout_end': str(end), 'boundary_guard_hours': 24,
        'training_stride_minutes': 60, 'prediction_stride_minutes': 5,
        'detector_selection': 'The denser, regime-weighted challenger replaces the incumbent only if its feasible rule has fewer eligible false-alarm days than the recalibrated incumbent and loses at most 0.02 development AUROC.',
        'localizer_selection': 'lowest development oracle-alarm mean search effort among MLP candidates',
        'alarm_selection': 'Minimize eligible false-alarm days on development. Preserve all incumbent detections, allow up to one hour of added delay per detected event, and retain active-row recall within five percentage points. Keep the original incumbent rule if no feasible rule reduces false-alarm days.',
        'legacy_comparison_alarm_selection': 'development timestep balanced accuracy on fixed threshold/smoothing/persistence grid',
        'operating_alarm_grid': OPERATING_ALARM_GRID,
        'operating_alarm_constraints': {
            'max_event_delay_increase_hours': MAX_EVENT_DELAY_INCREASE_HOURS,
            'max_active_recall_loss': MAX_ACTIVE_RECALL_LOSS,
            'max_challenger_auroc_loss': MAX_CHALLENGER_AUROC_LOSS,
            'incumbent_detector': INCUMBENT_DETECTOR, 'incumbent_rule': INCUMBENT_ALARM,
            'tie_break': 'Higher active-row recall, fewer eligible alarm readings, then shorter total state window.',
        },
        'detector_challenger': {
            'name': CHALLENGER, 'stride_minutes': CHALLENGER_STRIDE_MINUTES,
            'pump_on_min_m3h': HEALTHY_PUMP_ON_MIN_M3H,
            'healthy_pump_on_weight': HEALTHY_PUMP_ON_WEIGHT,
            'healthy_high_inflow_quantile': HEALTHY_HIGH_INFLOW_QUANTILE,
            'healthy_high_inflow_weight': HEALTHY_HIGH_INFLOW_WEIGHT,
        },
        'refit_after_selection': False,
        'reason_no_refit': 'Preserve exactly the fitted probabilities and development-selected alarm calibration',
        'synthetic_only_hypothesis': (
            f'Simulation differences transfer enough to give oracle top1>={TRANSFER_MIN_TOP1:.2f} '
            f'AND search_effort<={TRANSFER_MAX_SEARCH_EFFORT:.2f} on the 20 measured events'
        ),
        'synthetic_only_epochs_fixed': TRANSFER_EPOCHS,
        'synthetic_only_is_not_used_for_model_selection': True,
        'localization_target': 'one example per active event with equal-event weights, class-balanced in training',
        'activity_definition': 'Inclusive metadata start/end, including progressive onsets with zero measured flow',
        'hidden_layers': [64,32], 'activation': 'relu', 'optimizer': 'adam',
        'learning_rate': 0.001, 'alpha_l2': 0.001, 'batch_size': 256,
        'max_epochs': args.epochs, 'seed': 42, 'configs': CONFIGS,
        'holdout_use': 'The local 2018 holdout was reviewed for the initial submission. This revision freezes choices using the development interval only and then replays the same local holdout for retrospective comparison.',
        'data_scope': 'Supplied labeled course 2018 sensors and the course-model hydraulic signatures only.',
    }
    save_json(paths.METHODS/'protocol.json', protocol)
    comparison, candidates = [], {}

    with threadpool_limits(limits=2):
        # Fit feature builders and models, then compare the MLP candidates on development.
        for config in CONFIGS:
            name = config['name']
            print(f'TRAINING {name}', flush=True)
            paths.candidate_dir(name).mkdir(parents=True, exist_ok=True)
            tic = time.perf_counter()
            builder = FeatureBuilder(config['window_hours'], config['mode'], config['auxiliary']).fit(data, train)
            X = builder.transform(data)
            syn = None
            if config['augment']:
                Xs, ys, cs, manifest = generate_synthetic(data, builder, train, signatures, clusters,
                    n_segments=args.synthetic_segments)
                save_json(paths.candidate_dir(name)/'synthetic_manifest.json', manifest)
                syn = (Xs, ys, cs)
            fit_X = X[train_rows] if syn is None else np.vstack((X[train_rows], syn[0]))
            scaler = StandardScaler().fit(fit_X)
            Z = scaler.transform(X).astype(np.float32)
            Xd, yd = Z[train_rows], y[train_rows]
            Xl, yl, wl = localization_examples(Z, data, clusters, train_rows)
            Vloc, vyl, vwl = localization_examples(Z, data, clusters, dev_rows)
            if syn is not None:
                Zs = scaler.transform(syn[0]).astype(np.float32)
                Xd, yd = np.vstack((Xd, Zs)), np.r_[yd, syn[1]]
                active = syn[2] >= 0
                # Balance aggregate real and synthetic mass before class balance.
                sw = np.full(active.sum(), wl.sum() / max(active.sum(), 1))
                Xl = np.vstack((Xl, Zs[active])); yl = np.r_[yl, syn[2][active]]; wl = np.r_[wl, sw]
            detector, det_info = fit_mlp(Xd, yd, class_weights(yd, 2), 2,
                Z[dev_rows], y[dev_rows], max_epochs=args.epochs)
            localizer, loc_info = fit_mlp(Xl, yl, class_weights(yl, K, wl), K,
                Vloc, vyl, vwl, max_epochs=args.epochs)
            p = predict_probabilities(detector, Z)[:,1]
            if name == INCUMBENT_DETECTOR:
                incumbent_p = p
            c = predict_probabilities(localizer, Z)
            rule, grid = choose_alarm(p, y, dev)
            pred = prediction_frame(idx,p,c,rule)
            metrics, events = evaluate_predictions(pred,data['labels'],data['leaks'],clusters,
                                                  start=DEV_START,end=dev_end)
            oracle = prediction_frame(idx,p,c,rule,oracle=True)
            om, _ = evaluate_predictions(oracle,data['labels'],data['leaks'],clusters,
                                         start=DEV_START,end=dev_end)
            row = {'name': name, 'is_mlp': True, 'input_features': Z.shape[1],
                   'window_hours': config['window_hours'], 'augmented': config['augment'],
                   'auroc': metrics['auroc'], 'search_effort': metrics['search_effort'],
                   'oracle_search_effort': om['search_effort'],
                   'top1_accuracy': metrics['top1_accuracy'], 'oracle_top1_accuracy': om['top1_accuracy'],
                   'events_detected': metrics['events_detected'], 'events_total': metrics['events_total'],
                   'false_alarm_days_per_30': metrics['false_alarm_days_per_30'],
                   'detector_epochs': det_info['selected_epoch'], 'localizer_epochs': loc_info['selected_epoch'],
                   'detector_parameters': det_info['parameter_count'],
                   'localizer_parameters': loc_info['parameter_count'],
                   'training_seconds': time.perf_counter()-tic}
            comparison.append(row)
            candidate = {'config':config,'builder':builder,'scaler':scaler,
                         'detector':detector,'localizer':localizer,'rule':rule,
                         'detector_info':det_info,'localizer_info':loc_info}
            candidates[name] = candidate
            joblib.dump(candidate,paths.candidate_model(name),compress=3)
            save_json(paths.candidate_dir(name)/'development.json',{'metrics':metrics,'oracle_metrics':om,
                       'alarm':rule,'detector':det_info,'localizer':loc_info,
                       'normal_baseline':builder.baseline_report_})
            events.to_csv(paths.candidate_dir(name)/'development_events.csv',index=False)
            pd.DataFrame(grid).to_csv(paths.candidate_dir(name)/'alarm_grid.csv',index=False)
            pd.DataFrame(comparison).to_csv(paths.METHODS/'comparison.csv',index=False)
            print(json.dumps(row),flush=True)

        # Score a logistic detector and cosine signature ranker on the same development interval.
        base = candidates['residual_1h']
        Z = base['scaler'].transform(base['builder'].transform(data)).astype(np.float32)
        lr = LogisticRegression(C=1.0,class_weight='balanced',max_iter=600,random_state=42)
        lr.fit(Z[train_rows], y[train_rows])
        p = lr.predict_proba(Z)[:,1]
        pipe_order = list(signatures['pipe_ids'].astype(str))
        cmap = clusters.set_index('pipe_id')['cluster'].to_dict()
        ss = signatures['pressure_mean'].astype(float)
        norms = np.linalg.norm(ss,axis=1,keepdims=True)
        unit = np.divide(ss,norms,out=np.zeros_like(ss),where=norms>1e-8)
        centres = np.vstack([unit[[i for i,v in enumerate(pipe_order) if cmap[v]==k]].mean(axis=0)
                             for k in range(K)])
        centres /= np.maximum(np.linalg.norm(centres,axis=1,keepdims=True),1e-8)
        residual = data['pressures'].to_numpy() - base['builder'].pressure_baseline_prediction(data)
        resid = pd.DataFrame(residual,index=idx).rolling(12,min_periods=1).mean().to_numpy()
        resid /= np.maximum(np.linalg.norm(resid,axis=1,keepdims=True),1e-8)
        c = softmax(5 * resid @ centres.T,axis=1)
        rule,_ = choose_alarm(p,y,dev)
        bm,be = evaluate_predictions(prediction_frame(idx,p,c,rule),data['labels'],data['leaks'],clusters,
                                      start=DEV_START,end=dev_end)
        bo,_ = evaluate_predictions(prediction_frame(idx,p,c,rule,oracle=True),data['labels'],data['leaks'],clusters,
                                    start=DEV_START,end=dev_end)
        comparison.append({'name':'logistic_and_cosine_baseline','is_mlp':False,'input_features':Z.shape[1],
                           'window_hours':1,'augmented':False,'auroc':bm['auroc'],
                           'search_effort':bm['search_effort'],'oracle_search_effort':bo['search_effort'],
                           'top1_accuracy':bm['top1_accuracy'],'oracle_top1_accuracy':bo['top1_accuracy'],
                           'events_detected':bm['events_detected'],'events_total':bm['events_total'],
                           'false_alarm_days_per_30':bm['false_alarm_days_per_30']})
        save_json(paths.BASELINE_DIR/'development.json',{'metrics':bm,'oracle_metrics':bo,'alarm':rule})
        be.to_csv(paths.BASELINE_DIR/'development_events.csv',index=False)
        pd.DataFrame(comparison).to_csv(paths.METHODS/'comparison.csv',index=False)

        # Compare operating policies on development history only.
        incumbent = candidates[INCUMBENT_DETECTOR]
        challenger, challenger_p = train_detector_challenger(data, train, dev_rows, y, incumbent, args)
        inc_alarm, old_alarm, inc_grid = choose_operating_alarm(
            incumbent_p, data['labels'], data['leaks'], dev, INCUMBENT_ALARM)
        challenger_alarm, _, challenger_grid = choose_operating_alarm(
            challenger_p, data['labels'], data['leaks'], dev, INCUMBENT_ALARM, reference_p=incumbent_p)
        inc_auc = float(roc_auc_score(y[dev], incumbent_p[dev]))
        challenger_auc = float(roc_auc_score(y[dev], challenger_p[dev]))
        challenger_qualifies = bool(
            challenger_alarm is not None
            and challenger_alarm['false_alarm_days'] < inc_alarm['false_alarm_days']
            and challenger_auc >= inc_auc - MAX_CHALLENGER_AUROC_LOSS
        )
        best_det = CHALLENGER if challenger_qualifies else INCUMBENT_DETECTOR
        selected_alarm = challenger_alarm if challenger_qualifies else inc_alarm
        operating_policy = {
            'score_start': str(DEV_START), 'score_end': str(dev_end),
            'protocol': protocol['operating_alarm_constraints'],
            'incumbent_detector': INCUMBENT_DETECTOR, 'incumbent_development_auroc': inc_auc,
            'old_rule': old_alarm, 'recalibrated_incumbent_rule': inc_alarm,
            'challenger_detector': CHALLENGER, 'challenger_development_auroc': challenger_auc,
            'challenger_training': challenger['sampling'], 'challenger_feasible_rule': challenger_alarm,
            'challenger_selected': challenger_qualifies, 'selected_detector': best_det,
            'selected_rule': selected_alarm, 'holdout_use': protocol['holdout_use'],
        }
        save_json(paths.METHODS/'alarm_policy.json', operating_policy)
        pd.DataFrame(
            [{'detector': name, **row} for name, grid in
             ((INCUMBENT_DETECTOR, inc_grid), (CHALLENGER, challenger_grid)) for row in grid]
        ).to_csv(paths.METHODS/'operating_alarm_grid.csv', index=False)
        paths.candidate_dir(CHALLENGER).mkdir(parents=True, exist_ok=True)
        save_json(paths.candidate_dir(CHALLENGER)/'development.json', {
            'detector': challenger['detector_info'], 'sampling': challenger['sampling'],
            'metrics': {'auroc': challenger_auc, 'false_alarm_days': None if challenger_alarm is None
                        else challenger_alarm['false_alarm_days'], 'eligible_days': old_alarm['eligible_days']},
            'alarm': challenger_alarm,
        })
        pd.DataFrame(challenger_grid).to_csv(paths.candidate_dir(CHALLENGER)/'alarm_grid.csv', index=False)
        joblib.dump(challenger, paths.candidate_model(CHALLENGER), compress=3)
        candidates[CHALLENGER] = challenger

        # Freeze choices from development and save all the inference artifacts.
        mlp_rows = [r for r in comparison if r['is_mlp']]
        best_loc = min(mlp_rows,key=lambda r:(r['oracle_search_effort'],-r['oracle_top1_accuracy']))['name']
        d, l = candidates[best_det],candidates[best_loc]
        bundle = {'K':K,'detector':{'model':d['detector'],'builder':d['builder'],'scaler':d['scaler']},
                  'localizer':{'model':l['localizer'],'builder':l['builder'],'scaler':l['scaler']},
                  'alarm':selected_alarm,'detector_name':best_det,'localizer_name':best_loc,
                  'training_end_exclusive':str(TRAIN_END),'protocol':protocol}
        save_json(paths.SELECTION,{'detector':best_det,'localizer':best_loc,'K':K,'alarm':selected_alarm,
                  'selection_data':'development only','training_end_exclusive':str(TRAIN_END),
                  'feature_names_detector':d['builder'].feature_names_,
                  'feature_names_localizer':l['builder'].feature_names_})
        joblib.dump(bundle,paths.MODEL,compress=3)
        joblib.dump({s:{'builder':bundle[s]['builder'],'scaler':bundle[s]['scaler']}
                     for s in ('detector','localizer')},paths.PREPROCESSING,compress=3)
        weights = {}
        for s, model_path in (('detector', paths.DETECTOR_MODEL), ('localizer', paths.LOCALIZER_MODEL)):
            m=bundle[s]['model']
            joblib.dump(m, model_path, compress=3)
            for i,(w,b) in enumerate(zip(m.coefs_,m.intercepts_)):
                weights[f'{s}_W{i}']=w; weights[f'{s}_b{i}']=b
        np.savez_compressed(paths.WEIGHTS,**weights)

        # Score the frozen model on the retrospective holdout and save the
        # evidence consumed by the standalone forecast stage.
        tic = time.perf_counter()
        pred = predict({k:year_data[k] for k in SIGNAL_FILES},bundle)
        prediction_seconds=time.perf_counter()-tic
        data = year_data
        pred.to_csv(paths.HOLDOUT/'predictions_2018.csv',float_format='%.9g')
        dm,de=evaluate_predictions(pred,data['labels'],data['leaks'],clusters,start=DEV_START,end=dev_end)
        tm,te=evaluate_predictions(pred,data['labels'],data['leaks'],clusters,start=TEST_START,end=end)
        oracle=pred.copy();oracle['alarm']=1
        om,oe=evaluate_predictions(oracle,data['labels'],data['leaks'],clusters,start=TEST_START,end=end)
        te.to_csv(paths.HOLDOUT/'test_events.csv',index=False)
        oe.to_csv(paths.HOLDOUT/'test_oracle_events.csv',index=False)
        de.to_csv(paths.HOLDOUT/'selected_development_events.csv',index=False)
        intervals=bootstrap_intervals(pred,data['labels'],te,start=TEST_START,end=end,n_bootstrap=200,seed=42)
        save_json(paths.HOLDOUT/'test_metrics.json',tm)
        save_json(paths.HOLDOUT/'test_intervals.json',intervals)
        save_json(paths.HOLDOUT/'test_oracle_metrics.json',om)

        # Test synthetic-only transfer after the selected model is frozen.
        hypothesis_pass, synthetic_metrics = run_synthetic_transfer(
            year_data, signatures, clusters, K, args.synthetic_segments, selected_alarm,
            protocol['synthetic_only_hypothesis'],
        )
        summary={'selected_detector':best_det,'selected_localizer':best_loc,'K':K,
                 'development_metrics':dm,'holdout_metrics':tm,'holdout_oracle_metrics':om,
                 'alarm_policy':operating_policy,
                 'holdout_intervals':intervals,'synthetic_only_hypothesis_passed':hypothesis_pass,
                 'synthetic_only_all_events_localization':{
                     'search_effort':synthetic_metrics['search_effort'],
                     'top1_accuracy':synthetic_metrics['top1_accuracy']},
                 'full_year_prediction_seconds_excluding_io':prediction_seconds,
                 'training_experiment_seconds':time.perf_counter()-start_clock,
                 'python':platform.python_version(),'sklearn':sklearn.__version__,
                 'numpy':np.__version__,'threads':2,
                 'detector_parameters':d['detector_info']['parameter_count'],
                 'localizer_parameters':l['localizer_info']['parameter_count']}
        save_json(paths.HOLDOUT/'final_summary.json',summary)
        print('FINAL '+json.dumps({k:v for k,v in summary.items() if k not in
              ('development_metrics','holdout_metrics','holdout_oracle_metrics','holdout_intervals')}),flush=True)
        print('HOLDOUT '+json.dumps(tm),flush=True)


if __name__=='__main__':
    main()
