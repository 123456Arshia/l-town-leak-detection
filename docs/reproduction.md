# Reproducing the L-Town experiments

Use the Python 3.12 environment and pinned packages in the [quick start](../README.md#run-the-frozen-models). Run commands from the repository root. CPU execution is sufficient. The hydraulic stage uses EPANET through WNTR.

## Checks available from a fresh clone

The automated tests cover aligned timestamps, causal filling of missing readings, overlapping labels, alarm calibration, event scoring, the published event table and the fitted models’ command-line interface. The demo creates 288 five-minute readings from deterministic smooth curves around the saved training medians. Its four CSVs follow the fitted sensor schema. The example contains no ground-truth leak labels.

```sh
(cd code && python -m unittest discover -s tests -v)
python examples/generate_demo.py demo-input
python code/predict.py demo-input demo-predictions.csv --strict
python code/tools/plot_results.py --published-only --output scratch/figures --formats png
```

The plotting command regenerates the development comparison and holdout search-effort figures from the archived tables. The 15-minute challenger trained only a detector, so its row has a single bar.

The predictor reads four timestamp-aligned CSVs with the sensor names fitted during training. It saves one row per timestamp. In its default mode it can restore the fitted column order, forward-fill gaps and use training medians at the beginning of a missing series. The JSON summary lists repairs. Strict mode rejects such changes. Irregular cadence or missing sensor identities raise an error. [Input schema](data.md) · [Predictor](../code/leakml/predictor.py)

## Verify the published holdout without retraining

With the original course folder or archive, prepare the eight identified files and compare fresh predictions against the published results. The checker recomputes all aggregate and per-event metrics from the saved models. Each floating-point comparison uses an absolute tolerance of 0.00001. It exits with an error on a mismatch.

```sh
python scripts/prepare_data.py course "/path/to/DL_P1"
python scripts/verify_holdout.py
```

To score an existing course input directory in place, pass its path directly to `scripts/verify_holdout.py`. The checker uses the whole year as input history, then scores only the designated holdout. Public BattLeDIM inputs can be used for prediction via the [data guide](data.md#run-inference-on-public-data).

## Refit the complete pipeline

Use a separate checkout for retraining. The pipeline writes fitted artifacts, plots and results to the same paths as the published version. After setting up that checkout and preparing the course inputs, run the following in order. The copy step seeds the working cache with the published study’s junction simulation outputs. Stage 02 verifies the fingerprint against the network, sensor list and simulation configuration. For a fresh set of 782 EPANET simulations, omit the two cache setup lines in a fresh checkout.

```sh
python code/scripts/01_audit_historical_data.py
mkdir -p networks/artifacts/hydraulics
cp reference/junction_simulations.npz networks/artifacts/hydraulics/node_simulation_cache.npz
python code/scripts/02_simulate_hydraulic_network.py --workers 2
python code/scripts/03_cluster_pipes.py
python code/scripts/04_train_and_select_models.py --epochs 60 --synthetic-segments 240
python code/scripts/05_check_signature_consistency.py
python code/scripts/06_forecast_performance.py
python code/scripts/07_validate_predictor.py --reference docs/results/03_selection/predictions_2018.csv
python code/tools/plot_results.py
```

| Stage | What to inspect |
|---|---|
| 01–03 | Audit the data, run the baseline and junction simulations, compare candidate cluster counts, and verify the 905-pipe assignment. Results go in `docs/results/01_problem/`. Stage 02 reuses a matching simulation cache if present. |
| 04 | Fit the candidate models, logistic/cosine baseline, alarm and simulation-only localization experiment. The selected pair goes in `networks/artifacts/final/`. Development comparisons, holdout scores and transfer results go in `docs/results/02_methods/` through `04_assumption/`. |
| 05 | Compare simulated and observed pressure-change signatures for individual events. |
| 06 | Use the saved holdout scores to estimate the expected detection count under an independent-event model. |
| 07 | Run the tests, validate the full-year inference contract and compare CLI output against the training-run predictions. |

To compare a refit with the publication, run the following in the **refit checkout**, pointing to the original checkout’s reference files. The local original run used fixed seeds. Different BLAS implementations and hardware can affect model fitting.

```sh
python scripts/verify_holdout.py --reference "/path/to/original-checkout/docs/results/03_selection"
```

The primary measurements, historical forecast and transfer diagnostic are identified in the [scientific study](study.md). Each uses a different evaluation population or assumption.

## What reproduced on release

Scoring the published model reproduced all eight event records and the complete aggregate score table. Retraining with the reference simulation outputs reproduced the archived holdout metrics and intervals. A separate run regenerated all 782 junction simulations from an empty cache. Pipe assignments, detector AUROC, credited event alarms, delays and false-alarm days matched. The new localizer yielded 26.98% search effort and 75.80% Top-1, compared with 27.45% and 75.92% for the published model. The recorded simulation arrays differ slightly between runs. The precise source of that numerical difference was not established. [Machine-readable verification](results/reproduction.json)

The 2.4 MiB [reference cache](../reference/junction_simulations.npz) contains junction identifiers, the configuration fingerprint, and simulated hourly pressure, flow and tank-level arrays for the baseline and reference leaks. The measured course sensor and label tables are supplied separately by the course.
