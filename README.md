# Detecting and localizing leaks in the L-Town water network

[![Scientific checks](https://github.com/123456Arshia/l-town-leak-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/123456Arshia/l-town-leak-detection/actions/workflows/tests.yml)

**Arshia Taghavinejad** · Introduction to Deep Learning, Amirkabir University of Technology · Autumn 2026

Can five-minute pressure, flow, tank-level and demand readings tell us **when** a leak is active and **which pipes** to inspect? This study combines hydraulic simulations of the 905-pipe L-Town benchmark with two multilayer perceptrons. One estimates leak probability. The second ranks ten clusters of pipes with similar pressure responses. The repository includes both fitted networks, their preprocessing, the training pipeline and event-level evidence. [Read the scientific study](docs/study.md) · [Explore the results](docs/results) · [Reproduce the experiments](docs/reproduction.md)

## What the models achieved

The final evaluation covers **32,256 five-minute readings** from September 11 through December 31, 2018, in the course simulation. The models and alarm settings were selected on development data. An earlier project revision had already reviewed the same holdout, so the scores are retrospective. [Selection protocol](docs/results/02_methods/protocol.json)

| Question | Retrospective holdout result |
|---|---:|
| How well did the detector rank active above inactive readings? | **0.901 AUROC** |
| How often did an event interval contain an alarm? | **8 of 8** |
| How long from labeled onset to the first credited alarm? | **50 minutes** median |
| How often did an eligible day contain a false alarm? | **2 of 12 days** |
| What fraction of pipes would a ranked search cover through the correct cluster? | **27.45%** of pipes on average |
| How often did the true cluster rank first at alarm times? | **75.92%**, averaged equally across events |

The eight intervals form two connected episodes. A single alarm can count for overlapping leaks. The two incipient leaks waited more than 35 hours for their first credited alarms. The figure shows how both model ranking and cluster size affect search effort. [Per-event scores](docs/results/03_selection/test_events.csv) · [Uncertainty and limitations](docs/study.md#transfer-and-uncertainty)

![Search effort on the eight holdout leak intervals, with each cluster’s minimum possible search effort marked](docs/figures/event_search_effort.png)

## Run the frozen models

From a fresh clone, run the following with Python 3.12. The example constructs a day of artificial inputs from the saved sensor schema and fitted medians. It exercises the same predictor used for the study.

```sh
git clone https://github.com/123456Arshia/l-town-leak-detection.git
cd l-town-leak-detection
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt

python examples/generate_demo.py demo-input
python code/predict.py demo-input demo-predictions.csv --strict
```

The prediction file has 288 timestamps, a leak probability (`p_leak`), a binary alarm (`alarm`) and ten cluster probabilities (`c0` through `c9`). To translate a cluster rank into pipe IDs, use the [pipe-to-cluster mapping](networks/clusters.csv). The example has no event labels.

For a full year of public sensor data, run the commands below. The public BattLeDIM scenario and the course simulation have different observations and leak schedules. Recomputing the table above requires the original course inputs. [Data provenance and preparation](docs/data.md)

```sh
python scripts/prepare_data.py public
python code/predict.py data/battledim_2018 data/battledim_2018_predictions.csv --strict
```

## How the experiment works

1. **Build pipe signatures.** Simulate leaks at 782 junctions with EPANET through WNTR. Combine endpoint pressure responses to approximate each pipe’s signature, then group the pipes into ten clusters. [Simulation and clustering code](code/leakml/hydraulics.py)
2. **Estimate normal pressure.** Fit ridge regression on healthy training readings using calendar cycles, tank level and demand. Build causal features from residual pressure and trailing summaries. [Feature construction](code/leakml/data.py)
3. **Train and select the pair.** Compare pressure features, window lengths and synthetic augmentation against a logistic-regression detector and a cosine-similarity ranker. Select detector settings and the localizer on the chronological development interval. [Training and model selection](code/scripts/04_train_and_select_models.py) · [Candidate scores](docs/results/02_methods/comparison.csv)
4. **Score alarms and rankings.** Apply a six-reading moving average to leak probability and require three successive readings at or above 0.97. Evaluate event coverage and delay, false alarms on eligible days, and ranked pipe-search effort. [Evaluation code](code/leakml/evaluate.py) · [Frozen-pair metrics](docs/results/03_selection/test_metrics.json)

## Data and citation

The course adapted the L-Town network from the BattLeDIM benchmark. The authors of the benchmark provide the public data through Zenodo. The course scenario, evaluation choices, model selection and fitted models are documented separately in this repository. [BattLeDIM dataset, Vrachimis et al. (2020)](https://doi.org/10.5281/zenodo.4017659) · [Software citation](CITATION.cff)
