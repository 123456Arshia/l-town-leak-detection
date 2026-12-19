# Implementation guide

The [reproduction guide](../docs/reproduction.md) gives commands for inference, holdout verification and complete retraining. The numbered [scripts](scripts/) run the experiment in order. Their reusable components are in [leakml](leakml/).

| Module | Responsibility |
|---|---|
| [data.py](leakml/data.py) | Validate timestamps, align sensor channels, fit the healthy-pressure baseline and build trailing features. |
| [hydraulics.py](leakml/hydraulics.py) | Simulate junction leaks with EPANET, derive pipe signatures and cluster pipes by pressure response. |
| [augment.py](leakml/augment.py) | Generate synthetic leak segments for the localization experiments. |
| [learning.py](leakml/learning.py) | Construct event-weighted training examples, fit classifiers and select alarm policies. |
| [evaluate.py](leakml/evaluate.py) | Calculate row-level, event-level and eligible-day metrics and conditional uncertainty intervals. |
| [predictor.py](leakml/predictor.py) | Apply the fitted preprocessing, neural networks and alarm rule to sensor data. |
