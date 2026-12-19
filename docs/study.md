# Detecting and localizing leaks in L-Town

Two multilayer perceptrons use five-minute sensor readings to estimate whether a leak is active and rank the clusters of pipes to inspect. On the retrospective 2018 course holdout, the detector achieved an AUROC of **0.9015**. All eight recorded leak intervals contained an alarm. Several leaks were active together, and those eight intervals formed just **two non-overlapping episodes**. The score therefore measures alarm coverage of known intervals and gives limited evidence about the ability to distinguish new leaks during an ongoing incident.

## Data and experiment

The course dataset contains 105,120 readings from 33 pressure sensors, three flow meters, one tank-level sensor and 82 demand meters. It includes 13 abrupt and seven incipient leaks. Start and end timestamps define each active interval, including early stages of incipient leaks with zero recorded flow. The course uses the L-Town layout associated with BattLeDIM and its own sensor series and leak events. [Data audit](results/01_problem/data_audit.json)

| 2018 interval | Five-minute readings used in the split | Recorded leak intervals | Use |
|---|---:|---:|---|
| Jan 1–Jun 14 | 47,520 | 9 | Baseline calibration and sampled fitting |
| Jun 16–Sep 9 | 24,768 | 3 | Epoch, model and alarm selection |
| Sep 11–Dec 31 | 32,256 | 8 | Retrospective scoring |

The split boundaries were chosen using event times to keep whole events together. June 15 and September 10 provide 24 hours of history before scoring starts. Only training rows contributed to fitted preprocessing, including the 11,811 labeled healthy rows used to fit a ridge regression for expected pressure from calendar cycles, tank level and demand. The predictor uses current and past signals. The original feature audit checked that perturbing future readings left earlier features unchanged. The final pair retained its development-selected weights and alarm settings. An earlier project revision had already examined this holdout. [Selection protocol](results/02_methods/protocol.json) · [Feature audit](results/02_methods/feature_audit.json)

## From pressure signatures to alarms

A hydraulic simulation applied a reference leak at each of 782 junctions. For each pipe, averaging the available endpoint responses approximated the pressure change due to a leak. K-means grouped the normalized signatures of 903 pipes, with a separate cluster for the two near-zero pressure signatures. Among 10, 15 and 20 total clusters, 10 gave the highest silhouette (0.539). The largest cluster contains 302 of the network's 905 pipes. [Clustering comparison](results/01_problem/clustering_candidates.csv) · [Cluster sizes and coverage](results/01_problem/cluster_summary.csv)

Both networks use fully connected ReLU layers of 64 and 32 units. The detector uses 148 features, including pressure residuals and their six-hour summaries, calendar terms, flow, level and aggregate demand. It learned from 15-minute training samples with increased weight on healthy pump-on and high-inflow conditions. At inference, a six-reading trailing mean of the leak probability must reach 0.97 on three successive five-minute readings to trigger an alarm. The localizer uses 140 features and ten output classes. Its training combined observed events with simulated leak responses superimposed on 240 healthy 72-hour training segments. [Alarm settings](results/02_methods/alarm_policy.json) · [Feature audit](results/02_methods/feature_audit.json)

The logistic-detector/cosine-ranker baseline achieved 0.712 development AUROC and 0.410 oracle search effort. The six initial MLP pairs compared raw and residual pressure, 1/6/24-hour windows, auxiliary inputs and simulation augmentation. The augmented six-hour localizer had the lowest development oracle search effort (0.250). For this selection metric, every active reading contributes a ranking. The separately fitted detector challenger reduced development false-alarm days from four to two against the recalibrated incumbent while retaining an alarm within each of the three development events. Choosing among candidate networks, epochs and alarm settings on three events makes the development scores sensitive to this particular split. [Candidate comparison](results/02_methods/comparison.csv) · [Alarm comparison](results/02_methods/alarm_policy.json)

![Development comparison. The weighted 15-minute detector achieved 0.819 AUROC. The augmented six-hour localizer had 0.250 oracle search effort.](figures/model_comparison.png)

## Results from the selected pair

| Metric | Development | Retrospective holdout |
|---|---:|---:|
| Readings with an active leak | 85.32% | 90.26% |
| AUROC | 0.8188 | 0.9015 |
| Average precision | 0.9646 | 0.9884 |
| Events with an alarm | 3/3 | 8/8 |
| Median time from labeled onset to first alarm | 34 h 5 min | 50 min |
| Days with a false alarm / eligible days | 2/12 | 2/12 |
| Mean pipe-search effort | 19.93% | 27.45% |
| True cluster ranked first, averaged across events | 86.83% | 75.92% |

A constant score would achieve average precision equal to prevalence, 0.9026 on the holdout. A day enters the false-alarm denominator if it contains at least one reading with no active leak outside the inclusive 24-hour post-repair exclusion. The 12 eligible holdout days cover 2,854 eligible readings. The holdout spanned 112 calendar days. [Frozen-pair results](results/03_selection/final_summary.json)

For each alarm during a labeled event, *pipe-search effort* counts the fraction of pipes in the ranked clusters through and including the true cluster. *Top-1* records whether the true cluster ranks first. Scores are averaged within each event and then equally across events. A missed event receives effort 1 and Top-1 0. The 27.45% represents a model-based inspection workload. Actual field visits and repairs were outside the experiment.

![Holdout search effort by event, with the minimum effort set by each event’s true cluster size](figures/event_search_effort.png)

The two incipient holdout leaks, L13 and L19, waited 47 h 25 min and 35 h 25 min for their first credited alarm. L16 and L17 belonged to the same 70-pipe cluster, yet the localizer ranked it first on 100% and 0.08% of their respective alarm readings. Both overlapped L13. The final interval, L20, ends at the last recorded timestamp while the leak is still active. Its score covers the available readings, and the repair time is unknown. Four other events fell in the 302-pipe cluster, where even a correct first choice requires searching one-third of the pipes under this scoring convention. [Holdout event records](results/03_selection/test_events.csv) · [Cluster sizes](results/01_problem/cluster_summary.csv)

## Transfer and uncertainty

For 19 of the 20 recorded leaks, the cosine similarity between the observed pressure change and the simulated response of the known pipe reached 0.5. L14 had a negative cosine (−0.17). This retrospective check used the labeled pipe and healthy reference readings on either side of the event. Six events lacked enough isolated readings and required windows that included concurrent leaks. These conditions limit what signature agreement can establish about live identification. [Per-event signature checks](results/04_assumption/signature_consistency.csv)

A separate localizer trained on synthetic positive examples used healthy labeled training backgrounds. When given the active intervals, it achieved 73.64% Top-1 and 22.56% search effort across all 20 recorded events. On the eight holdout events the corresponding figures were 71.95% and 26.10%. These are localization-only diagnostics. They depend on supplied event timing and on the endpoint and leak-size approximations in the simulator. Nine of the ten clusters had a recorded leak. One holdout cluster had no observed positive example in training. [Synthetic transfer results](results/04_assumption/synthetic_only_metrics.json) · [Hydraulic assumptions](results/01_problem/hydraulic_summary.json)

Relative to the previous project revision, holdout median delay fell from 2 h 55 min to 50 min, while false-alarm days rose from zero to two and AUROC fell from 0.924 to 0.901. The 95% bootstrap intervals for the final pair were 0.843–0.939 for AUROC and 0.192–0.337 for search effort. These use 200 resamples of calendar days or event records with predictions held fixed. Long leaks span days, overlapping events share alarms, and the resampling omits training and model-selection variability. [Previous revision](results/05_preparation/previous_release_reference.json) · [Interval estimates](results/03_selection/test_intervals.json)

For illustration, assume independent events with a common detection probability. With an alarm credited in each of eight intervals, the two-sided 95% Clopper–Pearson interval for that probability is 0.631–1.000. Multiplying by 20 gives 12.61–20.00 for the **expected number of detections** across 20 comparable events. A future observed count has additional sampling variation. Shared alarms weaken the independence assumption, so the nominal coverage may be unreliable here. Hidden-test performance and transfer to an operating utility remain unmeasured. [Forecast assumptions](results/05_preparation/performance_forecast.json)

The release verification reproduced the holdout table from the frozen model and from a refit using the archived hydraulic responses. Recomputing all junction simulations preserved the detector results and changed mean localizer search effort from 27.45% to 26.98%. [Reproduction details](reproduction.md#what-reproduced-on-release)
