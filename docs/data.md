# Data and reproducibility

The published holdout results use a course simulation of L-TOWN during 2018. The project also accepts the public BattLeDIM 2018 SCADA recordings for inference. Both cover 105,120 five-minute timestamps from January 1 at 00:00 through December 31 at 23:55. Each supplies 33 pressure sensors (m), three flow meters (m³/h), one tank level (m) and 82 demand meters (L/h). The event schedules and measurements differ.

## Prepare the course scenario

From the repository root, pass the extracted course directory or the original ZIP to the preparation script. Choose one command according to the file you have.

```sh
python scripts/prepare_data.py course "/path/to/DL_P1"
python scripts/prepare_data.py course "/path/to/DL_P1.zip"
```

The script checks the SHA-256 of each input against the files used in the original project. It installs the following files. Repeating a successful preparation verifies the existing files. A different file at a destination path raises an error.

| Destination | Contents |
| --- | --- |
| `data/historical_2018/pressures_m.csv`, `flows_m3h.csv`, `levels_m.csv`, `demands_Lh.csv` | Measured signals used at inference |
| `data/historical_2018/labels.csv` | Binary leak activity, active leak count and total leak flow at each timestamp |
| `data/historical_2018/leaks.csv` | The 20 course events with pipe IDs, timing, diameters and peak flows |
| `data/historical_2018/leak_flows_m3h.csv` | Individual leak flow series for the 20 affected pipes |
| `networks/L-TOWN_Model.inp` | Course EPANET model used to generate hydraulic signatures |

To verify the frozen holdout scores, pass the directory containing the seven course CSVs to `python scripts/verify_holdout.py /path/to/historical_2018`. The checker uses the published model and pipe assignments. Rebuilding the hydraulic signatures also requires the course EPANET model. Inference alone reads only the four sensor tables.

## Run inference on public data

The public preparation downloads four 2018 SCADA files (about 86 MB total) directly from Zenodo record 4017659. It verifies the checksums published with that record, converts the semicolon delimiters and decimal commas, and orders the flow columns as `PUMP_1`, `p227`, `p235` to match the fitted model. The resulting CSVs preserve the original timestamps, precision and units.

```sh
python scripts/prepare_data.py public
python code/predict.py data/battledim_2018 data/battledim_2018_predictions.csv
```

To use a previously downloaded copy, point `--source-dir` at the directory containing `2018_SCADA_Pressures.csv`, `2018_SCADA_Flows.csv`, `2018_SCADA_Levels.csv` and `2018_SCADA_Demands.csv`.

```sh
python scripts/prepare_data.py public --source-dir "/path/to/zenodo-files"
```

Both preparation modes accept `--output-root /path/to/project` after the mode name. Their defaults write under the repository root. Data preparation uses the Python standard library (Python 3.11+).

## How the scenarios differ

A comparison across the full year aligned columns by sensor ID and rows by timestamp. Although the timestamp and sensor sets match, **3,196,050 of 3,468,960 pressure readings differ**. Flow, demand and tank-level readings also differ. The public `2018_Leakages.csv` contains 14 pipe IDs, all distinct from the 20 in the course event table. The public nominal INP identifies itself as L-TOWN v1.2, while the course INP identifies v1.1.

Pairing official public observations with course labels would assign truth from a different simulation. The public workflow yields predictions for inspection. The reported AUROC, event alarm coverage and localization scores apply to the course holdout. The original BattLeDIM competition used 2018 as history and 2019 for evaluation. [Competition data description](https://battledim.ucy.ac.cy/?page_id=33)

The public data are credited to Stelios G. Vrachimis and coauthors (2020), *Dataset of BattLeDIM: Battle of the Leakage Detection and Isolation Methods*, published under CC BY 4.0. [Zenodo record and file checksums](https://zenodo.org/records/4017659) · [Dataset license](https://creativecommons.org/licenses/by/4.0/)
