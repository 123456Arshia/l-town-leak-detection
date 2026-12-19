"""Strict loading and causal features for the supplied water-network dataset.

Only ``load_data(..., training=True)`` opens truth files. ``transform`` and
``pressure_baseline_prediction`` use sensor tables exclusively. Fit the normal
pressure baseline once on normal TRAIN rows, then reuse the fitted object.
"""

from __future__ import annotations

import csv
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# The first day of development and holdout supplies feature history before scoring.
TRAIN_END = pd.Timestamp("2018-06-15")
TEST_BOUNDARY = pd.Timestamp("2018-09-10")
DEV_START = TRAIN_END + pd.Timedelta(days=1)
TEST_START = TEST_BOUNDARY + pd.Timedelta(days=1)

SIGNAL_FILES = {
    "pressures": "pressures_m.csv",
    "flows": "flows_m3h.csv",
    "levels": "levels_m.csv",
    "demands": "demands_Lh.csv",
}
UNITS = {"pressures": "m", "flows": "m3/h", "levels": "m", "demands": "L/h",
         "leak_flows": "m3/h", "total_leak_m3h": "m3/h", "diameter_m": "m"}
CALENDAR_NAMES = [f"calendar_{kind}_{k}" for k in (1, 2, 3)
                  for kind in ("day_sin", "day_cos")] + [
                      "calendar_week_sin", "calendar_week_cos"]


def _read_series(path: Path) -> pd.DataFrame:
    # pandas normally mangles duplicate column names; catch the source error.
    with path.open(newline="", encoding="utf-8-sig") as stream:
        header = next(csv.reader(stream))
    if len(header) != len(set(header)):
        raise ValueError(f"Duplicate column name in {path.name}")
    frame = pd.read_csv(path, index_col=0)
    frame.index = pd.to_datetime(frame.index, errors="raise")
    frame.index.name = "Timestamp"
    return frame


def _validate_frames(frames: dict[str, pd.DataFrame]) -> tuple[pd.DatetimeIndex, float | None]:
    reference = None
    step = None
    for key, frame in frames.items():
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError(f"{key}: expected a nonempty DataFrame")
        idx = frame.index
        if not isinstance(idx, pd.DatetimeIndex) or idx.hasnans:
            raise ValueError(f"{key}: invalid datetime index")
        if idx.has_duplicates or not idx.is_monotonic_increasing:
            raise ValueError(f"{key}: timestamps must be sorted and unique")
        if frame.columns.has_duplicates:
            raise ValueError(f"{key}: duplicate sensor columns")
        if reference is None:
            reference = idx
            if len(idx) > 1:
                # Unit-safe: pandas 3 may parse these timestamps at microsecond
                # resolution, so the raw asi8 integers must not be assumed to be
                # nanoseconds. Timedelta.total_seconds() is correct for any unit.
                gaps = (idx[1:] - idx[:-1]).total_seconds().to_numpy(dtype=np.float64)
                if not np.all(gaps == gaps[0]) or gaps[0] <= 0:
                    raise ValueError(f"{key}: irregular cadence or missing timestamps")
                step = float(gaps[0])
        elif not idx.equals(reference):
            raise ValueError(f"{key}: timestamps differ from the other signal tables")
        try:
            values = frame.to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key}: signals must be numeric") from exc
        if not np.isfinite(values).all():
            raise ValueError(f"{key}: missing or non-finite values; no silent imputation")
    if reference is None:
        raise ValueError("No signal tables supplied")
    return reference, step


def _repair_signals(
    key: str, frame: pd.DataFrame, repair_log: list, defaults: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Fill from earlier readings or a fitted default at the start of a sensor series."""
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=np.float64)
    bad = ~np.isfinite(values)
    if not bad.any():
        return numeric
    per_column = {str(col): int(n) for col, n in zip(frame.columns, bad.sum(axis=0)) if n}
    filled = numeric.mask(bad).ffill()
    leading_values = int(filled.isna().to_numpy().sum())
    if leading_values:
        if defaults is not None:
            filled = filled.fillna(defaults)
        missing_defaults = filled.columns[filled.isna().any()].tolist()
        if missing_defaults:
            raise ValueError(
                f"{key}: leading missing or non-finite values need fitted training defaults "
                f"for sensors {missing_defaults}"
            )
    repair_log.append({
        "table": key, "action": "filled_non_finite_values",
        "filled_values": int(bad.sum()), "rows_affected": int(bad.any(axis=1).sum()),
        "columns": per_column, "leading_values": leading_values,
        "method": "forward fill with fitted training defaults for leading gaps",
    })
    warnings.warn(f"{key}: filled {int(bad.sum())} missing/non-finite values in "
                  f"{len(per_column)} column(s); see the repair log", stacklevel=3)
    return filled


def conform_columns(
    data: dict, expected: dict[str, list[str]], repair_log: list | None = None, *, strict: bool = False,
) -> dict:
    """Reorder sensor columns to the fitted schema when only their order differs.

    Strict mode rejects reordered columns. A missing or renamed sensor is
    left for ``FeatureBuilder`` to reject in either mode.
    """
    out = dict(data)
    for key, columns in expected.items():
        if key not in data:
            continue
        actual = list(data[key].columns)
        if actual != columns and len(actual) == len(columns) and set(actual) == set(columns):
            if strict:
                raise ValueError(f"{key}: sensor column order differs from the fitted schema")
            out[key] = data[key].loc[:, columns]
            if repair_log is not None:
                repair_log.append({"table": key, "action": "reordered_columns_to_fitted_schema"})
            warnings.warn(f"{key}: sensor columns were reordered to the fitted schema", stacklevel=2)
    return out


def load_data(folder: str | Path, training: bool = False,
              repair_log: list | None = None, *,
              imputation_values: dict[str, dict[str, float]] | None = None) -> dict[str, pd.DataFrame]:
    """Load four signal tables, optionally adding training/evaluation truth.

    ``folder`` may be the data folder or its parent. Rows are required to be
    sorted, unique, regular and aligned; sensor columns retain source order.
    No truth file is even opened when ``training=False``.

    When ``repair_log`` is a list, non-finite sensor values are filled from
    earlier readings. Leading gaps require ``imputation_values`` obtained from
    training data. Training always loads strictly. Missing timestamps and
    irregular cadence are never repaired.
    """
    folder = Path(folder)
    if (folder / "historical_2018").is_dir():
        folder = folder / "historical_2018"
    result = {key: _read_series(folder / name) for key, name in SIGNAL_FILES.items()}
    if repair_log is not None and not training:
        defaults = imputation_values or {}
        result = {key: _repair_signals(key, frame, repair_log, defaults.get(key))
                  for key, frame in result.items()}
    _validate_frames(result)
    if training:
        result["labels"] = _read_series(folder / "labels.csv")
        result["leak_flows"] = _read_series(folder / "leak_flows_m3h.csv")
        _validate_frames({k: v for k, v in result.items() if k != "leaks"})
        required = {"leak_active", "n_active", "total_leak_m3h"}
        if not required.issubset(result["labels"].columns):
            raise ValueError(f"labels.csv must contain {sorted(required)}")
        if not result["labels"]["leak_active"].isin([0, 1]).all():
            raise ValueError("leak_active must be binary")
        result["leaks"] = pd.read_csv(folder / "leaks.csv")
        for column in ("start", "peak", "end"):
            result["leaks"][column] = pd.to_datetime(result["leaks"][column], errors="raise")
        if result["leaks"].isna().any().any():
            raise ValueError("leaks.csv contains missing values")
        if result["leaks"]["leak_id"].duplicated().any():
            raise ValueError("leaks.csv contains duplicate leak IDs")
    return result


def _calendar(index: pd.DatetimeIndex) -> np.ndarray:
    seconds = index.hour.to_numpy() * 3600 + index.minute.to_numpy() * 60 + index.second.to_numpy()
    day = seconds / 86400.0
    week = (index.dayofweek.to_numpy() + day) / 7.0
    columns = []
    for harmonic in (1, 2, 3):
        angle = 2 * np.pi * harmonic * day
        columns.extend([np.sin(angle), np.cos(angle)])
    columns.extend([np.sin(2 * np.pi * week), np.cos(2 * np.pi * week)])
    return np.column_stack(columns)


class FeatureBuilder:
    """Causal pressure features and an optional train-only normal baseline.

    Features are current pressure, trailing mean/std, one-hour difference,
    and eight time cycles. Residual mode substitutes pressure minus a Ridge
    normal-pressure prediction. Auxiliary mode adds current/trailing flow,
    current tank level and summed AMR demand (converted from L/h to m3/h).

    History is taken only from the supplied table. For deployment, pass enough
    preceding signal history when scoring a new batch; the first rows otherwise
    use expanding means/stds and zero unavailable one-hour differences.
    """

    def __init__(self, window_hours: float = 1, mode: str = "raw", auxiliary: bool = False):
        if not 0 < float(window_hours) <= 24:
            raise ValueError("window_hours must be greater than zero and at most 24")
        if mode not in {"raw", "residual"}:
            raise ValueError("mode must be raw or residual")
        self.window_hours = float(window_hours)
        self.mode = mode
        self.auxiliary = bool(auxiliary)

    def _signals(self, data: dict) -> tuple[pd.DatetimeIndex, float | None]:
        missing = set(SIGNAL_FILES) - set(data)
        if missing:
            raise ValueError(f"Missing signal tables: {sorted(missing)}")
        return _validate_frames({key: data[key] for key in SIGNAL_FILES})

    def _check_schema(self, data: dict) -> pd.DatetimeIndex:
        if not hasattr(self, "baseline_model_"):
            raise RuntimeError("FeatureBuilder.fit must run before transform")
        idx, step = self._signals(data)
        if step is not None and not np.isclose(step, self.cadence_seconds_):
            raise ValueError(f"Cadence changed: fitted {self.cadence_seconds_} s, received {step} s")
        for key, expected in self.input_columns_.items():
            actual = list(data[key].columns)
            if actual != expected:
                raise ValueError(f"{key}: sensor column names/order differ from the fitted schema")
        return idx

    @staticmethod
    def _baseline_inputs(data: dict) -> np.ndarray:
        # Inflow is deliberately excluded: a leak itself can raise total inflow.
        return np.column_stack([
            _calendar(data["pressures"].index),
            data["levels"].to_numpy(dtype=np.float64),
            data["demands"].to_numpy(dtype=np.float64) / 1000.0,
        ])

    def fit(self, data: dict, train_mask) -> "FeatureBuilder":
        idx, step = self._signals(data)
        if step is None:
            raise ValueError("At least two timestamps are required to fit")
        if isinstance(train_mask, pd.Series) and not train_mask.index.equals(idx):
            raise ValueError("train_mask index does not match the signals")
        mask = np.asarray(train_mask)
        if mask.shape != (len(idx),) or mask.dtype.kind != "b":
            raise ValueError("train_mask must be a boolean vector aligned with signal timestamps")
        if "labels" not in data or not data["labels"].index.equals(idx):
            raise ValueError("Baseline fitting requires aligned labels from training=True")
        labels = data["labels"]["leak_active"].to_numpy()
        if not np.isin(labels, [0, 1]).all():
            raise ValueError("leak_active must be binary")
        normal = mask & (labels == 0)
        if normal.sum() < 10:
            raise ValueError("At least ten normal TRAIN rows are required for the baseline")
        window_steps = self.window_hours * 3600 / step
        delta_steps = 3600 / step
        if not np.isclose(window_steps, round(window_steps)) or not np.isclose(delta_steps, round(delta_steps)):
            raise ValueError("The window and one-hour difference must be exact multiples of the cadence")
        self.cadence_seconds_ = step
        self.window_steps_ = int(round(window_steps))
        self.delta_steps_ = int(round(delta_steps))
        self.input_columns_ = {key: list(data[key].columns) for key in SIGNAL_FILES}
        self.pressure_columns_ = list(data["pressures"].columns)
        self.baseline_feature_names_ = CALENDAR_NAMES + [
            f"level_{col}_m" for col in data["levels"].columns] + [
            f"amr_{col}_m3h" for col in data["demands"].columns]
        normal_data = {key: data[key].loc[normal] for key in SIGNAL_FILES}
        self.imputation_values_ = {
            key: frame.astype(np.float64).median().to_dict() for key, frame in normal_data.items()
        }
        baseline_x = self._baseline_inputs(normal_data)
        baseline_y = data["pressures"].to_numpy(dtype=np.float64)[normal]
        self.baseline_model_ = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        self.baseline_model_.fit(baseline_x, baseline_y)
        residual = baseline_y - self.baseline_model_.predict(baseline_x)
        self.baseline_rmse_ = np.sqrt(np.mean(residual ** 2, axis=0))
        med = np.median(residual, axis=0)
        self.noise_scale_ = np.maximum(1.4826 * np.median(np.abs(residual - med), axis=0), 0.01)
        self.baseline_report_ = {
            "fit_rows": int(normal.sum()), "train_rows": int(mask.sum()),
            "first_normal_train_timestamp": idx[normal][0].isoformat(),
            "last_normal_train_timestamp": idx[normal][-1].isoformat(),
            "fit_scope": "Normal TRAIN rows only; no DEV/TEST labels or observations fitted",
            "inference_gap_initialization": "Per-sensor medians on healthy TRAIN rows",
            "estimator": "StandardScaler + multi-output Ridge(alpha=10.0)",
            "predictors": self.baseline_feature_names_,
            "excluded_predictors": ["measured inflow", "leak labels", "leak flows", "future readings"],
            "rmse_scope": "In-sample normal TRAIN calibration; not held-out performance",
            "rmse_m_by_sensor": dict(zip(self.pressure_columns_, self.baseline_rmse_.tolist())),
            "residual_scale_m_by_sensor": dict(zip(self.pressure_columns_, self.noise_scale_.tolist())),
            "residual_scale_definition": "max(1.4826 * residual MAD, 0.01 m); not calibrated sensor noise",
        }
        prefix = "pressure" if self.mode == "raw" else "residual"
        self.feature_names_ = [f"{prefix}_{col}_{kind}" for kind in (
            "current_m", "trailing_mean_m", "trailing_std_m", "difference_1h_m")
            for col in self.pressure_columns_] + CALENDAR_NAMES.copy()
        if self.auxiliary:
            self.feature_names_ += [f"flow_{col}_{kind}_m3h" for kind in ("current", "trailing_mean")
                                    for col in self.input_columns_["flows"]]
            self.feature_names_ += [f"level_{col}_current_m" for col in self.input_columns_["levels"]]
            self.feature_names_.append("amr_total_current_m3h")
        self.n_features_out_ = len(self.feature_names_)
        return self

    def pressure_baseline_prediction(self, data: dict) -> np.ndarray:
        """Return normal-pressure predictions [timestamp, fitted sensor] in m."""
        self._check_schema(data)
        return self.baseline_model_.predict(self._baseline_inputs(data)).astype(np.float32)

    def transform(self, data: dict) -> np.ndarray:
        """Return float32 features, one row per supplied timestamp, with no truth access."""
        idx = self._check_schema(data)
        pressure = data["pressures"].to_numpy(dtype=np.float64)
        if self.mode == "residual":
            pressure = pressure - self.baseline_model_.predict(self._baseline_inputs(data))
        frame = pd.DataFrame(pressure, index=idx, columns=self.pressure_columns_)
        rolling = frame.rolling(self.window_steps_, min_periods=1)
        delta = np.zeros_like(pressure)
        if len(pressure) > self.delta_steps_:
            delta[self.delta_steps_:] = pressure[self.delta_steps_:] - pressure[:-self.delta_steps_]
        features = [pressure, rolling.mean().to_numpy(), rolling.std(ddof=0).to_numpy(), delta, _calendar(idx)]
        if self.auxiliary:
            features.extend([
                data["flows"].to_numpy(dtype=np.float64),
                data["flows"].rolling(self.window_steps_, min_periods=1).mean().to_numpy(),
                data["levels"].to_numpy(dtype=np.float64),
                data["demands"].sum(axis=1).to_numpy(dtype=np.float64)[:, None] / 1000.0,
            ])
        result = np.column_stack(features).astype(np.float32)
        if result.shape[1] != self.n_features_out_ or not np.isfinite(result).all():
            raise ValueError("Invalid generated feature matrix")
        return result

    def fit_transform(self, data: dict, train_mask) -> np.ndarray:
        return self.fit(data, train_mask).transform(data)
