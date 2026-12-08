"""Load the DACON wide-format sales panel and evaluate fixed forecast origins."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import re

import numpy as np
import pandas as pd

HORIZON = 21
SEED = 42
PHASE_END = {"236129": "2023-04-04", "236156": "2023-04-24"}
CATEGORY = "대분류"
STATIC_FEATURES = ["대분류", "중분류", "소분류", "브랜드", "쇼핑몰"]
DATE_HEADER = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class SalesPanel:
    history: np.ndarray
    dates: pd.DatetimeIndex
    metadata: pd.DataFrame
    sample: pd.DataFrame
    submission_order: np.ndarray
    forecast_dates: pd.DatetimeIndex
    phase: str


def identifiers(frame, filename):
    if "ID" not in frame:
        raise ValueError(f"{filename} must contain ID")
    ids = frame["ID"].str.strip()
    if ids.isna().any() or ids.eq("").any():
        raise ValueError(f"{filename} has missing IDs")
    # The online contest permits numeric IDs with or without left zero-padding.
    keys = ids.str.replace(r"^0+(?=[0-9]+$)", "", regex=True)
    if not keys.is_unique:
        raise ValueError(f"{filename} contains duplicate IDs")
    return pd.Index(keys)


def date_columns(frame):
    return sorted(name for name in frame.columns if DATE_HEADER.fullmatch(name))


def load_panel(data_dir, phase):
    data_dir = Path(data_dir)
    if phase not in PHASE_END:
        raise ValueError(f"Unknown competition phase: {phase}")
    train = pd.read_csv(data_dir / "train.csv", dtype={"ID": "string"}, encoding="utf-8-sig")
    sample = pd.read_csv(
        data_dir / "sample_submission.csv", dtype={"ID": "string"}, encoding="utf-8-sig"
    )
    train_ids = identifiers(train, "train.csv")
    sample_ids = identifiers(sample, "sample_submission.csv")
    positions = train_ids.get_indexer(sample_ids)
    if train.empty or len(train_ids) != len(sample_ids) or (positions < 0).any():
        raise ValueError("Train and submission template must contain the same unique IDs")

    dates = pd.date_range("2022-01-01", PHASE_END[phase], freq="D")
    forecast_dates = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=HORIZON, freq="D")
    train_columns = dates.strftime("%Y-%m-%d").tolist()
    forecast_columns = forecast_dates.strftime("%Y-%m-%d").tolist()
    if date_columns(train) != train_columns or date_columns(sample) != forecast_columns:
        raise ValueError(f"Date columns do not match the published schedule for {phase}")
    if set(sample.columns) != {"ID", *forecast_columns}:
        raise ValueError("Expected ID and the forecast dates in sample_submission.csv")

    static = [name for name in STATIC_FEATURES if name != "쇼핑몰" or phase == "236156"]
    missing = [name for name in ("제품", *static) if name not in train]
    if missing:
        raise ValueError(f"Missing metadata for {phase}: {', '.join(missing)}")
    metadata = train[static].astype("string").fillna("__missing__")
    history = train[train_columns].to_numpy(dtype=np.float32, copy=True)
    if not np.isfinite(history).all() or (history < 0).any():
        raise ValueError("Sales must be nonnegative and finite")
    return SalesPanel(history, dates, metadata, sample, positions, forecast_dates, phase)


def rolling_origins(total_days, folds=3):
    """Three adjacent, non-overlapping 21-day validation windows by default."""
    first = total_days - HORIZON * folds
    if folds < 1 or first < HORIZON:
        raise ValueError("Insufficient history for the requested validation windows")
    return range(first, total_days, HORIZON)


def submission_counts(forecast, expected_shape):
    forecast = np.asarray(forecast, dtype=np.float64)
    if forecast.shape != expected_shape or not np.isfinite(forecast).all():
        raise ValueError(f"Expected finite forecast with shape {expected_shape}")
    rounded = np.rint(np.maximum(forecast, 0))
    if (rounded >= 2**63).any():
        raise ValueError("Forecast exceeds the supported integer range")
    return rounded.astype(np.int64)


def psfa_by_category(actual, forecast, categories):
    """Local implementation of the public formula. Zero-actual category-days have zero error."""
    actual = np.asarray(actual, dtype=np.float64)
    forecast = np.asarray(forecast, dtype=np.float64)
    categories = np.asarray(categories)
    if (
        actual.ndim != 2
        or not all(actual.shape)
        or actual.shape != forecast.shape
        or categories.shape != (actual.shape[0],)
        or not np.isfinite(actual).all()
        or not np.isfinite(forecast).all()
        or (actual < 0).any()
        or (forecast < 0).any()
    ):
        raise ValueError("PSFA needs aligned, finite, nonnegative product-by-day arrays")

    scores = {}
    for category in np.unique(categories):
        index = categories == category
        observed = actual[index]
        predicted = forecast[index]
        scale = np.maximum(observed, predicted)
        relative_error = np.divide(
            np.abs(observed - predicted), scale, out=np.zeros_like(observed), where=scale > 0
        )
        volume = observed.sum(axis=0)
        weighted_error = np.divide(
            (relative_error * observed).sum(axis=0),
            volume,
            out=np.zeros_like(volume),
            where=volume > 0,
        )
        scores[str(category)] = float(1.0 - weighted_error.mean())
    return scores


def score_forecast(actual, forecast, categories):
    counts = submission_counts(forecast, actual.shape)
    group_scores = psfa_by_category(actual, counts, categories)
    observed = actual.astype(np.float64, copy=False)
    error = counts - observed
    positive = observed > 0
    zero_sales = observed == 0
    week_scores = {}
    for start in range(0, actual.shape[1], 7):
        week = slice(start, start + 7)
        category_scores = psfa_by_category(actual[:, week], counts[:, week], categories)
        week_scores[f"week_{start // 7 + 1}"] = float(np.mean(list(category_scores.values())))

    return {
        "psfa_local": float(np.mean(list(group_scores.values()))),
        "mae": float(np.abs(error).mean()),
        "bias_units": float(error.mean()),
        "underprediction_rate_on_positive_sales": (
            float((error[positive] < 0).mean()) if positive.any() else None
        ),
        "psfa_by_category": group_scores,
        "psfa_by_week": week_scores,
        "positive_prediction_rate_on_zero_sales": (
            float((counts[zero_sales] > 0).mean()) if zero_sales.any() else None
        ),
    }


def forecast_at(panel, forecaster, origin, forecast_dates):
    """The forecaster receives sales only through the day before its forecast window."""
    start = perf_counter()
    prediction = forecaster(panel.history[:, :origin], panel.metadata, forecast_dates)
    seconds = perf_counter() - start
    forecast = np.asarray(prediction)
    expected = (len(panel.metadata), len(forecast_dates))
    if forecast.shape != expected or not np.isfinite(forecast).all():
        raise ValueError(f"Invalid forecast at {forecast_dates[0].date()}: expected {expected}")
    return forecast, seconds


def validation_row(panel, model_name, origin, forecast, seconds):
    dates = panel.dates[origin:origin + HORIZON]
    result = score_forecast(
        panel.history[:, origin:origin + HORIZON], forecast, panel.metadata[CATEGORY]
    )
    return {
        "model": model_name,
        "phase": panel.phase,
        "train_end": panel.dates[origin - 1].strftime("%Y-%m-%d"),
        "validation_start": dates[0].strftime("%Y-%m-%d"),
        "validation_end": dates[-1].strftime("%Y-%m-%d"),
        "fit_and_forecast_seconds": round(seconds, 3),
        **result,
    }


def validate_models(panel, models, folds=3):
    rows = []
    for origin in rolling_origins(len(panel.dates), folds):
        dates = panel.dates[origin:origin + HORIZON]
        for name, forecaster in models.items():
            predicted, seconds = forecast_at(panel, forecaster, origin, dates)
            rows.append(validation_row(panel, name, origin, predicted, seconds))
    return pd.DataFrame(rows)


def save_submission(panel, forecast, output_path):
    counts = submission_counts(forecast, (len(panel.history), HORIZON))
    values = pd.DataFrame(
        counts[panel.submission_order],
        columns=panel.forecast_dates.strftime("%Y-%m-%d"),
    )
    values.insert(0, "ID", panel.sample["ID"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    values[panel.sample.columns].to_csv(output_path, index=False, encoding="utf-8")
