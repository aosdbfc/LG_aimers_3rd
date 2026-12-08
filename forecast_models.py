"""Seasonal reference forecasts and a direct multi-horizon CatBoost model."""

import numpy as np
import pandas as pd

from forecast_data import SEED

WEEK = 7
HISTORY_DAYS = 56


def seasonal_naive(history, metadata, dates):
    """Copy the last observed week into each forecast week."""
    return history[:, -WEEK:][:, np.arange(len(dates)) % WEEK]


def weekday_profile(history, metadata, dates):
    """Use four weeks of aligned weekdays to smooth day-of-week demand."""
    weekday_means = history[:, -28:].reshape(len(history), 4, WEEK).mean(axis=1)
    return weekday_means[:, np.arange(len(dates)) % WEEK]


def origin_features(history, metadata, dates):
    """All volume statistics end before the first forecast date."""
    if history.shape[1] < HISTORY_DAYS:
        raise ValueError(f"CatBoost needs at least {HISTORY_DAYS} observed days")
    series_count = len(history)
    horizon = len(dates)
    values = {
        f"lag_{lag}": history[:, -lag] for lag in (1, 7, 14, 21, 28, 56)
    }
    for days in (7, 14, 28, 56):
        window = history[:, -days:]
        values[f"mean_{days}"] = window.mean(axis=1)
        values[f"zero_share_{days}"] = (window == 0).mean(axis=1)
    values["std_28"] = history[:, -28:].std(axis=1)

    frame = pd.DataFrame(
        {key: np.repeat(value, horizon) for key, value in values.items()}
    )
    frame["same_weekday_mean"] = weekday_profile(history, metadata, dates).ravel()
    frame["horizon"] = np.tile(np.arange(1, horizon + 1, dtype=np.int16), series_count)
    frame["weekday"] = np.tile(dates.dayofweek.to_numpy(), series_count)
    frame["month"] = np.tile(dates.month.to_numpy(), series_count)
    row_index = np.repeat(np.arange(series_count), horizon)
    for column in metadata:
        frame[column] = metadata[column].to_numpy(dtype=str)[row_index]
    return frame


def lagged_training(history, metadata, dates, horizon, max_rows=350_000):
    """Build historical-origin training rows without borrowing data from the prediction window."""
    stop = history.shape[1]
    start = max(HISTORY_DAYS, stop - horizon - 11 * WEEK)
    origins = sorted(range(stop - horizon, start - 1, -WEEK))
    if not origins:
        raise ValueError("Not enough observed days to train lagged model")
    products_per_origin = min(len(history), max_rows // (len(origins) * horizon))
    if products_per_origin < 1:
        raise ValueError("max_rows is too small for the training windows")

    rng = np.random.default_rng(SEED)
    features, targets = [], []
    for origin in origins:
        rows = np.sort(rng.choice(len(history), size=products_per_origin, replace=False))
        features.append(
            origin_features(history[rows, :origin], metadata.iloc[rows], dates[origin:origin + horizon])
        )
        targets.append(history[rows, origin:origin + horizon].ravel())
    return pd.concat(features, ignore_index=True), np.concatenate(targets)


def catboost_forecast(history, metadata, dates, *, iterations=220, max_rows=350_000):
    """Fit a single model for all lead times, using only past sales and known dates."""
    from catboost import CatBoostRegressor

    observed_dates = pd.date_range(
        end=dates[0] - pd.Timedelta(days=1), periods=history.shape[1], freq="D"
    )
    train_x, train_y = lagged_training(
        history, metadata, observed_dates, len(dates), max_rows=max_rows
    )
    model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=iterations,
        depth=6,
        learning_rate=0.06,
        cat_features=metadata.columns.tolist(),
        random_seed=SEED,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(train_x, np.log1p(train_y))
    parts = []
    for start in range(0, len(history), 4096):
        stop = start + 4096
        frame = origin_features(history[start:stop], metadata.iloc[start:stop], dates)
        log_sales = model.predict(frame, thread_count=4)
        parts.append(np.maximum(np.expm1(log_sales), 0).reshape(-1, len(dates)))
    return np.concatenate(parts)
