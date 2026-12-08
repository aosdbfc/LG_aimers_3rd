"""Shared PyTorch training for direct sales forecasts, with LSTM and DLinear baselines."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from forecast_data import SEED


class SalesLSTM(nn.Module):
    def __init__(self, horizon):
        super().__init__()
        self.recurrent = nn.LSTM(input_size=1, hidden_size=24, batch_first=True)
        self.output = nn.Linear(24, horizon)

    def forward(self, history):
        states, _ = self.recurrent(history.unsqueeze(-1))
        return self.output(states[:, -1, :])


class SalesDLinear(nn.Module):
    def __init__(self, lookback, horizon, kernel=7):
        super().__init__()
        self.kernel = kernel
        self.trend = nn.Linear(lookback, horizon)
        self.seasonal = nn.Linear(lookback, horizon)

    def forward(self, history):
        width = self.kernel // 2
        padded = F.pad(history.unsqueeze(1), (width, width), mode="replicate")
        trend = F.avg_pool1d(padded, self.kernel, stride=1).squeeze(1)
        return self.trend(trend) + self.seasonal(history - trend)


def training_windows(history, lookback, horizon, max_examples):
    """Sample product/windows from the observed history on a reproducible weekly grid."""
    last_origin = history.shape[1] - horizon
    first_origin = max(lookback, last_origin - 23 * 7)
    origins = sorted(range(last_origin, first_origin - 1, -7))
    if not origins:
        raise ValueError("Need at least lookback + horizon days to train")
    per_origin = min(len(history), max_examples // len(origins))
    if per_origin < 1:
        raise ValueError("max_examples is too small for the training windows")

    rng = np.random.default_rng(SEED)
    inputs, outputs = [], []
    for origin in origins:
        rows = rng.choice(len(history), size=per_origin, replace=False)
        inputs.append(history[rows, origin - lookback:origin])
        outputs.append(history[rows, origin:origin + horizon])
    return np.concatenate(inputs), np.concatenate(outputs)


def squared_loss(prediction, target, under_weight):
    squared = (prediction - target).square()
    return torch.where(prediction < target, under_weight * squared, squared).mean()


def neural_forecast(
    history, dates, model_factory, *, lookback=56, epochs=8, max_examples=80_000,
    under_weight=1.0, batch_size=512,
):
    """Normalize from training history, learn the 21 lead times jointly, then undo scaling."""
    if lookback < 1 or epochs < 1 or under_weight < 1.0 or batch_size < 1:
        raise ValueError("Model settings require positive lookback, epochs, batch size and weight >= 1")
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    scale = np.maximum(history.max(axis=1, keepdims=True), 1.0).astype(np.float32)
    normalized = np.asarray(history / scale, dtype=np.float32)
    x_train, y_train = training_windows(normalized, lookback, len(dates), max_examples)
    dataset = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(SEED)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_factory(lookback, len(dates)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(epochs):
        model.train()
        for batch, target in loader:
            batch, target = batch.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = squared_loss(model(batch), target, under_weight)
            loss.backward()
            optimizer.step()

    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(history), batch_size):
            window = normalized[start:start + batch_size, -lookback:]
            forecast = model(torch.from_numpy(window).to(device))
            parts.append(forecast.cpu().numpy())
    return np.maximum(np.concatenate(parts) * scale, 0)


def lstm_forecast(history, metadata, dates, **settings):
    return neural_forecast(history, dates, lambda lookback, horizon: SalesLSTM(horizon), **settings)


def dlinear_forecast(history, metadata, dates, **settings):
    return neural_forecast(history, dates, SalesDLinear, **settings)
