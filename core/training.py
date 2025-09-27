"""Behaviour cloning trainer."""

from __future__ import annotations

import json
from typing import Callable, Iterable, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ProgressCallback = Callable[[int, int, float], None]


def fit_bc(
    model: nn.Module,
    X: torch.Tensor | Iterable[Iterable[float]],
    Y: torch.Tensor | Iterable[Iterable[float]],
    *,
    epochs: int = 20,
    batch: int = 128,
    lr: float = 1e-3,
    device: str = "cpu",
    progress_cb: Optional[ProgressCallback] = None,
) -> None:
    """Train a policy via supervised behaviour cloning."""

    if not torch.is_tensor(X):
        X = torch.tensor(list(X), dtype=torch.float32)
    else:
        X = X.float()
    if not torch.is_tensor(Y):
        Y = torch.tensor(list(Y), dtype=torch.float32)
    else:
        Y = Y.float()

    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("X and Y must be 2D tensors")
    if X.size(0) != Y.size(0):
        raise ValueError("X and Y must have the same number of samples")

    dataset = TensorDataset(X, Y)
    loader = DataLoader(dataset, batch_size=batch, shuffle=True)

    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        for batch_idx, (obs, acts) in enumerate(loader):
            obs = obs.to(device)
            acts = acts.to(device)
            pred = model(obs)
            loss = criterion(pred, acts)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if progress_cb is not None:
                progress_cb(epoch, batch_idx, float(loss.item()))


def sse_progress_callback(send_fn: Callable[[str], None]) -> ProgressCallback:
    """Wrap a send function so progress can be streamed via Server-Sent Events."""

    def _callback(epoch: int, batch_idx: int, loss: float) -> None:
        payload = {"epoch": epoch, "batch": batch_idx, "loss": loss}
        event = "event: loss\n" + f"data: {json.dumps(payload)}\n\n"
        send_fn(event)

    return _callback
