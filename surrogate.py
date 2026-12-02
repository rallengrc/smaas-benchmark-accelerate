from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_pipeline import FEATURE_COLUMNS, TARGET_COLUMNS


@dataclass(frozen=True)
class GPConfig:
    epochs: int = 20
    device: str = "auto"
    seed: int = 1234
    num_threads: int | None = None


@dataclass
class FittedSurrogate:
    model: Any
    feature_min: np.ndarray
    feature_range: np.ndarray
    target_mean: np.ndarray
    target_scale: np.ndarray
    device: str
    config: GPConfig


@dataclass(frozen=True)
class GPPrediction:
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    variance: np.ndarray


def resolve_device(requested: str) -> str:
    import torch

    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def fit_surrogate(frame: pd.DataFrame, config: GPConfig) -> FittedSurrogate:
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from gpytorch.mlls import ExactMarginalLogLikelihood

    if config.epochs < 1:
        raise ValueError("epochs must be positive")
    if config.num_threads is not None and config.num_threads > 0:
        torch.set_num_threads(config.num_threads)
    torch.manual_seed(config.seed)
    features = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    targets = frame[TARGET_COLUMNS].to_numpy(dtype=np.float64)
    feature_min = features.min(axis=0)
    feature_range = features.max(axis=0) - feature_min
    target_mean = targets.mean(axis=0)
    target_scale = targets.std(axis=0)
    feature_range = np.where(feature_range > 0, feature_range, 1.0)
    target_scale = np.where(target_scale > 0, target_scale, 1.0)

    device_name = resolve_device(config.device)
    device = torch.device(device_name)
    x = torch.from_numpy((features - feature_min) / feature_range).to(device=device, dtype=torch.float64).contiguous()
    y = torch.from_numpy((targets - target_mean) / target_scale).to(device=device, dtype=torch.float64).contiguous()
    model = SingleTaskGP(x, y).to(device)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll, optimizer_kwargs={"options": {"maxiter": config.epochs}})
    return FittedSurrogate(
        model=model,
        feature_min=feature_min,
        feature_range=feature_range,
        target_mean=target_mean,
        target_scale=target_scale,
        device=device_name,
        config=config,
    )


def predict_surrogate(fitted: FittedSurrogate, frame: pd.DataFrame) -> GPPrediction:
    import torch

    features = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    normalized = (features - fitted.feature_min) / fitted.feature_range
    x = torch.from_numpy(normalized).to(device=fitted.device, dtype=torch.float64)
    fitted.model.eval()
    with torch.inference_mode():
        posterior = fitted.model.posterior(x)
        normalized_mean = posterior.mean.detach().cpu().numpy()
        normalized_variance = posterior.variance.detach().cpu().numpy()
    mean = normalized_mean * fitted.target_scale + fitted.target_mean
    variance = normalized_variance * fitted.target_scale**2
    standard_deviation = np.sqrt(np.maximum(variance, 0.0))
    return GPPrediction(
        mean=mean,
        lower=mean - 1.96 * standard_deviation,
        upper=mean + 1.96 * standard_deviation,
        variance=variance,
    )


def save_surrogate(fitted: FittedSurrogate, path: Path | str) -> Path:
    import torch

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": fitted.model.state_dict(),
            "config": asdict(fitted.config),
            "feature_min": fitted.feature_min,
            "feature_range": fitted.feature_range,
            "target_mean": fitted.target_mean,
            "target_scale": fitted.target_scale,
            "training_inputs": [value.detach().cpu() for value in fitted.model.train_inputs],
            "training_targets": fitted.model.train_targets.detach().cpu(),
        },
        destination,
    )
    return destination
