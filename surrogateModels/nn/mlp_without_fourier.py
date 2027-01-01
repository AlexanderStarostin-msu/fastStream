#!/usr/bin/env python3
"""
USAGE
    python surrogateModels/nn/mlp_without_fourier.py --config surrogateModels/nn/nn.cfg
    python surrogateModels/nn/mlp_without_fourier.py --predict-only

REQUIREMENTS
  Implement the raw-coordinate MLP child: normalized [x, y, z], cos(beta),
  sin(beta), and normalized speed are concatenated directly before the first
  hidden Linear layer. No Fourier feature decomposition is used.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from surrogateModels.nn import nn as nn_base


MODEL_KIND = "without_fourier"


class MlpWithoutFourierFeatures(nn.Module):
    def __init__(self, hidden_dim: int = 128, seed: int = 0):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(6, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )

    def make_numpy_features(self, normalized_coordinates: np.ndarray,
                            parameter_features: np.ndarray) -> np.ndarray:
        return np.concatenate(
            (normalized_coordinates.astype(np.float32), parameter_features.astype(np.float32)),
            axis=-1,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def model_settings(config) -> dict:
    return {
        "kind": "without_fourier",
        "hidden_dim": config.getint("model", "hidden_dim"),
        "seed": config.getint("model", "seed"),
    }


def make_model(model_settings: dict, device: torch.device) -> MlpWithoutFourierFeatures:
    model = MlpWithoutFourierFeatures(
        hidden_dim=int(model_settings["hidden_dim"]),
        seed=int(model_settings["seed"]),
    )
    return model.to(device)


read_openfoam_u_internal = nn_base.read_openfoam_u_internal
read_cell_centres = nn_base.read_cell_centres
training_history_path = nn_base.training_history_path
save_training_history = nn_base.save_training_history
load_training_history = nn_base.load_training_history
save_model = nn_base.save_model
predict_field = nn_base.predict_field
prediction_metrics = nn_base.prediction_metrics
write_openfoam_field = nn_base.write_openfoam_field


def load_model(path: Path, device: torch.device):
    return nn_base.load_model(path, device, make_model)


def train_model(coordinates, betas, speeds, snapshots, model_settings,
                training_settings, device, resume=None):
    model_settings = dict(model_settings)
    model_settings["kind"] = "without_fourier"
    return nn_base.train_model(coordinates, betas, speeds, snapshots, model_settings,
                               training_settings, device, make_model, resume)


if __name__ == "__main__":
    nn_base.run_main(__import__(__name__, fromlist=["*"]))
