#!/usr/bin/env python3
"""
USAGE
    python surrogateModels/nn/mpl.py --config surrogateModels/nn/nn.cfg
    python surrogateModels/nn/mpl.py --predict-only

REQUIREMENTS
  Implement the Fourier-coordinate MLP child: Random Fourier features apply only
  to normalized [x, y, z], while cos(beta), sin(beta), and normalized speed are
  concatenated as raw features before the first hidden Linear layer.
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


class FourierFeatures(nn.Module):
    def __init__(self, in_dim: int, num_features: int, scale: float, seed: int):
        super().__init__()
        generator = np.random.default_rng(seed)
        frequencies = generator.normal(0.0, scale, size=(in_dim, num_features)).astype(np.float32)
        self.register_buffer("frequencies", torch.from_numpy(frequencies))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        projections = 2.0 * np.pi * (features @ self.frequencies)
        return torch.cat((torch.sin(projections), torch.cos(projections)), dim=-1)


MODEL_KIND = "mpl"


class FourierCoordMLP(nn.Module):
    def __init__(self, fourier_dim: int = 64, hidden_dim: int = 128,
                 fourier_scale: float = 1.5, seed: int = 0):
        super().__init__()
        self.fourier_dim = int(fourier_dim)
        self.fourier_scale = float(fourier_scale)
        self.fourier = FourierFeatures(3, self.fourier_dim, self.fourier_scale, seed)
        self.network = nn.Sequential(
            nn.Linear(self.fourier_dim * 2 + 3, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )

    def make_numpy_features(self, normalized_coordinates: np.ndarray,
                            parameter_features: np.ndarray) -> np.ndarray:
        coordinate_tensor = torch.from_numpy(normalized_coordinates.astype(np.float32))
        with torch.no_grad():
            fourier_features = self.fourier(coordinate_tensor.to(self.fourier.frequencies.device)).detach().cpu().numpy()
        return np.concatenate((fourier_features, parameter_features.astype(np.float32)), axis=-1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def model_settings(config) -> dict:
    return {
        "kind": "mpl",
        "fourier_dim": config.getint("model", "fourier_dim"),
        "hidden_dim": config.getint("model", "hidden_dim"),
        "fourier_scale": config.getfloat("model", "fourier_scale"),
        "seed": config.getint("model", "seed"),
    }


def make_model(model_settings: dict, device: torch.device) -> FourierCoordMLP:
    model = FourierCoordMLP(
        fourier_dim=int(model_settings["fourier_dim"]),
        hidden_dim=int(model_settings["hidden_dim"]),
        fourier_scale=float(model_settings["fourier_scale"]),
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
    model_settings["kind"] = "mpl"
    return nn_base.train_model(coordinates, betas, speeds, snapshots, model_settings,
                               training_settings, device, make_model, resume)


if __name__ == "__main__":
    nn_base.run_main(__import__(__name__, fromlist=["*"]))
