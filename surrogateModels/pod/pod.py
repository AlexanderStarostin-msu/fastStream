#!/usr/bin/env python3
"""
USAGE
    python surrogateModels/pod/pod.py [--config pod.cfg] [--refit] [--skip-cv]
    python surrogateModels/pod/pod.py --set pod.modes=10 --set gpr.optimize=false

REQUIREMENTS
  Load or train POD-RBF and POD-GPR velocity-field surrogates from the
  configured OpenFOAM campaign, optionally evaluate leave-one-case and
  leave-one-bearing-out errors, then compare both predictions with a target
  case after verifying its mesh against the training mesh. Model archives use
    non-pickled NPZ arrays; paths and numerical settings are read from JSON-formatted
    pod.cfg. Repeated --set section.key=value arguments override config settings.
"""

from __future__ import annotations

import argparse
import configparser
import gzip
import hashlib
import json
import re
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from surrogateModels.config import load_json_config  # noqa: E402

CASE_PATTERN = re.compile(r"^(?P<idx>\d+)_bt_(?P<beta>\d+)_U_(?P<u>[\d.]+)$")
NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
MESH_FILES = ("points", "faces", "owner", "neighbour")
COMPONENTS = ("Ux", "Uy", "Uz")


def find_latest_time_dir(case_dir: Path) -> Path:
    """Return the highest numeric time directory containing an internal U field."""
    roots = [case_dir]
    processor0 = case_dir / "processor0"
    if not any(path.is_dir() and _positive_number(path.name) for path in case_dir.iterdir()):
        if processor0.is_dir():
            roots = [processor0]
    candidates = []
    for root in roots:
        for path in root.iterdir():
            if path.is_dir() and _positive_number(path.name) and any(
                (path / filename).is_file() for filename in ("U", "U.gz")
            ):
                candidates.append((float(path.name), path))
    if not candidates:
        raise FileNotFoundError(f"No solved time directory with U or U.gz found in {case_dir}")
    return max(candidates, key=lambda item: item[0])[1]


def _positive_number(value: str) -> bool:
    try:
        return float(value) > 0
    except ValueError:
        return False


def read_openfoam_u_internal(u_file: Path) -> np.ndarray:
    """Read an ASCII volVectorField internalField as an (n_cells, 3) array."""
    opener = gzip.open if u_file.suffix == ".gz" else open
    with opener(u_file, "rt", errors="replace") as stream:
        text = stream.read()
    match = re.search(
        r"internalField\s+nonuniform\s+List<vector>\s+(\d+)\s*\((.*?)\)\s*;",
        text,
        flags=re.DOTALL,
    )
    if match is None:
        raise ValueError(f"{u_file}: expected ASCII internalField nonuniform List<vector>")
    vectors = re.findall(
        rf"\(\s*{NUMBER}\s+{NUMBER}\s+{NUMBER}\s*\)", match.group(2)
    )
    values = np.asarray(vectors, dtype=np.float64)
    count = int(match.group(1))
    if values.shape != (count, 3):
        raise ValueError(f"{u_file}: expected {count} vectors, parsed {len(values)}")
    return values


def parse_campaign_cases(campaign_dir: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Load named campaign cases, ordered by numeric case index."""
    records = []
    for path in campaign_dir.iterdir():
        match = CASE_PATTERN.match(path.name) if path.is_dir() else None
        if match:
            records.append((int(match["idx"]), float(match["beta"]), float(match["u"]), path))
    records.sort(key=lambda record: record[0])
    if len(records) != 16:
        raise ValueError(f"Expected 16 campaign cases, found {len(records)} in {campaign_dir}")
    names = [record[3].name for record in records]
    betas = np.asarray([record[1] for record in records], dtype=np.float64)
    speeds = np.asarray([record[2] for record in records], dtype=np.float64)
    snapshots = []
    for _, _, _, case_dir in records:
        velocity = read_openfoam_u_internal(find_latest_time_dir(case_dir) / "U")
        snapshots.append(velocity.reshape(-1))
    dof_counts = {snapshot.size for snapshot in snapshots}
    if len(dof_counts) != 1:
        raise ValueError(f"Inconsistent cell counts across cases: {sorted(dof_counts)}")
    return names, betas, speeds, np.vstack(snapshots)


def make_features(beta_deg: np.ndarray, speed: np.ndarray) -> np.ndarray:
    radians = np.deg2rad(beta_deg)
    return np.column_stack((np.cos(radians), np.sin(radians), speed))


class PodSurrogate(ABC):
    """Shared POD reduction and prediction contract for coefficient models."""

    kind = "base"

    def __init__(self, r_modes: int = 8):
        if r_modes < 1:
            raise ValueError("r_modes must be positive")
        self.r_modes = int(r_modes)

    def fit(self, betas: np.ndarray, speeds: np.ndarray, snapshots: np.ndarray) -> PodSurrogate:
        snapshots = np.asarray(snapshots, dtype=np.float64)
        if snapshots.ndim != 2 or snapshots.shape[0] < 2 or snapshots.shape[1] % 3:
            raise ValueError("snapshots must have shape (n_cases >= 2, 3 * n_cells)")
        if len(betas) != len(speeds) or len(betas) != snapshots.shape[0]:
            raise ValueError("beta, speed, and snapshot counts must match")
        self.mean_ = snapshots.mean(axis=0)
        centered = snapshots - self.mean_
        _, self.svals_, right_vectors = np.linalg.svd(centered, full_matrices=False)
        mode_count = min(self.r_modes, right_vectors.shape[0], snapshots.shape[0] - 1)
        self.basis_ = right_vectors[:mode_count]
        self.r_modes = mode_count
        coefficients = centered @ self.basis_.T
        self._fit_coefficients(make_features(np.asarray(betas), np.asarray(speeds)), coefficients)
        return self

    def predict(self, betas: np.ndarray, speeds: np.ndarray) -> np.ndarray:
        betas = np.asarray(betas, dtype=np.float64).reshape(-1)
        speeds = np.asarray(speeds, dtype=np.float64).reshape(-1)
        if betas.shape != speeds.shape:
            raise ValueError("beta and speed query arrays must have matching shapes")
        output = np.zeros((len(betas), self.mean_.size), dtype=np.float64)
        active = speeds > 1e-12
        if np.any(active):
            features = make_features(betas[active], speeds[active])
            output[active] = self.mean_ + self._predict_coefficients(features) @ self.basis_
        return output

    @abstractmethod
    def _fit_coefficients(self, features: np.ndarray, coefficients: np.ndarray) -> None:
        raise NotImplementedError

    @abstractmethod
    def _predict_coefficients(self, features: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def _archive_fields(self) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            model_kind=np.asarray([self.kind]),
            r_modes=np.asarray([self.r_modes], dtype=np.int32),
            mean=self.mean_,
            basis=self.basis_,
            svals=self.svals_,
            **self._archive_fields(),
        )


class PodRbf(PodSurrogate):
    """POD with SciPy's thin-plate-spline RBF coefficient interpolator."""

    kind = "rbf"

    def __init__(self, r_modes: int = 8, kernel: str = "thin_plate_spline", smoothing: float = 1e-2):
        super().__init__(r_modes)
        self.kernel = kernel
        self.smoothing = float(smoothing)

    def _fit_coefficients(self, features: np.ndarray, coefficients: np.ndarray) -> None:
        self.centers_ = features
        self.rbf_ = RBFInterpolator(
            features, coefficients, kernel=self.kernel, smoothing=self.smoothing
        )

    def _predict_coefficients(self, features: np.ndarray) -> np.ndarray:
        return self.rbf_(features)

    def _archive_fields(self) -> dict[str, np.ndarray]:
        return {
            "centers": self.rbf_.y,
            "weights": self.rbf_._coeffs,
            "kernel": np.asarray([self.kernel]),
            "smoothing": np.asarray([self.smoothing]),
        }

    @classmethod
    def load(cls, path: Path, expected_dof: int | None = None) -> PodRbf:
        with np.load(path, allow_pickle=False) as data:
            mean = data["mean"].astype(np.float64)
            if expected_dof is not None and mean.size != expected_dof:
                raise ValueError(f"DOF mismatch: {mean.size} != {expected_dof}")
            if "centers" in data:
                centers, weights = data["centers"], data["weights"]
            else:
                centers, weights = data["rbf_centers"], data["rbf_weights"]
            kernel = str(data["kernel"][0]) if "kernel" in data else "thin_plate_spline"
            smoothing = float(data["smoothing"][0]) if "smoothing" in data else 1e-2
            model = cls(int(data["r_modes"][0]) if "r_modes" in data else data["basis"].shape[0], kernel, smoothing)
            model.mean_ = mean
            model.basis_ = data["basis"].astype(np.float64)
            model.svals_ = data["svals"].astype(np.float64)
            model.centers_ = centers.astype(np.float64)
            model.rbf_ = RBFInterpolator(
                model.centers_,
                np.zeros((len(centers), model.basis_.shape[0])),
                kernel=kernel,
                smoothing=smoothing,
            )
            model.rbf_._coeffs = weights.astype(np.float64)
        return model


class PodGpr(PodSurrogate):
    """POD with an exact anisotropic squared-exponential Gaussian process."""

    kind = "gpr"

    def __init__(
        self,
        r_modes: int = 8,
        bearing_length_scale: float = 1.0,
        speed_length_scale: float = 1.0,
        noise: float = 1e-4,
        optimize: bool = True,
    ):
        super().__init__(r_modes)
        if bearing_length_scale <= 0 or speed_length_scale <= 0 or noise <= 0:
            raise ValueError("GPR length scales and noise must be positive")
        self.initial_length_scale = np.asarray((bearing_length_scale, speed_length_scale), dtype=np.float64)
        self.initial_noise = float(noise)
        self.optimize = bool(optimize)

    @staticmethod
    def _kernel(left: np.ndarray, right: np.ndarray, amplitude: float, scales: np.ndarray) -> np.ndarray:
        if len(scales) == 2:
            scales = np.asarray((scales[0], scales[0], scales[1]))
        delta = (left[:, None, :] - right[None, :, :]) / scales
        return amplitude**2 * np.exp(-0.5 * np.sum(delta * delta, axis=2))

    def _fit_coefficients(self, features: np.ndarray, coefficients: np.ndarray) -> None:
        self.feature_mean_ = features.mean(axis=0)
        self.feature_scale_ = features.std(axis=0)
        self.feature_scale_[self.feature_scale_ < 1e-12] = 1.0
        self.train_x_ = (features - self.feature_mean_) / self.feature_scale_
        self.target_scale_ = coefficients.std(axis=0)
        self.target_scale_[self.target_scale_ < 1e-12] = 1.0
        train_y = coefficients / self.target_scale_
        initial = np.log(np.r_[1.0, self.initial_length_scale, self.initial_noise])

        def objective(parameters: np.ndarray) -> float:
            amplitude, scales, noise = np.exp(parameters[0]), np.exp(parameters[1:3]), np.exp(parameters[3])
            covariance = self._kernel(self.train_x_, self.train_x_, amplitude, scales)
            covariance.flat[:: len(covariance) + 1] += noise + 1e-10
            try:
                factor = np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError:
                return 1e100
            projected = np.linalg.solve(factor, train_y)
            return float(
                0.5 * np.sum(projected * projected)
                + train_y.shape[1] * np.sum(np.log(np.diag(factor)))
                + 0.5 * train_y.size * np.log(2.0 * np.pi)
            )

        parameters = initial
        if self.optimize:
            result = minimize(
                objective,
                initial,
                method="L-BFGS-B",
                bounds=[(-5.0, 5.0), (-4.0, 4.0), (-4.0, 4.0), (-14.0, -1.0)],
            )
            if result.success and np.isfinite(result.fun):
                parameters = result.x
        self.amplitude_ = float(np.exp(parameters[0]))
        self.length_scale_ = np.exp(parameters[1:3])
        self.noise_ = float(np.exp(parameters[3]))
        covariance = self._kernel(self.train_x_, self.train_x_, self.amplitude_, self.length_scale_)
        covariance.flat[:: len(covariance) + 1] += self.noise_ + 1e-10
        self.alpha_ = np.linalg.solve(covariance, train_y)

    def _predict_coefficients(self, features: np.ndarray) -> np.ndarray:
        query = (features - self.feature_mean_) / self.feature_scale_
        covariance = self._kernel(query, self.train_x_, self.amplitude_, self.length_scale_)
        return (covariance @ self.alpha_) * self.target_scale_

    def _archive_fields(self) -> dict[str, np.ndarray]:
        return {
            "initial_length_scale": self.initial_length_scale,
            "scale_layout": np.asarray([2], dtype=np.uint8),
            "initial_noise": np.asarray([self.initial_noise]),
            "optimize": np.asarray([self.optimize], dtype=np.uint8),
            "feature_mean": self.feature_mean_,
            "feature_scale": self.feature_scale_,
            "target_scale": self.target_scale_,
            "train_x": self.train_x_,
            "alpha": self.alpha_,
            "amplitude": np.asarray([self.amplitude_]),
            "length_scale": self.length_scale_,
            "noise": np.asarray([self.noise_]),
        }

    @classmethod
    def load(cls, path: Path, expected_dof: int | None = None) -> PodGpr:
        with np.load(path, allow_pickle=False) as data:
            mean = data["mean"].astype(np.float64)
            if expected_dof is not None and mean.size != expected_dof:
                raise ValueError(f"DOF mismatch: {mean.size} != {expected_dof}")
            initial_scales = data["initial_length_scale"].astype(np.float64)
            if initial_scales.size == 3:
                initial_scales = initial_scales[[0, 2]]
            model = cls(
                r_modes=int(data["r_modes"][0]),
                bearing_length_scale=float(initial_scales[0]),
                speed_length_scale=float(initial_scales[1]),
                noise=float(data["initial_noise"][0]),
                optimize=bool(data["optimize"][0]),
            )
            model.scale_layout_ = int(data["scale_layout"][0]) if "scale_layout" in data else 3
            model.mean_ = mean
            model.basis_ = data["basis"].astype(np.float64)
            model.svals_ = data["svals"].astype(np.float64)
            for name in ("feature_mean", "feature_scale", "target_scale", "train_x", "alpha", "length_scale"):
                setattr(model, f"{name}_", data[name].astype(np.float64))
            model.amplitude_ = float(data["amplitude"][0])
            model.noise_ = float(data["noise"][0])
        return model


def field_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    true_vectors = truth.reshape(-1, 3)
    predicted_vectors = prediction.reshape(-1, 3)
    error = predicted_vectors - true_vectors
    true_magnitude = np.linalg.norm(true_vectors, axis=1)
    predicted_magnitude = np.linalg.norm(predicted_vectors, axis=1)
    vector_error = np.linalg.norm(error, axis=1)
    components = {}
    for index, name in enumerate(COMPONENTS):
        delta = error[:, index]
        components[name] = {
            "bias": float(delta.mean()),
            "mae": float(np.abs(delta).mean()),
            "rmse": float(np.sqrt(np.mean(delta**2))),
            "relative_l2": float(np.linalg.norm(delta) / max(np.linalg.norm(true_vectors[:, index]), 1e-12)),
        }
    return {
        "cell_count": int(len(true_vectors)),
        "vector": {
            "rmse": float(np.sqrt(np.mean(np.sum(error**2, axis=1)))),
            "relative_l2": float(np.linalg.norm(error) / max(np.linalg.norm(true_vectors), 1e-12)),
            "global_cosine_similarity": float(
                np.sum(true_vectors * predicted_vectors)
                / max(np.linalg.norm(true_vectors) * np.linalg.norm(predicted_vectors), 1e-12)
            ),
            "absolute_error_percentiles": {
                str(percentile): float(np.percentile(vector_error, percentile))
                for percentile in (50, 90, 95, 99, 100)
            },
        },
        "speed_magnitude": {
            "simulation_mean": float(true_magnitude.mean()),
            "prediction_mean": float(predicted_magnitude.mean()),
            "relative_l2": float(
                np.linalg.norm(predicted_magnitude - true_magnitude)
                / max(np.linalg.norm(true_magnitude), 1e-12)
            ),
        },
        "components": components,
    }


def verify_mesh_match(case_dir: Path, reference_case: Path) -> str:
    digest = hashlib.sha256()
    for filename in MESH_FILES:
        case_file = case_dir / "constant" / "polyMesh" / filename
        reference_file = reference_case / "constant" / "polyMesh" / filename
        if not case_file.is_file() or not reference_file.is_file():
            raise FileNotFoundError(f"Required mesh file is missing: {case_file} or {reference_file}")
        case_hash = hashlib.sha256(case_file.read_bytes()).digest()
        if case_hash != hashlib.sha256(reference_file.read_bytes()).digest():
            raise ValueError(f"Mesh mismatch in {filename}; cellwise POD comparison is invalid")
        digest.update(filename.encode("ascii"))
        digest.update(case_hash)
    return digest.hexdigest()


def read_case_parameters(case_dir: Path) -> tuple[float, float]:
    text = (case_dir / "constant" / "inputParameters").read_text()
    values = []
    for name in ("beta_deg", "U"):
        match = re.search(rf"^\s*{name}\s+{NUMBER}\s*;", text, re.MULTILINE)
        if match is None:
            raise ValueError(f"{name} is missing from {case_dir / 'constant' / 'inputParameters'}")
        values.append(float(match.group(1)))
    if not np.all(np.isfinite(values)) or values[1] <= 0:
        raise ValueError(f"Invalid beta_deg/U values in {case_dir}: {values}")
    return values[0], values[1]


POD_REQUIRED_SETTINGS = (
    "paths.campaign", "paths.target_case", "paths.model_dir", "paths.output_prefix",
    "pod.modes", "rbf.kernel", "rbf.smoothing", "gpr.bearing_length_scale",
    "gpr.speed_length_scale", "gpr.noise", "gpr.optimize", "analysis.cross_validation",
)


def _load_config(
    path: Path, overrides: tuple[str, ...] = ()
) -> tuple[configparser.ConfigParser, Path]:
    return load_json_config(path, POD_REQUIRED_SETTINGS, overrides)


def _configured_path(config: configparser.ConfigParser, section: str, key: str, base: Path) -> Path:
    path = Path(config.get(section, key))
    return (base / path).resolve() if not path.is_absolute() else path


def _plot_target(
    simulation: np.ndarray, predictions: dict[str, np.ndarray], output_path: Path, title: str
) -> None:
    truth = simulation.reshape(-1, 3)
    sample = np.linspace(0, len(truth) - 1, min(60000, len(truth)), dtype=np.int64)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for name, predicted in predictions.items():
        pred = predicted.reshape(-1, 3)
        axes[0, 0].scatter(
            np.linalg.norm(truth[sample], axis=1), np.linalg.norm(pred[sample], axis=1),
            s=3, alpha=0.25, label=name,
        )
    upper = max(float(np.linalg.norm(truth, axis=1).max()), *(float(np.linalg.norm(value.reshape(-1, 3), axis=1).max()) for value in predictions.values()))
    axes[0, 0].plot((0, upper), (0, upper), "k--", linewidth=1)
    axes[0, 0].set(title="Velocity magnitude", xlabel="Simulation |U| (m/s)", ylabel="Predicted |U| (m/s)")
    axes[0, 0].legend()
    for name, predicted in predictions.items():
        pred = predicted.reshape(-1, 3)
        axes[0, 1].scatter(truth[sample, 1], pred[sample, 1], s=3, alpha=0.25, label=name)
    component_limits = (float(min(np.min(truth), *(np.min(value) for value in predictions.values()))), float(max(np.max(truth), *(np.max(value) for value in predictions.values()))))
    axes[0, 1].plot(component_limits, component_limits, "k--", linewidth=1)
    axes[0, 1].set(title="Crosswind component Uy", xlabel="Simulation Uy (m/s)", ylabel="Predicted Uy (m/s)")
    axes[0, 1].legend()
    for name, predicted in predictions.items():
        error = np.linalg.norm(predicted.reshape(-1, 3) - truth, axis=1)
        axes[1, 0].hist(error, bins=60, histtype="step", linewidth=1.5, label=name)
        axes[1, 1].scatter(np.linalg.norm(truth[sample], axis=1), error[sample], s=3, alpha=0.25, label=name)
    axes[1, 0].set(title="Absolute vector error", xlabel="|Predicted U - simulation U| (m/s)", ylabel="Cell count")
    axes[1, 1].set(title="Error versus simulation speed", xlabel="Simulation |U| (m/s)", ylabel="Absolute error (m/s)")
    axes[1, 0].legend()
    axes[1, 1].legend()
    for axis in axes.flat:
        axis.grid(alpha=0.25)
    fig.suptitle(title)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _load_or_fit_rbf(
    path: Path, dof: int, betas: np.ndarray, speeds: np.ndarray, snapshots: np.ndarray,
    config: configparser.ConfigParser, refit: bool,
) -> PodRbf:
    modes = config.getint("pod", "modes")
    kernel = config.get("rbf", "kernel")
    smoothing = config.getfloat("rbf", "smoothing")
    if not refit and path.is_file():
        try:
            model = PodRbf.load(path, expected_dof=dof)
            if model.r_modes == min(modes, len(betas) - 1) and model.kernel == kernel and model.smoothing == smoothing:
                print(f"Loaded POD-RBF from {path}")
                return model
        except (KeyError, ValueError, OSError) as exc:
            print(f"Cannot load POD-RBF cache ({exc}); fitting it again")
    model = PodRbf(modes, kernel, smoothing).fit(betas, speeds, snapshots)
    model.save(path)
    return model


def _load_or_fit_gpr(
    path: Path, dof: int, betas: np.ndarray, speeds: np.ndarray, snapshots: np.ndarray,
    config: configparser.ConfigParser, refit: bool,
) -> PodGpr:
    modes = config.getint("pod", "modes")
    bearing_scale = config.getfloat("gpr", "bearing_length_scale")
    speed_scale = config.getfloat("gpr", "speed_length_scale")
    noise = config.getfloat("gpr", "noise")
    optimize = config.getboolean("gpr", "optimize")
    if not refit and path.is_file():
        try:
            model = PodGpr.load(path, expected_dof=dof)
            if (
                model.scale_layout_ == 2
                and
                model.r_modes == min(modes, len(betas) - 1)
                and np.array_equal(model.initial_length_scale, np.asarray((bearing_scale, speed_scale)))
                and model.initial_noise == noise
                and model.optimize == optimize
            ):
                print(f"Loaded POD-GPR from {path}")
                return model
        except (KeyError, ValueError, OSError) as exc:
            print(f"Cannot load POD-GPR cache ({exc}); fitting it again")
    model = PodGpr(modes, bearing_scale, speed_scale, noise, optimize).fit(betas, speeds, snapshots)
    model.save(path)
    return model


def _cross_validation(
    betas: np.ndarray, speeds: np.ndarray, snapshots: np.ndarray,
    model_factory: Any,
) -> dict[str, Any]:
    held_case = np.empty_like(snapshots)
    for index in range(len(betas)):
        train = np.arange(len(betas)) != index
        held_case[index] = model_factory().fit(betas[train], speeds[train], snapshots[train]).predict(
            betas[index:index + 1], speeds[index:index + 1]
        )[0]
    held_bearing = np.empty_like(snapshots)
    for beta in np.unique(betas):
        test = betas == beta
        train = ~test
        held_bearing[test] = model_factory().fit(betas[train], speeds[train], snapshots[train]).predict(
            betas[test], speeds[test]
        )
    return {
        "leave_one_case_out": [field_metrics(truth, prediction) for truth, prediction in zip(snapshots, held_case)],
        "leave_one_bearing_out": [field_metrics(truth, prediction) for truth, prediction in zip(snapshots, held_bearing)],
    }


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train and compare POD-RBF and POD-GPR models")
    parser.add_argument("--config", type=Path, default=script_dir / "pod.cfg")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
        help="Override any JSON setting; repeat for multiple overrides",
    )
    parser.add_argument("--refit", action="store_true", help="Ignore cached models and fit again")
    parser.add_argument("--skip-cv", action="store_true", help="Skip campaign cross-validation")
    args = parser.parse_args()
    try:
        config, config_dir = _load_config(args.config, tuple(args.overrides))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    campaign_dir = _configured_path(config, "paths", "campaign", config_dir)
    target_dir = _configured_path(config, "paths", "target_case", config_dir)
    output_prefix = _configured_path(config, "paths", "output_prefix", config_dir)
    model_dir = _configured_path(config, "paths", "model_dir", config_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    names, betas, speeds, snapshots = parse_campaign_cases(campaign_dir)
    target_beta, target_speed = read_case_parameters(target_dir)
    reference_case = next(
        path for path in sorted(campaign_dir.iterdir())
        if path.is_dir() and CASE_PATTERN.match(path.name)
    )
    mesh_digest = verify_mesh_match(target_dir, reference_case)
    target_time = find_latest_time_dir(target_dir)
    simulation = read_openfoam_u_internal(target_time / "U").reshape(-1)
    if simulation.size != snapshots.shape[1]:
        raise ValueError(f"Target DOF {simulation.size} differs from training DOF {snapshots.shape[1]}")

    rbf_path = model_dir / "pod_rbf.npz"
    gpr_path = model_dir / "pod_gpr.npz"
    models: dict[str, PodSurrogate] = {
        "POD-RBF": _load_or_fit_rbf(rbf_path, simulation.size, betas, speeds, snapshots, config, args.refit),
        "POD-GPR": _load_or_fit_gpr(gpr_path, simulation.size, betas, speeds, snapshots, config, args.refit),
    }
    predictions = {
        name: model.predict(np.asarray([target_beta]), np.asarray([target_speed]))[0]
        for name, model in models.items()
    }
    report: dict[str, Any] = {
        "case": str(target_dir),
        "simulation_time": target_time.name,
        "beta_deg": target_beta,
        "speed_m_per_s": target_speed,
        "training_cases": names,
        "reference_mesh_case": str(reference_case),
        "mesh_sha256": mesh_digest,
        "models": {
            name: {"archive": str(path), "metrics": field_metrics(simulation, predictions[name])}
            for name, path in (("POD-RBF", rbf_path), ("POD-GPR", gpr_path))
        },
    }
    if config.getboolean("analysis", "cross_validation") and not args.skip_cv:
        rbf_factory = lambda: PodRbf(
            config.getint("pod", "modes"), config.get("rbf", "kernel"), config.getfloat("rbf", "smoothing")
        )
        bearing_scale = config.getfloat("gpr", "bearing_length_scale")
        speed_scale = config.getfloat("gpr", "speed_length_scale")
        gpr_factory = lambda: PodGpr(
            config.getint("pod", "modes"), bearing_scale, speed_scale,
            config.getfloat("gpr", "noise"), config.getboolean("gpr", "optimize"),
        )
        report["cross_validation"] = {
            name: _cross_validation(betas, speeds, snapshots, factory)
            for name, factory in (("POD-RBF", rbf_factory), ("POD-GPR", gpr_factory))
        }
    report_path = output_prefix.with_suffix(".json")
    plot_path = output_prefix.with_suffix(".png")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    _plot_target(simulation, predictions, plot_path, f"{target_dir.name}: beta={target_beta:g}°, U={target_speed:g} m/s")
    for name, values in report["models"].items():
        metrics = values["metrics"]
        print(
            f"{name}: relative L2={metrics['vector']['relative_l2']:.6g}, "
            f"RMSE={metrics['vector']['rmse']:.6g} m/s, "
            f"cosine={metrics['vector']['global_cosine_similarity']:.6g}"
        )
    print(f"Mesh verified against {reference_case.name} ({mesh_digest})")
    print(f"Metrics: {report_path}\nPlot: {plot_path}")


if __name__ == "__main__":
    main()