#!/usr/bin/env python3
"""
USAGE
    python -m unittest surrogateModels.nn.test_nn

REQUIREMENTS
  Provide the shared coordinate-MLP contract and OpenFOAM workflow used by
  the Fourier and raw-coordinate child implementations.
"""

from __future__ import annotations

import argparse
import configparser
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from surrogateModels.config import load_json_config  # noqa: E402

CHECKPOINT_VERSION = 4
SUPPORTED_CHECKPOINT_VERSIONS = (2, 3, CHECKPOINT_VERSION)
CASE_PATTERN = re.compile(r"^(?P<idx>\d+)_bt_(?P<beta>\d+)_U_(?P<u>[\d.]+)$")
NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?(?:\d+(?:\.\d*)?|\.\d+))?)"
MESH_FILES = ("points", "faces", "owner", "neighbour")

NN_REQUIRED_SETTINGS = (
    "paths.campaign", "paths.target_case", "paths.model_file", "paths.metrics_file",
    "model.kind", "model.hidden_dim", "model.seed",
    "model.fourier_dim", "model.fourier_scale",
    "training.epochs", "training.batch_size", "training.steps_per_epoch",
    "training.learning_rate", "training.weight_decay", "training.validation_samples",
    "training.seed", "training.device", "training.num_threads",
    "output.field_name", "output.prediction_batch_size", "streamlines.plot_script",
    "streamlines.origin", "streamlines.output_file", "streamlines.color_by_magnitude",
)


class CoordinateMlpBase(nn.Module, ABC):
    """Shared two-hidden-layer coordinate MLP structure."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, seed: int = 0):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )

    @abstractmethod
    def make_numpy_features(
        self,
        normalized_coordinates: np.ndarray,
        parameter_features: np.ndarray,
    ) -> np.ndarray:
        raise NotImplementedError

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


ModelFactory = Callable[[dict[str, Any], torch.device], nn.Module]


def find_latest_time_dir(case_dir: Path) -> Path:
    roots = [case_dir]
    processor0 = case_dir / "processor0"
    if not any(path.is_dir() and _positive_number(path.name) for path in case_dir.iterdir()) and processor0.is_dir():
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
    vectors = re.findall(rf"\(\s*{NUMBER}\s+{NUMBER}\s+{NUMBER}\s*\)", match.group(2))
    values = np.asarray(vectors, dtype=np.float64)
    count = int(match.group(1))
    if values.shape != (count, 3):
        raise ValueError(f"{u_file}: expected {count} vectors, parsed {len(values)}")
    return values


def parse_campaign_cases(campaign_dir: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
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
    snapshots = [read_openfoam_u_internal(find_latest_time_dir(record[3]) / "U").reshape(-1) for record in records]
    dof_counts = {snapshot.size for snapshot in snapshots}
    if len(dof_counts) != 1:
        raise ValueError(f"Inconsistent cell counts across cases: {sorted(dof_counts)}")
    return names, betas, speeds, np.vstack(snapshots)


def verify_mesh_match(case_a: Path, case_b: Path) -> None:
    def file_digest(case_dir: Path, name: str) -> str:
        path = case_a / "constant" / "polyMesh" / name if case_a == case_dir else case_b / "constant" / "polyMesh" / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing mesh file: {path}")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    for name in MESH_FILES:
        a = case_a / "constant" / "polyMesh" / name
        b = case_b / "constant" / "polyMesh" / name
        if not a.is_file() or not b.is_file():
            raise FileNotFoundError(f"Missing mesh file for {name}")
        if hashlib.sha256(a.read_bytes()).digest() != hashlib.sha256(b.read_bytes()).digest():
            raise ValueError(f"Mesh mismatch between {case_a.name} and {case_b.name}: {name}")


def _configured_path(config: configparser.ConfigParser, key: str, config_dir: Path) -> Path:
    path = Path(config.get("paths", key))
    return (config_dir / path).resolve() if not path.is_absolute() else path


def _load_config(path: Path, overrides: tuple[str, ...] = ()):
    return load_json_config(path, NN_REQUIRED_SETTINGS, overrides)


def _campaign_cases(campaign_dir: Path) -> list[Path]:
    cases = []
    for path in campaign_dir.iterdir():
        match = CASE_PATTERN.match(path.name) if path.is_dir() else None
        if match:
            cases.append((int(match["idx"]), path))
    cases.sort(key=lambda item: item[0])
    if len(cases) != 16:
        raise ValueError(f"Expected 16 campaign cases, found {len(cases)} in {campaign_dir}")
    return [path for _, path in cases]


def _read_target_parameters(case_dir: Path) -> tuple[float, float]:
    text = (case_dir / "constant" / "inputParameters").read_text()
    values = []
    for name in ("beta_deg", "U"):
        match = re.search(rf"^\s*{name}\s+{NUMBER}\s*;", text, re.MULTILINE)
        if match is None:
            raise ValueError(f"{name} is missing from {case_dir / 'constant' / 'inputParameters'}")
        values.append(float(match.group(1)))
    if not np.all(np.isfinite(values)) or values[1] < 0:
        raise ValueError(f"Invalid beta_deg/U values in {case_dir}: {values}")
    return values[0], values[1]


def _device_from_config(config: configparser.ConfigParser) -> torch.device:
    requested = config.get("training", "device").lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(requested)


def _cell_centre_cache_signature(case_dir: Path, time_name: str) -> str:
    digest = hashlib.sha256()
    digest.update(str(case_dir.resolve()).encode("utf-8") + b"\0" + time_name.encode("utf-8") + b"\0")
    poly_mesh = case_dir / "constant" / "polyMesh"
    for name in MESH_FILES:
        path = poly_mesh / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing mesh file: {path}")
        digest.update(name.encode("utf-8") + b"\0" + path.read_bytes())
    return digest.hexdigest()


def read_cell_centres(case_dir: Path, time_name: str, cache_path: Path | None = None) -> np.ndarray:
    signature = _cell_centre_cache_signature(case_dir, time_name)
    if cache_path is not None and cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cache:
            if cache.get("signature") is not None and str(cache["signature"].item()) == signature:
                return np.asarray(cache["coordinates"])
    post_process = shutil.which("postProcess")
    if post_process is None:
        raise FileNotFoundError("OpenFOAM postProcess is required")
    with tempfile.TemporaryDirectory(prefix="fourier_mlp_mesh_") as temporary:
        temporary_case = Path(temporary)
        for name in ("constant", "system"):
            source = case_dir / name
            (temporary_case / name).symlink_to(source, target_is_directory=True)
        (temporary_case / time_name).mkdir()
        subprocess.run([post_process, "-case", str(temporary_case), "-func", "writeCellCentres", "-time", time_name], check=True)
        centres = read_openfoam_u_internal(temporary_case / time_name / "C")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = cache_path.with_suffix(".tmp")
        with temporary_path.open("wb") as file:
            np.savez_compressed(file, signature=np.asarray(signature), coordinates=np.asarray(centres))
        temporary_path.replace(cache_path)
    return centres


def training_history_path(model_path: Path) -> Path:
    return model_path.with_suffix(".history.json")


def save_training_history(path: Path, history: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(history, indent=2) + "\n")
    temporary.replace(path)


def load_training_history(path: Path, checkpoint: dict[str, Any]) -> list[dict[str, float]]:
    if path.exists():
        history = json.loads(path.read_text())
        if not isinstance(history, list):
            raise ValueError(f"{path}: training history must be a JSON array")
        return history
    return list(checkpoint.get("history", []))


def save_model(path: Path, model: nn.Module, checkpoint: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({**checkpoint, "state_dict": model.state_dict()}, temporary)
    temporary.replace(path)


def load_model(path: Path, device: torch.device, factory: ModelFactory) -> tuple[nn.Module, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("version") not in SUPPORTED_CHECKPOINT_VERSIONS or checkpoint.get("output_transform") != "velocity_per_speed":
        raise ValueError(f"{path}: incompatible checkpoint")
    model_settings = checkpoint["model"]
    legacy_kind = model_settings.setdefault("kind", "mpl")
    if legacy_kind == "mpl":
        model_settings["kind"] = "with_fourier"
    elif legacy_kind in {"mlp", "without_fourier"}:
        model_settings["kind"] = "raw"
    model = factory(model_settings, device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def train_model(
    coordinates: np.ndarray,
    betas: np.ndarray,
    speeds: np.ndarray,
    snapshots: np.ndarray,
    model_settings: dict[str, Any],
    training_settings: dict[str, Any],
    device: torch.device,
    factory: ModelFactory,
    resume: tuple[nn.Module, dict[str, Any]] | None = None,
):
    model_settings = dict(model_settings)
    snapshots = np.asarray(snapshots, dtype=np.float32).reshape(len(betas), len(coordinates), 3).copy()
    coordinates = np.asarray(coordinates, dtype=np.float32)
    betas = np.asarray(betas, dtype=np.float32)
    speeds = np.asarray(speeds, dtype=np.float32)
    if snapshots.shape[:2] != (len(betas), len(coordinates)) or len(betas) != len(speeds):
        raise ValueError("Training coordinates, parameters, and snapshots have incompatible shapes")
    if np.any(~np.isfinite(speeds)) or np.any(speeds <= 0):
        raise ValueError("Training cases must have finite, positive inflow speeds")
    snapshots /= speeds[:, None, None]

    if resume is None:
        coordinate_scale = coordinates.std(axis=0)
        coordinate_scale[coordinate_scale < 1e-8] = 1.0
        speed_scale = float(speeds.std())
        if speed_scale < 1e-8:
            speed_scale = 1.0
        output_values = snapshots.reshape(-1, 3)
        output_mean = output_values.mean(axis=0)
        output_scale = output_values.std(axis=0)
        output_scale[output_scale < 1e-8] = 1.0
        normalization = {
            "coordinate_mean": coordinates.mean(axis=0).astype(float).tolist(),
            "coordinate_scale": coordinate_scale.astype(float).tolist(),
            "speed_mean": [float(speeds.mean())],
            "speed_scale": speed_scale,
            "output_mean": output_mean.astype(float).tolist(),
            "output_scale": output_scale.astype(float).tolist(),
        }
        torch.manual_seed(int(training_settings["seed"]))
        model = factory(model_settings, device)
        history = []
        completed_epochs = 0
    else:
        model, previous_checkpoint = resume
        if previous_checkpoint["model"] != model_settings:
            raise ValueError("Model settings differ from the checkpoint; cannot resume training")
        normalization = previous_checkpoint["normalization"]
        history = list(previous_checkpoint.get("history", []))
        completed_epochs = int(previous_checkpoint.get("completed_epochs", len(history)))

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training_settings["learning_rate"]), weight_decay=float(training_settings["weight_decay"]))
    if resume is not None:
        previous_checkpoint = resume[1]
        if "optimizer_state" in previous_checkpoint:
            optimizer.load_state_dict(previous_checkpoint["optimizer_state"])
            for group in optimizer.param_groups:
                group["lr"] = float(training_settings["learning_rate"])
                group["weight_decay"] = float(training_settings["weight_decay"])

    random = np.random.default_rng(int(training_settings["seed"]))
    if resume is not None and "numpy_rng_state" in previous_checkpoint:
        random.bit_generator.state = previous_checkpoint["numpy_rng_state"]
    batch_size = int(training_settings["batch_size"])
    validation_count = int(training_settings["validation_samples"])
    validation_case_ids = random.integers(0, len(betas), size=validation_count)
    validation_cell_ids = random.integers(0, len(coordinates), size=validation_count)

    def batch_features(case_ids, cell_ids):
        radians = np.deg2rad(betas[case_ids])
        normalized_coordinates = (coordinates[cell_ids] - normalization["coordinate_mean"] ) / normalization["coordinate_scale"]
        normalized_speed = (
            speeds[case_ids] - normalization["speed_mean"][0]
        ) / float(np.asarray(normalization["speed_scale"]).reshape(-1)[0])
        parameter_features = np.column_stack((np.cos(radians), np.sin(radians), normalized_speed)).astype(np.float32)
        input_values = model.make_numpy_features(normalized_coordinates, parameter_features)
        output_mean = np.asarray(normalization["output_mean"], dtype=np.float32)
        output_scale = np.asarray(normalization["output_scale"], dtype=np.float32)
        target_values = (snapshots[case_ids, cell_ids] - output_mean) / output_scale
        return torch.from_numpy(input_values).to(device), torch.from_numpy(target_values).to(device)

    model.train()
    final_epoch = completed_epochs + int(training_settings["epochs"])
    for epoch in range(completed_epochs + 1, final_epoch + 1):
        losses = []
        for _ in range(int(training_settings["steps_per_epoch"])):
            sampled = random.integers(0, len(betas) * len(coordinates), size=batch_size)
            case_ids, cell_ids = sampled // len(coordinates), sampled % len(coordinates)
            inputs, targets = batch_features(case_ids, cell_ids)
            optimizer.zero_grad(set_to_none=True)
            loss = functional.mse_loss(model(inputs), targets)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            validation_loss = 0.0
            for start in range(0, validation_count, batch_size):
                stop = min(start + batch_size, validation_count)
                inputs, targets = batch_features(validation_case_ids[start:stop], validation_cell_ids[start:stop])
                validation_loss += float(functional.mse_loss(model(inputs), targets).cpu()) * (stop - start)
        validation_loss /= validation_count
        history.append({"epoch": float(epoch), "training_loss": float(np.mean(losses)), "validation_loss": validation_loss})
        print(f"epoch {epoch}/{final_epoch}: train={history[-1]['training_loss']:.6g}, validation={validation_loss:.6g}", flush=True)
        model.train()

    checkpoint = {
        "version": CHECKPOINT_VERSION,
        "output_transform": "velocity_per_speed",
        "model": model_settings,
        "normalization": normalization,
        "optimizer_state": optimizer.state_dict(),
        "numpy_rng_state": random.bit_generator.state,
        "history": history,
        "completed_epochs": final_epoch,
    }
    return model, checkpoint, history


def predict_field(model: nn.Module, checkpoint: dict[str, Any], coordinates: np.ndarray, beta: float, speed: float, batch_size: int, device: torch.device) -> np.ndarray:
    if not np.isfinite(speed) or speed < 0:
        raise ValueError("Prediction speed must be finite and non-negative")
    if speed == 0:
        return np.zeros((len(coordinates), 3), dtype=np.float64)
    normalization = checkpoint["normalization"]
    normalized_coordinates = (coordinates - normalization["coordinate_mean"] ) / normalization["coordinate_scale"]
    normalized_speed = (
        speed - normalization["speed_mean"][0]
    ) / float(np.asarray(normalization["speed_scale"]).reshape(-1)[0])
    radians = np.deg2rad(beta)
    parameter_features = np.asarray([np.cos(radians), np.sin(radians), normalized_speed], dtype=np.float32)
    prediction = np.empty((len(coordinates), 3), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(coordinates), batch_size):
            stop = min(start + batch_size, len(coordinates))
            count = stop - start
            params = np.repeat(parameter_features.reshape(1, 3), count, axis=0)
            inputs = model.make_numpy_features(normalized_coordinates[start:stop].astype(np.float32), params)
            normalized = model(torch.from_numpy(inputs).to(device)).cpu().numpy()
            velocity_per_speed = normalized * normalization["output_scale"] + normalization["output_mean"]
            prediction[start:stop] = velocity_per_speed * speed
    return prediction.astype(np.float64)


def prediction_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    truth = truth.reshape(-1, 3)
    prediction = prediction.reshape(-1, 3)
    error = prediction - truth
    truth_norm = float(np.linalg.norm(truth))
    return {
        "relative_l2": float(np.linalg.norm(error) / max(truth_norm, 1e-12)),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "global_cosine_similarity": float(np.sum(truth * prediction) / max(float(np.linalg.norm(truth) * np.linalg.norm(prediction)), 1e-12)),
        "component_mae": np.mean(np.abs(error), axis=0).tolist(),
        "component_bias": np.mean(error, axis=0).tolist(),
    }


def write_openfoam_field(source: Path, output: Path, field_name: str, prediction: np.ndarray) -> None:
    text = source.read_text()
    field_match = re.compile(r"internalField\s+nonuniform\s+List<vector>\s+\d+\s*\(.*?\)\s*;", re.DOTALL)
    if not field_match.search(text):
        raise ValueError(f"{source}: expected ASCII nonuniform vector internalField")
    values = "\n".join(f"({x:.12g} {y:.12g} {z:.12g})" for x, y, z in prediction.reshape(-1, 3))
    field = f"internalField   nonuniform List<vector>\n{len(prediction)}\n(\n{values}\n);"
    text = field_match.sub(field, text, count=1)
    text, replacements = re.subn(rf"(\bobject\s+)U(\s*;)", rf"\g<1>{field_name}\g<2>", text, count=1)
    if replacements != 1:
        raise ValueError(f"{source}: could not rename the OpenFOAM field object")
    output.write_text(text)


def run_main(model_module, argv: list[str] | None = None) -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=f"Train and apply {model_module.MODEL_KIND} coordinate MLP")
    parser.add_argument("--config", type=Path, default=script_dir / "nn.cfg")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE")
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--resume-training", action="store_true")
    args = parser.parse_args(argv)
    if args.predict_only and args.resume_training:
        parser.error("--predict-only and --resume-training cannot be used together")

    try:
        config, config_dir = _load_config(args.config, tuple(args.overrides))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    configured_kind = config.get("model", "kind")
    if configured_kind != model_module.MODEL_KIND:
        parser.error(f"Configured model.kind={configured_kind}; running script for {model_module.MODEL_KIND}")

    campaign_dir = _configured_path(config, "campaign", config_dir)
    target_dir = _configured_path(config, "target_case", config_dir)
    model_path = _configured_path(config, "model_file", config_dir)
    history_path = training_history_path(model_path)
    metrics_path = _configured_path(config, "metrics_file", config_dir)
    field_name = config.get("output", "field_name")

    names, betas, speeds, snapshots = parse_campaign_cases(campaign_dir)
    case_dirs = _campaign_cases(campaign_dir)
    reference_case = case_dirs[0]
    for case_dir in case_dirs[1:]:
        verify_mesh_match(case_dir, reference_case)
    verify_mesh_match(target_dir, reference_case)
    reference_time = find_latest_time_dir(reference_case)
    coordinates = read_cell_centres(reference_case, reference_time.name, model_path.with_suffix(".cell_centres.npz"))
    snapshots = snapshots.reshape(len(names), len(coordinates), 3).astype(np.float32)

    device = _device_from_config(config)
    torch.set_num_threads(config.getint("training", "num_threads"))
    model_settings = model_module.model_settings(config)
    training_settings = {
        "epochs": config.getint("training", "epochs"),
        "batch_size": config.getint("training", "batch_size"),
        "steps_per_epoch": config.getint("training", "steps_per_epoch"),
        "learning_rate": config.getfloat("training", "learning_rate"),
        "weight_decay": config.getfloat("training", "weight_decay"),
        "validation_samples": config.getint("training", "validation_samples"),
        "seed": config.getint("training", "seed"),
    }

    if args.predict_only:
        model, checkpoint = load_model(model_path, device, model_module.make_model)
        history = load_training_history(history_path, checkpoint)
    else:
        resume = None
        if args.resume_training:
            if not model_path.is_file():
                raise FileNotFoundError(f"Cannot resume training; model checkpoint does not exist: {model_path}")
            resumed_model, checkpoint = load_model(model_path, device, model_module.make_model)
            checkpoint["history"] = load_training_history(history_path, checkpoint)
            resume = (resumed_model, checkpoint)
        model, checkpoint, history = train_model(
            coordinates, betas, speeds, snapshots, model_settings, training_settings,
            device, model_module.make_model, resume,
        )
        save_model(model_path, model, checkpoint)
        save_training_history(history_path, history)

    target_beta, target_speed = _read_target_parameters(target_dir)
    target_time = find_latest_time_dir(target_dir)
    target_simulation = read_openfoam_u_internal(target_time / "U")
    prediction = predict_field(model, checkpoint, coordinates, target_beta, target_speed,
                               config.getint("output", "prediction_batch_size"), device)
    output_field = target_time / field_name
    write_openfoam_field(target_time / "U", output_field, field_name, prediction)
    report = {
        "target_case": str(target_dir), "time": target_time.name,
        "beta_deg": target_beta, "speed_m_per_s": target_speed,
        "output_transform": "velocity_per_speed multiplied by requested speed",
        "calm_speed_exact_zero": True,
        "training_cases": names,
        "mesh_reference": str(reference_case), "model_kind": configured_kind,
        "model_file": str(model_path), "prediction_field": str(output_field),
        "device": str(device), "training_history": history,
        "metrics": prediction_metrics(target_simulation, prediction),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Prediction field: {output_field}")
    print(f"Training history: {history_path}")
    print(f"Metrics: {metrics_path}")
    print(json.dumps(report["metrics"], indent=2))
