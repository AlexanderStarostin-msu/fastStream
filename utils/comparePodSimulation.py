#!/usr/bin/env python3
"""
USAGE
    python utils/comparePodSimulation.py [CASE_DIR]
    python utils/comparePodSimulation.py CASE_DIR --surrogate FILE
        --campaign-dir DIR --output-prefix PATH

REQUIREMENTS
    Compare the POD-RBF velocity prediction for beta_deg and U in
    CASE_DIR/constant/inputParameters against the case's latest ASCII OpenFOAM
    U field. Require an exact mesh match with the first campaign case before
    comparing cell values. Write a JSON metrics report and PNG diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from surrogateModels.pod.pod import PodRbf as PodRbfSurrogate, find_latest_time_dir, read_openfoam_u_internal


PARAMETER_PATTERN = re.compile(
    r"^\s*{name}\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*;",
    re.MULTILINE,
)
MESH_FILES = ("points", "faces", "owner", "neighbour")
COMPONENTS = ("Ux", "Uy", "Uz")


def read_case_parameters(case_dir: Path) -> tuple[float, float]:
    parameter_file = case_dir / "constant" / "inputParameters"
    text = parameter_file.read_text()
    values = []
    for name in ("beta_deg", "U"):
        match = re.search(PARAMETER_PATTERN.pattern.format(name=name), text, re.MULTILINE)
        if match is None:
            raise ValueError(f"{name} is missing from {parameter_file}")
        values.append(float(match.group(1)))
    beta_deg, speed = values
    if not np.isfinite(beta_deg) or not np.isfinite(speed) or speed <= 0:
        raise ValueError(f"Invalid beta_deg/U values in {parameter_file}: {values}")
    return beta_deg, speed


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_mesh_match(case_dir: Path, reference_case: Path) -> str:
    case_mesh = case_dir / "constant" / "polyMesh"
    reference_mesh = reference_case / "constant" / "polyMesh"
    combined = hashlib.sha256()
    for name in MESH_FILES:
        case_file = case_mesh / name
        reference_file = reference_mesh / name
        if not case_file.is_file() or not reference_file.is_file():
            raise FileNotFoundError(f"Required mesh file is missing: {case_file} or {reference_file}")
        case_digest = sha256_file(case_file)
        reference_digest = sha256_file(reference_file)
        if case_digest != reference_digest:
            raise ValueError(
                f"Mesh mismatch in {name}: {case_file} differs from {reference_file}; "
                "cell-index comparison would not be reliable"
            )
        combined.update(name.encode("ascii"))
        combined.update(bytes.fromhex(case_digest))
    return combined.hexdigest()


def calculate_metrics(simulation: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    if simulation.shape != prediction.shape or simulation.ndim != 2 or simulation.shape[1] != 3:
        raise ValueError(
            f"Expected matching (n_cells, 3) arrays; got {simulation.shape} and {prediction.shape}"
        )

    error = prediction - simulation
    sim_magnitude = np.linalg.norm(simulation, axis=1)
    pred_magnitude = np.linalg.norm(prediction, axis=1)
    magnitude_error = pred_magnitude - sim_magnitude
    vector_error = np.linalg.norm(error, axis=1)
    component_metrics: dict[str, dict[str, float]] = {}

    for index, name in enumerate(COMPONENTS):
        component_error = error[:, index]
        component_metrics[name] = {
            "bias": float(np.mean(component_error)),
            "mae": float(np.mean(np.abs(component_error))),
            "rmse": float(np.sqrt(np.mean(component_error**2))),
            "relative_l2": float(
                np.linalg.norm(component_error)
                / max(float(np.linalg.norm(simulation[:, index])), 1e-12)
            ),
        }

    denominator = float(np.linalg.norm(simulation))
    cosine_denominator = float(np.linalg.norm(simulation) * np.linalg.norm(prediction))
    return {
        "cell_count": int(simulation.shape[0]),
        "vector": {
            "rmse": float(np.sqrt(np.mean(np.sum(error**2, axis=1)))),
            "relative_l2": float(np.linalg.norm(error) / max(denominator, 1e-12)),
            "mean_absolute_magnitude_error": float(np.mean(np.abs(magnitude_error))),
            "magnitude_rmse": float(np.sqrt(np.mean(magnitude_error**2))),
            "global_cosine_similarity": float(
                np.sum(simulation * prediction) / max(cosine_denominator, 1e-12)
            ),
            "absolute_error_percentiles": {
                str(percentile): float(np.percentile(vector_error, percentile))
                for percentile in (50, 90, 95, 99, 100)
            },
        },
        "speed_magnitude": {
            "simulation_mean": float(np.mean(sim_magnitude)),
            "prediction_mean": float(np.mean(pred_magnitude)),
            "relative_l2": float(
                np.linalg.norm(magnitude_error)
                / max(float(np.linalg.norm(sim_magnitude)), 1e-12)
            ),
        },
        "components": component_metrics,
    }


def plot_comparison(
    simulation: np.ndarray,
    prediction: np.ndarray,
    output_path: Path,
    case_label: str,
    beta_deg: float,
    speed: float,
) -> None:
    sim_magnitude = np.linalg.norm(simulation, axis=1)
    pred_magnitude = np.linalg.norm(prediction, axis=1)
    vector_error = np.linalg.norm(prediction - simulation, axis=1)
    sample_size = min(60_000, len(simulation))
    sample = np.linspace(0, len(simulation) - 1, sample_size, dtype=np.int64)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    ax = axes[0, 0]
    ax.scatter(sim_magnitude[sample], pred_magnitude[sample], s=3, alpha=0.25)
    max_magnitude = max(float(np.max(sim_magnitude)), float(np.max(pred_magnitude)))
    ax.plot([0, max_magnitude], [0, max_magnitude], "k--", linewidth=1)
    ax.set(title="Velocity magnitude", xlabel="Simulation |U| (m/s)", ylabel="POD |U| (m/s)")
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    for index, name in enumerate(COMPONENTS):
        ax.scatter(
            simulation[sample, index],
            prediction[sample, index],
            s=3,
            alpha=0.2,
            label=name,
        )
    component_min = float(min(np.min(simulation), np.min(prediction)))
    component_max = float(max(np.max(simulation), np.max(prediction)))
    ax.plot([component_min, component_max], [component_min, component_max], "k--", linewidth=1)
    ax.set(title="Velocity components", xlabel="Simulation U (m/s)", ylabel="POD U (m/s)")
    ax.legend(markerscale=3)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.hist(vector_error, bins=60, color="tab:purple", alpha=0.8)
    ax.set(title="Absolute vector error", xlabel="|POD U - simulation U| (m/s)", ylabel="Cell count")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    ax.scatter(sim_magnitude[sample], vector_error[sample], s=3, alpha=0.25)
    ax.set(
        title="Error versus simulation speed",
        xlabel="Simulation |U| (m/s)",
        ylabel="Absolute vector error (m/s)",
    )
    ax.grid(alpha=0.25)

    fig.suptitle(f"{case_label}: beta={beta_deg:g}°, U={speed:g} m/s")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare a POD-RBF velocity prediction with an OpenFOAM simulation."
    )
    parser.add_argument(
        "case_dir",
        nargs="?",
        type=Path,
        default=REPO_ROOT / "surrogateModels" / "bt_105_U_11",
        help="OpenFOAM simulation case directory",
    )
    parser.add_argument(
        "--surrogate",
        type=Path,
        default=REPO_ROOT / "cfdCampaigns" / "windInLdW_u.npz",
        help="POD-RBF surrogate NPZ file",
    )
    parser.add_argument(
        "--campaign-dir",
        type=Path,
        default=REPO_ROOT / "cfdCampaigns" / "windInLdW",
        help="Training campaign directory used for the reference mesh",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        help="Output filename prefix (default: CASE_DIR/pod_comparison)",
    )
    args = parser.parse_args()

    case_dir = args.case_dir.resolve()
    surrogate_path = args.surrogate.resolve()
    campaign_dir = args.campaign_dir.resolve()
    if not case_dir.is_dir():
        raise FileNotFoundError(f"Simulation case directory not found: {case_dir}")
    if not surrogate_path.is_file():
        raise FileNotFoundError(f"Surrogate file not found: {surrogate_path}")

    reference_cases = sorted(
        path for path in campaign_dir.iterdir()
        if path.is_dir() and re.match(r"^\d+_bt_", path.name)
    )
    if not reference_cases:
        raise FileNotFoundError(f"No training cases found in {campaign_dir}")
    reference_case = reference_cases[0]
    mesh_digest = verify_mesh_match(case_dir, reference_case)

    beta_deg, speed = read_case_parameters(case_dir)
    time_dir = find_latest_time_dir(case_dir)
    velocity_file = time_dir / "U"
    if not velocity_file.is_file():
        raise ValueError(
            f"{velocity_file} is compressed or missing; provide an ASCII U field for comparison"
        )
    simulation = read_openfoam_u_internal(velocity_file)

    with np.load(surrogate_path, allow_pickle=False) as archive:
        if "fluid_mask" in archive and len(archive["fluid_mask"]) != simulation.shape[0]:
            raise ValueError(
                f"Surrogate mask has {len(archive['fluid_mask'])} cells, "
                f"but simulation has {simulation.shape[0]}"
            )
    model = PodRbfSurrogate.load(surrogate_path, expected_dof=simulation.size)
    prediction = model.predict([beta_deg], [speed])[0].reshape(-1, 3)
    metrics = calculate_metrics(simulation, prediction)

    output_prefix = args.output_prefix or case_dir / "pod_comparison"
    output_prefix = output_prefix.resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = output_prefix.with_suffix(".json")
    png_path = output_prefix.with_suffix(".png")

    report = {
        "case": str(case_dir),
        "simulation_time": time_dir.name,
        "beta_deg": beta_deg,
        "speed_m_per_s": speed,
        "surrogate": str(surrogate_path),
        "reference_mesh_case": str(reference_case),
        "mesh_sha256": mesh_digest,
        "metrics": metrics,
    }
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    plot_comparison(simulation, prediction, png_path, case_dir.name, beta_deg, speed)

    print(f"Compared {case_dir.name} at t={time_dir.name}, beta={beta_deg:g}°, U={speed:g} m/s")
    print(f"Mesh verified against {reference_case.name} (SHA-256 {mesh_digest})")
    print(f"Cells: {metrics['cell_count']}")
    print(f"Vector relative L2 error: {metrics['vector']['relative_l2']:.6g}")
    print(f"Vector RMSE: {metrics['vector']['rmse']:.6g} m/s")
    print(f"Velocity-magnitude relative L2 error: {metrics['speed_magnitude']['relative_l2']:.6g}")
    print(f"Global cosine similarity: {metrics['vector']['global_cosine_similarity']:.6g}")
    print(f"Metrics: {json_path}")
    print(f"Plot: {png_path}")


if __name__ == "__main__":
    main()
