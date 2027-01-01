#!/usr/bin/env python3
"""
USAGE
  python surrogateModels/nn/run_pipeline.py
  python surrogateModels/nn/run_pipeline.py --set training.epochs=300
  python surrogateModels/nn/run_pipeline.py --predict-only
  python surrogateModels/nn/run_pipeline.py --resume-training
  python surrogateModels/nn/run_pipeline.py --set streamlines.origin='[0,0,20]'

REQUIREMENTS
  Load JSON settings, apply command-line overrides, run Fourier-MLP training,
  checkpoint continuation, or checkpoint-only inference, then render the
  configured target velocity field with plotStreamlines.py. Stop before
  training if required config, case, renderer, or streamline settings are
  missing or invalid.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from surrogateModels.nn.nn import (  # noqa: E402
    NN_REQUIRED_SETTINGS,
    _configured_path,
    _load_config,
    find_latest_time_dir,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train or infer the configured MLP implementation, then render its OpenFOAM streamlines"
    )
    parser.add_argument("--config", type=Path, default=SCRIPT_DIR / "nn.cfg")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
        help="Override any JSON setting; repeat for multiple overrides",
    )
    parser.add_argument(
        "--predict-only", action="store_true", help="Use the saved checkpoint without retraining"
    )
    parser.add_argument(
        "--resume-training", action="store_true",
        help="Continue training from the saved checkpoint for training.epochs additional epochs",
    )
    args = parser.parse_args()
    if args.predict_only and args.resume_training:
        parser.error("--predict-only and --resume-training cannot be used together")

    try:
        config, config_dir = _load_config(args.config, tuple(args.overrides))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    target_dir = _configured_path(config, "target_case", config_dir)
    renderer = Path(config.get("streamlines", "plot_script"))
    if not renderer.is_absolute():
        renderer = (config_dir / renderer).resolve()
    output_path = Path(config.get("streamlines", "output_file"))
    if not output_path.is_absolute():
        output_path = (config_dir / output_path).resolve()
    field_name = config.get("output", "field_name")
    try:
        origin = json.loads(config.get("streamlines", "origin"))
    except json.JSONDecodeError as error:
        parser.error(f"streamlines.origin must be a JSON array of three numbers: {error}")
    if (
        not isinstance(origin, list)
        or len(origin) != 3
        or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
               for value in origin)
    ):
        parser.error("streamlines.origin must be a JSON array of exactly three finite numbers")

    preflight_errors = []
    if not target_dir.is_dir():
        preflight_errors.append(f"target case does not exist: {target_dir}")
    if not renderer.is_file():
        preflight_errors.append(f"streamline renderer does not exist: {renderer}")
    if output_path.suffix.lower() != ".png":
        preflight_errors.append(f"streamlines.output_file must end in .png: {output_path}")
    if not field_name:
        preflight_errors.append("output.field_name must not be empty")
    if preflight_errors:
        parser.error("pipeline preflight failed:\n  - " + "\n  - ".join(preflight_errors))

    model_kind = config.get("model", "kind")
    implementation_files = {
        "with_fourier": "mlp_with_fourier.py",
        "raw": "mlp_raw.py",
    }
    if model_kind not in implementation_files:
        parser.error("model.kind must be 'with_fourier' or 'raw'")
    command = [
        sys.executable,
        str(SCRIPT_DIR / implementation_files[model_kind]),
        "--config",
        str(args.config.resolve()),
    ]
    for override in args.overrides:
        command.extend(("--set", override))
    if args.predict_only:
        command.append("--predict-only")
    if args.resume_training:
        command.append("--resume-training")
    subprocess.run(command, cwd=REPO_ROOT, check=True)

    time_dir = find_latest_time_dir(target_dir)
    field_path = time_dir / field_name
    if not field_path.is_file():
        parser.error(f"MLP prediction field was not created: {field_path}")

    render_command = [
        sys.executable,
        str(renderer),
        field_name,
        "--case",
        str(target_dir),
        "--time",
        time_dir.name,
        "--origin",
        *(str(value) for value in origin),
    ]
    if config.getboolean("streamlines", "color_by_magnitude"):
        render_command.append("--color")
    render_command.extend(("--output", str(output_path)))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(render_command, cwd=REPO_ROOT, check=True)
    print(f"Streamlines: {output_path}")


if __name__ == "__main__":
    main()
