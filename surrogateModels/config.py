"""Shared JSON configuration loading for surrogate-model applications."""

from __future__ import annotations

import configparser
import json
from pathlib import Path
from typing import Iterable


def load_json_config(
    path: Path,
    required_settings: Iterable[str],
    overrides: Iterable[str] = (),
) -> tuple[configparser.ConfigParser, Path]:
    """Load scalar JSON settings and apply validated ``section.key=value`` overrides."""
    path = Path(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found: {path}") from None
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: invalid JSON at line {error.lineno}, column {error.colno}: {error.msg}") from None

    if not isinstance(document, dict):
        raise ValueError(f"{path}: top-level JSON value must be an object of sections")

    required = set(required_settings)
    known_sections = {setting.split(".", 1)[0] for setting in required}
    config = configparser.ConfigParser(interpolation=None)
    errors = []

    for section, values in document.items():
        if section not in known_sections:
            errors.append(f"unknown section [{section}]")
            continue
        if not isinstance(values, dict):
            errors.append(f"[{section}] must contain a JSON object")
            continue
        config.add_section(section)
        for key, value in values.items():
            setting = f"{section}.{key}"
            if setting not in required:
                errors.append(f"unknown setting [{section}] {key}")
                continue
            if value is None or isinstance(value, dict):
                errors.append(f"[{section}] {key} must be a scalar or JSON array")
                continue
            serialized = json.dumps(value) if isinstance(value, list) else str(value)
            if isinstance(value, bool):
                serialized = str(value).lower()
            config.set(section, key, serialized)

    for override in overrides:
        if "=" not in override:
            errors.append(f"CLI override {override!r} must use section.key=value")
            continue
        setting, value = override.split("=", 1)
        if "." not in setting:
            errors.append(f"CLI override {override!r} must use section.key=value")
            continue
        section, key = setting.split(".", 1)
        if setting not in required:
            errors.append(f"unknown CLI setting {setting!r}")
            continue
        if not config.has_section(section):
            config.add_section(section)
        config.set(section, key, value.strip())

    missing = sorted(setting for setting in required if not config.has_option(*setting.split(".", 1)))
    if missing:
        errors.append("missing required settings: " + ", ".join(missing))
    if errors:
        details = "\n".join(f"  - {error}" for error in errors)
        raise ValueError(f"{path}: configuration errors:\n{details}")

    return config, path.resolve().parent