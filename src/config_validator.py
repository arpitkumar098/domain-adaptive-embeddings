"""
Configuration Validator
========================
Validates YAML configs against expected schemas.
Catches typos and missing fields BEFORE training crashes.

Usage:
    python -m src.config_validator
"""

import sys
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console

console = Console()

# ── Training Config Schema ───────────────────────────────────────────────────
TRAINING_SCHEMA = {
    "base_model": {"type": str, "required": True},
    "training": {
        "type": dict,
        "required": True,
        "children": {
            "epochs": {"type": int, "min": 1, "max": 100},
            "batch_size": {"type": int, "min": 1, "max": 512},
            "learning_rate": {"type": float, "min": 1e-7, "max": 1e-2},
            "warmup_ratio": {"type": float, "min": 0.0, "max": 1.0},
            "weight_decay": {"type": float, "min": 0.0, "max": 1.0},
            "fp16": {"type": bool},
            "max_grad_norm": {"type": float, "min": 0.1, "max": 10.0},
        },
    },
    "loss": {
        "type": dict,
        "required": True,
        "children": {
            "type": {
                "type": str,
                "allowed": [
                    "MultipleNegativesRankingLoss",
                    "TripletLoss",
                    "CosineSimilarityLoss",
                ],
            },
        },
    },
    "matryoshka": {
        "type": dict,
        "children": {
            "enabled": {"type": bool},
            "dimensions": {"type": list},
        },
    },
}

EVAL_SCHEMA = {
    "baseline_models": {"type": list, "required": True},
    "metrics": {"type": dict, "required": True},
    "statistics": {
        "type": dict,
        "children": {
            "bootstrap_samples": {"type": int, "min": 100, "max": 100000},
            "confidence_level": {"type": float, "min": 0.5, "max": 0.999},
        },
    },
}


def validate_config(config: dict, schema: dict, path: str = "") -> list[str]:
    """Validate a config dict against a schema. Returns list of errors."""
    errors = []

    for key, rules in schema.items():
        full_path = f"{path}.{key}" if path else key

        if key not in config:
            if rules.get("required", False):
                errors.append(f"Missing required key: {full_path}")
            continue

        value = config[key]

        # Type check
        expected_type = rules.get("type")
        if expected_type and not isinstance(value, expected_type):
            errors.append(
                f"{full_path}: expected {expected_type.__name__}, "
                f"got {type(value).__name__}"
            )
            continue

        # Min/max for numbers
        if isinstance(value, (int, float)):
            if "min" in rules and value < rules["min"]:
                errors.append(f"{full_path}: {value} < minimum {rules['min']}")
            if "max" in rules and value > rules["max"]:
                errors.append(f"{full_path}: {value} > maximum {rules['max']}")

        # Allowed values
        if "allowed" in rules and value not in rules["allowed"]:
            errors.append(
                f"{full_path}: '{value}' not in allowed values {rules['allowed']}"
            )

        # Recurse into children
        if "children" in rules and isinstance(value, dict):
            child_errors = validate_config(value, rules["children"], full_path)
            errors.extend(child_errors)

    # Check for unknown keys
    for key in config:
        if key not in schema:
            pass  # Allow extra keys (forward compatibility)

    return errors


def validate_all():
    """Validate all config files."""
    all_valid = True

    # Training config
    train_path = Path("configs/training_config.yaml")
    if train_path.exists():
        with open(train_path) as f:
            config = yaml.safe_load(f)
        errors = validate_config(config, TRAINING_SCHEMA)
        if errors:
            console.print(f"[red]✗ {train_path}:[/red]")
            for e in errors:
                console.print(f"  [red]• {e}[/red]")
            all_valid = False
        else:
            console.print(f"[green]✓ {train_path} — valid[/green]")

    # Eval config
    eval_path = Path("configs/eval_config.yaml")
    if eval_path.exists():
        with open(eval_path) as f:
            config = yaml.safe_load(f)
        errors = validate_config(config, EVAL_SCHEMA)
        if errors:
            console.print(f"[red]✗ {eval_path}:[/red]")
            for e in errors:
                console.print(f"  [red]• {e}[/red]")
            all_valid = False
        else:
            console.print(f"[green]✓ {eval_path} — valid[/green]")

    return all_valid


if __name__ == "__main__":
    console.print("[bold]Config Validation[/bold]\n")
    valid = validate_all()
    if valid:
        console.print("\n[bold green]All configs valid.[/bold green]")
    else:
        console.print("\n[bold red]Config errors found. Fix before training.[/bold red]")
        sys.exit(1)
