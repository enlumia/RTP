"""Launch a frozen, reportable HSAR grid without modifying formal presets."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from json_io import read_json, write_json


RELEASE_ROOT = Path(__file__).resolve().parents[2]
PRESETS_PATH = RELEASE_ROOT / "configs" / "rtp_presets.json"


def _preset(name: str) -> dict:
    payload = read_json(PRESETS_PATH)
    by_name = {str(row["id"]): row for row in payload["presets"]}
    if name not in by_name:
        raise ValueError(f"Unknown RTP preset in experiment config: {name}")
    return by_name[name]


def _runner(model: str) -> Path:
    candidates = {
        "qwen25": RELEASE_ROOT / "rtp/adapters/qwen25/rtp_runner.py",
        "qwen3": RELEASE_ROOT / "rtp/adapters/qwen3/rtp_runner.py",
        "internvl3": RELEASE_ROOT / "rtp/adapters/internvl3/rtp_runner.py",
    }
    try:
        return candidates[model]
    except KeyError as error:
        raise ValueError(f"Unsupported model kind: {model}") from error


def _validate_frozen_spec(spec: dict, preset: dict) -> None:
    """Check that shared settings match the preset before launching the grid."""
    declared = dict(spec.get("frozen_shared_settings", {}))
    for key in ("attention_layer", "hidden_layers", "sigma", "lambda", "max_pixels", "max_tiles"):
        if key in declared and declared[key] != preset.get(key):
            raise ValueError(
                f"Frozen analysis setting {key}={declared[key]!r} conflicts with "
                f"preset {preset['id']} value {preset.get(key)!r}"
            )
    if "component_limit_per_role" in declared and int(declared["component_limit_per_role"]) != 100:
        raise ValueError("Reportable HSAR grids use the fixed 100-component-per-role limit")
    values = list(spec["values"])
    if not values or len({str(value) for value in values}) != len(values):
        raise ValueError("A grid must declare at least one unique value")


def command_for(
    spec: dict,
    preset: dict,
    args: argparse.Namespace,
    value: float | str,
    index: int,
) -> tuple[Path, list[str]]:
    model = str(preset["model"])
    output = args.output_root / f"{spec['grid_parameter']}_{index:02d}_{str(value).replace('.', 'p')}"
    command = [
        args.python,
        str(_runner(model)),
        "--dataset", str(preset["dataset"]),
        "--dataset-path", str(args.dataset_path),
        "--model-path", str(args.model_path),
        "--workspace-root", str(args.workspace_root),
        "--output-dir", str(output),
        "--attention-layer", str(preset["attention_layer"]),
        "--hidden-layers", ",".join(str(item) for item in preset["hidden_layers"]),
        "--sigma", str(preset["sigma"]),
        "--alpha", str(preset["alpha"]),
        "--lambda-residual", str(preset["lambda"]),
        "--hsar-variant", str(spec.get("hsar_variant", "full_hsar")),
        "--experimental",
    ]
    parameter = str(spec["grid_parameter"])
    if parameter == "alpha":
        command[command.index("--alpha") + 1] = str(value)
    elif parameter == "lambda":
        command[command.index("--lambda-residual") + 1] = str(value)
    else:
        raise ValueError(f"Unsupported grid parameter: {parameter}")
    if model in {"qwen25", "qwen3"}:
        command.extend([
            "--max-pixels", str(preset["max_pixels"]),
            "--answer-max-new-tokens", str(preset["answer_max_new_tokens"]),
        ])
    else:
        command.extend([
            "--max-tiles", str(preset["max_tiles"]),
            "--vision-microbatch-size", str(preset["vision_microbatch_size"]),
            "--language-mlp-chunk-size", str(preset["language_mlp_chunk_size"]),
            "--language-norm-chunk-size", str(preset["language_norm_chunk_size"]),
        ])
    if args.ids:
        command.extend(["--ids", args.ids])
    if args.resume:
        command.append("--resume")
    return output, command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--ids", help="Optional comma-separated IDs for a smoke run.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    spec = read_json(args.config)
    required = {"experiment", "preset", "grid_parameter", "values"}
    missing = required - set(spec)
    if missing:
        raise ValueError(f"Experiment config is missing: {sorted(missing)}")
    if not args.model_path.exists() or not args.dataset_path.is_file():
        raise FileNotFoundError("--model-path and --dataset-path must exist")
    args.output_root.mkdir(parents=True, exist_ok=True)
    preset = _preset(str(spec["preset"]))
    _validate_frozen_spec(spec, preset)
    resolved = {
        "experiment": spec["experiment"],
        "frozen_spec": spec,
        "preset": preset,
        "model_path": str(args.model_path),
        "dataset_path": str(args.dataset_path),
        "workspace_root": str(args.workspace_root),
        "commands": [],
    }
    for index, value in enumerate(spec["values"]):
        output, command = command_for(spec, preset, args, value, index)
        resolved["commands"].append({"value": value, "output_dir": str(output), "command": command})
        print("Launching:", subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, cwd=RELEASE_ROOT, check=True)
    write_json(args.output_root / "resolved_config.json", resolved)


if __name__ == "__main__":
    main()
