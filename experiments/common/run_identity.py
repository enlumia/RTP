"""Verify experiment inputs before reusing any completed rows."""
import hashlib
from pathlib import Path

from json_io import read_json, read_jsonl, write_json


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_identity(path: Path) -> dict:
    """Track checkpoint changes without loading multi-GB weight shards twice."""
    path = path.resolve(strict=True)
    files = {}
    for p in sorted(path.iterdir()) if path.is_dir() else [path]:
        if not p.is_file():
            continue
        if p.suffix in {".safetensors", ".bin", ".pt", ".pth", ".ckpt"}:
            stat = p.stat()
            files[p.name] = [stat.st_size, stat.st_mtime_ns]
        elif p.suffix in {".json", ".txt", ".model", ".py", ".jinja"}:
            files[p.name] = sha256(p)
    return {"path": str(path), "files": files}


def start_run(directory: Path, config: dict, resume: bool, key: str = "id") -> dict:
    """Resume only matching runs. Never replace an existing run's configuration."""
    settings = directory / "config.json"
    results = directory / "results.jsonl"
    if not (settings.exists() or results.exists()):
        write_json(settings, config)
        return {}
    if not resume:
        raise FileExistsError("Run already exists. Use --resume or a new output directory.")
    if not settings.is_file():
        raise ValueError("Missing config.json. Use a new output directory.")
    previous = read_json(settings)
    if previous != config:
        changed = sorted(k for k in previous.keys() | config.keys()
                         if k not in previous or k not in config or previous[k] != config[k])
        raise ValueError(f"Cannot resume: different {', '.join(changed)}. Use a new output directory.")
    return read_jsonl(results, key=key)
