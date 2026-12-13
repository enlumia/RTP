"""Shared input checks and image identities for the fixed transfer splits."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLUSTERS = {"zoom": 582, "tree": 312}
CELLS = tuple(f"{ds}_{model}" for ds in CLUSTERS for model in ("qwen25", "internvl3"))


def rgb_cluster(path):
    """Hash decoded pixels and dimensions, independent of filename or encoding."""
    from PIL import Image

    with Image.open(path) as src:
        image = src.convert("RGB")
    digest = hashlib.sha256(str(image.size).encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def frozen_rows(dataset):
    spec = json.loads((ROOT / "configs" / f"{dataset}_manifest.json").read_text())
    return {str(r["id"]): r for r in spec["rows"]}


def check_clusters(dataset, rows):
    count = len({r["rgb_cluster"] for r in rows})
    if count != CLUSTERS[dataset]:
        raise ValueError(f"{dataset}: expected {CLUSTERS[dataset]} image clusters, got {count}")


def load_rows(dataset, manifest):
    """Validate the full split before allowing a subset or any model inference."""
    data = json.loads(manifest.read_text())
    rows = data["rows"]
    expected = frozen_rows(dataset)
    if data.get("dataset", dataset) != dataset or len(rows) != len(expected) or {
        str(r["id"]) for r in rows
    } != set(expected):
        raise ValueError("Use the complete frozen manifest for the requested dataset")
    for row in rows:
        sid = row["id"] = str(row["id"])
        ref = expected[sid]
        if row["gt"] != ref["gt"]:
            raise ValueError(f"Ground-truth label differs: {sid}")
        if hashlib.sha256(row["Text"].encode()).hexdigest() != ref["text_sha256"]:
            raise ValueError(f"Question/option order differs: {sid}")
        if hashlib.sha256(Path(row["image"]).read_bytes()).hexdigest() != ref["image_sha256"]:
            raise ValueError(f"Image differs: {sid}")
        cluster = rgb_cluster(row["image"])
        if row.get("rgb_cluster", cluster) != cluster:
            raise ValueError(f"Image cluster differs: {sid}")
        row.update(image_sha256=ref["image_sha256"], rgb_cluster=cluster)
    check_clusters(dataset, rows)
    return rows
