"""Misclassification share for every CIFAR-10-C corruption and class pair.

One ViT load. Logits only: no hidden states, no attention, no JSONL.
Each pair uses the same test indices as extract (first ``samples_per_dataset``
matches at the configured severity). An image that sits in two pairs is
classified once per corruption. Resize and normalization follow the ViT
preprocessor (224, mean 0.5, std 0.5) and run as a tensor batch.

The Average column is the unweighted mean of the pair shares. Every pair has
the same count, so that mean is also the pooled share. No corruption is that
same average on the clean CIFAR-10 images at those indices. The indices do
not depend on the corruption, so the column is constant down the table.

    uv run cifar10c_misclassification.py
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForImageClassification

from extract_vit_probabilities import (
    HERE,
    _CIFAR10C_CLASSES,
    class_match_indices,
    samples_per_dataset,
)

MODEL = "nateraw/vit-base-patch16-224-cifar10"
CONFIG_DIR = HERE / "config" / "vit" / "cifar10_c"
DATA_ROOT = HERE / "CIFAR-10-C"
OUTPUT = HERE / "vit_results" / "cifar10_c" / "misclassification_by_corruption.csv"
BATCH = 64


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pair_configs() -> list[tuple[str, dict]]:
    configs = []
    for path in sorted(CONFIG_DIR.glob("*_weighted.yaml")):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        configs.append((path, cfg))
    if not configs:
        raise FileNotFoundError(f"No weighted configs in {CONFIG_DIR}")
    return configs


def severity_and_limit(configs: list[tuple[Path, dict]]) -> tuple[int, int]:
    severities = {int(cfg["dataset"]["severity"]) for _, cfg in configs}
    if len(severities) != 1:
        raise ValueError(f"CIFAR-10-C configs disagree on severity: {sorted(severities)}")
    limits = {samples_per_dataset(path) for path, _ in configs}
    if len(limits) != 1 or None in limits:
        raise ValueError(f"CIFAR-10-C configs disagree on sample size: {sorted(limits)}")
    return severities.pop(), limits.pop()


def pair_index_sets(labels: np.ndarray, configs, limit: int) -> dict[str, np.ndarray]:
    names = {name: index for index, name in enumerate(_CIFAR10C_CLASSES)}
    sets = {}
    for path, cfg in configs:
        classes = cfg["dataset"]["include_classes"]
        sets[path.stem.removesuffix("_weighted")] = class_match_indices(
            labels, [names[name] for name in classes], limit
        )
    return sets


def corruptions() -> list[str]:
    names = sorted(path.stem for path in DATA_ROOT.glob("*.npy") if path.name != "labels.npy")
    if len(names) != 19:
        raise ValueError(f"Expected 19 CIFAR-10-C corruptions, found {len(names)}")
    return names


def predict(model, images: np.ndarray, device: torch.device) -> np.ndarray:
    """Argmax class for uint8 images (N, 32, 32, 3)."""
    dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
    preds = []
    for start in range(0, len(images), BATCH):
        batch = torch.from_numpy(np.ascontiguousarray(images[start:start + BATCH]))
        batch = batch.to(device).permute(0, 3, 1, 2).float().div_(255)
        batch = F.interpolate(batch, size=(224, 224), mode="bilinear", align_corners=False)
        batch = batch.sub_(0.5).div_(0.5).to(dtype)
        with torch.inference_mode():
            logits = model(pixel_values=batch).logits
        preds.append(logits.argmax(dim=-1).to("cpu"))
    return torch.cat(preds).numpy()


def shares_from_predictions(
    pred: np.ndarray,
    union: np.ndarray,
    labels: np.ndarray,
    pairs: dict[str, np.ndarray],
) -> dict[str, float]:
    shares = {}
    for pair, indices in pairs.items():
        pos = np.searchsorted(union, indices)
        shares[pair] = float(np.mean(pred[pos] != labels[indices]))
    shares["Average"] = float(np.mean([shares[pair] for pair in pairs]))
    return shares


def uncorrupted_share(
    union: np.ndarray,
    labels: np.ndarray,
    pairs: dict[str, np.ndarray],
    model,
    device: torch.device,
) -> float:
    """Clean CIFAR-10 misclassification share on the indices used for every corruption."""
    from datasets import load_dataset

    clean = load_dataset("uoft-cs/cifar10", split="test")
    images = np.stack([np.asarray(clean[int(i)]["img"], dtype=np.uint8) for i in union])
    pred = predict(model, images, device)
    return shares_from_predictions(pred, union, labels, pairs)["Average"]


def rates_for_corruption(
    name: str,
    sl: slice,
    union: np.ndarray,
    labels: np.ndarray,
    pairs: dict[str, np.ndarray],
    model,
    device: torch.device,
) -> dict[str, float]:
    images = np.asarray(np.load(DATA_ROOT / f"{name}.npy", mmap_mode="r")[sl][union])
    return shares_from_predictions(predict(model, images, device), union, labels, pairs)


def write_table(rows: list[dict[str, object]], columns: list[str]) -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    header = " ".join(f"{column:>22}" for column in columns)
    print(header)
    for row in rows:
        cells = []
        for column in columns:
            value = row[column]
            cells.append(f"{value:>22}" if column == "corruption" else f"{value:22.4f}")
        print(" ".join(cells))
    print(f"Wrote {OUTPUT}")


def main() -> None:
    started = time.perf_counter()
    configs = pair_configs()
    severity, limit = severity_and_limit(configs)
    labels = np.load(DATA_ROOT / "labels.npy")
    block = len(labels) // 5
    sl = slice((severity - 1) * block, severity * block)
    labels = labels[sl]
    pairs = pair_index_sets(labels, configs, limit)
    union = np.unique(np.concatenate(list(pairs.values())))
    print(
        f"severity {severity}, {limit} images per pair, "
        f"{len(union)} unique images, {len(corruptions())} corruptions",
        flush=True,
    )

    device = pick_device()
    dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
    model = AutoModelForImageClassification.from_pretrained(
        MODEL,
        attn_implementation="sdpa",
        dtype=dtype,
        local_files_only=True,
    ).to(device).eval()
    print(f"ViT is on {device} ({dtype})", flush=True)

    clean_share = uncorrupted_share(union, labels, pairs, model, device)
    print(f"No corruption: {clean_share:.4f}", flush=True)

    columns = ["corruption", "No corruption", "Average", *pairs]
    rows = []
    for name in corruptions():
        shares = rates_for_corruption(name, sl, union, labels, pairs, model, device)
        rows.append({"corruption": name, "No corruption": clean_share, **shares})
        print(f"{name}: average {shares['Average']:.4f}", flush=True)
    rows.sort(key=lambda row: row["Average"], reverse=True)
    write_table(rows, columns)
    print(f"Total run time: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
