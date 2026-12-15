import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import yaml
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForImageClassification
from transformers.utils import logging

from huggingface_hub import login

logging.set_verbosity_error()
logger = logging.get_logger(__name__)

HERE = Path(__file__).resolve().parent

_CIFAR10C_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

def check_config(cfg: dict):
    hub_id = cfg.get("dataset", {}).get("hub_id")
    split = cfg.get("dataset", {}).get("split")
    include_classes = cfg.get("dataset", {}).get("include_classes")
    positive_class = cfg.get("strength", {}).get("positive_class")
    negative_class = cfg.get("strength", {}).get("negative_class")
    extract_attention_weights = cfg.get("strength", {}).get("extract_attention_weights")
    model_pretrained = cfg.get("model", {}).get("pretrained")
    model_device_map = cfg.get("model", {}).get("device_map")
    output_path = cfg.get("output", {}).get("path")

    if not hub_id or not split or not include_classes:
        raise ValueError("Hub ID, dataset split and include classes must be specified in the config file.")
    elif not isinstance(include_classes, list) or len(include_classes) != 2:
        raise ValueError("Include classes must be a list of 2 classes.")
    elif positive_class == negative_class:
        raise ValueError("Positive and negative classes must be different.")
    elif positive_class not in include_classes or negative_class not in include_classes:
        raise ValueError("Positive and negative classes must be in include classes.")
    elif not model_pretrained:
        raise ValueError("Model pretrained must be specified in the config file.")
    elif not model_device_map:
        raise ValueError("Model device map must be specified in the config file.")
    elif not output_path:
        raise ValueError("Output path must be specified in the config file.")


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_label(dataset, label_name: str) -> int:
    return dataset.features.get("label").str2int(label_name)


def get_label_name(dataset, label_idx: int) -> str:
    return dataset.features.get("label").int2str(label_idx)


def samples_per_dataset(extract_config: Path) -> int | None:
    """Sample size lives only in the matching table1 JSON."""
    table1 = HERE / "table1" / "vit" / extract_config.parent.name / f"{extract_config.stem}.json"
    if not table1.is_file():
        return None
    return json.loads(table1.read_text(encoding="utf-8"))["samples_per_dataset"]


def class_match_indices(labels, include_ids, limit=None) -> np.ndarray:
    """First matching positions, in dataset order. Same indices for CIFAR-10 and CIFAR-10-C."""
    indices = np.nonzero(np.isin(np.asarray(labels), list(include_ids)))[0]
    if limit is not None:
        indices = indices[:limit]
    return indices


def load_cifar10_c(severity=None, include_classes=None, limit=None, corruption="glass_blur"):
    """Local CIFAR-10-C .npy files as a Hugging Face dataset.

    Each corruption file stacks severities 1-5, 10000 images each, in CIFAR-10 test order.
    The kept rows are the same test indices CIFAR-10 keeps for that class pair.
    """
    from datasets import ClassLabel, Dataset, Features, Image
    from PIL import Image as PILImage

    if severity is not None and severity not in range(1, 6):
        raise ValueError("CIFAR-10-C severity must be an integer from 1 to 5.")

    root = HERE / "CIFAR-10-C"
    path = root / f"{corruption}.npy"
    if not path.is_file():
        known = sorted(p.stem for p in root.glob("*.npy") if p.name != "labels.npy")
        raise FileNotFoundError(f"Unknown CIFAR-10-C corruption {corruption!r}. Known: {', '.join(known)}")

    names = {name: index for index, name in enumerate(_CIFAR10C_CLASSES)}
    allowed = list(names.values()) if include_classes is None else [names[name] for name in include_classes]

    labels = np.load(root / "labels.npy")
    block = len(labels) // 5
    sl = slice((severity - 1) * block, severity * block) if severity else slice(None)
    labels = labels[sl]
    indices = class_match_indices(labels, allowed, limit)
    images = np.load(path, mmap_mode="r")[sl]

    features = Features({
        "image": Image(),
        "label": ClassLabel(names=_CIFAR10C_CLASSES),
    })
    return Dataset.from_dict(
        {
            "image": [PILImage.fromarray(np.array(images[i])) for i in indices],
            "label": [int(labels[i]) for i in indices],
        },
        features=features,
    )


def select_dataset(dataset, include_classes: list[str] | None):
    allowed = {get_label(dataset, name) for name in include_classes}
    labels = np.asarray(dataset["label"])
    indices = np.nonzero(np.isin(labels, list(allowed)))[0]
    return dataset.select(indices)


def get_weights(
    model: AutoModelForImageClassification,
    initial_strengths: torch.Tensor,
    hidden_states: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """
    Get raw attention logits (pre-softmax), shape (layers, tokens, tokens).
    """
    # Number of attention heads is specified in the model config
    num_heads = model.config.num_attention_heads

    # Head dimension is the embedding dimension divided by the number of heads 
    head_dim = model.config.hidden_size // num_heads
    num_tokens = initial_strengths.shape[-1]
    scale = 1.0 / math.sqrt(head_dim)

    weight_rows: list[torch.Tensor] = []

    for layer_idx, layer in enumerate(model.vit.layers):
        h = hidden_states[layer_idx]
        h_norm = layer.layernorm_before(h)

        # Extract query and key vectors with shape (seq, embedding_dim)
        q = layer.attention.q_proj(h_norm)
        k = layer.attention.k_proj(h_norm)
        seq_len = h.shape[0]

        # Split embedding dimensin into separate heads
        q = q.view(seq_len, num_heads, head_dim)
        k = k.view(seq_len, num_heads, head_dim)

        attn_logits = q.permute(1, 0, 2) @ k.permute(1, 2, 0) * scale

        # Take the average attention over heads
        patch_logits = attn_logits.mean(dim=0)
        weight_rows.append(patch_logits)

    weights = torch.stack(weight_rows, dim=0)
    return weights


def parse_args():
    parser = argparse.ArgumentParser(description="Extract ViT token-layer probabilities to JSONL.")
    parser.add_argument(
        "--config",
        type=Path,
        default=HERE / "config" / "cifar10" / "cat_dog.yaml",
        help="YAML configuration file",
    )
    return parser.parse_args()


def main():
    start_time = time.time()
    args = parse_args()
    cfg = load_config(args.config)
    check_config(cfg)

    # Extract config values
    hub_id = cfg.get("dataset", {}).get("hub_id")
    split = cfg.get("dataset", {}).get("split")
    include_classes = cfg.get("dataset", {}).get("include_classes")
    positive_class = cfg.get("strength", {}).get("positive_class")
    negative_class = cfg.get("strength", {}).get("negative_class")
    extract_attention_weights = bool(cfg["strength"].get("extract_attention_weights", False))
    model_pretrained = cfg.get("model", {}).get("pretrained")
    model_device_map = cfg.get("model", {}).get("device_map")
    output_path = cfg.get("output", {}).get("path")

    # Login to Hugging Face
    login()

    # Load dataset
    sample_size = samples_per_dataset(args.config)
    if hub_id == "CIFAR-10-C":
        dataset = load_cifar10_c(
            cfg.get("dataset", {}).get("severity"),
            include_classes,
            sample_size,
            corruption=cfg.get("dataset", {}).get("corruption", "glass_blur"),
        )
        full_dataset = dataset
    else:
        full_dataset = load_dataset(hub_id, split=split)
        allowed = [get_label(full_dataset, name) for name in include_classes]
        indices = class_match_indices(full_dataset["label"], allowed, sample_size)
        dataset = full_dataset.select(indices.tolist())
    positive_label = get_label(full_dataset, positive_class)
    negative_label = get_label(full_dataset, negative_class)

    # Load model
    processor = AutoImageProcessor.from_pretrained(model_pretrained)
    model = AutoModelForImageClassification.from_pretrained(
        model_pretrained,
        device_map=model_device_map,
    )

    # Set model to evaluation mode
    model.eval()
    device = next(model.parameters()).device

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_images = 0
    n_misclassified = 0
    with output_path.open("w", encoding="utf-8") as f:
        for instance in tqdm(dataset, desc="Calculating initial strengths"):
            image_path = instance.get("img") or instance.get("image")
            label = instance.get("label")

            # Preprocess image (for ViT, this normalises, rescales and resizes images to 224 x 224)
            inputs = processor(images=image_path, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}

            # Forward pass, with inference mode enabled for fastser inference
            with torch.inference_mode():
                outputs = model(**inputs, output_hidden_states=True)

            # Logits is shape (batch_size, num_classes)
            pred_label = outputs.logits.argmax(-1).item()
            pred_label_name = get_label_name(full_dataset, pred_label)
            n_images += 1
            n_misclassified += int(pred_label) != int(label)

            # Hidden states is shape (num_layers, batch_size, num_tokens, hidden_size)
            # Stack hidden states and squeeze to remove batch dimension
            # After, hidden_states is shape (num_layers, num_tokens, hidden_size)
            all_hidden_states = torch.stack(outputs.hidden_states).squeeze()

            # hidden_states[0] refers to activations after ViT embedding block (before first encoder block)
            # so take hidden_states[1:] to get activations after first encoder block
            hidden_states = all_hidden_states[1:, :, :]

            # Apply unembedding matrix to get intermediate outputs with shape (num_layers, num_tokens, num_classes)
            intermediate_outputs = model.classifier(hidden_states)

            # Extract logits for positive and negative classes with shape (num_layers, num_tokens, 2)
            pair_logits = intermediate_outputs[..., [positive_label, negative_label]]

            # Apply softmax to get probabilities with shape (num_layers, num_tokens, 2)
            pair_probs = torch.softmax(pair_logits, dim=-1)

            # Extract probabilities for positive class with shape (num_layers, num_tokens)
            initial_strengths = pair_probs[..., 0]

            # Scale to -1 to 1 range
            initial_strengths = 2*(initial_strengths - 0.5)

            # Extract attention weights if specified in config
            if extract_attention_weights:
                weights = get_weights(
                    model,
                    initial_strengths,
                    all_hidden_states, # Use all hidden states, including before first encoder block
                )
               
            data = {
                "label": label,
                "result": {
                    "query": {
                        "query": str(image_path),
                        "query_probs": initial_strengths.tolist(),
                    },
                    "answer": {
                        "answer": pred_label_name,
                    },
                },
            }
            if extract_attention_weights:
                data["weights"] = weights.tolist()
            f.write(json.dumps(data) + "\n")

    rate = n_misclassified / n_images
    print(f"Misclassification rate: {rate:.4f} ({n_misclassified}/{n_images})")
    print(f"Completed writing initial strengths to {output_path.resolve()}")
    print(f"Time taken: {time.time() - start_time:.1f}")

if __name__ == "__main__":
    main()
