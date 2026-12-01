import argparse
import json
import logging
import math
import os
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForImageClassification
from transformers.utils import logging

from huggingface_hub import login
from huggingface_hub.utils import disable_progress_bars

logging.set_verbosity_error()
logger = logging.get_logger(__name__)

HERE = Path(__file__).resolve().parent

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


    if not include_classes:
        return dataset
    allowed = {get_label(dataset, name) for name in include_classes}
    labels = np.asarray(dataset["label"])
    indices = np.nonzero(np.isin(labels, list(allowed)))[0]
    return dataset.select(indices)


def _reshape_for_heads(tensor: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """(batch, seq, hidden) -> (batch, num_heads, seq, head_dim)."""
    seq_len, _ = tensor.shape
    return tensor.view(seq_len, num_heads, head_dim)


def get_weights(
    model: AutoModelForImageClassification,
    initial_strengths: torch.Tensor,
    hidden_states: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """
    Full attention weights, shape (layers, tokens, tokens).

    Mean pre-softmax logits over heads, then sigmoid centered on that matrix.
    """
    vit = model.vit
    num_heads = model.config.num_attention_heads
    head_dim = model.config.hidden_size // num_heads
    num_tokens = initial_strengths.shape[-1]
    scale = 1.0 / math.sqrt(head_dim)

    weight_rows: list[torch.Tensor] = []

    for layer_idx, layer in enumerate(vit.layers):
        h = hidden_states[layer_idx]
        h_norm = layer.layernorm_before(h)

        q = _reshape_for_heads(layer.attention.q_proj(h_norm), num_heads, head_dim)
        k = _reshape_for_heads(layer.attention.k_proj(h_norm), num_heads, head_dim)
        
        attn_logits = q.permute(1, 0, 2) @ k.permute(1, 2, 0) * scale
        cls_patch_logits = attn_logits.mean(dim=0)

        patch_weights = cls_patch_logits
        temperature = 0.5
        patch_weights = torch.sigmoid(
            (patch_weights - patch_weights.mean()) / temperature
        )
        weight_rows.append(patch_weights)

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
    full_dataset = load_dataset(hub_id, split=split)
    dataset = select_dataset(full_dataset, include_classes)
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

    with output_path.open("w", encoding="utf-8") as f:
        for instance in tqdm(dataset, desc="Calculating initial strengths"):
            image_path = instance.get("img") or instance.get("image")
            label = instance.get("label")

            inputs = processor(images=image_path, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.inference_mode():
                outputs = model(**inputs, output_hidden_states=True)

            pred_label = outputs.logits.argmax(-1).item()
            pred_label_name = get_label_name(full_dataset, pred_label)

            hidden_states = torch.stack(outputs.hidden_states).squeeze()
            # hidden_states[0] refers to activations after embeddings (before first encoder block)
            # so take hidden_states[1:] to get activations after first encoder block
            hidden_states = hidden_states[1:, :, :]
         
            interpreted_activations = model.classifier(hidden_states)
            pair_logits = interpreted_activations[..., [positive_label, negative_label]]
            pair_probs = torch.softmax(pair_logits, dim=-1)
            initial_strengths = pair_probs[..., 0]
            initial_strengths = 2*(initial_strengths - 0.5)

            if extract_attention_weights:
                weights = get_weights(
                    model,
                    initial_strengths,
                    hidden_states,
                )
               
            data = {
                "label": label,
                "result": {
                    "query": {
                        "query": str(image_path),
                        "query_probs": initial_strengths.detach().cpu().tolist(),
                    },
                    "answer": {
                        "answer": pred_label_name,
                    },
                },
            }
            if extract_attention_weights:
                data["weights"] = weights.detach().cpu().tolist()
            f.write(json.dumps(data) + "\n")

    logger.info("Completed writing initial strengths to %s", output_path.resolve())


if __name__ == "__main__":
    main()
