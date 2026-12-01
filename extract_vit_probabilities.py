import argparse
import json
import logging
import math
import os
import warnings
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

            # Preprocess image (for ViT, this normalises, rescales and resizes images to 224 x 224)
            inputs = processor(images=image_path, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}

            # Forward pass, with inference mode enabled for fastser inference
            with torch.inference_mode():
                outputs = model(**inputs, output_hidden_states=True)

            # Logits is shape (batch_size, num_classes)
            pred_label = outputs.logits.argmax(-1).item()
            pred_label_name = get_label_name(full_dataset, pred_label)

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
                logger.info("Extracting attention weights")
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

    logger.info("Completed writing initial strengths to %s", output_path.resolve())
    logger.info("Time taken: %s", time.time() - start_time)

if __name__ == "__main__":
    main()
