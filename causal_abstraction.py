"""Load Table 1 ViT strengths with run_table1.load_input."""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path
import random

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'table1'))

from extract_vit_probabilities import load_config
from propagate import propagate
from run_table1 import load_input, load_vision_image_dataset, read_json

random.seed(42)

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--data-subdir', type=str, default='vit/food101')
    parser.add_argument(
        '--config-file',
        type=str,
        default='table1/vit/food101/cheesecake_chocolate_cake.json',
    )
    return parser.parse_args()

def load_vit(model_pretrained: str, model_device_map: str):
    processor = AutoImageProcessor.from_pretrained(model_pretrained)
    model = AutoModelForImageClassification.from_pretrained(
        model_pretrained,
        device_map=model_device_map,
    )
    model.eval()
    device = next(model.parameters()).device
    return processor, model, device


def hidden_states_for_image(processor, model, device, image) -> torch.Tensor:
    """Encoder states for one image. Shape is (layers, tokens, hidden)."""
    inputs = processor(images=image, return_tensors='pt')
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True)
    # (num_layers, batch, num_tokens, hidden_size). Index 0 is the embedding output.
    all_hidden_states = torch.stack(outputs.hidden_states)
    # All hidden states (num_layers, batch, num_tokens, hidden_size).
    # Get all hidden states except the embedding output (first layer)
    return all_hidden_states[1:, 0]


def get_model_interchange_pred(model, base_hidden_states, source_hidden_states, layer: int, chunk: int = 32) -> torch.Tensor:
    """Class logits after swapping each token at one layer. Shape is (tokens, classes)."""
    n_tokens = base_hidden_states.shape[0]
    logits = []
    with torch.inference_mode():
        # Iterate over the tokens in chunks to avoid memory issues
        for chunk_start in range(0, n_tokens, chunk):
            # Get the indices of the tokens to be interchanged
            chunk_stop = min(chunk_start + chunk, n_tokens) 
            chunk_indices = torch.arange(chunk_start, chunk_stop, device=base_hidden_states.device)

            num_tokens_in_chunk = chunk_indices.numel()
            # base has shape (num_tokens, num_layers, hidden_size)
            # base.unsqueeze(0) has shape (1, num_tokens, num_layers, hidden_size)
            # expand base to have shape (num_tokens_in_chunk, num_tokens, num_layers, hidden_size)
            # The (-1, -1) means keep those dimensions unchanged. Take clone because expand returns a view.
            # batch has shape (num_tokens_in_chunk, num_tokens, hidden_size)

            # batch contains the hidden states of the current chunk of tokens (for base input)
            batch = base_hidden_states.unsqueeze(0).expand(num_tokens_in_chunk, -1, -1).clone()

            # rows has shape (num_tokens_in_chunk,)
            rows = torch.arange(num_tokens_in_chunk, device=base_hidden_states.device)
            
            # Perform the token interchange intervention for the given layer
            batch[rows, chunk_indices] = source_hidden_states[chunk_indices]

            for block in model.vit.layers[layer + 1:]:
                batch = block(batch)

            # batch has shape (num_tokens_in_chunk, num_tokens, hidden_size)
            # at this point, the batch represents the hidden states of the final layer after layernorm
            batch = model.vit.layernorm(batch)

            # Get the prediction by looking at the CLS token for the final layer 
            # Because we have already processed the batch through all layers of the ViT model, we don't need to specify the final layer
            batch_pred_logits = model.classifier(batch[:, 0])

            logits.append(batch_pred_logits)

    return torch.cat(logits, dim=0)


def get_hypothesis_interchange_pred(
    base: np.ndarray,
    source: np.ndarray,
    layer: int,
    strategy: str = 'linear',
) -> np.ndarray:
    """Perform token interchange intervention between the hypothesis and source intermediate outputs for entire specified layer
    and return the prediction of the model for the given strategy."""
    num_tokens = base.shape[0]
    # Insert new axis of length 1 with None at the front

    # base[None] has shape (1, num_tokens, num_layers)
    # Edited has shape (num_tokens, num_tokens, num_layers)
    edited = np.repeat(base[None], num_tokens, axis=0)

    # Perform the token interchange intervention for the given layer
    # For instance, if we're changing token (120, 6), then 
    # we should replace edited[120, 120, 6] with source[120, 6]
    edited[np.arange(num_tokens), np.arange(num_tokens), layer] = source[:, layer]

    # Propagate takes (num_records, num_tokens, num_layers). Each record is one token interchange.
    if strategy == 'linear':
        propagated = propagate(edited, linear=True)
    elif strategy == 'quadratic':
        propagated = propagate(edited, quadratic=True)
    elif strategy == 'cls_only':
        propagated = propagate(edited, cls_only=True)
    elif strategy == 'cls_patch_only':
        propagated = propagate(edited, cls_patch_only=True)
    elif strategy == 'cls_attention':
        propagated = propagate(edited, cls_attention=True)
    elif strategy == 'full_attention':
        propagated = propagate(edited, full_attention=True)
    else:
        raise ValueError(f"Invalid strategy: {strategy}")

    # Retrieve the prediction by looking at the CLS token of the last layer
    return np.where(propagated[:, 0, -1] >= 0, 1, -1)

def main() -> None:
    args = parse_args()
    config_path = ROOT / args.config_file
    config = read_json(config_path)
    data_dir = args.data_dir / args.data_subdir
    num_pairs = 50

    extract_config = load_config(
        ROOT / 'config' / 'vit' / config_path.parent.name / f'{config_path.stem}.yaml'
    )
    processor, vit, device = load_vit(
        extract_config['model']['pretrained'],
        'mps',
    )
    positive_index = vit.config.label2id[config['positive_class']]
    negative_index = vit.config.label2id[config['negative_class']]

    count = 0
    for model_config in config['models']:
        model_name = model_config['name']
        for dataset, file in zip(config['datasets'], model_config['files']):
            path = data_dir / file
            raw, answers, answer_texts, ground_truth, ground_truth_texts, weights = load_input(
                path,
                config,
            )
            images = load_vision_image_dataset(config)
            hidden_cache: dict[int, torch.Tensor] = {}

            def cached_hidden_states(index: int) -> torch.Tensor:
                if index not in hidden_cache:
                    record = images[index]
                    image = record.get('img') or record.get('image')
                    hidden_cache[index] = hidden_states_for_image(processor, vit, device, image)
                return hidden_cache[index]

            pairs = list(combinations(range(len(answers)), 2))
            pairs = random.sample(pairs, num_pairs)

            for pair in tqdm(pairs, desc="Causal abstraction"):
                base_idx, source_idx = pair
                base_strengths = raw[base_idx]
                source_strengths = raw[source_idx]
                num_tokens = base_strengths.shape[0]
                num_layers = base_strengths.shape[1]
                # Get hidden states for the two images
                base_hidden_states = cached_hidden_states(base_idx)
                source_hidden_states = cached_hidden_states(source_idx)

                # Initialize agreements matrix to store interchange agreements
                agreements = np.zeros((num_tokens, num_layers))

                for layer in range(num_layers):
                    # Get hypothesis prediction after interchange intervention
                    hypothesis_pred = get_hypothesis_interchange_pred(base_strengths, source_strengths, layer)

                    # Get model prediction after interchange intervention
                    logits = get_model_interchange_pred(
                        vit, base_hidden_states[layer], source_hidden_states[layer], layer,
                    )
                    model_pred = torch.where(
                        logits[:, int(positive_index)] >= logits[:, int(negative_index)],
                        1,
                        -1,
                    ).cpu().numpy()
                    agreements[:, layer] = hypothesis_pred == model_pred

                count += agreements.mean()
                
            print(f"Model {model_name} / Dataset {dataset} / File {file}: {count / num_pairs}")

if __name__ == '__main__':
    main()
