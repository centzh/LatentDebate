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
from propagate import propagate, propagate_at_location
from run_table1 import load_input, load_vision_image_dataset, read_json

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


def hidden_states_for_images(processor, model, device, image_a, image_b):
    """Encoder states for both images. Shape is (layers, tokens, hidden)."""
    inputs = processor(images=[image_a, image_b], return_tensors='pt')
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True)
    # (num_layers, batch, num_tokens, hidden_size). Index 0 is the embedding output.
    all_hidden_states = torch.stack(outputs.hidden_states)
    return all_hidden_states[1:, 0], all_hidden_states[1:, 1]


def logits_from_layer(model, hidden_states: torch.Tensor, layer: int) -> torch.Tensor:
    """Finish the ViT from the output of one encoder layer. Shape is (1, classes)."""
    h = hidden_states[layer].unsqueeze(0)
    with torch.inference_mode():
        for block in model.vit.layers[layer + 1:]:
            h = block(h)
        h = model.vit.layernorm(h)
        return model.classifier(h[:, 0])


def _sign_from_cls(matrix: np.ndarray) -> np.ndarray:
    """Map CLS strength at the last layer to +1 / -1 / 0."""
    cls = matrix[0, -1]
    return np.select([cls >= 0, cls < 0], [1, -1], default=0).astype(np.int8)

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
        extract_config['model']['device_map'],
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
            strengths = propagate(raw, linear=True)
            images = load_vision_image_dataset(config)

            pairs = list(combinations(range(len(answers)), 2))
            pairs = random.sample(pairs, num_pairs)

            for pair in tqdm(pairs, desc="Causal abstraction"):
                p1, p2 = pair
                # a = strengths[p1].copy()
                # b = strengths[p2].copy()
                a = raw[p1].copy()
                b = raw[p2].copy()
                record_a = images[p1]
                record_b = images[p2]
                image_a = record_a.get('img') or record_a.get('image')
                image_b = record_b.get('img') or record_b.get('image')
                hidden_states_a, hidden_states_b = hidden_states_for_images(
                    processor, vit, device, image_a, image_b,
                )
                agreements = np.zeros((a.shape[0], a.shape[1]))
                for token in range(a.shape[0]):
                    for layer in range(a.shape[1]):

                        # Intervene on hypothesis
                        a[token, layer] = b[token, layer]
                        # a = propagate_at_location(a, token, layer, linear=True)
                        a = propagate(a[None], linear=True)[0]
                        hypothesis_pred = _sign_from_cls(a).item()

                        # Intervene on model. States are (layers, tokens, hidden).
                        state = hidden_states_a.clone()
                        state[layer, token] = hidden_states_b[layer, token]
                        logits = logits_from_layer(vit, state, layer)

                        model_pred = 1 if logits[0, int(positive_index)] >= logits[0, int(negative_index)] else -1
                        agreements[token, layer] = hypothesis_pred == model_pred
                
                count += agreements.mean()
                
            print(f"Model {model_name} / Dataset {dataset} / File {file}: {count / num_pairs}")

if __name__ == '__main__':
    main()
