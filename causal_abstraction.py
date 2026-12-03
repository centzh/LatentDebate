"""Load Table 1 ViT strengths with run_table1.load_input."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'table1'))

from run_table1 import load_input, read_json
from propagate import propagate, propagate_at_location
import random
from itertools import combinations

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

def _sign_from_cls(matrix: np.ndarray) -> np.ndarray:
    """Map CLS strength at the last layer to +1 / -1 / 0."""
    cls = matrix[0, -1]
    return np.select([cls >= 0, cls < 0], [1, -1], default=0).astype(np.int8)

def main() -> None:
    args = parse_args()
    config = read_json(ROOT / args.config_file)
    data_dir = args.data_dir / args.data_subdir
    num_pairs = 50

    for model in config['models']:
        for dataset, file in zip(config['datasets'], model['files']):
            path = data_dir / file
            raw, answers, answer_texts, ground_truth, ground_truth_texts, weights = load_input(
                path,
                config,
            )
            print(
                f'{model["name"]} / {dataset["name"]} / {file}: '
                f'records={len(answers)} strengths={raw.shape} '
                f'weights={None if weights is None else weights.shape}',
                flush=True,
            )
            strengths = propagate(raw, linear=True)

            pairs = list(combinations(range(len(answers)), 2))
            pairs = random.sample(pairs, num_pairs)

            for pair in pairs:
                p1, p2 = pair
                a = strengths[p1].copy()
                b = strengths[p2].copy()
                for i in range(a.shape[0]):
                    for j in range(a.shape[1]):
                        a[i, j] = b[i, j]
                        a = propagate_at_location(a, i, j, linear=True)
                        pred = _sign_from_cls(a)
                        
if __name__ == '__main__':
    main()
