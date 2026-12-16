"""Train XGBoost misclassification detectors from per-example ViT features.

Algorithm
---------
Same XGBoost protocol as ``table2/run.py``: 100 trees, maximum depth 2,
learning rate 0.03, instance subsample 0.8, column subsample 0.8, logistic
loss. Seeds are 42, 43, and 44. Performance is AUROC on a held-out half,
summarized as the mean and sample standard deviation across seeds.

Decisions
---------
- An instance is one image. Each propagation strategy is a separate 15-column
  feature set for that image, so each strategy gets its own classifier.
  Strategy rows are not stacked as extra training instances.
- The label is the glass-blur mistake from
  ``cifar10c_misclassification.py``: the 10-way argmax of
  ``nateraw/vit-base-patch16-224-cifar10`` differs from the CIFAR-10-C class.
  Image order matches the JSONL rows. These are the rates in
  ``vit_results/cifar10_c/misclassification_by_corruption.csv``, not the
  ``answer`` string stored in the JSONL.
- The split is 50/50 and stratified by the misclassification label inside
  each class pair, with ``random_state=0``. The same indices are used for every
  boosting seed. Table 2 instead takes a fixed ordered half (rows 0–249 test,
  250–499 train). That ordered half puts all 7 automobile/truck errors into
  train, so the test AUROC is undefined. Stratifying keeps errors in both halves.
- One classifier per strategy is fit on the training images from all five
  pairs together. Several pairs have fewer than 10 errors, so a separate model
  per pair would be fit on a handful of positive examples. AUROC is reported on
  the pooled test images and, separately, on each pair's test images.
- Each strategy is scored on all 15 columns, and on each triplet alone. A
  triplet is one statistic across the three layer regions, matching Table 2's
  isolated feature groups (AvgInit, VarInit, AvgFin, VarFin), plus NumAttkInit.
  NumAttkInit counts sign disagreements on the input matrix, which is what
  Table 2 does. Table 2's Latent Debate Detector drops the earliest region;
  these runs keep all three regions inside every triplet.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np


def _ensure_xgboost():
    """Re-exec with scikit-learn's OpenMP library when the system one is absent."""
    try:
        import xgboost  # noqa: F401
        return
    except Exception as error:
        if os.environ.get('LATENT_XGB_REEXEC') == '1' or __name__ != '__main__':
            raise error
    import sklearn

    lib_dir = str(Path(sklearn.__file__).resolve().parent / '.dylibs')
    env = os.environ.copy()
    env['DYLD_LIBRARY_PATH'] = lib_dir + os.pathsep + env.get('DYLD_LIBRARY_PATH', '')
    env['LATENT_XGB_REEXEC'] = '1'
    os.execve(sys.executable, [sys.executable, *sys.argv], env)


_ensure_xgboost()

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from xgboost import XGBClassifier

from extract_features import FEATURE_NAMES, STRATEGIES

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
SPLIT_SEED = 0
# One statistic across the three layer regions. Column order matches FEATURE_NAMES.
FEATURE_GROUPS = {
    'All': list(range(len(FEATURE_NAMES))),
    'AvgInit': [0, 4, 8],
    'VarInit': [1, 5, 9],
    'AvgFin': [2, 6, 10],
    'VarFin': [3, 7, 11],
    'NumAttkInit': [12, 13, 14],
}
CLASSIFIER = {
    'objective': 'binary:logistic',
    'n_estimators': 100,
    'max_depth': 2,
    'learning_rate': 0.03,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 1,
    'reg_lambda': 1,
    'reg_alpha': 0,
    'eval_metric': 'logloss',
    'tree_method': 'hist',
    'device': 'cpu',
    'n_jobs': 2,
}


def glass_blur_mistakes() -> dict[str, np.ndarray]:
    """Per-image glass-blur mistakes, in JSONL row order for each class pair.

    Same forward pass, indices, and comparison as
    ``cifar10c_misclassification.py``.
    """
    import torch
    from transformers import AutoModelForImageClassification

    root = HERE.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from cifar10c_misclassification import (
        DATA_ROOT,
        MODEL,
        pair_configs,
        pair_index_sets,
        pick_device,
        predict,
        severity_and_limit,
    )

    configs = pair_configs()
    severity, limit = severity_and_limit(configs)
    labels = np.load(DATA_ROOT / 'labels.npy')
    block = len(labels) // 5
    severity_slice = slice((severity - 1) * block, severity * block)
    labels = labels[severity_slice]
    pairs = pair_index_sets(labels, configs, limit)
    # Union is the set of all indices that are in any of the pairs 
    # This is not going to be 500 * num_pairs because of duplicates 
    # But this can be something we fix later
    union = np.unique(np.concatenate(list(pairs.values())))
    device = pick_device()
    dtype = torch.float16 if device.type in ('cuda', 'mps') else torch.float32
    model = AutoModelForImageClassification.from_pretrained(
        MODEL,
        attn_implementation='sdpa',
        dtype=dtype,
        local_files_only=True,
    ).to(device).eval()
    # Load all severities for glass blur corruption 
    all_severity_images = np.asarray(np.load(DATA_ROOT / 'glass_blur.npy', mmap_mode='r'))
    severity_images = all_severity_images[severity_slice]
    # Only get subset of images
    # These are images that are glass blur, highest severity, be
    images = severity_images[union]
    predicted = predict(model, images, device)
    mistakes = {}
    for pair, indices in pairs.items():
        position = np.searchsorted(union, indices)
        mistakes[pair] = (predicted[position] != labels[indices]).astype(np.int64)
    return mistakes


def load_labels(config_dir: Path, data_dir: Path) -> list[dict]:
    """Glass-blur mistake labels in the same order as ``extract_features.py``."""
    del data_dir
    mistakes = glass_blur_mistakes()
    rows = []
    index = 0
    for config_path in sorted(config_dir.glob('*.json')):
        config = json.loads(config_path.read_text(encoding='utf-8'))
        pair = f"{config['positive_class']}_{config['negative_class']}"
        if pair not in mistakes:
            raise ValueError(f'No glass-blur labels for {pair}')
        labels = mistakes[pair]
        if len(labels) != config['samples_per_dataset']:
            raise ValueError(
                f'{pair}: expected {config["samples_per_dataset"]} images, found {len(labels)}'
            )
        for dataset in config['datasets']:
            for local, label in enumerate(labels):
                rows.append({
                    'pair': pair,
                    'index': index,
                    'local_index': local,
                    'dataset': dataset['name'],
                    'y': int(label),
                })
                index += 1
        print(
            f'{pair}: {int(labels.sum())}/{len(labels)} misclassified '
            f'({labels.mean():.4f})',
            flush=True,
        )
    return rows


def load_features(path: Path) -> dict[tuple[str, int, str], np.ndarray]:
    features = {}
    with path.open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            key = (row['pair'], int(row['index']), row['strategy'])
            features[key] = np.asarray([float(row[name]) for name in FEATURE_NAMES], dtype=np.float64)
    return features


def assemble(labels: list[dict], features: dict, strategy: str):
    rows = sorted(labels, key=lambda row: (row['pair'], row['local_index']))
    x = np.vstack([
        features[(row['pair'], row['index'], strategy)] for row in rows
    ])
    y = np.asarray([row['y'] for row in rows], dtype=np.int64)
    pairs = np.asarray([row['pair'] for row in rows])
    return x, y, pairs


def split_masks(y: np.ndarray, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stratified 50/50 inside each class pair. Indices do not depend on the booster seed."""
    train = np.zeros(len(y), dtype=bool)
    test = np.zeros(len(y), dtype=bool)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=SPLIT_SEED)
    for pair in dict.fromkeys(pairs.tolist()):
        index = np.flatnonzero(pairs == pair)
        train_index, test_index = next(splitter.split(np.zeros((len(index), 1)), y[index]))
        train[index[train_index]] = True
        test[index[test_index]] = True
    return train, test


def auroc(y: np.ndarray, probability: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float('nan')
    return float(roc_auc_score(y, probability))


def evaluate(x: np.ndarray, y: np.ndarray, pairs: np.ndarray, seed: int) -> list[dict]:
    train, test = split_masks(y, pairs)
    model = XGBClassifier(**CLASSIFIER, random_state=seed)
    model.fit(x[train], y[train])
    probability = model.predict_proba(x[test])[:, 1]
    scores = [{'pair': 'all', 'auroc': auroc(y[test], probability)}]
    for pair in dict.fromkeys(pairs.tolist()):
        chosen = pairs[test] == pair
        scores.append({'pair': pair, 'auroc': auroc(y[test][chosen], probability[chosen])})
    return scores


def summarize(runs: list[dict], strategies: list[str], pairs: list[str]) -> list[dict]:
    summary = []
    for strategy in strategies:
        for features in FEATURE_GROUPS:
            for pair in ('all', *pairs):
                values = [
                    row['auroc'] for row in runs
                    if row['strategy'] == strategy
                    and row['features'] == features
                    and row['pair'] == pair
                ]
                finite = [value for value in values if np.isfinite(value)]
                summary.append({
                    'strategy': strategy,
                    'features': features,
                    'pair': pair,
                    'mean_auroc': float(np.mean(finite)) if finite else float('nan'),
                    'sample_std_auroc': float(np.std(finite, ddof=1)) if len(finite) > 1 else float('nan'),
                    **{f'seed_{seed}': float(value) for seed, value in zip(SEEDS, values)},
                })
    return summary


def pooled_summary_table(rows: list[dict]) -> list[dict]:
    """One row per strategy. Columns are the pooled-test AUROC of each feature group."""
    grouped: dict[str, dict[str, dict]] = {}
    for row in rows:
        if row['pair'] != 'all':
            continue
        grouped.setdefault(row['strategy'], {})[row['features']] = row
    table = []
    for strategy in STRATEGIES:
        if strategy not in grouped:
            continue
        record = {'strategy': strategy}
        for features in FEATURE_GROUPS:
            cell = grouped[strategy][features]
            record[features] = f"{float(cell['mean_auroc']):.3f} ± {float(cell['sample_std_auroc']):.3f}"
        table.append(record)
    return table


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    config_dir = HERE / 'vit' / 'cifar10_c'
    data_dir = HERE.parent / 'data' / 'vit' / 'cifar10_c'
    feature_path = HERE / 'results' / 'features' / 'per_example_features.csv'
    labels = load_labels(config_dir, data_dir)
    features = load_features(feature_path)
    pairs = list(dict.fromkeys(row['pair'] for row in labels))
    print(f'{len(labels)} images', flush=True)
    for pair in pairs:
        chosen = [row['y'] for row in labels if row['pair'] == pair]
        print(f'  {pair}: {sum(chosen)}/{len(chosen)} misclassified', flush=True)

    runs = []
    for strategy in STRATEGIES:
        x, y, pair_per_row = assemble(labels, features, strategy)
        for feature_name, columns in FEATURE_GROUPS.items():
            selected = x[:, columns]
            for seed in SEEDS:
                for score in evaluate(selected, y, pair_per_row, seed):
                    runs.append({
                        'strategy': strategy,
                        'features': feature_name,
                        'seed': seed,
                        **score,
                    })
                    print(
                        f"{strategy} / {feature_name} / {score['pair']} / seed {seed}: "
                        f"AUROC {score['auroc']:.4f}",
                        flush=True,
                    )

    summary = summarize(runs, list(STRATEGIES), pairs)
    out = HERE / 'results' / 'features' / 'misclassification_auroc.csv'
    write_csv(out, summary)
    table = pooled_summary_table(summary)
    table_path = HERE / 'results' / 'features' / 'misclassification_summary.csv'
    write_csv(table_path, table)
    for row in table:
        cells = ', '.join(f'{name}={row[name]}' for name in FEATURE_GROUPS)
        print(f'{row["strategy"]}: {cells}', flush=True)
    print(f'Wrote {table_path}', flush=True)
    print(f'Wrote {out}', flush=True)


if __name__ == '__main__':
    main()
