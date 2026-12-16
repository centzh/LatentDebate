"""Train XGBoost misclassification detectors from per-example ViT features.

Algorithm
---------
Same XGBoost protocol as ``table2/run.py`` except the learning rate and the
number of trees. Those two are chosen by a grid search on an inner split of
the training half. Maximum depth stays 2. Instance subsample is 0.8, column
subsample is 0.8, and the loss is logistic. Seeds are 42, 43, and 44.
Performance on the held-out half is AUROC, area under the precision-recall
curve, accuracy, precision, recall, and F1, summarized as the mean and sample
standard deviation across seeds.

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
  per pair would be fit on a handful of positive examples. Metrics are reported
  on the pooled test images and, separately, on each pair's test images.
- Learning rate and ``n_estimators`` are chosen once per strategy and feature
  group. The search fits on 75% of the outer training half and ranks candidates
  by AUROC on the remaining 25%, stratified on the label. The outer test half
  is not used. Every booster seed then refits those chosen values on the full
  training half. Depth stays 2. Area under the precision-recall curve uses the
  same mistake probabilities as AUROC and does not use a threshold. Accuracy,
  precision, recall, and F1 use a probability threshold of 0.5 on the mistake
  class.
- Each strategy is scored on all 15 columns, on the five columns from the last
  layer region only, and on each triplet alone. A triplet is one statistic
  across the three layer regions, matching Table 2's isolated feature groups
  (AvgInit, VarInit, AvgFin, VarFin), plus NumAttkInit. NumAttkInit counts
  sign disagreements on the input matrix, which is what Table 2 does. Table 2's
  Latent Debate Detector drops the earliest region; these runs keep all three
  regions inside every triplet. The last region is index 2. ``layer_regions``
  maps that index to layers 8–11 when the ViT has 12 layers.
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

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from xgboost import XGBClassifier

from extract_features import FEATURE_NAMES, N_LAYER_REGIONS, STRATEGIES

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
SPLIT_SEED = 0
def _region_columns(region: int) -> list[int]:
    """Column indices whose names end in ``_{region}``."""
    suffix = f'_{region}'
    return [index for index, name in enumerate(FEATURE_NAMES) if name.endswith(suffix)]


# One statistic across the three layer regions, plus every statistic in the
# last region. Region 2 is layers 8–11 for a 12-layer ViT (see layer_regions).
FEATURE_GROUPS = {
    'All': list(range(len(FEATURE_NAMES))),
    'Upper': _region_columns(N_LAYER_REGIONS - 1),
    'AvgInit': [0, 4, 8],
    'VarInit': [1, 5, 9],
    'AvgFin': [2, 6, 10],
    'VarFin': [3, 7, 11],
    'NumAttkInit': [12, 13, 14],
}
CLASSIFIER = {
    'objective': 'binary:logistic',
    'max_depth': 2,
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
LEARNING_RATES = (0.01, 0.03, 0.1, 0.3)
N_ESTIMATORS = (50, 100, 200, 400)
# Used only when the training half cannot support an inner stratified split.
FALLBACK_LEARNING_RATE = 0.03
FALLBACK_N_ESTIMATORS = 100
METRIC_NAMES = ('auroc', 'auprc', 'accuracy', 'precision', 'recall', 'f1')
DECISION_THRESHOLD = 0.5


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


def _ranked_score(y: np.ndarray, probability: np.ndarray, score) -> float:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float('nan')
    return float(score(y, probability))


def auroc(y: np.ndarray, probability: np.ndarray) -> float:
    return _ranked_score(y, probability, roc_auc_score)


def auprc(y: np.ndarray, probability: np.ndarray) -> float:
    """Area under the precision-recall curve for the mistake class."""
    return _ranked_score(y, probability, average_precision_score)


def classification_scores(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    """Ranking scores plus thresholded accuracy, precision, recall, and F1."""
    if len(y) == 0:
        return {name: float('nan') for name in METRIC_NAMES}
    predicted = (probability >= DECISION_THRESHOLD).astype(np.int64)
    return {
        'auroc': auroc(y, probability),
        'auprc': auprc(y, probability),
        'accuracy': float(accuracy_score(y, predicted)),
        'precision': float(precision_score(y, predicted, zero_division=0)),
        'recall': float(recall_score(y, predicted, zero_division=0)),
        'f1': float(f1_score(y, predicted, zero_division=0)),
    }


def model_params(learning_rate: float, n_estimators: int, seed: int) -> dict:
    return {
        **CLASSIFIER,
        'learning_rate': learning_rate,
        'n_estimators': n_estimators,
        'random_state': seed,
    }


def choose_hyperparameters(x_train: np.ndarray, y_train: np.ndarray) -> tuple[float, int]:
    """Pick learning rate and tree count by validation AUROC on the training half.

    The fit uses the first booster seed. Callers refit every seed on the full
    training half with the returned values. Depth stays at ``CLASSIFIER``.
    """
    counts = np.bincount(y_train.astype(np.int64))
    if counts.size < 2 or int(counts.min()) < 2:
        print(
            f'  inner split unavailable, using learning_rate={FALLBACK_LEARNING_RATE:g} '
            f'n_estimators={FALLBACK_N_ESTIMATORS}',
            flush=True,
        )
        return FALLBACK_LEARNING_RATE, FALLBACK_N_ESTIMATORS
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=SPLIT_SEED)
    try:
        fit_index, val_index = next(splitter.split(np.zeros((len(y_train), 1)), y_train))
    except ValueError:
        print(
            f'  inner split unavailable, using learning_rate={FALLBACK_LEARNING_RATE:g} '
            f'n_estimators={FALLBACK_N_ESTIMATORS}',
            flush=True,
        )
        return FALLBACK_LEARNING_RATE, FALLBACK_N_ESTIMATORS

    best_key = None
    best = (FALLBACK_LEARNING_RATE, FALLBACK_N_ESTIMATORS)
    best_score = float('nan')
    for learning_rate in LEARNING_RATES:
        for n_estimators in N_ESTIMATORS:
            model = XGBClassifier(**model_params(learning_rate, n_estimators, SEEDS[0]))
            model.fit(x_train[fit_index], y_train[fit_index])
            probability = model.predict_proba(x_train[val_index])[:, 1]
            score = auroc(y_train[val_index], probability)
            # Prefer a defined AUROC, then fewer trees, then a smaller step size.
            key = (
                score if np.isfinite(score) else -np.inf,
                -n_estimators,
                -learning_rate,
            )
            if best_key is None or key > best_key:
                best_key = key
                best = (learning_rate, n_estimators)
                best_score = score
    learning_rate, n_estimators = best
    print(
        f'  chose learning_rate={learning_rate:g} n_estimators={n_estimators} '
        f'(val AUROC {best_score:.4f})',
        flush=True,
    )
    return learning_rate, n_estimators


def evaluate(
    x: np.ndarray,
    y: np.ndarray,
    pairs: np.ndarray,
    seed: int,
    learning_rate: float,
    n_estimators: int,
    train: np.ndarray,
    test: np.ndarray,
) -> list[dict]:
    model = XGBClassifier(**model_params(learning_rate, n_estimators, seed))
    model.fit(x[train], y[train])
    probability = model.predict_proba(x[test])[:, 1]
    scores = [{'pair': 'all', **classification_scores(y[test], probability)}]
    for pair in dict.fromkeys(pairs.tolist()):
        chosen = pairs[test] == pair
        scores.append({
            'pair': pair,
            **classification_scores(y[test][chosen], probability[chosen]),
        })
    return scores


def _mean_std(values: list[float]) -> tuple[float, float]:
    finite = [value for value in values if np.isfinite(value)]
    mean = float(np.mean(finite)) if finite else float('nan')
    std = float(np.std(finite, ddof=1)) if len(finite) > 1 else float('nan')
    return mean, std


def summarize(runs: list[dict], strategies: list[str], pairs: list[str]) -> list[dict]:
    summary = []
    for strategy in strategies:
        for features in FEATURE_GROUPS:
            for pair in ('all', *pairs):
                matched = [
                    row for row in runs
                    if row['strategy'] == strategy
                    and row['features'] == features
                    and row['pair'] == pair
                ]
                by_seed = {row['seed']: row for row in matched}
                record = {
                    'strategy': strategy,
                    'features': features,
                    'pair': pair,
                    'learning_rate': matched[0]['learning_rate'],
                    'n_estimators': matched[0]['n_estimators'],
                }
                for metric in METRIC_NAMES:
                    values = [float(by_seed[seed][metric]) for seed in SEEDS]
                    mean, std = _mean_std(values)
                    record[f'mean_{metric}'] = mean
                    record[f'sample_std_{metric}'] = std
                    for seed, value in zip(SEEDS, values):
                        record[f'{metric}_seed_{seed}'] = value
                summary.append(record)
    return summary


def pooled_summary_table(rows: list[dict]) -> list[dict]:
    """One row per strategy and feature group, pooled test, mean ± std."""
    grouped: dict[tuple[str, str], dict] = {}
    for row in rows:
        if row['pair'] != 'all':
            continue
        grouped[(row['strategy'], row['features'])] = row
    table = []
    for strategy in STRATEGIES:
        for features in FEATURE_GROUPS:
            cell = grouped.get((strategy, features))
            if cell is None:
                continue
            record = {
                'strategy': strategy,
                'features': features,
                'learning_rate': cell['learning_rate'],
                'n_estimators': cell['n_estimators'],
            }
            for metric in METRIC_NAMES:
                mean = float(cell[f'mean_{metric}'])
                std = float(cell[f'sample_std_{metric}'])
                record[metric] = f'{mean:.3f} ± {std:.3f}'
            table.append(record)
    return table


def misclassification_counts(labels: list[dict]) -> list[dict]:
    """Images and mistake share for each pair, then the pooled total.

    Each pair contributes one row per image. An image that belongs to two pairs
    is counted in both, and again in ``all``.
    """
    pairs = list(dict.fromkeys(row['pair'] for row in labels))
    rows = []
    for pair in (*pairs, 'all'):
        chosen = labels if pair == 'all' else [row for row in labels if row['pair'] == pair]
        n_images = len(chosen)
        n_misclassified = int(sum(row['y'] for row in chosen))
        rows.append({
            'pair': pair,
            'n_images': n_images,
            'n_misclassified': n_misclassified,
            'share': n_misclassified / n_images if n_images else float('nan'),
        })
    return rows


def log_misclassification_counts(rows: list[dict]) -> None:
    for row in rows:
        print(
            f"{row['pair']}: {row['n_misclassified']}/{row['n_images']} misclassified "
            f"({row['share']:.4f})",
            flush=True,
        )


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
    counts = misclassification_counts(labels)
    log_misclassification_counts(counts)
    counts_path = HERE / 'results' / 'features' / 'misclassification_counts.csv'
    write_csv(counts_path, counts)
    print(f'Wrote {counts_path}', flush=True)

    runs = []
    for strategy in STRATEGIES:
        x, y, pair_per_row = assemble(labels, features, strategy)
        train, test = split_masks(y, pair_per_row)
        for feature_name, columns in FEATURE_GROUPS.items():
            selected = x[:, columns]
            print(f'{strategy} / {feature_name}: tuning', flush=True)
            learning_rate, n_estimators = choose_hyperparameters(selected[train], y[train])
            for seed in SEEDS:
                for score in evaluate(
                    selected,
                    y,
                    pair_per_row,
                    seed,
                    learning_rate,
                    n_estimators,
                    train,
                    test,
                ):
                    runs.append({
                        'strategy': strategy,
                        'features': feature_name,
                        'seed': seed,
                        'learning_rate': learning_rate,
                        'n_estimators': n_estimators,
                        **score,
                    })
                    rendered = ', '.join(
                        f'{name} {score[name]:.4f}' for name in METRIC_NAMES
                    )
                    print(
                        f'{strategy} / {feature_name} / {score["pair"]} / seed {seed}: '
                        f'{rendered}',
                        flush=True,
                    )

    summary = summarize(runs, list(STRATEGIES), pairs)
    out = HERE / 'results' / 'features' / 'misclassification_auroc.csv'
    write_csv(out, summary)
    table = pooled_summary_table(summary)
    table_path = HERE / 'results' / 'features' / 'misclassification_summary.csv'
    write_csv(table_path, table)
    for row in table:
        cells = ', '.join(f'{name}={row[name]}' for name in METRIC_NAMES)
        print(
            f'{row["strategy"]} / {row["features"]} '
            f'(lr={row["learning_rate"]:g}, trees={row["n_estimators"]}): {cells}',
            flush=True,
        )
    print(f'Wrote {table_path}', flush=True)
    print(f'Wrote {out}', flush=True)


if __name__ == '__main__':
    main()
