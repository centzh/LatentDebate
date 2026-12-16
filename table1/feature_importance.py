"""SHAP importance of the 15-feature misclassification detectors.

The full training split is the reference distribution. SHAP
TreeExplainer uses the interventional perturbation and attributes the
positive-class probability. Importance for each of the 15 inputs is the mean
absolute SHAP value on the test images, averaged over seeds 42, 43, and 44.

The joint 15-column model is explained, not the separate triplets, so the
contributions come from one prediction. Layer regions 0–3, 4–7, and 8–11 are
Lower, Middle, and Upper. The heatmap rows run Upper, Middle, Lower. The
columns are NumAtkInit, VarFin, AvgFin, VarInit, AvgInit.
"""
from __future__ import annotations

import csv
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

HERE = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(HERE / 'results' / 'features' / '.mplconfig'))

import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier

from extract_features import FEATURE_NAMES
from train_misclassification import (
    SEEDS,
    STRATEGIES,
    assemble,
    choose_hyperparameters,
    load_features,
    load_labels,
    model_params,
    split_masks,
)

# None uses every training image as the interventional background.
REFERENCE_SIZE = None
REFERENCE_SEED = 0
REGION_ROWS = ('Upper', 'Middle', 'Lower')
# Upper is the last layer band. Column order is the requested heatmap order.
HEATMAP_COLUMNS = ('NumAtkInit', 'VarFin', 'AvgFin', 'VarInit', 'AvgInit')
_COLUMN_OFFSET = {
    'AvgInit': 0,
    'VarInit': 1,
    'AvgFin': 2,
    'VarFin': 3,
    'NumAtkInit': None,
}


def feature_index(region: int, column: str) -> int:
    """Index of one region-statistic in ``FEATURE_NAMES``."""
    if column == 'NumAtkInit':
        return 12 + region
    return region * 4 + _COLUMN_OFFSET[column]


def reference_indices(train: np.ndarray, size: int | None, seed: int) -> np.ndarray:
    chosen = np.flatnonzero(train)
    if size is None or size >= len(chosen):
        return chosen
    rng = np.random.default_rng(seed)
    return rng.choice(chosen, size=size, replace=False)


def positive_shap(explainer: shap.TreeExplainer, samples: np.ndarray) -> np.ndarray:
    """SHAP values for the positive-class probability, shaped (samples, features)."""
    values = explainer.shap_values(samples)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 3:
        values = values[:, :, -1]
    if values.shape != samples.shape:
        raise ValueError(f'SHAP shape {values.shape} != samples {samples.shape}')
    return values


def importance_matrix(mean_abs: np.ndarray) -> np.ndarray:
    """Rows Upper, Middle, Lower. Columns NumAtkInit, VarFin, AvgFin, VarInit, AvgInit."""
    region_for_row = (2, 1, 0)
    matrix = np.zeros((len(REGION_ROWS), len(HEATMAP_COLUMNS)), dtype=np.float64)
    for row, region in enumerate(region_for_row):
        for column, name in enumerate(HEATMAP_COLUMNS):
            matrix[row, column] = mean_abs[feature_index(region, name)]
    return matrix


def explain_strategy(x: np.ndarray, y: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    train, test = split_masks(y, pairs)
    learning_rate, n_estimators = choose_hyperparameters(x[train], y[train])
    background_index = reference_indices(train, REFERENCE_SIZE, REFERENCE_SEED)
    background = x[background_index]
    explained = x[test]
    accumulated = np.zeros(x.shape[1], dtype=np.float64)
    for seed in SEEDS:
        model = XGBClassifier(**model_params(learning_rate, n_estimators, seed))
        model.fit(x[train], y[train])
        masker = shap.maskers.Independent(background, max_samples=len(background))
        explainer = shap.TreeExplainer(
            model,
            data=masker,
            model_output='probability',
            feature_perturbation='interventional',
        )
        values = positive_shap(explainer, explained)
        accumulated += np.abs(values).mean(axis=0)
    return accumulated / len(SEEDS)


def plot_heatmap(matrix: np.ndarray, strategy: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(9.4, 3.4))
    image = axis.imshow(matrix, cmap='Blues', aspect='auto')
    axis.set_xticks(range(len(HEATMAP_COLUMNS)), HEATMAP_COLUMNS)
    axis.set_yticks(range(len(REGION_ROWS)), REGION_ROWS)
    axis.set_title(strategy)
    ceiling = float(matrix.max()) if matrix.size else 1.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            color = 'white' if ceiling > 0 and value > 0.6 * ceiling else 'black'
            axis.text(column, row, f'{value:.3f}', ha='center', va='center', color=color)
    figure.colorbar(image, ax=axis, label='mean |SHAP|')
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def write_matrix(path: Path, strategy: str, matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['strategy', 'region', *HEATMAP_COLUMNS])
        for region, row in zip(REGION_ROWS, matrix):
            writer.writerow([strategy, region, *row.tolist()])


def main():
    labels = load_labels(HERE / 'vit' / 'cifar10_c', HERE.parent / 'data' / 'vit' / 'cifar10_c')
    features = load_features(HERE / 'results' / 'features' / 'per_example_features.csv')
    output = HERE / 'results' / 'features' / 'shap'
    for strategy in STRATEGIES:
        print(f'{strategy}: explaining test images', flush=True)
        x, y, pairs = assemble(labels, features, strategy)
        if x.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f'{strategy}: expected {len(FEATURE_NAMES)} features, got {x.shape[1]}')
        matrix = importance_matrix(explain_strategy(x, y, pairs))
        plot_heatmap(matrix, strategy, output / f'{strategy}_importance.png')
        write_matrix(output / f'{strategy}_importance.csv', strategy, matrix)
        print(matrix, flush=True)
    print(f'Wrote {output}', flush=True)


if __name__ == '__main__':
    main()
