"""Vision diagnostic figures for Table 1 runs."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
from tqdm import tqdm

try:
    from propagate import _attention_scores, propagate
except ImportError:
    from table1.propagate import _attention_scores, propagate

VISION_PLOT_MAX_EXAMPLES = 10
VISION_AGREEMENT_PLOT_MAX = VISION_PLOT_MAX_EXAMPLES  # backwards-compatible alias
_VIT_PATCH_GRID = 14
_SKIP_BASELINE_METHODS = frozenset({'random', 'average', 'majority voting'})


def _json_sanitize(value):
    """Replace non-finite floats with null so sweep.json stays strict JSON."""
    if isinstance(value, dict):
        return {key: _json_sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_sanitize(item) for item in value]
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    return value


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_sanitize(value), ensure_ascii=False, indent=2, allow_nan=False)
        + '\n',
        encoding='utf-8',
    )


def add_strength_colorbar(
    fig,
    mappable,
    *,
    right: float = 0.89,
    bottom: float = 0.12,
    height: float = 0.76,
    layout_top: float = 0.96,
):
    """Place the strength colorbar in a dedicated axis on the right."""
    fig.tight_layout(rect=[0, 0, right - 0.03, layout_top])
    cax = fig.add_axes([right, bottom, 0.02, height])
    fig.colorbar(mappable, cax=cax, label='Strength')


def plot_positive_negative_heatmaps(
    matrix,
    positive_label: str,
    negative_label: str,
    output_path: Path,
):
    import matplotlib.pyplot as plt

    # Split by CLS token strength at the deepest layer (token 0, last layer).
    positive_mask = matrix[:, 0, -1] >= 0
    negative_mask = matrix[:, 0, -1] < 0

    positive = matrix[positive_mask]
    negative = matrix[negative_mask]

    positive_mean = positive.mean(axis=0)
    positive_std = positive.std(axis=0)
    negative_mean = negative.mean(axis=0)
    negative_std = negative.std(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    vmin, vmax = -1, 1

    im = axes[0].imshow(
        positive_mean.T,
        cmap='coolwarm',
        vmin=vmin,
        vmax=vmax,
        aspect='auto',
    )
    axes[0].set_title(f'{positive_label} mean')
    axes[0].set_xlabel('Token')
    axes[0].set_ylabel('Layer')

    axes[1].imshow(
        negative_mean.T,
        cmap='coolwarm',
        vmin=vmin,
        vmax=vmax,
        aspect='auto',
    )
    axes[1].set_title(f'{negative_label} mean')
    axes[1].set_xlabel('Token')
    axes[1].set_ylabel('Layer')

    axes[0].invert_yaxis()
    axes[1].invert_yaxis()

    add_strength_colorbar(fig, im)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    return {
        'positive_mean': positive_mean,
        'positive_std': positive_std,
        'negative_mean': negative_mean,
        'negative_std': negative_std,
        'positive_samples': positive,
        'negative_samples': negative,
    }


def _vision_row_to_array(row) -> np.ndarray:
    img = row.get('img') or row.get('image')
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _show_layer_axis(ax, title: str, cls_value: float) -> None:
    """Keep the layer name and print the CLS strength under the patches."""
    ax.set_title(title, fontsize=8)
    ax.set_xlabel(f'CLS {cls_value:+.2f}', fontsize=7)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _upsample_patch_grid(patch: np.ndarray, height: int, width: int) -> np.ndarray:
    from scipy.ndimage import zoom

    if patch.shape[0] == height and patch.shape[1] == width:
        return patch
    sy = height / patch.shape[0]
    sx = width / patch.shape[1]
    return zoom(patch, (sy, sx), order=1)


def _plot_instance_spatial_heatmaps(
    idx: int,
    rows: list[tuple[str, np.ndarray]],
    vision_images,
    out_path: Path,
    suptitle: str,
    *,
    patch_grid: int = 14,
    layer_names: list[str] | None = None,
) -> None:
    """Image column, then one 14×14 patch overlay per layer for each activation row."""
    import matplotlib.pyplot as plt

    n_tokens, n_layers = rows[0][1].shape[1], rows[0][1].shape[2]
    n_patches = patch_grid * patch_grid
    if n_tokens != n_patches + 1:
        return

    ref_image = _vision_row_to_array(vision_images[idx]) if vision_images is not None else None
    patch_indices = np.arange(1, n_patches + 1)
    vmin, vmax = -1.0, 1.0
    fig, axes = plt.subplots(
        len(rows),
        n_layers + 1,
        figsize=(2.1 * (n_layers + 1), 2.5 * len(rows)),
        squeeze=False,
    )
    mappable = None

    for row_i, (row_title, tensor) in enumerate(rows):
        image_ax = axes[row_i, 0]
        if ref_image is not None:
            image_ax.imshow(ref_image, aspect='equal')
        else:
            image_ax.text(0.5, 0.5, f'Instance {idx}', ha='center', va='center')
        image_ax.set_title(row_title, fontsize=10)
        image_ax.axis('off')

        sample = tensor[idx]
        for layer in range(n_layers):
            ax = axes[row_i, layer + 1]
            patch_map = sample[patch_indices, layer].reshape(patch_grid, patch_grid)
            if ref_image is not None:
                h, w = ref_image.shape[:2]
                ax.imshow(ref_image, aspect='equal')
                overlay = _upsample_patch_grid(patch_map, h, w)
                mappable = ax.imshow(
                    overlay,
                    cmap='coolwarm',
                    vmin=vmin,
                    vmax=vmax,
                    alpha=0.55,
                    aspect='equal',
                )
            else:
                mappable = ax.imshow(
                    patch_map,
                    cmap='coolwarm',
                    vmin=vmin,
                    vmax=vmax,
                    aspect='equal',
                )
            layer_title = ''
            if row_i == 0:
                layer_title = layer_names[layer] if layer_names else f'L{layer}'
            _show_layer_axis(ax, layer_title, float(sample[0, layer]))

    if mappable is not None:
        add_strength_colorbar(fig, mappable, right=0.92, bottom=0.08, height=0.78, layout_top=0.94)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(suptitle, fontsize=11, y=0.98)
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def _plot_grouped_spatial(
    idx: int,
    groups: list[tuple[str, list[tuple[str, np.ndarray]]]],
    vision_images,
    out_path: Path,
    suptitle: str,
    *,
    patch_grid: int = 14,
) -> None:
    """One chart. Each method is its own block of rows, with a gap between blocks."""
    import matplotlib.pyplot as plt

    first = groups[0][1][0][1]
    n_tokens, n_layers = first.shape[1], first.shape[2]
    n_patches = patch_grid * patch_grid
    if n_tokens != n_patches + 1:
        return

    ref_image = _vision_row_to_array(vision_images[idx]) if vision_images is not None else None
    patch_indices = np.arange(1, n_patches + 1)
    n_cols = n_layers + 1
    total_rows = sum(len(rows) for _, rows in groups)
    fig = plt.figure(figsize=(1.7 * n_cols, 1.75 * total_rows + 0.35 * len(groups)))
    outer = fig.add_gridspec(len(groups), 1, hspace=0.55)
    mappable = None

    for group_i, (method, rows) in enumerate(groups):
        inner = outer[group_i].subgridspec(len(rows), n_cols, wspace=0.04, hspace=0.45)
        for row_i, (row_title, tensor) in enumerate(rows):
            image_ax = fig.add_subplot(inner[row_i, 0])
            if ref_image is not None:
                image_ax.imshow(ref_image, aspect='equal')
            else:
                image_ax.text(0.5, 0.5, f'Instance {idx}', ha='center', va='center')
            image_ax.set_title(method if row_i == 0 else '', fontsize=8)
            image_ax.set_xlabel(row_title, fontsize=7)
            image_ax.set_xticks([])
            image_ax.set_yticks([])
            sample = tensor[idx]
            for layer in range(n_layers):
                ax = fig.add_subplot(inner[row_i, layer + 1])
                patch_map = sample[patch_indices, layer].reshape(patch_grid, patch_grid)
                if ref_image is not None:
                    h, w = ref_image.shape[:2]
                    ax.imshow(ref_image, aspect='equal')
                    overlay = _upsample_patch_grid(patch_map, h, w)
                    mappable = ax.imshow(
                        overlay, cmap='coolwarm', vmin=-1.0, vmax=1.0, alpha=0.55, aspect='equal',
                    )
                else:
                    mappable = ax.imshow(
                        patch_map, cmap='coolwarm', vmin=-1.0, vmax=1.0, aspect='equal',
                    )
                layer_title = f'L{layer}' if group_i == 0 and row_i == 0 else ''
                _show_layer_axis(ax, layer_title, float(sample[0, layer]))

    if mappable is not None:
        add_strength_colorbar(fig, mappable, right=0.92, bottom=0.06, height=0.84, layout_top=0.93)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(suptitle, fontsize=11, y=0.995)
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def _plot_grouped_tokens(
    idx: int,
    groups: list[tuple[str, list[tuple[str, np.ndarray]]]],
    vision_images,
    out_path: Path,
    suptitle: str,
) -> None:
    """Token-layer view of the same grouped rows."""
    import matplotlib.pyplot as plt

    total_rows = sum(len(rows) for _, rows in groups)
    fig = plt.figure(figsize=(14, 2.4 * total_rows + 0.3 * len(groups)))
    outer = fig.add_gridspec(len(groups), 1, hspace=0.45)
    last_im = None
    for group_i, (method, rows) in enumerate(groups):
        inner = outer[group_i].subgridspec(len(rows), 2, wspace=0.08, hspace=0.25)
        for row_i, (row_title, tensor) in enumerate(rows):
            image_ax = fig.add_subplot(inner[row_i, 0])
            if vision_images is not None:
                image = vision_images[idx]
                image_ax.imshow(np.asarray(image.get('img') or image.get('image')))
            else:
                image_ax.text(0.5, 0.5, f'Instance {idx}', ha='center', va='center')
            image_ax.set_title(f'{method} — {row_title}' if row_i == 0 else row_title, fontsize=9)
            image_ax.axis('off')
            heat_ax = fig.add_subplot(inner[row_i, 1])
            last_im = heat_ax.imshow(
                tensor[idx].T, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto',
            )
            heat_ax.set_xlabel('Token')
            heat_ax.set_ylabel('Layer')
            heat_ax.invert_yaxis()
    fig.suptitle(suptitle, fontsize=11)
    if last_im is not None:
        add_strength_colorbar(fig, last_im, bottom=0.06, height=0.84, layout_top=0.94)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def plot_label_zero_instances(
    raw: np.ndarray,
    labels: np.ndarray,
    answer_texts: list[str],
    config: dict,
    output_dir: Path,
):
    """One figure per instance where map_answer_to_label is 0 (neither positive nor negative class)."""
    import matplotlib.pyplot as plt

    zero_indices = np.flatnonzero(labels == 0)
    if zero_indices.size == 0:
        return []

    positive_label = str(config['positive_class'])
    negative_label = str(config['negative_class'])
    plot_dir = Path(output_dir) / 'label_zero_instances'
    plot_dir.mkdir(parents=True, exist_ok=True)

    latent = propagate(raw, linear=True)
    quadratic = propagate(raw, quadratic=True)
    cls_only = propagate(raw, cls_only=True)
    panels = [
        ('Raw', raw),
        ('Linear', latent),
        ('Quadratic', quadratic),
        ('CLS only', cls_only),
    ]

    written = []
    vmin, vmax = -1, 1
    for idx in tqdm(zero_indices, desc='Plot label-zero instances', unit='img'):
        answer_class = answer_texts[idx]
        fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 6))
        last_im = None
        for ax, (title, tensor) in zip(axes, panels):
            last_im = ax.imshow(
                tensor[idx].T,
                cmap='coolwarm',
                vmin=vmin,
                vmax=vmax,
                aspect='auto',
            )
            ax.set_title(title)
            ax.set_xlabel('Token')
            ax.set_ylabel('Layer')
            ax.invert_yaxis()

        fig.suptitle(
            f'Instance {idx} | model answer: "{answer_class}" '
            f'(not {positive_label} or {negative_label})',
            fontsize=12,
        )
        add_strength_colorbar(fig, last_im, bottom=0.15, height=0.7, layout_top=0.88)

        safe_answer = re.sub(r'[^\w\-.]+', '_', answer_class.lower()).strip('_') or 'unknown'
        out_path = plot_dir / f'instance_{idx:05d}_{safe_answer}.png'
        plt.savefig(out_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        written.append({
            'index': int(idx),
            'answer_class': answer_class,
            'path': str(out_path),
        })

    summary_path = Path(output_dir) / 'label_zero_instances.json'
    _write_json(summary_path, {
        'positive_class': positive_label,
        'negative_class': negative_label,
        'count': len(written),
        'instances': written,
    })
    return written


def label_to_class_name(label: int, config: dict) -> str:
    if label == 1:
        return str(config.get('positive_class', 'positive'))
    if label == -1:
        return str(config.get('negative_class', 'negative'))
    if label == 0:
        return 'other'
    return f'label_{label}'


def _subsample_indices(indices: np.ndarray, max_count: int) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size <= max_count:
        return indices
    positions = np.linspace(0, indices.size - 1, max_count, dtype=int)
    return indices[positions]


def _output_for_method(
    method: str,
    strengths: np.ndarray,
    attention_weights=None,
    *,
    use_attention_weights: bool | None = None,
) -> np.ndarray:
    """Propagated token-layer tensor. Attention weights are optional and passed through."""
    name = method.lower()
    if use_attention_weights is None:
        use_attention_weights = attention_weights is not None
    kwargs = {
        'attention_weights': attention_weights,
        'use_attention_weights': use_attention_weights,
    }
    if 'full attention' in name:
        return propagate(strengths, full_attention=True, **kwargs)
    if 'attention cls' in name:
        return propagate(strengths, cls_attention=True, full_attention=False, **kwargs)
    if 'quadratic' in name:
        return propagate(strengths, quadratic=True, **kwargs)
    if 'patch only' in name and 'cls' in name:
        return propagate(strengths, cls_patch_only=True, **kwargs)
    if 'cls only' in name:
        return propagate(strengths, cls_only=True, **kwargs)
    if name == 'linear' or name == 'weighted' or 'latent' in name or 'debate' in name:
        return propagate(strengths, linear=True, **kwargs)
    return strengths


def activation_rows(
    method: str,
    raw: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    compare: bool = False,
) -> list[tuple[str, np.ndarray]]:
    """Rows drawn on every diagnostic figure.

    Unweighted run: raw strengths, the tensor the method consumes, then its output.
    Weighted run: raw strengths, raw times the attention weights, then that tensor after propagation.
    Compare run: raw strengths, the unweighted output, and the weighted output.
    """
    if compare:
        if weights is None:
            raise ValueError('A compare plot needs attention weights')
        return [
            ('Raw', raw),
            ('Unweighted output', _output_for_method(method, raw)),
            ('Weighted output', _output_for_method(method, raw, attention_weights=weights)),
        ]
    if weights is not None and weights.ndim == raw.ndim:
        masked = raw * weights
        return [
            ('Raw', raw),
            ('raw*weights', masked),
            ('Weighted output', _output_for_method(method, raw, attention_weights=weights)),
        ]
    if weights is not None:
        return [
            ('Raw', raw),
            ('Output', _output_for_method(method, raw, attention_weights=weights)),
        ]
    if method.strip().lower() == 'raw' or 'unweighted' in method.lower():
        return [
            ('Raw', raw),
            ('Input', raw),
            ('Output', raw),
        ]
    return [
        ('Raw', raw),
        ('Input', raw),
        ('Output', _output_for_method(method, raw)),
    ]


def _cls_weighted_input(raw: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Strengths scaled by the sigmoid CLS attention row. Shape matches raw."""
    scores = _attention_scores(np.transpose(weights, (0, 2, 3, 1)))
    return raw * scores[:, 0, :, :]


def _is_full_attention(method: str) -> bool:
    return 'full attention' in method.lower()


def _plot_methods(predictions: dict[str, np.ndarray], *, weighted_run: bool) -> list[str]:
    """Linear, Quadratic, and Full Attention. Full Attention is weighted-only."""
    methods = []
    for method in predictions:
        name = method.strip().lower()
        if name not in {'linear', 'quadratic'} and not _is_full_attention(method):
            continue
        if _is_full_attention(method) and not weighted_run:
            continue
        methods.append(method)
    return methods


def _method_row_groups(
    methods: list[str],
    raw: np.ndarray,
    weights: np.ndarray | None,
    *,
    weighted_run: bool,
) -> list[tuple[str, list[tuple[str, np.ndarray]]]]:
    """Raw, optional weighted input, then that input after propagation."""
    groups = []
    weighted_input = None
    if weighted_run:
        if weights is None:
            raise ValueError('A weighted plot needs attention weights')
        weighted_input = _cls_weighted_input(raw, weights)
    for method in methods:
        if not weighted_run:
            groups.append((method, [
                ('Raw input', raw),
                ('Propagated', _output_for_method(method, raw)),
            ]))
            continue
        if _is_full_attention(method):
            # The input is already scaled, so the pool must not scale it again.
            groups.append((method, [
                ('Raw input', raw),
                ('Weighted input', weighted_input),
                ('Propagated', _output_for_method(
                    method,
                    weighted_input,
                    attention_weights=weights,
                    use_attention_weights=False,
                )),
            ]))
            continue
        # Strengths are already scaled, so do not scale them again.
        # Attention CLS still needs the matrix for its pool.
        propagated = _output_for_method(
            method,
            weighted_input,
            attention_weights=weights if 'attention cls' in method.lower() else None,
            use_attention_weights=False,
        )
        groups.append((method, [
            ('Raw input', raw),
            ('Weighted input', weighted_input),
            ('Propagated', propagated),
        ]))
    return groups


def matrix_for_method(method: str, raw: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    rows = activation_rows(method, raw, weights)
    return rows[-1][1]


def _plot_method_vs_vit_comparison(
    idx: int,
    *,
    method: str,
    rows: list[tuple[str, np.ndarray]],
    llm_label: int,
    method_label: int,
    answer_class: str,
    pred_name: str,
    vision_images,
    out_path: Path,
    suptitle: str,
    ground_truth_name: str | None = None,
    ground_truth_label: int | None = None,
) -> None:
    import matplotlib.pyplot as plt

    vmin, vmax = -1, 1
    fig, axes = plt.subplots(len(rows), 2, figsize=(14, 3.6 * len(rows)), squeeze=False)
    last_im = None
    for row_i, (row_title, tensor) in enumerate(rows):
        image_ax = axes[row_i, 0]
        if vision_images is not None:
            image = vision_images[idx]
            image_ax.imshow(np.asarray(image.get('img') or image.get('image')))
        else:
            image_ax.text(0.5, 0.5, f'Instance {idx}\n(no image)', ha='center', va='center')
        image_ax.set_title(row_title)
        image_ax.axis('off')

        last_im = axes[row_i, 1].imshow(
            tensor[idx].T,
            cmap='coolwarm',
            vmin=vmin,
            vmax=vmax,
            aspect='auto',
        )
        detail = ''
        if row_i == 0:
            if ground_truth_name:
                detail = (
                    f'\nViT {answer_class} ({llm_label}), '
                    f'GT {ground_truth_name} ({ground_truth_label})'
                )
            else:
                detail = f'\nViT {answer_class} ({llm_label})'
        if row_i == len(rows) - 1:
            detail = f'{detail}\n{method}: {pred_name} ({method_label})'.strip()
        axes[row_i, 1].set_title(f'{row_title}{detail}')
        axes[row_i, 1].set_xlabel('Token')
        axes[row_i, 1].set_ylabel('Layer')
        axes[row_i, 1].invert_yaxis()

    fig.suptitle(suptitle, fontsize=11)
    if last_im is not None:
        add_strength_colorbar(fig, last_im, bottom=0.08, height=0.8, layout_top=0.94)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)

    raw_tensor = rows[0][1]
    if vision_images is not None and raw_tensor.shape[1] == _VIT_PATCH_GRID * _VIT_PATCH_GRID + 1:
        spatial_path = out_path.with_name(f'{out_path.stem}_spatial{out_path.suffix}')
        _plot_instance_spatial_heatmaps(
            idx,
            rows,
            vision_images,
            spatial_path,
            suptitle,
        )


def _plot_combined_prediction_comparisons(
    raw,
    llm,
    predictions,
    answer_texts,
    config,
    root: Path,
    vision_images,
    *,
    agree: bool,
    max_examples: int | None,
    progress_desc: str,
    suptitle: str,
    weights,
    weighted_run: bool,
) -> dict[str, list[dict]]:
    """One figure per instance. Every method is a separate block of rows."""
    methods = _plot_methods(predictions, weighted_run=weighted_run)
    if not methods:
        _write_json(root / 'summary.json', {
            'agreement' if agree else 'disagreement': True,
            'max_examples': max_examples,
            'methods_plotted': [],
            'instances': [],
        })
        return {}

    stacked = np.stack([predictions[method] for method in methods], axis=0)
    if agree:
        selected = np.flatnonzero(np.all(stacked == llm[None, :], axis=0))
    else:
        selected = np.flatnonzero(np.any(stacked != llm[None, :], axis=0))
    if max_examples is not None and selected.size > max_examples:
        selected = _subsample_indices(selected, max_examples)

    groups = _method_row_groups(methods, raw, weights, weighted_run=weighted_run)
    written: list[dict] = []
    for idx in tqdm(selected, desc=progress_desc, unit='img'):
        answer_class = answer_texts[int(idx)]
        llm_ref = int(llm[int(idx)])
        bucket = 'reference_zero' if llm_ref == 0 else 'reference_nonzero'
        safe_answer = re.sub(r'[^\w\-.]+', '_', answer_class.lower()).strip('_') or 'unknown'
        out_path = root / bucket / f'instance_{int(idx):05d}_{safe_answer}.png'
        title = f'Instance {int(idx)} — {suptitle}'
        _plot_grouped_tokens(int(idx), groups, vision_images, out_path, title)
        if vision_images is not None and raw.shape[1] == _VIT_PATCH_GRID * _VIT_PATCH_GRID + 1:
            _plot_grouped_spatial(
                int(idx),
                groups,
                vision_images,
                out_path.with_name(f'{out_path.stem}_spatial{out_path.suffix}'),
                title,
            )
        written.append({
            'index': int(idx),
            'answer_class': answer_class,
            'llm_label': llm_ref,
            'llm_bucket': bucket,
            'method_labels': {
                method: int(predictions[method][int(idx)]) for method in methods
            },
            'path': str(out_path),
        })

    _write_json(root / 'summary.json', {
        'agreement' if agree else 'disagreement': True,
        'max_examples': max_examples,
        'methods_plotted': methods,
        'count': len(written),
        'instances': written,
    })
    return {'all': written}


def _plot_prediction_comparisons(
    raw: np.ndarray,
    llm: np.ndarray,
    predictions: dict[str, np.ndarray],
    answer_texts: list[str],
    config: dict,
    output_dir: Path,
    vision_images,
    *,
    agree: bool,
    max_examples: int | None,
    root_name: str,
    progress_desc: str,
    suptitle: str,
    weights: np.ndarray | None = None,
    compare: bool = False,
    weighted_run: bool = False,
) -> dict[str, list[dict]]:
    root = Path(output_dir) / root_name
    root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, list[dict]] = {}
    if vision_images is not None and len(vision_images) != len(raw):
        raise ValueError(
            f'Vision image count ({len(vision_images)}) != JSONL rows ({len(raw)}); '
            're-extract jsonl or fix vision_dataset in config'
        )

    if not compare:
        return _plot_combined_prediction_comparisons(
            raw,
            llm,
            predictions,
            answer_texts,
            config,
            root,
            vision_images,
            agree=agree,
            max_examples=max_examples,
            progress_desc=progress_desc,
            suptitle=suptitle,
            weights=weights,
            weighted_run=weighted_run,
        )

    for method, values in tqdm(predictions.items(), desc=progress_desc, unit='method'):
        if method.strip().lower() in _SKIP_BASELINE_METHODS:
            continue
        if agree:
            match_idx = np.flatnonzero(values == llm)
            if match_idx.size == 0:
                summary[method] = []
                continue
            plot_idx = (
                _subsample_indices(match_idx, max_examples)
                if max_examples is not None
                else match_idx
            )
        else:
            plot_idx = np.flatnonzero(values != llm)
            if plot_idx.size == 0:
                summary[method] = []
                continue
            if max_examples is not None and plot_idx.size > max_examples:
                plot_idx = _subsample_indices(plot_idx, max_examples)

        safe_method = re.sub(r'[^\w\-.]+', '_', method).strip('_')
        rows = activation_rows(method, raw, weights, compare=compare)
        written: list[dict] = []

        for idx in tqdm(plot_idx, desc=f'  {method}', unit='img', leave=False):
            answer_class = answer_texts[idx]
            pred_name = label_to_class_name(int(values[idx]), config)
            llm_ref = int(llm[idx])
            bucket = 'reference_zero' if llm_ref == 0 else 'reference_nonzero'
            safe_answer = re.sub(r'[^\w\-.]+', '_', answer_class.lower()).strip('_') or 'unknown'
            out_path = root / bucket / safe_method / f'instance_{idx:05d}_{safe_answer}.png'
            _plot_method_vs_vit_comparison(
                int(idx),
                method=method,
                rows=rows,
                llm_label=llm_ref,
                method_label=int(values[idx]),
                answer_class=answer_class,
                pred_name=pred_name,
                vision_images=vision_images,
                out_path=out_path,
                suptitle=f'Instance {idx} — {suptitle}',
            )
            written.append({
                'index': int(idx),
                'answer_class': answer_class,
                'llm_label': llm_ref,
                'llm_bucket': bucket,
                'method_label': int(values[idx]),
                'path': str(out_path),
            })

        summary[method] = written

    _write_json(root / 'summary.json', {
        'agreement' if agree else 'disagreement': True,
        'max_examples': max_examples,
        'methods_plotted': sorted(predictions.keys()),
        'methods': {
            method: {'count': len(items), 'instances': items}
            for method, items in summary.items()
        },
    })
    return summary


def plot_vit_ground_truth_mismatches(
    raw: np.ndarray,
    vit_labels: np.ndarray,
    ground_truth: np.ndarray,
    ground_truth_texts: list[str],
    predictions: dict[str, np.ndarray],
    answer_texts: list[str],
    config: dict,
    output_dir: Path,
    vision_images=None,
    *,
    max_examples: int | None = VISION_PLOT_MAX_EXAMPLES,
    weights: np.ndarray | None = None,
    compare: bool = False,
    weighted_run: bool = False,
) -> dict[str, list[dict]]:
    """Figures where the head and the ground truth are the two classes of the pair, and they differ."""
    in_pair = (vit_labels != 0) & (ground_truth != 0)
    mismatch_idx = np.flatnonzero(in_pair & (vit_labels != ground_truth))
    if mismatch_idx.size == 0:
        summary = {method: [] for method in predictions if method.lower() not in _SKIP_BASELINE_METHODS}
        root = Path(output_dir) / 'vit_gt_mismatches'
        root.mkdir(parents=True, exist_ok=True)
        _write_json(root / 'summary.json', {
            'vit_vs_ground_truth_mismatch': True,
            'count': 0,
            'methods': summary,
        })
        return summary

    root = Path(output_dir) / 'vit_gt_mismatches'
    root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, list[dict]] = {}
    if vision_images is not None and len(vision_images) != len(raw):
        raise ValueError(
            f'Vision image count ({len(vision_images)}) != JSONL rows ({len(raw)}); '
            're-extract jsonl or fix vision_dataset in config',
        )

    plot_idx = (
        _subsample_indices(mismatch_idx, max_examples)
        if max_examples is not None and mismatch_idx.size > max_examples
        else mismatch_idx
    )

    if not compare:
        methods = _plot_methods(predictions, weighted_run=weighted_run)
        groups = _method_row_groups(methods, raw, weights, weighted_run=weighted_run)
        written: list[dict] = []
        for idx in tqdm(plot_idx, desc='Plot ViT≠GT mismatches', unit='img'):
            vit_name = answer_texts[int(idx)]
            gt_name = ground_truth_texts[int(idx)]
            safe_vit = re.sub(r'[^\w\-.]+', '_', vit_name.lower()).strip('_') or 'unknown'
            safe_gt = re.sub(r'[^\w\-.]+', '_', gt_name.lower()).strip('_') or 'unknown'
            out_path = root / f'instance_{int(idx):05d}_vit_{safe_vit}_gt_{safe_gt}.png'
            title = (
                f'Instance {int(idx)} — ViT head ≠ dataset ground truth '
                f'(pred {vit_name} vs GT {gt_name})'
            )
            _plot_grouped_tokens(int(idx), groups, vision_images, out_path, title)
            if vision_images is not None and raw.shape[1] == _VIT_PATCH_GRID * _VIT_PATCH_GRID + 1:
                _plot_grouped_spatial(
                    int(idx),
                    groups,
                    vision_images,
                    out_path.with_name(f'{out_path.stem}_spatial{out_path.suffix}'),
                    title,
                )
            written.append({
                'index': int(idx),
                'vit_answer_class': vit_name,
                'vit_label': int(vit_labels[int(idx)]),
                'ground_truth_class': gt_name,
                'ground_truth_label': int(ground_truth[int(idx)]),
                'method_labels': {
                    method: int(predictions[method][int(idx)]) for method in methods
                },
                'path': str(out_path),
            })
        _write_json(root / 'summary.json', {
            'vit_vs_ground_truth_mismatch': True,
            'max_examples': max_examples,
            'total_mismatches': int(mismatch_idx.size),
            'methods_plotted': methods,
            'count': len(written),
            'instances': written,
        })
        return {'all': written}

    for method, values in tqdm(predictions.items(), desc='Plot ViT≠GT mismatches', unit='method'):
        if method.strip().lower() in _SKIP_BASELINE_METHODS:
            continue
        safe_method = re.sub(r'[^\w\-.]+', '_', method).strip('_')
        rows = activation_rows(method, raw, weights, compare=compare)
        written: list[dict] = []

        for idx in tqdm(plot_idx, desc=f'  {method}', unit='img', leave=False):
            vit_name = answer_texts[idx]
            gt_name = ground_truth_texts[idx]
            vit_ref = int(vit_labels[idx])
            gt_ref = int(ground_truth[idx])
            pred_name = label_to_class_name(int(values[idx]), config)
            safe_vit = re.sub(r'[^\w\-.]+', '_', vit_name.lower()).strip('_') or 'unknown'
            safe_gt = re.sub(r'[^\w\-.]+', '_', gt_name.lower()).strip('_') or 'unknown'
            out_path = root / safe_method / f'instance_{idx:05d}_vit_{safe_vit}_gt_{safe_gt}.png'
            _plot_method_vs_vit_comparison(
                int(idx),
                method=method,
                rows=rows,
                llm_label=vit_ref,
                method_label=int(values[idx]),
                answer_class=vit_name,
                pred_name=pred_name,
                vision_images=vision_images,
                out_path=out_path,
                suptitle=(
                    f'Instance {idx} — ViT head ≠ dataset ground truth '
                    f'(pred {vit_name} vs GT {gt_name})'
                ),
                ground_truth_name=gt_name,
                ground_truth_label=gt_ref,
            )
            written.append({
                'index': int(idx),
                'vit_answer_class': vit_name,
                'vit_label': vit_ref,
                'ground_truth_class': gt_name,
                'ground_truth_label': gt_ref,
                'method_label': int(values[idx]),
                'path': str(out_path),
            })
        summary[method] = written

    _write_json(root / 'summary.json', {
        'vit_vs_ground_truth_mismatch': True,
        'max_examples': max_examples,
        'total_mismatches': int(mismatch_idx.size),
        'methods_plotted': sorted(predictions.keys()),
        'methods': {
            method: {'count': len(items), 'instances': items}
            for method, items in summary.items()
        },
    })
    return summary


def plot_prediction_disagreements(
    raw: np.ndarray,
    llm: np.ndarray,
    predictions: dict[str, np.ndarray],
    answer_texts: list[str],
    config: dict,
    output_dir: Path,
    vision_images=None,
    max_examples: int | None = VISION_PLOT_MAX_EXAMPLES,
    weights: np.ndarray | None = None,
    compare: bool = False,
    weighted_run: bool = False,
) -> dict[str, list[dict]]:
    """One figure per disagreement: input image, ViT (raw) heatmap, method heatmap."""
    return _plot_prediction_comparisons(
        raw,
        llm,
        predictions,
        answer_texts,
        config,
        output_dir,
        vision_images,
        agree=False,
        max_examples=max_examples,
        root_name='prediction_disagreements',
        progress_desc='Plot prediction disagreements',
        suptitle='prediction disagreement',
        weights=weights,
        compare=compare,
        weighted_run=weighted_run,
    )


def _mean_ablated_strength(bucket: dict, *, attackers: bool) -> list:
    if attackers:
        return bucket.get(
            'mean_final_strength_negatives',
            bucket.get('mean_final_strength_positives', []),
        )
    return bucket['mean_final_strength_positives']


def _plot_ablated_final_strength_lines(ax, sweep: dict, *, show_legend: bool) -> None:
    above = sweep['ablate_above']
    below = sweep['ablate_below']
    ax.axhline(
        0.0,
        color='0.25',
        linestyle='--',
        linewidth=1.5,
        zorder=0,
        label='Zero strength' if show_legend else None,
    )
    ax.plot(
        above['thresholds'],
        _mean_ablated_strength(above, attackers=False),
        'o-',
        label='Ablate supporters > threshold',
    )
    ax.plot(
        below['thresholds'],
        _mean_ablated_strength(below, attackers=True),
        's-',
        label='Ablate attackers < threshold',
    )
    ax.set_xlabel('Ablation threshold')
    ax.set_ylabel('Mean ablated CLS final strength')
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.grid(True, alpha=0.3)
    if show_legend:
        ax.legend(fontsize=8)


def _load_pair_sweep(repo_root: Path, dataset: str, pair: str) -> dict | None:
    sweep_path = (
        repo_root / 'vit_results' / dataset / pair / 'cls_patch_supporter_ablation' / 'sweep.json'
    )
    if sweep_path.is_file():
        return json.loads(sweep_path.read_text(encoding='utf-8'))

    config_path = repo_root / 'table1' / dataset / f'{pair}.json'
    data_path = repo_root / 'data' / dataset / f'{pair}.jsonl'
    if not config_path.is_file() or not data_path.is_file():
        return None

    import sys

    table1_dir = repo_root / 'table1'
    table1_dir_str = str(table1_dir)
    if table1_dir_str not in sys.path:
        sys.path.insert(0, table1_dir_str)
    import run_table1  # noqa: WPS433

    config = run_table1.read_json(config_path)
    raw, _, _, _, _, _ = run_table1.load_input(data_path, config)
    return run_table1.analyze_cls_patch_supporter_ablation(raw, output_dir=None, quiet=True)


def plot_cls_patch_ablation_strength_grid(
    repo_root: Path,
    dataset: str,
) -> Path | None:
    """Combine per-pair ablated final strength curves for one vision dataset."""
    import math

    import matplotlib.pyplot as plt

    repo_root = Path(repo_root)
    dataset_dir = repo_root / 'vit_results' / dataset
    pair_dirs = sorted(p for p in dataset_dir.iterdir() if p.is_dir())
    pairs: list[tuple[str, dict]] = []
    for pair_dir in pair_dirs:
        sweep = _load_pair_sweep(repo_root, dataset, pair_dir.name)
        if sweep is not None:
            pairs.append((pair_dir.name, sweep))

    if not pairs:
        print(f'No ablation sweeps for {dataset}; skip combined strength figure.', flush=True)
        return None

    n = len(pairs)
    ncols = min(3, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4 * nrows), squeeze=False)

    for index, (pair_name, sweep) in enumerate(pairs):
        row, col = divmod(index, ncols)
        ax = axes[row][col]
        _plot_ablated_final_strength_lines(ax, sweep, show_legend=(index == 0))
        ax.set_title(pair_name)
        ax.tick_params(labelsize=8)

    for index in range(n, nrows * ncols):
        row, col = divmod(index, ncols)
        axes[row][col].axis('off')

    fig.suptitle(f'{dataset}: ablated final strength vs threshold', fontsize=13)
    fig.tight_layout()
    out = dataset_dir / 'ablated_final_strength_all_pairs.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out.relative_to(repo_root)}', flush=True)
    return out


def plot_cls_patch_supporter_ablation(sweep: dict, output_dir: Path) -> None:
    """Save flip rate and mean ablated CLS strength vs ablation threshold."""
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir) / 'cls_patch_supporter_ablation'
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / 'sweep.json', sweep)

    above = sweep['ablate_above']
    below = sweep['ablate_below']

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        above['thresholds'],
        above['flip_rates'],
        'o-',
        label='Ablate supporters > threshold',
    )
    ax.plot(
        below['thresholds'],
        below['flip_rates'],
        's-',
        label='Ablate attackers < threshold',
    )
    ax.set_xlabel('Ablation threshold')
    ax.set_ylabel('Flip rate (CLS-patch-positive samples)')
    ax.set_title('CLS patch only: prediction flip rate vs ablation threshold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    flip_path = output_dir / 'flip_rate_vs_threshold.png'
    fig.tight_layout()
    plt.savefig(flip_path, dpi=200, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_ablated_final_strength_lines(ax, sweep, show_legend=True)
    ax.set_title('CLS patch only: ablated final strength vs ablation threshold')
    strength_path = output_dir / 'ablated_final_strength_vs_threshold.png'
    fig.tight_layout()
    plt.savefig(strength_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_prediction_agreements(
    raw: np.ndarray,
    llm: np.ndarray,
    predictions: dict[str, np.ndarray],
    answer_texts: list[str],
    config: dict,
    output_dir: Path,
    vision_images=None,
    max_examples: int | None = VISION_PLOT_MAX_EXAMPLES,
    weights: np.ndarray | None = None,
    compare: bool = False,
    weighted_run: bool = False,
) -> dict[str, list[dict]]:
    """Sample figures where ViT and method predictions match (same layout as disagreements)."""
    return _plot_prediction_comparisons(
        raw,
        llm,
        predictions,
        answer_texts,
        config,
        output_dir,
        vision_images,
        agree=True,
        max_examples=max_examples,
        root_name='prediction_agreements',
        progress_desc='Plot prediction agreements',
        suptitle='prediction agreement',
        weights=weights,
        compare=compare,
        weighted_run=weighted_run,
    )
