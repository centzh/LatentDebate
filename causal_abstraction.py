"""Interchange agreement between a propagation strategy and the ViT.

Omit the class pair to run every pair in the dataset. Omit --strategy to run
every strategy. --strategy cls_attention and --strategy full_attention read
the *_weighted JSONL files, which hold the attention weights.

One strategy, one pair:

    uv run causal_abstraction.py food101 cheesecake_chocolate_cake --strategy linear

Every strategy, one pair:

    uv run causal_abstraction.py food101 cheesecake_chocolate_cake

One strategy, every pair:

    uv run causal_abstraction.py food101 --strategy linear

Every strategy, every pair:

    uv run causal_abstraction.py food101

Add --weighted to use the *_weighted configs. Results are written under
causal_results/<dataset>/<pair>/<strategy>.json. agreement is the mean of a
(token, layer) matrix, where each entry is the fraction of image pairs that
agree at that cell. The heatmap is saved beside the JSON.

The strategy propagates the base image and the source image separately, pastes
the source's propagated value into one cell, and recomputes only the cells
downstream of that paste. The ViT still swaps the residual at that layer and
reruns the later blocks.

The cost is dominated by early layers: intervening at layer 0 reruns every
later block, and the last layer reruns none. --layers 8:12 scores only layers
8, 9, 10 and 11. --max-tokens 32 always keeps the CLS token and samples the
rest, which cuts the ViT batch in proportion. Both change the agreement,
because it is then averaged over that subset.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from itertools import combinations
from pathlib import Path

# Home is over quota on the cluster. Point caches at the volume before torch is imported.
# Triton otherwise creates ~/.triton during torch.compile and dies with errno 122.
_VOLUME = Path('/vol/gpudata/vz626-latentdebate')
if _VOLUME.is_dir():
    _cache_root = _VOLUME / '.cache'
    _hf = _cache_root / 'huggingface'
    os.environ.setdefault('XDG_CACHE_HOME', str(_cache_root))
    os.environ.setdefault('HF_HOME', str(_hf))
    os.environ.setdefault('HF_DATASETS_CACHE', str(_hf / 'datasets'))
    os.environ.setdefault('HUGGINGFACE_HUB_CACHE', str(_hf / 'hub'))
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    os.environ.setdefault('TORCH_HOME', str(_cache_root / 'torch'))
    os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', str(_cache_root / 'torch' / 'inductor'))
    os.environ.setdefault('TRITON_CACHE_DIR', str(_cache_root / 'triton'))
    os.environ.setdefault('MPLCONFIGDIR', str(_cache_root / 'matplotlib'))
    os.environ.setdefault('TMPDIR', str(_VOLUME / 'tmp'))
    for _path in (
        os.environ['HF_DATASETS_CACHE'],
        os.environ['HUGGINGFACE_HUB_CACHE'],
        os.environ['TORCH_HOME'],
        os.environ['TORCHINDUCTOR_CACHE_DIR'],
        os.environ['TRITON_CACHE_DIR'],
        os.environ['MPLCONFIGDIR'],
        os.environ['TMPDIR'],
    ):
        Path(_path).mkdir(parents=True, exist_ok=True)

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForImageClassification

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'table1'))

from extract_vit_probabilities import load_config
from run_table1 import load_input, load_vision_image_dataset, read_json

STRATEGIES = (
    'linear',
    'quadratic',
    'cls_only',
    'cls_patch_only',
    'cls_attention',
    'full_attention',
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('dataset', help='e.g. food101 or cifar10')
    parser.add_argument(
        'pair',
        nargs='?',
        help='class pair, e.g. cheesecake_chocolate_cake (omit to run every pair)',
    )
    parser.add_argument(
        '--strategy',
        action='append',
        choices=STRATEGIES,
        help='propagation strategy; repeat for several. Omit to run every strategy',
    )
    parser.add_argument(
        '--weighted',
        action='store_true',
        help='use the *_weighted JSONL files (cls_attention and full_attention do this on their own)',
    )
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument(
        '--device',
        choices=('auto', 'cuda', 'mps', 'cpu'),
        default='auto',
        help='auto uses CUDA, then MPS, then CPU',
    )
    parser.add_argument('--num-pairs', type=int, default=50, help='image pairs to sample')
    parser.add_argument(
        '--layers',
        help='layer slice to intervene on, e.g. 8:12 (default: every layer)',
    )
    parser.add_argument(
        '--max-tokens',
        type=int,
        help='intervene on this many tokens, always including CLS (default: every token)',
    )
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'causal_results')
    args = parser.parse_args()
    if args.num_pairs < 1:
        parser.error('--num-pairs must be at least 1')
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error('--max-tokens must be at least 1')
    return args


def parse_layer_slice(spec: str | None, n_layers: int) -> list[int]:
    if not spec:
        return list(range(n_layers))
    if ':' in spec:
        start_text, end_text = spec.split(':', 1)
        start = int(start_text) if start_text else 0
        end = int(end_text) if end_text else n_layers
    else:
        start = int(spec)
        end = start + 1
    if not 0 <= start < end <= n_layers:
        raise SystemExit(f'--layers {spec} is outside 0:{n_layers}')
    return list(range(start, end))


def select_tokens(n_tokens: int, max_tokens: int | None, seed: int) -> np.ndarray:
    if max_tokens is None or max_tokens >= n_tokens:
        return np.arange(n_tokens)
    chosen = np.random.default_rng(seed).choice(n_tokens - 1, size=max_tokens - 1, replace=False)
    return np.sort(np.concatenate(([0], chosen + 1)))


def cuda_compute_dtype() -> torch.dtype:
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def resolve_device(requested: str) -> str:
    if requested != 'auto':
        return requested
    if torch.cuda.is_available():
        return 'cuda'
    mps = getattr(torch.backends, 'mps', None)
    if mps is not None and mps.is_available():
        return 'mps'
    return 'cpu'


def stem_for(pair: str, weighted: bool) -> str:
    base = pair.removesuffix('_weighted')
    if weighted or pair.endswith('_weighted'):
        return f'{base}_weighted'
    return base


def pairs_for(dataset: str, weighted: bool) -> list[str]:
    config_dir = ROOT / 'config' / 'vit' / dataset
    if not config_dir.is_dir():
        raise SystemExit(f'No configs in {config_dir}')
    if weighted:
        found = sorted(path.stem.removesuffix('_weighted') for path in config_dir.glob('*_weighted.yaml'))
    else:
        found = sorted(
            path.stem
            for path in config_dir.glob('*.yaml')
            if not path.stem.endswith('_weighted')
        )
    if not found:
        label = 'weighted ' if weighted else ''
        raise SystemExit(f'No {label}configs in {config_dir}')
    return found


def selected_stems(dataset: str, pair: str | None, weighted: bool) -> list[str]:
    if pair:
        return [stem_for(pair, weighted)]
    return [stem_for(name, weighted) for name in pairs_for(dataset, weighted)]


def strategies_for(requested: list[str] | None, attention_available: bool, source: str) -> list[str]:
    if requested:
        needs_weights = [name for name in requested if name in ('cls_attention', 'full_attention')]
        if needs_weights and not attention_available:
            joined = ', '.join(needs_weights)
            raise SystemExit(f'{source} has no attention weights. {joined} needs a weighted extract.')
        return list(dict.fromkeys(requested))
    names = [name for name in STRATEGIES if name != 'full_attention' or attention_available]
    if not attention_available:
        print(f'Skipping full_attention for {source}: no attention weights.')
    return names


def _enable_fast_sdp() -> None:
    """Prefer flash and mem-efficient SDPA. Sequence length 197 can fall through to the math kernel."""
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)


def _make_tail(blocks, layernorm, classifier, compile_tail: bool):
    """Run encoder blocks from this start layer, then the CLS head."""
    def tail(batch: torch.Tensor) -> torch.Tensor:
        for block in blocks:
            batch = block(batch)
        cls = layernorm(batch[:, :1])
        return classifier(cls[:, 0])

    if compile_tail:
        return torch.compile(tail, mode='reduce-overhead')
    return tail


def _install_tails(model) -> None:
    """One tail per start layer, including the empty tail after the last block."""
    compile_tail = next(model.parameters()).is_cuda
    n_layers = len(model.vit.layers)
    model._interchange_tails = [
        _make_tail(tuple(model.vit.layers[start:]), model.vit.layernorm, model.classifier, compile_tail)
        for start in range(n_layers + 1)
    ]


def load_vit(model_pretrained: str, model_device_map: str):
    processor = AutoImageProcessor.from_pretrained(model_pretrained)
    # Eager attention writes a (batch, heads, tokens, tokens) score matrix in
    # fp32. On a GPU that matrix is larger than the CPU's 32-token chunks, so
    # the GPU run was the slower one. SDPA does not materialize it.
    model = AutoModelForImageClassification.from_pretrained(
        model_pretrained,
        attn_implementation='sdpa',
    )
    model.to(model_device_map)
    model.eval()
    device = next(model.parameters()).device
    dtype_name = 'float32'
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        _enable_fast_sdp()
        compute_dtype = cuda_compute_dtype()
        model.to(dtype=compute_dtype)
        dtype_name = 'bfloat16' if compute_dtype == torch.bfloat16 else 'float16'
    _install_tails(model)
    print(
        f'ViT is on {device} with {model.config._attn_implementation} attention ({dtype_name})',
        flush=True,
    )
    return processor, model, device


def hidden_states_for_image(processor, model, device, image) -> torch.Tensor:
    """Encoder states for one image. Shape is (layers, tokens, hidden)."""
    inputs = processor(images=image, return_tensors='pt')
    param_dtype = next(model.parameters()).dtype
    inputs = {
        key: value.to(device=device, dtype=param_dtype) if torch.is_floating_point(value) else value.to(device)
        for key, value in inputs.items()
    }
    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True)
    # (num_layers, batch, num_tokens, hidden_size). Index 0 is the embedding output.
    # Residuals stay in the model dtype, so each later swap copies a low-precision batch.
    all_hidden_states = torch.stack(outputs.hidden_states)
    return all_hidden_states[1:, 0]


def get_model_interchange_pred(
    model,
    base_hidden_states,
    source_hidden_states,
    layer: int,
    token_index: torch.Tensor,
    chunk: int | None = None,
) -> torch.Tensor:
    """Class logits after swapping the selected tokens at one layer. Shape is (selected, classes)."""
    n_selected = token_index.numel()
    # One forward for every selected token on GPU. CPU stays in small chunks.
    if chunk is None:
        chunk = n_selected if base_hidden_states.is_cuda else 32
    # no_grad rather than inference_mode: compiled CUDA graphs reject inference-mode tensors.
    tail = model._interchange_tails[layer + 1]
    logits = []
    with torch.no_grad():
        for chunk_start in range(0, n_selected, chunk):
            chunk_tokens = token_index[chunk_start:chunk_start + chunk]
            num_tokens_in_chunk = chunk_tokens.numel()
            # batch is (chunk, all tokens, hidden): one row per swapped token.
            batch = base_hidden_states.unsqueeze(0).expand(num_tokens_in_chunk, -1, -1).clone()
            rows = torch.arange(num_tokens_in_chunk, device=base_hidden_states.device)
            batch[rows, chunk_tokens] = source_hidden_states[chunk_tokens]
            logits.append(tail(batch))

    return torch.cat(logits, dim=0)


def model_interchange_signs(
    model,
    base_hidden_states,
    source_hidden_states,
    positive_index: int,
    negative_index: int,
    token_index: torch.Tensor,
    layers: list[int],
) -> np.ndarray:
    """ViT class sign after each selected interchange. Shape is (tokens, layers)."""
    signs = []
    for layer in layers:
        logits = get_model_interchange_pred(
            model, base_hidden_states[layer], source_hidden_states[layer], layer, token_index,
        )
        signs.append(logits[:, int(positive_index)] >= logits[:, int(negative_index)])
    stacked = torch.stack(signs, dim=1)
    return torch.where(stacked, 1, -1).to(dtype=torch.int8).cpu().numpy()


def _combine(energy: np.ndarray, initial: np.ndarray) -> np.ndarray:
    agg = np.tanh(energy)
    return agg + (1.0 - np.tanh(np.abs(energy))) * initial


def _attention_scores_shared(weight: np.ndarray) -> np.ndarray:
    """(layers, query, key) logits -> (query, key, layers) scores, matching propagate."""
    logits = np.transpose(weight, (1, 2, 0))
    centered = logits - logits.mean(axis=(0, 1), keepdims=True)
    scaled = np.clip(centered / 0.5, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-scaled))


def _propagate_fast(initial: np.ndarray, strategy: str, weight: np.ndarray | None) -> np.ndarray:
    """Same recurrence as propagate.propagate, without a Python loop per record."""
    records, n_tokens, n_layers = initial.shape
    final = np.empty_like(initial)
    scores = None
    if weight is not None and strategy in ('cls_attention', 'full_attention'):
        scores = _attention_scores_shared(weight)
    if strategy == 'full_attention' and scores is None:
        raise ValueError('full_attention requires attention_weights')

    if strategy == 'cls_only':
        final[:] = initial
        for layer in range(1, n_layers):
            final[:, 0, layer] = _combine(final[:, 0, layer - 1], initial[:, 0, layer])
        return final

    if strategy == 'cls_patch_only':
        for layer in range(n_layers):
            final[:, 1:, layer] = initial[:, 1:, layer]
            energy = final[:, 1:, layer].sum(axis=1)
            if layer > 0:
                energy = energy + final[:, 0, layer - 1]
            final[:, 0, layer] = _combine(energy, initial[:, 0, layer])
        return final

    if strategy == 'cls_attention':
        final[:, 1:, :] = initial[:, 1:, :]
        final[:, 0, 0] = initial[:, 0, 0]
        for layer in range(1, n_layers):
            prev = final[:, :, layer - 1]
            if scores is None:
                energy = prev.mean(axis=1)
            else:
                query = scores[0, :, layer]
                denom = query.sum()
                if abs(denom) < 1e-12:
                    denom = 1e-12
                energy = (prev * query).sum(axis=1) / denom
            final[:, 0, layer] = _combine(energy, initial[:, 0, layer])
        return final

    if strategy == 'full_attention':
        final[:, :, 0] = initial[:, :, 0]
        for layer in range(1, n_layers):
            query_key = scores[:, :, layer]
            denom = query_key.sum(axis=1)
            denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
            energy = (final[:, :, layer - 1] @ query_key.T) / denom
            final[:, :, layer] = _combine(energy, initial[:, :, layer])
        return final

    if strategy == 'linear':
        for layer in range(n_layers):
            final[:, n_tokens - 1, layer] = initial[:, n_tokens - 1, layer]
            for token in range(n_tokens - 2, 0, -1):
                final[:, token, layer] = _combine(final[:, token + 1, layer], initial[:, token, layer])
            energy = np.zeros(records, dtype=initial.dtype)
            if n_tokens > 1:
                energy += final[:, 1, layer]
            if layer > 0:
                energy += final[:, 0, layer - 1]
            final[:, 0, layer] = _combine(energy, initial[:, 0, layer])
        return final

    if strategy == 'quadratic':
        for layer in range(n_layers):
            final[:, n_tokens - 1, layer] = initial[:, n_tokens - 1, layer]
            running = np.array(final[:, n_tokens - 1, layer], copy=True)
            for token in range(n_tokens - 2, -1, -1):
                energy = running
                if token == 0 and layer > 0:
                    energy = energy + final[:, 0, layer - 1]
                final[:, token, layer] = _combine(energy, initial[:, token, layer])
                running += final[:, token, layer]
        return final

    raise ValueError(f'Invalid strategy: {strategy}')


def _attention_weight(strategy: str, weight: np.ndarray | None) -> np.ndarray | None:
    if strategy in ('cls_attention', 'full_attention'):
        return weight
    return None


def _resume_after_swap(
    initial: np.ndarray,
    final_base: np.ndarray,
    final_source: np.ndarray,
    strategy: str,
    weight: np.ndarray | None,
    token_index: np.ndarray,
    layer_index: np.ndarray,
) -> np.ndarray:
    """Paste each source cell onto the propagated base and recompute downstream cells.

    Returns the resumed grids in layer-major order, shape (n_layers_selected * n_tokens_selected, tokens, layers).
    The pasted cell stays at the source's propagated value.
    """
    n_tokens, n_layers = initial.shape
    n_level = layer_index.size
    n_selected = token_index.size
    n = n_level * n_selected
    token_i = np.broadcast_to(token_index[None, :], (n_level, n_selected)).reshape(-1)
    layer_i = np.broadcast_to(layer_index[:, None], (n_level, n_selected)).reshape(-1)

    final = np.broadcast_to(final_base, (n, n_tokens, n_layers)).copy()
    rows = np.arange(n)
    final[rows, token_i, layer_i] = final_source[token_i, layer_i]

    scores = None
    if weight is not None and strategy in ('cls_attention', 'full_attention'):
        scores = _attention_scores_shared(weight)
    if strategy == 'full_attention' and scores is None:
        raise ValueError('full_attention requires attention_weights')

    if strategy == 'cls_only':
        for layer in range(1, n_layers):
            recompute = (token_i == 0) & (layer_i < layer)
            updated = _combine(final[:, 0, layer - 1], initial[0, layer])
            final[recompute, 0, layer] = updated[recompute]
        return final

    if strategy == 'cls_patch_only':
        for layer in range(n_layers):
            # A patch reaches the CLS token on its own layer. A CLS paste is held fixed
            # and reaches the CLS token on higher layers only.
            recompute = np.where(token_i == 0, layer_i < layer, layer_i <= layer)
            energy = final[:, 1:, layer].sum(axis=1)
            if layer > 0:
                energy = energy + final[:, 0, layer - 1]
            updated = _combine(energy, initial[0, layer])
            final[recompute, 0, layer] = updated[recompute]
        return final

    if strategy == 'cls_attention':
        for layer in range(1, n_layers):
            recompute = layer_i < layer
            prev = final[:, :, layer - 1]
            if scores is None:
                energy = prev.mean(axis=1)
            else:
                query = scores[0, :, layer]
                denom = query.sum()
                if abs(denom) < 1e-12:
                    denom = 1e-12
                energy = (prev * query).sum(axis=1) / denom
            updated = _combine(energy, initial[0, layer])
            final[recompute, 0, layer] = updated[recompute]
        return final

    if strategy == 'full_attention':
        for layer in range(1, n_layers):
            recompute = layer_i < layer
            query_key = scores[:, :, layer]
            denom = query_key.sum(axis=1)
            denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
            energy = (final[:, :, layer - 1] @ query_key.T) / denom
            updated = _combine(energy, initial[:, layer])
            final[recompute, :, layer] = updated[recompute]
        return final

    if strategy == 'linear':
        for layer in range(n_layers):
            on_layer = layer_i == layer
            for token in range(n_tokens - 2, 0, -1):
                recompute = on_layer & (token_i > token)
                updated = _combine(final[:, token + 1, layer], initial[token, layer])
                final[recompute, token, layer] = updated[recompute]
            energy = np.zeros(n, dtype=initial.dtype)
            if n_tokens > 1:
                energy += final[:, 1, layer]
            if layer > 0:
                energy += final[:, 0, layer - 1]
            recompute_cls = (layer_i < layer) | (on_layer & (token_i != 0))
            updated = _combine(energy, initial[0, layer])
            final[recompute_cls, 0, layer] = updated[recompute_cls]
        return final

    if strategy == 'quadratic':
        for layer in range(n_layers):
            on_layer = layer_i == layer
            running = np.array(final[:, n_tokens - 1, layer], copy=True)
            for token in range(n_tokens - 2, -1, -1):
                energy = running
                if token == 0 and layer > 0:
                    energy = energy + final[:, 0, layer - 1]
                    recompute = (layer_i < layer) | (on_layer & (token_i != 0))
                else:
                    recompute = on_layer & (token_i > token)
                updated = _combine(energy, initial[token, layer])
                final[recompute, token, layer] = updated[recompute]
                running = running + final[:, token, layer]
        return final

    raise ValueError(f'Invalid strategy: {strategy}')


def hypothesis_signs(
    base: np.ndarray,
    source: np.ndarray,
    strategy: str,
    weight: np.ndarray | None,
    token_index: np.ndarray,
    layers: list[int],
    source_weight: np.ndarray | None = None,
) -> np.ndarray:
    """CLS sign after pasting one propagated cell. Shape is (tokens, layers)."""
    layer_index = np.asarray(layers)
    n_selected = token_index.size
    n_level = layer_index.size
    base_weight = _attention_weight(strategy, weight)
    if source_weight is None:
        source_attention = base_weight
    else:
        source_attention = _attention_weight(strategy, source_weight)
    final_base = _propagate_fast(base[None, ...], strategy, base_weight)[0]
    final_source = _propagate_fast(source[None, ...], strategy, source_attention)[0]
    final = _resume_after_swap(
        base, final_base, final_source, strategy, base_weight, token_index, layer_index,
    )
    cls = final[:, 0, -1].reshape(n_level, n_selected)
    return np.where(cls.T >= 0, 1, -1).astype(np.int8)


def write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


def write_agreement_heatmap(
    path: Path,
    matrix: np.ndarray,
    token_ids: np.ndarray,
    layers: list[int],
    title: str,
) -> None:
    """Save the (token, layer) agreement matrix. Rows of the image are layers."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 3.5))
    image = ax.imshow(matrix.T, vmin=0.0, vmax=1.0, aspect='auto', interpolation='nearest', cmap='viridis')
    ax.set_xlabel('Token')
    ax.set_ylabel('Layer')
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels(layers)
    ax.invert_yaxis()
    if token_ids.size <= 32:
        ax.set_xticks(range(token_ids.size))
        ax.set_xticklabels([str(int(token)) for token in token_ids])
    else:
        ticks = np.linspace(0, token_ids.size - 1, num=9, dtype=int)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(int(token_ids[tick])) for tick in ticks])
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.02, pad=0.02, label='Agreement')
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def score_file(
    *,
    raw: np.ndarray,
    weights,
    images,
    processor,
    vit,
    device,
    positive_index: int,
    negative_index: int,
    strategies: list[str],
    sampled: list[tuple[int, int]],
    desc: str,
    layer_spec: str | None,
    max_tokens: int | None,
    seed: int,
) -> tuple[dict[str, float], dict[str, np.ndarray], dict]:
    hidden_cache: dict[int, torch.Tensor] = {}

    def cached_hidden_states(index: int) -> torch.Tensor:
        if index not in hidden_cache:
            record = images[index]
            image = record.get('img') or record.get('image')
            hidden_cache[index] = hidden_states_for_image(processor, vit, device, image)
        return hidden_cache[index]

    n_tokens, n_layers = raw.shape[1], raw.shape[2]
    layers = parse_layer_slice(layer_spec, n_layers)
    tokens = select_tokens(n_tokens, max_tokens, seed)
    token_index = torch.as_tensor(tokens, device=device)
    print(
        f'Scoring {len(tokens)}/{n_tokens} tokens at layers {layers[0]}:{layers[-1] + 1}',
        flush=True,
    )

    agreement_counts = {
        strategy: np.zeros((tokens.size, len(layers)), dtype=np.float64) for strategy in strategies
    }
    for base_idx, source_idx in tqdm(sampled, desc=desc):
        base_strengths = raw[base_idx]
        source_strengths = raw[source_idx]
        base_hidden_states = cached_hidden_states(base_idx)
        source_hidden_states = cached_hidden_states(source_idx)
        weight = None if weights is None or weights[base_idx].ndim != 3 else weights[base_idx]
        source_weight = None if weights is None or weights[source_idx].ndim != 3 else weights[source_idx]
        model_signs = model_interchange_signs(
            vit,
            base_hidden_states,
            source_hidden_states,
            positive_index,
            negative_index,
            token_index,
            layers,
        )

        for strategy in strategies:
            hypothesis_signs_for_pair = hypothesis_signs(
                base_strengths, source_strengths, strategy, weight, tokens, layers, source_weight,
            )
            agreement_counts[strategy] += hypothesis_signs_for_pair == model_signs

    n = len(sampled)
    matrices = {strategy: agreement_counts[strategy] / n for strategy in strategies}
    scores = {strategy: float(matrix.mean()) for strategy, matrix in matrices.items()}
    selection = {
        'layers': layers,
        'token_ids': tokens,
        'n_layers_available': n_layers,
        'n_tokens': int(tokens.size),
        'n_tokens_available': n_tokens,
    }
    return scores, matrices, selection


def sample_pairs(n_records: int, num_pairs: int, seed: int) -> list[tuple[int, int]]:
    pool = list(combinations(range(n_records), 2))
    if num_pairs > len(pool):
        raise SystemExit(f'--num-pairs {num_pairs} is larger than the {len(pool)} available image pairs')
    return random.Random(seed).sample(pool, num_pairs)


def run_stem(args, stem: str, device_map: str, models: dict) -> None:
    config_path = ROOT / 'table1' / 'vit' / args.dataset / f'{stem}.json'
    if not config_path.is_file():
        raise SystemExit(f'Missing Table 1 config: {config_path}')
    config = read_json(config_path)
    extract_config = load_config(ROOT / 'config' / 'vit' / args.dataset / f'{stem}.yaml')
    pretrained = extract_config['model']['pretrained']
    if pretrained not in models:
        print(f'Loading {pretrained} on {device_map}')
        models[pretrained] = load_vit(pretrained, device_map)
    processor, vit, device = models[pretrained]

    # id2label keys are strings, so label2id values are often "16" rather than 16.
    # PyTorch rejects a string index with "invalid data type 'str'".
    positive_index = int(vit.config.label2id[config['positive_class']])
    negative_index = int(vit.config.label2id[config['negative_class']])
    data_dir = args.data_dir / 'vit' / args.dataset
    images = load_vision_image_dataset(config)

    for model_config in config['models']:
        model_name = model_config['name']
        for dataset_name, file_name in zip(config['datasets'], model_config['files']):
            path = data_dir / file_name
            if not path.is_file():
                raise SystemExit(f'Missing strengths: {path}')
            raw, answers, _answer_texts, _ground_truth, _ground_truth_texts, weights = load_input(path, config)
            attention_available = weights is not None and weights.ndim == 4
            strategies = strategies_for(args.strategy, attention_available, path.name)
            sampled = sample_pairs(len(answers), args.num_pairs, args.seed)
            label = f'{args.dataset}/{stem}'
            if len(strategies) == 1:
                label = f'{label}/{strategies[0]}'
            scores, matrices, selection = score_file(
                raw=raw,
                weights=weights,
                images=images,
                processor=processor,
                vit=vit,
                device=device,
                positive_index=positive_index,
                negative_index=negative_index,
                strategies=strategies,
                sampled=sampled,
                desc=label,
                layer_spec=args.layers,
                max_tokens=args.max_tokens,
                seed=args.seed,
            )
            for strategy, agreement in scores.items():
                matrix = matrices[strategy]
                result = {
                    'dataset': args.dataset,
                    'pair': stem,
                    'strategy': strategy,
                    'model': model_name,
                    'table_dataset': dataset_name['name'] if isinstance(dataset_name, dict) else dataset_name,
                    'file': file_name,
                    'num_pairs': len(sampled),
                    'seed': args.seed,
                    'layers': selection['layers'],
                    'n_tokens': selection['n_tokens'],
                    'n_tokens_available': selection['n_tokens_available'],
                    'agreement': agreement,
                    'agreement_by_cell': matrix.tolist(),
                }
                suffix = ''
                if selection['layers'] != list(range(selection['n_layers_available'])):
                    suffix += f".layers{selection['layers'][0]}-{selection['layers'][-1]}"
                if selection['n_tokens'] != selection['n_tokens_available']:
                    suffix += f".tokens{selection['n_tokens']}"
                out = args.output_dir / args.dataset / stem / f'{strategy}{suffix}.json'
                heatmap = out.with_suffix('.png')
                write_result(out, result)
                write_agreement_heatmap(
                    heatmap,
                    matrix,
                    selection['token_ids'],
                    selection['layers'],
                    title=f'{args.dataset} / {stem} / {strategy}',
                )
                print(
                    f'{args.dataset} / {stem} / {strategy}: {agreement:.4f} -> '
                    f'{out.relative_to(ROOT)} , {heatmap.relative_to(ROOT)}'
                )


def main() -> None:
    args = parse_args()
    weighted = args.weighted or any(
        name in ('cls_attention', 'full_attention') for name in (args.strategy or [])
    )
    stems = selected_stems(args.dataset, args.pair, weighted)
    device_map = resolve_device(args.device)
    models: dict = {}
    for stem in stems:
        run_stem(args, stem, device_map, models)


if __name__ == '__main__':
    main()
