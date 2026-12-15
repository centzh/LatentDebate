"""Extract AvgInit, VarInit, AvgFin, VarFin, NumAttkInit, and NumAttkFin per strategy.

The 12 ViT layers are split into three equal regions, layers 0–3, 4–7, and
8–11. Each example and strategy gets 18 columns: AvgInit, VarInit, AvgFin, and
VarFin on each region, then NumAttkInit on each region, then NumAttkFin.
Means and variances use the tokens and layers inside that region. An attack
edge is counted in the region of its receiving layer, so each triplet sums to
the full graph.

Both counts use the graph that ``propagate`` uses for that strategy. An edge
is an attack when the two endpoints have different polarity (``sign`` differs,
so exact zeros are their own polarity). NumAttkInit takes that sign from the
input matrix. NumAttkFin takes it from the propagated matrix.

Graphs follow ``propagate`` (token 0 is CLS; within a layer, energy flows from
higher token indices toward lower ones):

- cls_only: CLS tokens across layers, with an edge between consecutive layers.
- cls_patch_only: each patch on a layer connects to that layer's CLS, and
  consecutive CLS tokens connect across layers.
- linear / debate_weighted: each token connects to the next-higher token on
  the same layer, and consecutive CLS tokens connect across layers.
  ``debate_weighted`` is the same propagation call as ``linear``.
- quadratic: every pair of tokens on the same layer is connected.
- cls_attention: every token on layer L-1 connects to the CLS token on layer L.
- full_attention: every token on layer L-1 connects to every token on layer L.
  Requires attention weights. Attention changes the propagated values, and
  therefore which edges are attacks. It does not change which pairs are edges.

Pass ``--lump`` to pool every example into one mean, one variance, and one
attack-edge total per strategy. With ``--config-dir``, each class pair is
pooled on its own and an ``all`` row pools every pair together.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from propagate import propagate

HERE = Path(__file__).resolve().parent

STRATEGIES = (
    'cls_only',
    'cls_patch_only',
    'linear',
    'debate_weighted',
    'quadratic',
    'cls_attention',
    'full_attention',
)

N_LAYER_REGIONS = 3
FEATURE_NAMES = (
    *(
        name
        for index in range(N_LAYER_REGIONS)
        for name in (
            f'AvgInit_{index}',
            f'VarInit_{index}',
            f'AvgFin_{index}',
            f'VarFin_{index}',
        )
    ),
    *(f'NumAttkInit_{index}' for index in range(N_LAYER_REGIONS)),
    *(f'NumAttkFin_{index}' for index in range(N_LAYER_REGIONS)),
)


def layer_regions(num_layers: int) -> list[tuple[int, int]]:
    """Split layers into ``N_LAYER_REGIONS`` equal contiguous bands."""
    if num_layers % N_LAYER_REGIONS != 0:
        raise ValueError(
            f'{num_layers} layers cannot be split into {N_LAYER_REGIONS} equal regions'
        )
    size = num_layers // N_LAYER_REGIONS
    return [(index * size, (index + 1) * size) for index in range(N_LAYER_REGIONS)]


def mean_and_variance(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-record mean and population variance over tokens and layers."""
    flat = np.asarray(matrix, dtype=np.float64).reshape(matrix.shape[0], -1)
    return flat.mean(axis=1), flat.var(axis=1)


def _polarity(values: np.ndarray) -> np.ndarray:
    return np.sign(values)


def num_attack_edges(
    strengths: np.ndarray,
    strategy: str,
    *,
    layer_start: int = 0,
    layer_end: int | None = None,
) -> np.ndarray:
    """Count attack edges whose receiving layer is in ``[layer_start, layer_end)``.

    Polarity is the sign of ``strengths``. Pass the input matrix for NumAttkInit
    and the propagated matrix for NumAttkFin.
    """
    if strategy == 'debate_weighted':
        strategy = 'linear'
    if strengths.ndim != 3:
        raise ValueError(
            f'strengths must be (records, tokens, layers), got {strengths.shape}'
        )

    signs = _polarity(strengths)
    num_records, num_tokens, num_layers = signs.shape
    if layer_end is None:
        layer_end = num_layers
    if not 0 <= layer_start <= layer_end <= num_layers:
        raise ValueError(f'bad layer span [{layer_start}, {layer_end}) for {num_layers} layers')
    count = np.zeros(num_records, dtype=np.int64)
    start, end = layer_start, layer_end
    if start == end:
        return count

    def _vertical(cls: np.ndarray) -> np.ndarray:
        """CLS edges that arrive on a layer inside this region."""
        first = max(start, 1)
        if first >= end:
            return np.zeros(num_records, dtype=np.int64)
        return (cls[:, first:end] != cls[:, first - 1:end - 1]).sum(axis=1)

    if strategy == 'cls_only':
        count += _vertical(signs[:, 0, :])

    elif strategy == 'cls_patch_only':
        cls = signs[:, 0, start:end]
        if num_tokens > 1:
            count += (signs[:, 1:, start:end] != cls[:, None, :]).sum(axis=(1, 2))
        count += _vertical(signs[:, 0, :])

    elif strategy == 'linear':
        region = signs[:, :, start:end]
        if num_tokens > 1:
            count += (region[:, :-1, :] != region[:, 1:, :]).sum(axis=(1, 2))
        count += _vertical(signs[:, 0, :])

    elif strategy == 'quadratic':
        region = signs[:, :, start:end]
        for token in range(num_tokens - 1):
            dst = region[:, token, :]
            src = region[:, token + 1 :, :]
            count += (src != dst[:, None, :]).sum(axis=(1, 2))

    elif strategy == 'cls_attention':
        first = max(start, 1)
        if first < end:
            cls_next = signs[:, 0, first:end]
            prev = signs[:, :, first - 1:end - 1]
            count += (prev != cls_next[:, None, :]).sum(axis=(1, 2))

    elif strategy == 'full_attention':
        first = max(start, 1)
        for layer in range(first, end):
            prev = signs[:, :, layer - 1]
            curr = signs[:, :, layer]
            count += (prev[:, :, None] != curr[:, None, :]).sum(axis=(1, 2))

    else:
        raise ValueError(f'Unknown strategy: {strategy}')

    return count


def propagate_strategies(
    initial: np.ndarray,
    attention_weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run every strategy from ``run_table1.predict_all``.

    ``full_attention`` is included only when ``attention_weights`` has shape
    ``(records, layers, tokens, tokens)``.
    """
    weight_kwargs = {}
    include_full_attention = (
        attention_weights is not None and attention_weights.ndim == 4
    )
    if include_full_attention:
        weight_kwargs = {
            'attention_weights': attention_weights,
            'use_attention_weights': True,
        }

    linear = propagate(initial, linear=True, **weight_kwargs)
    propagated = {
        'cls_only': propagate(initial, cls_only=True, **weight_kwargs),
        'cls_patch_only': propagate(initial, cls_patch_only=True, **weight_kwargs),
        'linear': linear,
        'debate_weighted': linear,
        'quadratic': propagate(initial, quadratic=True, **weight_kwargs),
        'cls_attention': propagate(
            initial,
            cls_attention=True,
            full_attention=False,
            **weight_kwargs,
        ),
    }
    if include_full_attention:
        propagated['full_attention'] = propagate(
            initial,
            full_attention=True,
            **weight_kwargs,
        )
    return propagated


def _region_values(regional: list[tuple], index: int) -> list[float | int]:
    """Four continuous stats per region, then NumAttkInit, then NumAttkFin."""
    continuous = []
    attacks_init = []
    attacks_fin = []
    for avg_init, var_init, avg_fin, var_fin, attack_init, attack_fin in regional:
        continuous.extend((
            float(avg_init[index]),
            float(var_init[index]),
            float(avg_fin[index]),
            float(var_fin[index]),
        ))
        attacks_init.append(int(attack_init[index]))
        attacks_fin.append(int(attack_fin[index]))
    return continuous + attacks_init + attacks_fin


def extract_features(
    initial: np.ndarray,
    attention_weights: np.ndarray | None = None,
    propagated: dict[str, np.ndarray] | None = None,
    *,
    pair: str | None = None,
    index_offset: int = 0,
) -> list[dict]:
    """One row per sample and strategy, with 18 region features."""
    initial = np.asarray(initial, dtype=np.float64)
    if propagated is None:
        propagated = propagate_strategies(initial, attention_weights)

    regions = layer_regions(initial.shape[2])
    rows = []
    for strategy in STRATEGIES:
        if strategy not in propagated:
            continue
        final = propagated[strategy]
        regional = []
        for start, end in regions:
            avg_init, var_init = mean_and_variance(initial[:, :, start:end])
            avg_fin, var_fin = mean_and_variance(final[:, :, start:end])
            attacks_init = num_attack_edges(
                initial,
                strategy,
                layer_start=start,
                layer_end=end,
            )
            attacks_fin = num_attack_edges(
                final,
                strategy,
                layer_start=start,
                layer_end=end,
            )
            regional.append((avg_init, var_init, avg_fin, var_fin, attacks_init, attacks_fin))
        for index in range(initial.shape[0]):
            row = {
                'index': index + index_offset,
                'strategy': strategy,
            }
            for name, values in zip(FEATURE_NAMES, _region_values(regional, index), strict=True):
                row[name] = values
            if pair is not None:
                row = {'pair': pair, **row}
            rows.append(row)
    return rows


class _Moments:
    """Running sum and sum of squares over every scalar entry."""

    def __init__(self):
        self.n = 0
        self.sum = 0.0
        self.sumsq = 0.0

    def add(self, matrix: np.ndarray) -> None:
        values = np.asarray(matrix, dtype=np.float64).ravel()
        self.n += int(values.size)
        self.sum += float(values.sum())
        self.sumsq += float(np.dot(values, values))

    def merge(self, other: '_Moments') -> None:
        self.n += other.n
        self.sum += other.sum
        self.sumsq += other.sumsq

    def mean(self) -> float:
        return self.sum / self.n

    def variance(self) -> float:
        mean = self.mean()
        return self.sumsq / self.n - mean * mean


class FeaturePool:
    """Features with every example's entries treated as one matrix, per layer region."""

    def __init__(self):
        self.regions: list[tuple[int, int]] | None = None
        self.initial: list[_Moments] = []
        self.final: dict[str, list[_Moments]] = {}
        self.attacks_init: dict[str, list[int]] = {}
        self.attacks_fin: dict[str, list[int]] = {}
        self.n_examples = 0
        self.seen: set[str] = set()

    def _ensure(self, num_layers: int) -> None:
        regions = layer_regions(num_layers)
        if self.regions is None:
            self.regions = regions
            self.initial = [_Moments() for _ in regions]
            self.final = {name: [_Moments() for _ in regions] for name in STRATEGIES}
            self.attacks_init = {name: [0 for _ in regions] for name in STRATEGIES}
            self.attacks_fin = {name: [0 for _ in regions] for name in STRATEGIES}
        elif self.regions != regions:
            raise ValueError(f'region mismatch: {self.regions} vs {regions}')

    def add_batch(self, initial: np.ndarray, attention_weights: np.ndarray | None) -> None:
        self._ensure(initial.shape[2])
        propagated = propagate_strategies(initial, attention_weights)
        self.n_examples += int(initial.shape[0])
        for region_index, (start, end) in enumerate(self.regions or []):
            self.initial[region_index].add(initial[:, :, start:end])
        for strategy, final in propagated.items():
            self.seen.add(strategy)
            for region_index, (start, end) in enumerate(self.regions or []):
                self.final[strategy][region_index].add(final[:, :, start:end])
                self.attacks_init[strategy][region_index] += int(num_attack_edges(
                    initial,
                    strategy,
                    layer_start=start,
                    layer_end=end,
                ).sum())
                self.attacks_fin[strategy][region_index] += int(num_attack_edges(
                    final,
                    strategy,
                    layer_start=start,
                    layer_end=end,
                ).sum())

    def merge(self, other: 'FeaturePool') -> None:
        if other.regions is None:
            return
        self._ensure(other.regions[-1][1])
        self.n_examples += other.n_examples
        self.seen |= other.seen
        for region_index, moments in enumerate(other.initial):
            self.initial[region_index].merge(moments)
        for strategy in other.seen:
            for region_index, moments in enumerate(other.final[strategy]):
                self.final[strategy][region_index].merge(moments)
                self.attacks_init[strategy][region_index] += other.attacks_init[strategy][region_index]
                self.attacks_fin[strategy][region_index] += other.attacks_fin[strategy][region_index]

    def rows(self, pair: str) -> list[dict]:
        rows = []
        for strategy in STRATEGIES:
            if strategy not in self.seen:
                continue
            regional = []
            for region_index, moments in enumerate(self.final[strategy]):
                regional.append((
                    np.array([self.initial[region_index].mean()]),
                    np.array([self.initial[region_index].variance()]),
                    np.array([moments.mean()]),
                    np.array([moments.variance()]),
                    np.array([self.attacks_init[strategy][region_index]]),
                    np.array([self.attacks_fin[strategy][region_index]]),
                ))
            row = {
                'pair': pair,
                'strategy': strategy,
                'n_examples': self.n_examples,
            }
            for name, value in zip(FEATURE_NAMES, _region_values(regional, 0), strict=True):
                row[name] = value
            rows.append(row)
        return rows


def _record_arrays(record: dict, path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    query = record['result']['query']
    selected = np.asarray(query['query_probs'], dtype=np.float64).T
    if 'weights' not in record:
        return selected, None
    weight = np.asarray(record['weights'], dtype=np.float64)
    num_tokens, num_layers = selected.shape
    if weight.ndim == 3 and weight.shape != (num_layers, num_tokens, num_tokens):
        raise ValueError(
            f'{path.name}: attention shape {weight.shape} != '
            f'{(num_layers, num_tokens, num_tokens)}'
        )
    return selected, weight


def iter_strength_chunks(path: Path, chunk_size: int):
    """Yield ``(strengths, attention_weights)`` batches from a JSONL file."""
    raw = []
    weights = []
    saw_weights = False
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            selected, weight = _record_arrays(json.loads(line), path)
            raw.append(selected)
            if weight is not None:
                saw_weights = True
                weights.append(weight)
            elif saw_weights:
                raise ValueError(f'{path.name}: some records are missing weights')
            if len(raw) == chunk_size:
                yield _stack_chunk(raw, weights)
                raw = []
                weights = []
    if raw:
        yield _stack_chunk(raw, weights)


def _stack_chunk(raw: list[np.ndarray], weights: list[np.ndarray]):
    initial = np.asarray(raw, dtype=np.float64)
    attention = np.asarray(weights, dtype=np.float64) if weights else None
    return initial, attention


def pool_strengths(path: Path, chunk_size: int) -> FeaturePool:
    pool = FeaturePool()
    seen = 0
    for initial, weights in iter_strength_chunks(path, chunk_size):
        pool.add_batch(initial, weights)
        seen += initial.shape[0]
        print(f'  {path.name}: {seen} examples', flush=True)
    return pool


def load_strengths(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load token-layer strengths, shaped (records, tokens, layers).

    JSONL stores ``query_probs`` as (layers, tokens). Attention weights, when
    present, stay (records, layers, tokens, tokens).
    """
    batches = list(iter_strength_chunks(path, chunk_size=10**9))
    if not batches:
        raise ValueError(f'{path.name}: no records')
    raw = [batch[0] for batch in batches]
    weights = [batch[1] for batch in batches if batch[1] is not None]
    initial = np.concatenate(raw, axis=0)
    attention = np.concatenate(weights, axis=0) if weights else None
    return initial, attention


def write_feature_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _print_summary(label: str, rows: list[dict]) -> None:
    print(f'{label}: {len({row["index"] for row in rows})} samples', flush=True)
    for strategy in STRATEGIES:
        subset = [row for row in rows if row['strategy'] == strategy]
        if not subset:
            continue
        means = {
            name: float(np.mean([row[name] for row in subset]))
            for name in FEATURE_NAMES
        }
        rendered = ', '.join(f'{name}={value:.4f}' for name, value in means.items())
        print(f'  {strategy}: {rendered}', flush=True)


def _config_paths(args) -> list[Path]:
    paths = [HERE / name for name in args.config_file]
    if args.config_dir is not None:
        directory = args.config_dir
        if not directory.is_absolute():
            directory = HERE / directory
        paths.extend(sorted(directory.glob('*.json')))
    if not paths:
        raise ValueError('Pass --config-file or --config-dir')
    return paths


def _inputs_for_config(config_path: Path, data_dir: Path):
    config = json.loads(config_path.read_text(encoding='utf-8'))
    pair = f"{config['positive_class']}_{config['negative_class']}"
    for model in config['models']:
        for dataset, file in zip(config['datasets'], model['files']):
            path = data_dir / file
            if not path.is_file():
                raise FileNotFoundError(f'Missing input: {path}')
            yield pair, model['name'], dataset['name'], path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config-file',
        action='append',
        default=[],
        help='Config JSON under table1/. Repeat to score several files.',
    )
    parser.add_argument(
        '--config-dir',
        type=Path,
        help='Score every config JSON in this directory (for example vit/cifar10_c)',
    )
    parser.add_argument(
        '--lump',
        action='store_true',
        help=(
            'Pool every example in a class pair into one mean, variance, and '
            'attack-edge total. Also write an all row across every pair.'
        ),
    )
    parser.add_argument(
        '--chunk-size',
        type=int,
        default=64,
        help='Examples per propagation batch',
    )
    parser.add_argument(
        '--data-dir',
        type=Path,
        default=HERE.parent / 'data',
        help='Directory that contains the JSONL files named in the config',
    )
    parser.add_argument('--output-dir', type=Path, default=HERE / 'results' / 'features')
    return parser.parse_args()


def _run_lumped(args, inputs) -> None:
    from IPython import embed; embed()
    combined = FeaturePool()
    rows = []
    for pair, model_name, dataset_name, path in inputs:
        print(f'{model_name} / {dataset_name} / {pair}', flush=True)
        pool = pool_strengths(path, args.chunk_size)
        rows.extend(pool.rows(pair))
        combined.merge(pool)
        _print_lumped(pair, pool.rows(pair))
    rows.extend(combined.rows('all'))
    _print_lumped('all', combined.rows('all'))
    out = args.output_dir / 'lumped_features.csv'
    write_feature_csv(out, rows)
    print(f'Wrote {out}', flush=True)


def _print_lumped(label: str, rows: list[dict]) -> None:
    if not rows:
        return
    print(f'{label}: {rows[0]["n_examples"]} examples lumped together', flush=True)
    for row in rows:
        rendered = ', '.join(f'{name}={row[name]:.4f}' for name in FEATURE_NAMES)
        print(f'  {row["strategy"]}: {rendered}', flush=True)


def main():
    args = parse_args()
    if args.chunk_size < 1:
        raise ValueError('--chunk-size must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = [
        item
        for config_path in _config_paths(args)
        for item in _inputs_for_config(config_path, args.data_dir)
    ]
    if args.lump:
        _run_lumped(args, inputs)
        return

    _run_per_example(args, inputs)


def _run_per_example(args, inputs) -> None:
    """Write one feature row per example and strategy."""
    out = args.output_dir / (
        'per_example_features.csv' if len(inputs) > 1 else f'{inputs[0][3].stem}_features.csv'
    )
    next_index = 0
    writer = None
    with out.open('w', encoding='utf-8', newline='') as handle:
        for pair, model_name, dataset_name, path in inputs:
            print(f'{model_name} / {dataset_name} / {pair}', flush=True)
            pair_start = next_index
            for initial, weights in iter_strength_chunks(path, args.chunk_size):
                rows = extract_features(
                    initial,
                    weights,
                    pair=pair,
                    index_offset=next_index,
                )
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                next_index += int(initial.shape[0])
                print(f'  {path.name}: {next_index - pair_start} examples', flush=True)
    print(f'Wrote {next_index} examples to {out}', flush=True)


if __name__ == '__main__':
    main()
