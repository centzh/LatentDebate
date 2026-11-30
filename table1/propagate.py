"""Token-layer strength propagation used by Table 1 predictions and plots."""
from __future__ import annotations

import numpy as np


def _attention_scale(attention_weights, token: int, layer: int):
    """Per-token factor. Vector weights are (N, tokens, layers). Full matrices are (N, layers, query, key)."""
    if attention_weights is None or token == 0:
        return 1.0
    if attention_weights.ndim == 4:
        return attention_weights[:, layer, 0, token]
    return attention_weights[:, token, layer]


def _self_scale(attention_weights, token: int, layer: int):
    """Factor on a token's own strength. Full matrices use that token's diagonal."""
    if attention_weights is not None and attention_weights.ndim == 4:
        return attention_weights[:, layer, token, token]
    return _attention_scale(attention_weights, token, layer)


def aggregate(final, layer: int, query: int, attention_weights):
    """Pool the previous layer. A full matrix is a weighted mean of that query's row."""
    prev = final[:, :, layer - 1]
    if attention_weights is not None and attention_weights.ndim == 4:
        row = attention_weights[:, layer - 1, query, :]
        row_sum = np.maximum(row.sum(axis=1), 1e-12)
        return np.sum(prev * row, axis=1) / row_sum
    if query == 0:
        return prev.sum(axis=1)
    return prev.sum(axis=1)


def propagate(initial, quadratic=False, cls_patch_only=False, cls_only=False, weighted=False, attention_weights=None, cls_attention=False, full_attention=False):
    """Original topology or within-layer quadratic topology, probability semantics."""
    num_records, tokens, layers = initial.shape
    final = np.zeros_like(initial)

    for layer in range(0, layers):
        for token in range(tokens - 1, -1, -1):
            energy = np.zeros(num_records, dtype=np.float64)

            if cls_attention:
                if token == 0 and layer > 0:
                    energy += aggregate(final, layer, 0, attention_weights)
                    influence = 1 - np.tanh(np.abs(energy))
                    scale = _self_scale(attention_weights, token, layer)
                    final[:, token, layer] = (
                        np.tanh(energy) + influence * initial[:, token, layer]
                    )
                else:
                    final[:, token, layer] = initial[:, token, layer]

            elif full_attention:
                if layer > 0:
                    energy += aggregate(final, layer, token, attention_weights)
                    influence = 1 - np.tanh(np.abs(energy))
                    scale = _self_scale(attention_weights, token, layer)
                    final[:, token, layer] = (
                        np.tanh(energy) + influence * initial[:, token, layer] * scale
                    )
                else:
                    final[:, token, layer] = initial[:, token, layer]

            elif cls_only:
                if token == 0 and layer:
                    energy += final[:, token, layer - 1]
                influence = 1 - np.tanh(np.abs(energy))
                scale = _attention_scale(attention_weights, token, layer)
                final[:, token, layer] = (
                    np.tanh(energy) + influence * initial[:, token, layer] * scale
                )

            elif weighted:
                near_zero = np.abs(initial[:, token, layer]) < 0.01
                energy += final[:, :, layer].sum(axis=1)
                influence = 1 - np.tanh(np.abs(energy))
                scale = _attention_scale(attention_weights, token, layer)
                propagated = np.tanh(energy) + influence * initial[:, token, layer] * scale
                final[:, token, layer] = np.where(
                    near_zero,
                    initial[:, token, layer],
                    propagated,
                )

            else:
                if quadratic:
                    # Aggregate from all preceding tokens on the same layer.
                    energy += final[:, token + 1:, layer].sum(axis=1)

                elif cls_patch_only:
                    if token == 0:
                        energy += final[:, token + 1:, layer].sum(axis=1)

                elif token + 1 < tokens:
                    # Linear topology: previous token on the same layer.
                    energy += final[:, token + 1, layer]

                # Last-position tokens also receive the last-position node from the layer below.
                if token == 0 and layer:
                    energy += final[:, token, layer - 1]

                influence = 1 - np.tanh(np.abs(energy))
                scale = _attention_scale(attention_weights, token, layer)
                final[:, token, layer] = np.tanh(energy) + influence * initial[:, token, layer] * scale

    return final
