"""Token-layer strength propagation used by Table 1 predictions and plots."""
import numpy as np

_ATTENTION_TEMPERATURE = 0.5


def _attention_scores(logits: np.ndarray) -> np.ndarray:
    """Sigmoid of logits centered on each record and layer. Shape is unchanged."""
    centered = logits - logits.mean(axis=(1, 2), keepdims=True)
    scaled = np.clip(centered / _ATTENTION_TEMPERATURE, -60, 60)
    return 1.0 / (1.0 + np.exp(-scaled))


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    denom = weights.sum(axis=1)
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    return (values * weights).sum(axis=1) / denom

def propagate(
    initial,
    cls_only=False,
    cls_patch_only=False,
    linear=False,
    quadratic=False,
    cls_attention=False,
    full_attention=False,
    attention_weights=None,
    use_attention_weights=False,
):
    """Original topology or within-layer quadratic topology, probability semantics."""
    num_records, num_tokens, num_layers = initial.shape
    final = np.zeros_like(initial)

    # Attention weights are (num_records, num_layers, num_tokens, num_tokens), but 
    # initial strengths are (num_records, num_tokens, num_layers) so need to reshape
    if attention_weights is not None:
        if attention_weights.ndim != 4:
            raise ValueError(
                'attention_weights must be (records, layers, tokens, tokens), '
                f'got {attention_weights.shape}'
            )
        # (records, layers, query, key) -> (records, query, key, layers)
        attention_weights = np.transpose(attention_weights, (0, 2, 3, 1))
        attention_weights = _attention_scores(attention_weights)

    # if use_attention_weights:
    #     if attention_weights is None:
    #         raise ValueError('use_attention_weights requires attention_weights')
    #     # CLS query row, aligned with (records, tokens, layers).
    #     initial = initial * attention_weights[:, 0, :, :]

    for layer in range(num_layers):
        for token in range(num_tokens-1, -1, -1):
            
            # Initialise energy for the current token and layer (i.e. argument)
            energy = np.zeros(num_records)
            if cls_only:
                # Only modify the strength of the CLS token, using the strength of the CLS token below it
                if token == 0 and layer > 0:
                    energy += final[:, token, layer - 1]

            # Same layer architectures
            elif cls_patch_only:
                # CLS reads the other tokens on this layer, and the CLS token from the layer below.
                if token == 0:
                    if layer > 0:
                        energy += final[:, token, layer - 1]
                    energy += final[:, 1:, layer].sum(axis=1)

            elif linear:
                # If not the last token, add the strength of the token immediately to the right of it
                if token + 1 < num_tokens:
                    energy += final[:, token + 1, layer]

                # If the token is the CLS token, add the strength of the token below it
                if token == 0 and layer > 0:
                    energy += final[:, token, layer - 1]

            elif quadratic:
                # Aggregate from all higher-index tokens on the same layer.
                energy += final[:, token + 1:, layer].sum(axis=1)

                # CLS also reads the CLS token from the layer below.
                if token == 0 and layer > 0:
                    energy += final[:, token, layer - 1]

            # Cross-layer architectures
            elif cls_attention:
                if token == 0 and layer > 0:
                    prev = final[:, :, layer - 1]
                    if attention_weights is None:
                        energy += prev.mean(axis=1)
                    else:
                        energy += _weighted_mean(prev, attention_weights[:, 0, :, layer])

            elif full_attention:
                if attention_weights is None:
                    raise ValueError('full_attention requires attention_weights')
                if layer > 0:
                    energy += _weighted_mean(
                        final[:, :, layer - 1],
                        attention_weights[:, token, :, layer],
                    )

            else:
                raise ValueError(f"Invalid architecture")

            # Consider the aggregated strength of its neighbours 
            agg_strength = np.tanh(energy)
            agg_strength_abs = np.tanh(np.abs(energy))

            # Final strength is a linear combination of the aggregated strength and the initial strength
            final[:, token, layer] = agg_strength + (1 - agg_strength_abs)*initial[:, token, layer]

    return final

def propagate_at_location(strengths, t, l, linear=False, quadratic=False, cls_attention=False, full_attention=False, attention_weights=None, use_attention_weights=False):

    num_tokens, num_layers = strengths.shape
    final = strengths.copy()
    if linear:
        # Resolve the layer that the target token is on first
        for i in range(t-1, -1, -1):
            energy = 0 
            try:
                energy += final[i+1, l]
            except:
                from IPython import embed; embed()
            
        if l < num_layers - 1:
            for layer in range(l + 1, num_layers):
                for token in range(num_tokens - 1, -1, -1):
                    energy = 0
                    if token + 1 < num_tokens:
                        energy += final[token + 1, layer]
                    if token == 0 and layer > 0:
                        energy += final[token, layer - 1]

                    agg_strength = np.tanh(energy)
                    agg_strength_abs = np.tanh(np.abs(energy))
                    try:
                        final[t, l] = agg_strength + (1 - agg_strength_abs)*strengths[t, l]
                    except:
                        print(f"Error at location {t}, {l}")
                        from IPython import embed; embed()

    return final
            
        
