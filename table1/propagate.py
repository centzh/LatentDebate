"""Token-layer strength propagation used by Table 1 predictions and plots."""
import numpy as np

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

    if use_attention_weights and cls_attention:
        if attention_weights is None:
            raise ValueError('use_attention_weights requires attention_weights')
        # CLS query row, aligned with (records, tokens, layers).
        initial = initial * attention_weights[:, 0, :, :]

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
                # Aggregate from all preceding tokens on the same layer.
                energy += final[:, token + 1:, layer].sum(axis=1)

            # Cross-layer architectures
            elif cls_attention:
                if token == 0 and layer > 0:
                    energy += final[:, :, layer - 1].sum(axis=1)
    
            elif full_attention:
                if attention_weights is None:
                    raise ValueError('full_attention requires attention_weights')
                if layer > 0:
                    weights = attention_weights[:, token, :, layer]
                    denom = weights.sum(axis=1)
                    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
                    energy += (final[:, :, layer - 1] * weights).sum(axis=1) / denom

            else:
                raise ValueError(f"Invalid architecture")

            # Consider the aggregated strength of its neighbours 
            agg_strength = np.tanh(energy)
            agg_strength_abs = np.tanh(np.abs(energy))

            # Final strength is a linear combination of the aggregated strength and the initial strength
            final[:, token, layer] = agg_strength + (1 - agg_strength_abs)*initial[:, token, layer]

    return final