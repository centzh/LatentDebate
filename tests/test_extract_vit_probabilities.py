"""Lightweight checks for extract_vit_probabilities. No checkpoint or dataset download."""

from types import SimpleNamespace

import torch
from datasets import ClassLabel, Dataset
from torch import nn

from extract_vit_probabilities import get_weights, select_dataset


class _Attention(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)


class _Block(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.layernorm_before = nn.LayerNorm(hidden_size)
        self.attention = _Attention(hidden_size)


class _StubViT(nn.Module):
    """Just enough of a ViT for get_weights: layernorm, q_proj, k_proj."""

    def __init__(self, n_layers: int, hidden_size: int, num_heads: int):
        super().__init__()
        self.vit = nn.Module()
        self.vit.layers = nn.ModuleList([_Block(hidden_size) for _ in range(n_layers)])
        self.config = SimpleNamespace(
            num_attention_heads=num_heads,
            hidden_size=hidden_size,
        )


def _is_constant(matrix: torch.Tensor) -> bool:
    fill = matrix.reshape(-1)[0].item()
    return torch.allclose(matrix, matrix.new_full(matrix.shape, fill))


def test_identical_tokens_have_a_constant_logit_matrix():
    model = _StubViT(n_layers=2, hidden_size=8, num_heads=2)
    hidden_states = (torch.zeros(4, 8), torch.zeros(4, 8))

    weights = get_weights(model, torch.zeros(4), hidden_states)

    assert weights.shape == (2, 4, 4)
    assert torch.isfinite(weights).all()
    assert _is_constant(weights[0])
    assert _is_constant(weights[1])


def test_each_layer_reads_its_own_hidden_state():
    torch.manual_seed(0)
    model = _StubViT(n_layers=2, hidden_size=8, num_heads=2)
    hidden_states = (torch.randn(5, 8), torch.zeros(5, 8))

    weights = get_weights(model, torch.zeros(5), hidden_states)

    assert weights.shape == (2, 5, 5)
    assert torch.isfinite(weights).all()
    assert not _is_constant(weights[0])
    assert _is_constant(weights[1])
    assert (weights < 0).any()


def test_select_dataset_keeps_named_classes():
    dataset = Dataset.from_dict({"label": [0, 1, 0, 2], "image": list("abcd")})
    dataset = dataset.cast_column("label", ClassLabel(names=["cat", "dog", "bird"]))

    chosen = select_dataset(dataset, ["cat", "dog"])

    assert chosen["label"] == [0, 1, 0]
    assert chosen["image"] == ["a", "b", "c"]
