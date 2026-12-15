# Extract features

`extract_features.py` turns each CIFAR-10-C JSONL into per-image propagation features. Run it from `table1/`.

```bash
../.venv/bin/python extract_features.py \
  --config-dir vit/cifar10_c \
  --data-dir ../data/vit/cifar10_c \
  --chunk-size 64 \
  --output-dir results/features
```

Configs are the JSON files in `table1/vit/cifar10_c/`. Each names a class pair and a JSONL under `--data-dir`. `--config-file` can be repeated instead of `--config-dir`. `--lump` pools every image in a pair into one row and writes `lumped_features.csv`. The default writes one row per image and strategy.

## What a row is

One image and one propagation strategy. Strategies are `cls_only`, `cls_patch_only`, `linear`, `debate_weighted`, `quadratic`, `cls_attention`, and `full_attention`. `debate_weighted` is the same propagation call as `linear`. `full_attention` is included only when the JSONL has attention weights. The graph for each strategy is the one in `propagate.py`. Token 0 is the CLS token. Within a layer, energy flows from higher token indices toward lower ones.

The 12 ViT layers are split into three equal regions: 0–3, 4–7, and 8–11. Each row has 18 numeric columns:

| Columns | Meaning |
|---|---|
| `AvgInit_0..2`, `VarInit_0..2` | Mean and population variance of the input strengths in that region |
| `AvgFin_0..2`, `VarFin_0..2` | Same statistics on that strategy's propagated matrix |
| `NumAttkInit_0..2` | Attack edges, using the sign of the input matrix |
| `NumAttkFin_0..2` | Attack edges, using the sign of the propagated matrix |

An edge is an attack when its endpoints have different signs. Exact zeros are their own sign. The edge is counted in the region of its receiving layer, so each triplet sums to the full graph. Attention weights change propagated values, and therefore `NumAttkFin`. They do not change which pairs are edges.

`index` is a global id, 0 through 2499 for the five CIFAR-10-C pairs in filename order, 500 images each. It restarts inside each chunk of `--chunk-size` only in the sense that the same image ids are written once per strategy before the next chunk.

## Output

`results/features/per_example_features.csv` when more than one JSONL is scored. A single config writes `{jsonl_stem}_features.csv` instead.
