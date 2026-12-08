# Vision Table 1

Commands run from the repository root. Table 1 does not write plots.

`extract` writes the JSONL. `score` runs Table 1 from that JSONL. `run` does both: it extracts, then scores.

`--weighted` selects the attention-weighted config (`dumplings_gyoza_weighted`). Omit it for the plain config.

`score` and `run` refresh `vit_results/<dataset>/table1.csv` and `table1_average.csv`. Columns are `avg_unweighted`, `avg_weighted`, then each class pair with its unweighted column beside its weighted column. Each average is computed inside its own half. `table1.csv` is agreement with the ViT head. `table1_average.csv` is that number as a percent of Raw on the same column.

## One class pair

```bash
uv run vision.py extract food101 dumplings_gyoza
uv run vision.py score food101 dumplings_gyoza
uv run vision.py run food101 dumplings_gyoza          # extract, then score
```

Weighted extract:

```bash
uv run vision.py extract food101 dumplings_gyoza --weighted
uv run vision.py score food101 dumplings_gyoza --weighted
uv run vision.py run food101 dumplings_gyoza --weighted   # extract, then score
```

## Every class pair in a dataset

```bash
uv run vision.py extract food101
uv run vision.py score food101
uv run vision.py run food101          # extract, then score every pair
```

Weighted configs only:

```bash
uv run vision.py extract food101 --weighted
uv run vision.py score food101 --weighted
uv run vision.py run food101 --weighted   # extract, then score every weighted pair
```

`cifar10` works the same way as `food101`.

## Plots

`plot` writes every image where the ViT head and the ground truth are the two classes of the pair and they disagree. A head answer outside the pair, such as clam chowder on a dumplings/gyoza run, is left out. It does not write agreement or disagreement figures. Linear, Quadratic, and Full Attention are drawn on one figure. An unweighted figure has raw input and the propagated output. A weighted figure adds the input after the CLS attention-row scaling. Full Attention is included only for a weighted run.

```bash
uv run vision.py plot food101 caesar_salad_caprese_salad
uv run vision.py plot food101 caesar_salad_caprese_salad --weighted
uv run vision.py plot food101
uv run vision.py plot food101 --weighted
```

`--compare` draws raw, the unweighted output, and the weighted output on one figure. It needs both JSONL files.

```bash
uv run vision.py plot food101 caesar_salad_caprese_salad --compare
uv run vision.py plot food101 --compare
```

Compared figures go in `vit_results/<dataset>/<pair>_compared/`.

## Causal abstraction

`causal_abstraction.py` samples image pairs from an existing JSONL and reports how often a propagation strategy agrees with the ViT after a token interchange. `--strategy` is one of `linear`, `quadratic`, `cls_only`, `cls_patch_only`, `cls_attention`, `full_attention`. Omit it to run every strategy. `cls_attention` and `full_attention` read the `*_weighted` JSONL files, because those hold the attention weights.

One strategy, one class pair:

```bash
uv run causal_abstraction.py food101 cheesecake_chocolate_cake --strategy linear
```

Every strategy, one class pair:

```bash
uv run causal_abstraction.py food101 cheesecake_chocolate_cake
```

One strategy, every class pair:

```bash
uv run causal_abstraction.py food101 --strategy linear
uv run causal_abstraction.py food101 --strategy cls_attention
uv run causal_abstraction.py food101 --strategy full_attention
```

`cls_attention` and `full_attention` use `data/vit/food101/*_weighted.jsonl`.

Every strategy, every class pair:

```bash
uv run causal_abstraction.py food101
```

`--weighted` selects the `*_weighted` configs, same as `vision.py`. Each result is written to `causal_results/<dataset>/<pair>/<strategy>.json`. The default sample is 50 image pairs with seed 42.

Intervening at an early layer reruns every later ViT block, so that is where the time goes. `--layers 8:12` scores only those layers. `--max-tokens 32` keeps the CLS token and 31 other patches. Either flag averages agreement over that subset, and the JSON filename records the subset.

## Files

| Step | Path |
|------|------|
| Extract config | `config/vit/<dataset>/<pair>.yaml` |
| JSONL | `data/vit/<dataset>/<pair>.jsonl` |
| Table 1 config | `table1/vit/<dataset>/<pair>.json` |
| One pair | `vit_results/<dataset>/<pair>/` |
| Both halves | `vit_results/<dataset>/table1.csv`, `table1_average.csv` |
| Causal abstraction | `causal_results/<dataset>/<pair>/<strategy>.json` |
