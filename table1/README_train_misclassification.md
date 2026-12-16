# Train misclassification detectors

`train_misclassification.py` fits one XGBoost classifier per propagation strategy. The target is whether the ViT misclassifies that glass-blur image. Run it from `table1/`, after `extract_features.py`.

```bash
DYLD_LIBRARY_PATH="../.venv/lib/python3.13/site-packages/sklearn/.dylibs" \
  ../.venv/bin/python train_misclassification.py
```

`DYLD_LIBRARY_PATH` points XGBoost at the OpenMP library bundled with scikit-learn. The script re-executes itself with that path if the import fails. Inputs are fixed: `vit/cifar10_c/*.json`, `results/features/per_example_features.csv`.

## Label

A positive example is a glass-blur mistake from `cifar10c_misclassification.py`: the 10-class argmax of `nateraw/vit-base-patch16-224-cifar10` differs from the CIFAR-10-C class. Image order matches the JSONL rows, and the rates match `vit_results/cifar10_c/misclassification_by_corruption.csv`.

That forward pass is not the one that wrote the JSONL. Features come from `extract_vit_probabilities.py` (Hugging Face processor, float32). Labels come from bilinear resize, `(x − 0.5) / 0.5`, and float16. A few images can disagree.

## Classifier

Same fixed settings as `table2/run.py` except the learning rate and the number of trees: max depth 2, subsample 0.8, column subsample 0.8, logistic loss. Seeds are 42, 43, and 44.

Learning rate is chosen from `0.01, 0.03, 0.1, 0.3` and the tree count from `50, 100, 200, 400`, once per strategy and feature group. The search trains on 75% of the outer training half and keeps the pair with the highest AUROC on the other 25%. That inner split is stratified on the label with `random_state=0`. Ties go to fewer trees, then a smaller learning rate. The outer test half is not used for the search. If the training half has too few mistakes for an inner split, the run uses learning rate `0.03` and 100 trees. Every seed then refits the chosen values on the full training half.

An instance is one image. Strategy rows are alternate 15-column feature sets, not extra instances. One model per strategy is fit on the training half of all five pairs together. The split is 50/50, stratified on the label inside each pair, `random_state=0`. Every booster seed uses that same split. Table 2's ordered half is not used: it put every automobile/truck error into train.

Each strategy is scored on all 15 columns, on `Upper`, and on each triplet alone: `AvgInit`, `VarInit`, `AvgFin`, `VarFin`, `NumAttkInit`. A triplet is one statistic across the three layer regions. `Upper` is every statistic in the last region: `AvgInit_2`, `VarInit_2`, `AvgFin_2`, `VarFin_2`, and `NumAttkInit_2`. Region index 2 is layers 8–11, from `layer_regions` in `extract_features.py`. `NumAttkInit` is the Table 2 attack count (signs of the input). AUROC, area under the precision-recall curve, accuracy, precision, recall, and F1 are reported on the pooled test half and on each pair's test images. The precision-recall area is average precision on the mistake probabilities, with no threshold. Accuracy, precision, recall, and F1 threshold the mistake probability at 0.5. Each summary cell is the mean and sample standard deviation across the three seeds.

## Output

- `results/features/misclassification_counts.csv` — one row per pair, then `all`. Columns are `n_images`, `n_misclassified`, and `share`. The `all` row sums the pair rows, so an image in two pairs is counted twice.
- `results/features/misclassification_auroc.csv` — one row per strategy, feature group, and pair. Columns include the chosen learning rate and tree count, then the mean, sample standard deviation, and per-seed value of AUROC, area under the precision-recall curve, accuracy, precision, recall, and F1.
- `results/features/misclassification_summary.csv` — one row per strategy and feature group. Pooled test only. Each metric is `mean ± std`.
