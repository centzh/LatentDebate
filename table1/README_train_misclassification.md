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

Same protocol as `table2/run.py`: 100 trees, max depth 2, learning rate 0.03, subsample 0.8, column subsample 0.8, logistic loss. Seeds are 42, 43, and 44.

An instance is one image. Strategy rows are alternate 18-column feature sets, not extra instances. One model per strategy is fit on the training half of all five pairs together. The split is 50/50, stratified on the label inside each pair, `random_state=0`. Every booster seed uses that same split. Table 2's ordered half is not used: it put every automobile/truck error into train.

Each strategy is scored on all 18 columns and on each triplet alone: `AvgInit`, `VarInit`, `AvgFin`, `VarFin`, `NumAttkInit`, `NumAttkFin`. A triplet is one statistic across the three layer regions. `NumAttkInit` is the Table 2 attack count (signs of the input). `NumAttkFin` uses signs of the propagated matrix. AUROC is reported on the pooled test half and on each pair's test images. The summary cell is the mean and sample standard deviation across the three seeds.

## Output

- `results/features/misclassification_auroc.csv` — one row per strategy, feature group, and pair.
- `results/features/misclassification_summary.csv` — pooled test AUROC, `mean ± std`, one row per strategy.
