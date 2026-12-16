# Feature importance

`feature_importance.py` explains the joint 15-feature misclassification model with SHAP. Run it from `table1/`, after `extract_features.py`. It retrains the classifiers itself. It does not read `misclassification_summary.csv`.

```bash
DYLD_LIBRARY_PATH="../.venv/lib/python3.13/site-packages/sklearn/.dylibs" \
  MPLCONFIGDIR="results/features/.mplconfig" \
  ../.venv/bin/python feature_importance.py
```

Labels, the split, and the XGBoost settings are imported from `train_misclassification.py`. Learning rate and tree count are chosen with that script's training-half search before the three seeds are fit. The label is the glass-blur 10-class mistake. See `README_train_misclassification.md` for the forward-pass difference between those labels and the JSONL features.

## What is explained

For each strategy, the model uses all 15 columns. The separate triplets are not explained. The background is every training image (`REFERENCE_SIZE = None`). `shap.TreeExplainer` uses interventional perturbation and `model_output='probability'`, so a SHAP value is a change in the predicted probability of a mistake. The values for one image, plus the explainer's baseline, reconstruct `predict_proba`.

Importance of a column is the mean absolute SHAP value on the test images, averaged over seeds 42, 43, and 44. The absolute value drops the sign: a cell says how far the feature moves the probability, not whether it raises or lowers it.

The heatmap has rows Upper, Middle, Lower, which are layer regions 8–11, 4–7, and 0–3. Columns are `NumAtkInit`, `VarFin`, `AvgFin`, `VarInit`, `AvgInit`. Each cell is that statistic in that region.

## Output

`results/features/shap/{strategy}_importance.png` and `{strategy}_importance.csv`. `debate_weighted` matches `linear`, because they share a propagation.
