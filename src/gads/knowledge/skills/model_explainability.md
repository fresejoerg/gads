---
id: model_explainability
description: "Explaining a fitted supervised model: permutation importance vs SHAP vs impurity (they answer different questions), the native gads_feature_importance(use_shap=True), TreeExplainer vs model-agnostic explainers, SHAP plots, one prediction's explanation, partial dependence, and what 'drivers' may and may not claim. LIME is not installed."
triggers: ["shap", "shapley", "explainability", "explainable", "interpretability", "interpretable model", "explain predictions", "explain the prediction", "explain the predictions", "feature importance", "feature importances", "feature attribution", "key drivers", "what drives", "why the model", "local explanation", "partial dependence", "lime explanation", "lime explainer", "lime_tabular"]
---
# Explaining a Fitted Model

## Call the native first
`gads_feature_importance` is pre-loaded when your code names it. It measures importance on
the HELD-OUT data and, with `use_shap=True`, adds SHAP:

```python
res = gads_feature_importance(model, X_test, y_test, use_shap=True)   # shap_rows=200 default
res["importance_table"]     # feature, importance_mean/std (permutation), rank, mean_abs_shap
res["shap_values"]          # rows x features (x classes for some classifiers)
res["shap_sample"]          # the explained held-out rows, same order as shap_values
res["shap_top_features"], res["shap_rank_agreement"], res["shap_method"], res["shap_error"]
```

It picks the explainer (TreeExplainer for tree models, otherwise a model-agnostic one that
works on whole pipelines, text columns included), samples rows, and never fails the step if
SHAP fails: check `res["shap_available"]` and print `res["shap_error"]` when it is False.
Pass the model and the RAW `X_test` the pipeline expects, never training data.

**Not for AutoGluon.** A `TabularPredictor` is not an sklearn estimator: use its own
`predictor.feature_importance(df_test)` (held-out permutation importance) and follow the
`autogluon_tabular` skill; the rest of this page (what the measures mean, writing it up)
still applies.

## Three measures, three questions
| Measure | Question it answers | Use for |
|---|---|---|
| Permutation (held-out) | How much does the held-out SCORE drop without this feature? | The headline ranking |
| Mean \|SHAP\| | How much does this feature move individual PREDICTIONS? | Direction and per-row explanations |
| Impurity (`.feature_importances_`) | How often trees split on it in training | Never as the headline: biased toward high-cardinality and continuous features |

When the two rankings disagree (`shap_rank_agreement` < 0.5), say so; do not pick the one
that tells the nicer story. Usual causes: correlated features (SHAP splits the credit,
permutation can hide both, since the twin still carries the signal) or a feature that
changes predictions without changing the score.

## Plots
```python
import shap, matplotlib.pyplot as plt
vals = res["shap_values"]
if vals.ndim == 3:            # one slice per class: explain the positive / class of interest
    vals = vals[:, :, 1]
shap.summary_plot(vals, res["shap_sample"], show=False)                  # beeswarm: direction
plt.savefig("shap_summary.png", dpi=120, bbox_inches="tight"); plt.close("all")
shap.summary_plot(vals, res["shap_sample"], plot_type="bar", show=False)  # magnitude only
```
Read a beeswarm as: points right of zero push the prediction up; colour is the feature's
value (high = red). For gradient-boosted classifiers TreeExplainer explains log-odds, for a
random forest the probability; do not compare SHAP magnitudes across models.

## One prediction ("why this customer?")
LIME is not installed, and `import lime` fails. Use the SHAP row instead:
```python
i = 0   # position in res["shap_sample"]
contrib = pd.Series(vals[i], index=res["shap_sample"].columns).sort_values(key=abs, ascending=False)
print(res["shap_sample"].iloc[i]); print(contrib.head(8))
```

## Shape of an effect
Partial dependence shows HOW the prediction changes along one feature (sklearn ships it):
```python
from sklearn.inspection import PartialDependenceDisplay
PartialDependenceDisplay.from_estimator(model, X_test, ["feature_a", "feature_b"])
```

## Writing it up
- "Drivers" are what the MODEL relies on, which is association, not cause. Never write
  "X causes Y" or "increasing X will raise Y" from importance or SHAP; that needs a causal
  design (see the causal recipes).
- Report the measure and the data it was computed on ("permutation importance on 2,000
  held-out rows").
- If you hand-roll SHAP: never on the full dataset (KernelExplainer on thousands of rows
  runs for hours), never on training data for the headline, and `TreeExplainer(pipeline)`
  fails: explain `pipe[-1]` on `pipe[:-1].transform(X)` with `get_feature_names_out()`, and
  say that the features are then the encoded ones.
