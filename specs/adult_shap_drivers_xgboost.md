---
name: "Adult Income drivers (XGBoost + SHAP explanation)"
datasets:
  - amlb/adult.csv
target_column: class
domain: census income prediction
disable_recipes: true
sample_rows: 15000
taxonomy:
  intent: predictive
  task: [classification.binary]
  modality: [tabular]
  domain: public_sector
  domain_detail: "census income prediction (UCI Adult), model explanation, XGBoost variant"
  deliverable: [model_artifact, report_narrative]
  validation: [holdout_metric]
---
What drives whether an adult earns more than $50K per year, according to a strong model?

Dataset: 48,842 census records (OpenML data_id 1590, the AMLB 'adult' task).
- `class`: '<=50K' or '>50K' (target, ~24% positive)
- 14 demographic and employment features (age, workclass, education, occupation,
  hours-per-week, capital gains/losses, native country, ...)

Fit an XGBoost classifier (`xgboost.XGBClassifier`) on a stratified split and report its held-out
ROC AUC.
Then explain it: rank the features by held-out permutation importance AND by SHAP, say
where the two rankings agree and disagree and why, show a SHAP summary plot, and explain
two individual predictions (one predicted >50K, one predicted <=50K) feature by feature.
Be explicit that these are drivers of the model's predictions, not causes of income.
