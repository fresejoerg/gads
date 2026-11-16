---
id: timeseries_forecast.autogluon.standard
version: 1.5.0
schema_version: 1
author: gads-core

# ——— ROUTING METADATA ———
applies_when:
  # Explicit subtypes (SPRINT-8): no hierarchical reconciliation, so `forecasting.hierarchical`
  # is not claimed. Probabilistic is: the predictor emits quantile forecasts.
  task_type: [forecasting.univariate, forecasting.multivariate, forecasting.probabilistic]
  data_modality: [tabular, time_series]
  signals:
    - temporal_ordering_required: true
    - objective_contains: [forecast, predict future, next N, upcoming, trend]
  anti_signals:
    - task: causal_inference
    - task: causal_impact

# ——— SCHEMA CONTRACT ———
requires:
  variables:
    - name: df
      kind: pandas.DataFrame
  capabilities: [autogluon, pandas]

# ——— DAG TEMPLATE ———
dag:
  - id: profile_time_series
    intent: >
      This is the first step, so load the data first: `import pandas as pd` and
      `df = pd.read_csv("<the CSV from the available files>")`. Then profile it with the
      pre-loaded native and bind its outputs, exactly:
      `prof = gads_profile_timeseries(df, target_col=globals().get("target_column"))`,
      `df = prof["df"]`, `timestamp_col = prof["timestamp_col"]`,
      `target_col = prof["target_col"]`, `item_id_col = prof["item_id_col"]`,
      `inferred_freq = prof["inferred_freq"]`, `n_series = prof["n_series"]`,
      `naive_mae = prof["naive_mae"]`. Print one line summarising them. Do nothing else in
      this step: no conversion, no model, no plots.
    worker_tier: T2
    produces: [timestamp_col, target_col, item_id_col, inferred_freq, n_series]
    attached_skills: []
    fallback_native: gads_profile_timeseries
    fallback_call: >-
      import glob, pandas as pd;
      df = globals().get("df") if globals().get("df") is not None else pd.read_csv(sorted(glob.glob("*.csv"))[0]);
      prof = gads_profile_timeseries(df, target_col=globals().get("target_column"));
      df = prof["df"]; timestamp_col = prof["timestamp_col"]; target_col = prof["target_col"];
      item_id_col = prof["item_id_col"]; inferred_freq = prof["inferred_freq"];
      n_series = prof["n_series"]; naive_mae = prof["naive_mae"]
    postconditions:
      - "isinstance(timestamp_col, str)"
      - "isinstance(target_col, str)"
      - "inferred_freq is not None"
    required_metrics: [n_series, naive_mae]

  - id: prepare_timeseries_dataframe
    intent: >
      Convert `df` to AutoGluon's long-format TimeSeriesDataFrame `ts_df`:
      `from autogluon.timeseries import TimeSeriesDataFrame` and
      `ts_df = TimeSeriesDataFrame.from_data_frame(df[[item_id_col, timestamp_col, target_col]],
      id_column=item_id_col, timestamp_column=timestamp_col)`. If there are more than 200
      distinct series, first keep the 200 longest and say so. Print the shape and a sample.
      Do nothing else in this step: no model, no metrics, no plots.
    depends_on: [profile_time_series]
    worker_tier: T2
    produces: [ts_df]
    attached_skills: []
    postconditions:
      - "ts_df is not None"
      - "len(ts_df) > 0"

  - id: train_forecast_model
    intent: >
      Train a TimeSeriesPredictor (fit pattern in the attached skill): derive
      `prediction_length` from the data (~10% of median series length, minimum 1 —
      never a hardcoded number), eval_metric MASE, time-budgeted presets, and persist the
      predictor as model_timeseries.joblib.
      Then read the scores with the pre-loaded native, exactly:
      `scores = gads_forecast_scores(predictor_ts, ts_df)`,
      `best_model_mase = scores["best_model_mase"]`,
      `seasonal_naive_mase = scores["seasonal_naive_mase"]`,
      `interval_coverage = scores["interval_coverage"]`, `interval_n = scores["interval_n"]`.
      It undoes AutoGluon's negated scores, selects the SeasonalNaive row (the baseline on the
      identical window) and measures how many held-out points fall inside the 80% band; do not
      read the leaderboard by hand.
    depends_on: [prepare_timeseries_dataframe]
    worker_tier: T2
    produces: [predictor_ts, prediction_length, best_model_mase, seasonal_naive_mase,
               interval_coverage, interval_n]
    attached_skills: [autogluon_timeseries]
    postconditions:
      - "predictor_ts is not None"
      - "isinstance(best_model_mase, float)"
      - "isinstance(seasonal_naive_mase, float)"
      - "isinstance(interval_coverage, float)"
    required_metrics: [best_model_mase, seasonal_naive_mase, prediction_length,
                       interval_coverage, interval_n]

  - id: generate_forecasts_and_visualize
    intent: >
      Forecast and chart with the pre-loaded native, exactly:
      `forecasts = predictor_ts.predict(ts_df)` and
      `viz = gads_plot_forecasts(forecasts, ts_df, target_col=target_col)`. It writes
      figure_1_forecast.json (history, forecast mean, 80% interval) and returns
      `viz["summary"]` (per series: last observed, next and end forecast, change %, trend)
      and `viz["trend_up"]`/`viz["trend_down"]`. Print `viz["summary"]`. Then write ONE
      insight with gads_emit_insight("figure_1_forecast.json", <text>): the horizon
      (`prediction_length`), the best model, best_model_mase vs seasonal_naive_mase (the
      model earns its keep only if best_model_mase < seasonal_naive_mase), the 80% interval's
      held-out coverage as "round(interval_coverage * interval_n) of interval_n points inside
      the 80% prediction interval", and the dominant trend from the summary. Do NOT call MASE
      < 1 "beating seasonal-naive". Do nothing else
      in this step: no refitting, no reconversion, no other charts.
    depends_on: [train_forecast_model]
    worker_tier: T2
    produces: [forecasts]
    attached_skills: []
    fallback_native: gads_plot_forecasts
    fallback_call: >-
      forecasts = predictor_ts.predict(ts_df);
      viz = gads_plot_forecasts(forecasts, ts_df, target_col=globals().get("target_col"))
    postconditions:
      - "forecasts is not None"

# ——— GLOBAL INVARIANTS ———
invariants:
  - "USE AUTOGLUON: always use TimeSeriesPredictor — NEVER implement ARIMA, ETS, or Prophet from scratch."
  - "TIME BUDGET: always set time_limit=120 with presets='fast_training'. NOTE: a wall-clock budget makes model selection machine-load-dependent — this recipe is for exploratory forecasting; reproducibility-critical runs must pin an explicit fixed model set instead."
  - "ITEM_ID: every dataset needs a series-identifier column; add a constant one for a single series."
  - "PREDICTION_LENGTH: derive from the data (~10% of median series length, min 1). Never hardcode."
  - "BASELINE COMPARISON: always report best_model_mase against seasonal_naive_mase from the same leaderboard (same validation window). The model earns its keep only if it is lower. MASE < 1 is NOT that test: it compares against the in-sample seasonal-naive error, and seasonal-naive itself exceeds 1 out of sample on trending data."
  - "UNCERTAINTY CLAIMS: the band is a PREDICTION interval, not a confidence interval. Describe it only through its measured held-out coverage (k of n points inside vs the nominal 80%). Never call it calibrated, well calibrated or reliable: with this few points the coverage is coarse, and the window also chose the model."
  - "PERSIST: save the fitted predictor as model_timeseries.joblib."
---

# Time Series Forecasting with AutoGluon

## Rationale
AutoGluon's TimeSeriesPredictor trains and ensembles statistical, tree-based, and deep
forecasting models in one call, handling validation splitting and seasonality
internally — eliminating the classic failure modes of hand-rolled ARIMA/Prophet
pipelines (wrong frequency strings, missing seasonality, validation leakage). The recipe
keeps the forecasting judgments — horizon derived from the data, baseline comparison,
uncertainty bands in the deliverable with their held-out coverage measured (1.5.0: reports
had called the band "well calibrated" with nothing measured, a recurring Critique finding) —
and delegates API mechanics to the
`autogluon_timeseries` skill.

## When to use
Forecasting future values of one or more series. The spec needs the timestamp column,
the value to forecast, and optionally a grouping column. Use
`causal_effect.timeseries.causalimpact` instead when the question is the effect of an
intervention on a series.

## Key Constraints
- More than 200 series: subsample to the longest 200.
- `prediction_length` must be derived from data characteristics.
- Results are time-budgeted and therefore not bitwise-reproducible across machines —
  acceptable for exploration, not for benchmarks.
