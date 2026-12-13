---
id: tabular_eda.relational.standard
version: 1.3.1
schema_version: 1
author: gads-core

# ——— ROUTING METADATA ———
applies_when:
  task_type: [eda, exploratory_analysis, data_profiling, descriptive_analysis]
  data_modality: [relational]
  signals:
    - no_labeled_target: true
    - objective_contains: [explore, exploratory, eda, profile, profiling, understand the data,
                           data quality, describe the data, tables, files, datasets,
                           join, joins, relationships, keys, schema, database]
  anti_signals:
    - objective_contains: [train a model, build a classifier, forecast, predict the]
    - task: causal_inference

# ——— SCHEMA CONTRACT ———
requires:
  variables:
    - name: tables
      kind: dict[str, pandas.DataFrame]
  capabilities: [pandas, matplotlib, seaborn]

# ——— FOR LATER STAGES (approach_docs/042) ———
provides:
  - kind: transformation_manifest
    file: eda_transformations.meta.json
    description: "per-column imputation, scaling, encoding and drop decisions, the target column and the recommended split"
  - kind: eda_summary
    file: eda_summary.md
    description: "narrative summary of the data and its problems"

# ——— DAG TEMPLATE ———
dag:
  - id: load_tables
    intent: >
      Load EVERY tabular data file in the working directory (.csv, .tsv, .parquet, .feather,
      .xlsx; skip names starting with `transformed` or `gads_`) into a dict `tables` mapping
      the FILE NAME (e.g. "customers.csv") to its DataFrame. Read each file as-is on the FULL data
      — do not sample, do not parse or clean columns yet (an amount stored as text such as
      "$1,299.00" must stay visible to the quality step). Bind `n_data_files` = the number of such files found.
      Profile each table separately: for every column the dtype, non-null count, null rate,
      number of unique values; for numeric columns min, max, mean, std, quartiles and skew;
      for others the most frequent values. Store `table_profiles` as {file name: profile} and
      print a short table per file. Bind `n_tables_profiled = len(table_profiles)` and
      `total_rows` (sum of rows over all tables). End the step with
      `assert n_tables_profiled == n_data_files`.
    worker_tier: T2
    produces: [tables, table_profiles, n_data_files, n_tables_profiled, total_rows]
    required_metrics: [n_data_files, n_tables_profiled, total_rows]
    attached_skills: [tabular_profiling]
    fallback_native: gads_load_tables
    # Self-sufficient: this node LOADS the data, so its fallback cannot reference upstream
    # variables. It loads every file — the single-table recipe's `_fs[0]` is how one file won.
    fallback_call: "tables = gads_load_tables('.'); table_profiles = {n: gads_profile_dataframe(t) for n, t in tables.items()}; n_data_files = len(tables); n_tables_profiled = len(table_profiles); total_rows = int(sum(len(t) for t in tables.values()))"
    report:
      title: Tables
      summary: Every file loaded and profiled on its own.
    postconditions:
      - "n_tables_profiled == n_data_files"
      - "n_data_files >= 2"

  - id: infer_relationships
    intent: >
      Work out how the tables relate. For each table find candidate KEYS (no nulls, unique).
      For each key, find the columns in OTHER tables that reference it (a foreign key: most
      of its distinct values occur in the key). Compare key values after trimming whitespace
      and ignoring case, and count how many only match after that normalization — that is a
      key-format problem to report. For every relationship record the parent table and key,
      the child table and column, the cardinality from the parent's side (1:1 or 1:N — 1:N
      when a parent key appears in several child rows), the number of child rows whose key
      has no parent (orphans), and the number of parent keys never referenced. When two
      tables are both 1:N children of the same parent, record them as an N:M sibling pair:
      they must never be joined to each other directly.
      Store the result in `relationships` as a dict with keys `keys`, `relationships` (a list
      of dicts with parent_table, parent_key, child_table, child_key, cardinality,
      n_child_orphans, n_parent_unreferenced, n_format_mismatches) and `siblings`. Bind
      `n_relationships` and `n_orphan_rows` (total orphan child rows) as plain integers, and
      print each relationship on one line. Draw a small entity-relationship diagram
      (tables as boxes, relationships as labelled edges) and save it with `plt.savefig`.
      This recipe only runs on related tables, so finding none means the search was wrong:
      end the step with `assert n_relationships >= 1`.
    depends_on: [load_tables]
    worker_tier: T2
    produces: [relationships, n_relationships, n_orphan_rows]
    required_metrics: [n_relationships, n_orphan_rows]
    attached_skills: [tabular_profiling]
    fallback_native: gads_infer_relationships
    fallback_call: "relationships = gads_infer_relationships(tables); n_relationships = relationships['n_relationships']; n_orphan_rows = relationships['n_orphan_rows']"
    report:
      title: Keys and relationships
    postconditions:
      - "n_relationships >= 1"

  - id: assess_quality
    intent: >
      Assess data quality TABLE BY TABLE and store {file name: findings} in `table_quality`.
      For each table: duplicate rows, duplicated key values, constant or identifier-like
      columns, high-missing columns, and numeric outlier rates (1.5*IQR). Then look for the
      problems that hide in text columns: numbers stored as text with currency symbols or
      thousands separators ("$1,299.00", "4,500"), category labels that differ only in case or
      surrounding whitespace ("North" vs "north " — report the distinct raw labels per canonical
      label), date columns written in several formats or with an ambiguous day/month order — call
      `parsed, report = gads_parse_dates(table[col])` (already defined; it handles ISO,
      day- or month-first, month names, compact and Unix-epoch values) and use its report, and negative values in columns that count or
      measure something. Also run cross-table checks using `relationships`: orphaned keys,
      and dates that are out of order between related tables (e.g. a child record dated
      before its parent was created). Put the text-format and cross-table findings in
      `table_quality['_format_issues']` as a list of dicts with table, column and issue.
      Bind `n_flagged_columns` (columns with at least one problem, over all tables) and
      `n_format_issues` (length of that list) as plain integers.
    depends_on: [infer_relationships]
    worker_tier: T2
    produces: [table_quality, n_flagged_columns, n_format_issues]
    required_metrics: [n_flagged_columns, n_format_issues]
    attached_skills: [tabular_profiling]
    fallback_native: gads_assess_table_quality
    fallback_call: "table_quality = gads_assess_table_quality(tables, table_profiles); table_quality['_format_issues'] = table_quality['format_issues']; n_flagged_columns = table_quality['n_flagged_columns']; n_format_issues = table_quality['n_format_issues']"
    report:
      title: Data quality per table

  - id: univariate_distributions
    intent: >
      Visualise each TABLE's columns separately: histograms for numeric columns and bar charts
      of the most frequent labels for categorical ones, one or more figures per table, each
      titled with its file name. Skip key and constant columns. Plot RAW labels for the
      categorical columns flagged with inconsistent labels so the problem is visible. You may
      sample for plotting only — say so in the title if you do.
      You MUST actually create the image files: call `plt.savefig("<name>.png")` for every
      figure and close it. Collect the saved filenames in `univariate_figures`, bind
      `n_univariate_figures = len(univariate_figures)` and `n_tables_plotted` (how many
      tables have at least one figure). End with `assert n_tables_plotted == len(tables)`.
    depends_on: [assess_quality]
    worker_tier: T2
    produces: [univariate_figures, n_univariate_figures, n_tables_plotted]
    required_metrics: [n_univariate_figures, n_tables_plotted]
    attached_skills: [tabular_visualization, visualization_best_practices]
    # Simplified chart mode (approach_docs/046): the numbers each histogram/bar chart shows.
    figure:
      kind: distribution
      data: univariate_summary
      covers: '[f"{_t}: {_c}" for _t, _d in tables.items() for _c in _d.columns]'
    simplified_intent: >
      Summarise the distribution of each TABLE's columns, keyed "<file name>: <column>":
      quantiles for numeric columns, the most frequent RAW labels with their counts for
      categorical ones (so inconsistent labels stay visible). Key and constant columns may be
      left out, but list each in `univariate_summary['_skipped']` with the reason. Cover every
      table in `tables`.
    report:
      title: Distributions per table
    postconditions:
      - "n_tables_plotted == len(tables)"

  - id: build_joined_view
    intent: >
      Build ONE analysis table `joined` at an explicit grain, without losing or duplicating
      rows. Choose the grain: normally the largest table that references another (the fact
      table, e.g. one row per order line); state it in `join_grain` (the file name). Attach each
      PARENT of the grain with a LEFT join on the key (normalize the key on both sides with
      strip + upper first, and make sure the parent is unique on it). A table that is ANOTHER
      1:N child of the same parent (a sibling of the grain, e.g. payments next to
      order lines, both per customer) must first be AGGREGATED to one row per key — e.g. its row
      count, numeric means, the most frequent label — and only then joined. Never join two
      sibling tables directly and never drop or deduplicate rows to make a join fit.
      Record every step in `join_log` as dicts with step, rows_before, rows_after. Bind
      `n_joined_rows = len(joined)` and `join_row_delta = n_joined_rows - <rows of the grain
      table>`, and end with `assert join_row_delta == 0`.
    depends_on: [assess_quality]
    worker_tier: T2
    produces: [joined, join_log, join_grain, n_joined_rows, join_row_delta]
    required_metrics: [n_joined_rows, join_row_delta]
    attached_skills: [tabular_profiling]
    fallback_native: gads_build_joined_view
    # Re-derives the relationships from `tables` rather than trusting the model's
    # `relationships`, whose shape a failed upstream attempt may have changed (run 456545a4).
    fallback_call: "joined, join_log = gads_build_joined_view(tables, gads_infer_relationships(tables)); join_grain = join_log[0]['step'].split(': ', 1)[1]; n_joined_rows = len(joined); join_row_delta = n_joined_rows - len(tables[join_grain])"
    report:
      title: Joined view
    postconditions:
      - "join_row_delta == 0"

  - id: cross_table_relationships
    intent: >
      Analyse relationships ACROSS tables on `joined`. Coerce the columns you use to proper
      types in a COPY (strip currency symbols and thousands separators, normalize label case
      and whitespace, parse dates with `gads_parse_dates(series)[0]`, never with one fixed
      `format=`) — do not modify `tables`. Compute a correlation
      matrix over the numeric columns (Spearman) and flag pairs above 0.8 in `correlations`.
      Then compare the grain's measures across attributes that come from OTHER tables (e.g.
      a measure of the grain by an attribute of its parent, entities with vs. without a
      related record).
      Save every figure with `plt.savefig("<name>.png")`, collect the names in
      `cross_figures` and bind `n_cross_figures = len(cross_figures)`.
    depends_on: [build_joined_view]
    worker_tier: T2
    produces: [correlations, cross_figures, n_cross_figures]
    required_metrics: [n_cross_figures]
    attached_skills: [tabular_visualization, visualization_best_practices]
    report:
      title: Relationships across tables
    postconditions:
      - "n_cross_figures > 0"

  - id: recommend_transformations
    intent: >
      Decide, FOR EACH TABLE, how each of its columns should be prepared, and record it with
      `gads_write_transformation_manifest` — one call per table, never hand-written JSON.
      For a table, build `decisions` mapping each column to
      `{"impute": ..., "scale": ..., "encode": ..., "rationale": "..."}`, choosing ONLY from
        impute: median | mean | mode | constant | forward_fill | drop_rows | drop_column | None
        scale:  standard | minmax | robust | log1p | quantile_normal | None
        encode: onehot | ordinal | target | frequency | None
      and justify each choice from the statistics measured. Name the cleaning a column needs
      first (parse a date format, strip a currency symbol, normalize labels) in its rationale.
      Never scale or encode a datetime or a key column. Then call, for each table:
        transformations = gads_write_transformation_manifest(decisions, df=tables[name],
            source_file=name, merge=True)
      `merge=True` keeps the entries already written for the other tables. Bind
      `n_manifest_files = len(transformations["files"])` and `n_manifest_columns` (columns
      over all files), and end with `assert n_manifest_files == len(tables)`.
    depends_on: [assess_quality]
    worker_tier: T2
    produces: [transformations, n_manifest_files, n_manifest_columns]
    required_metrics: [n_manifest_files, n_manifest_columns]
    attached_skills: [tabular_profiling]
    fallback_native: gads_recommend_transformations
    fallback_call: "import os as _os_rt; _os_rt.path.exists('eda_transformations.meta.json') and _os_rt.remove('eda_transformations.meta.json'); [gads_recommend_transformations(t, table_profiles.get(n), None, target_col=None, ml_intent=False, source_file=n, merge=True) for n, t in tables.items()]; import json as _js_rt; transformations = _js_rt.load(open('eda_transformations.meta.json')); n_manifest_files = len(transformations['files']); n_manifest_columns = sum(len(f['columns']) for f in transformations['files'].values())"
    report:
      title: Recommended transformations
    postconditions:
      - "n_manifest_files == len(tables)"

  - id: eda_summary
    intent: >
      Write a short narrative summary to `eda_summary.md` and store the text in
      `eda_summary_text`. Cover, with the actual numbers measured earlier: what each table
      contains (rows, columns, grain), how the tables relate (keys, cardinalities, orphans,
      key-format problems), what is wrong in each table (missingness, duplicates, text-format
      problems, impossible values, cross-table inconsistencies), the joined view EXACTLY as
      built earlier — its grain is `join_grain` and it has `n_joined_rows` rows; quote those
      variables, and do not build, or describe, a different join here — the notable
      relationships across tables, and what must be cleaned before the data is modelled or
      joined in production. Use the variables of the earlier steps (`table_profiles`,
      `relationships`, `table_quality`, `join_log`, `correlations`) rather than recomputing
      them. Do not restate the task or invent findings.
    depends_on: [recommend_transformations, univariate_distributions, cross_table_relationships]
    worker_tier: T2
    produces: [eda_summary_text]
    attached_skills: []
    report:
      title: Summary
    postconditions:
      - "eda_summary_text is not None"

# ——— INVARIANTS ———
invariants:
  - "EVERY data file is loaded, profiled and assessed as its own table. Analysing one file, or only a merged table, is a failure of this recipe."
  - "Profiling and quality assessment run on the FULL data of each table — never sample for them. Sampling is permitted for plotting only, and must be stated in the figure."
  - "Raw values are kept in `tables`. Cleaning (type coercion, label normalization, date parsing) happens on copies, so the quality findings describe the data as delivered."
  - "Keys are compared after trimming whitespace and ignoring case, and the number of values that match only after that is reported — it is a data problem, not a detail."
  - "A join never changes the number of rows of the grain table. A 1:N child is aggregated to one row per key BEFORE it is joined; two children of the same parent are never joined to each other. Dropping or deduplicating rows to make a join fit is forbidden."
  - "A step that produces a file must WRITE that file (plt.savefig, the manifest writer). Returning a filename or describing a figure produces nothing."
  - "The manifest is written with gads_write_transformation_manifest(..., source_file=<file name>, merge=True), once per table, as `eda_transformations.meta.json`; any other `.json` name renders as a broken figure."
  - "Recommendation values come only from the declared vocabularies."
  - "Datetime and key columns are never scaled or encoded."
---

## Rationale

The single-table EDA recipe (`tabular_eda.descriptive.standard`) is built around one `df`.
Given three related files (users, subscriptions, events — hosted run d9cc90c3, 2026-12-04)
it was compiled anyway, through the SpecDrafter's recipe hint, although the Router had
labelled the data `relational`. The model then merged the files into one wide table: no
file was profiled on its own, no key was examined, and subscriptions shrank from 385 to
277 rows because a user can hold several subscriptions and the merge kept one. The run
still scored PASS, because nothing in that contract could see it.

This recipe makes the multi-table structure the subject of the analysis:

- **Every table is a first-class object.** Loading, profiling, quality and distributions
  run per file, and `n_tables_profiled == n_data_files` is asserted in the step.
- **Relationships are a deliverable.** Keys, cardinalities, orphans and key-format
  mismatches are what a relational dataset most often gets wrong, and they decide how
  every later join behaves.
- **The joined view has a stated grain and a row-count guard.** One-to-many children are
  aggregated before joining, so the view can neither fan out nor silently lose rows; the
  assert turns a bad join into a retried step rather than a plausible-looking table.
- **The manifest has one entry per file**, so each file can later be transformed on its
  own by `gads_apply_transformations`.

Natives (`gads_load_tables`, `gads_infer_relationships`, `gads_assess_table_quality`,
`gads_build_joined_view`) are opt-in fallbacks only (approach_docs/019): the model does
each step, and its capability on relational data stays measured.

Postconditions are advisory (not evaluated at runtime); the asserts in the intents and the
`required_metrics` are what the executor and the scorecard enforce.
