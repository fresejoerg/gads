"""
GADS Native EDA Nodes

Deterministic primitives for the `tabular_eda.descriptive.standard` recipe
(approach_docs/021). Three of these are opt-in *fallbacks* for nodes whose work is
genuine judgment (profiling, quality assessment, transformation recommendation) — the
model writes those normally and its capability stays measured. One,
`gads_apply_transformations`, is a correctness primitive that is always available:
applying a transformation manifest has exactly one right answer, and the ORDER of
operations (split -> fit on train -> apply to all partitions) is a leakage guard that
must not depend on what a model happened to generate.

Design per approach_docs/019: nativize invariant/correctness operations, keep genuinely
variable work model-generated. Annotation-free and self-contained (imports inside) so the
source injects verbatim into the sandbox kernel via the preamble.
"""


def gads_profile_dataframe(df, top_k=10):
    """Per-column profile of a DataFrame: dtype, nulls, cardinality, numeric stats.

    Full-data (never sampled) — this is the difference between the recipe and the
    DataAnalyzer's 5000-row planner probe. Returns a dict with `columns` (per-column
    stats) plus dataset-level `n_rows`, `n_cols`, `missing_cell_rate`.
    """
    import numpy as np
    import pandas as pd

    n_rows = int(len(df))
    n_cols = int(df.shape[1])
    columns = {}

    for col in df.columns:
        s = df[col]
        n_missing = int(s.isna().sum())
        entry = {
            "dtype": str(s.dtype),
            "count": int(n_rows - n_missing),
            "n_missing": n_missing,
            "missing_rate": round(n_missing / n_rows, 6) if n_rows else 0.0,
            "n_unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            clean = s.dropna()
            if len(clean):
                entry.update({
                    "min": float(clean.min()), "max": float(clean.max()),
                    "mean": float(clean.mean()), "std": float(clean.std()),
                    "q25": float(clean.quantile(0.25)),
                    "median": float(clean.median()),
                    "q75": float(clean.quantile(0.75)),
                    "skew": float(clean.skew()) if len(clean) > 2 else 0.0,
                })
        else:
            vc = s.value_counts(dropna=True).head(top_k)
            entry["top_values"] = {str(k): int(v) for k, v in vc.items()}
        columns[str(col)] = entry

    total_cells = n_rows * n_cols
    missing_cells = int(df.isna().sum().sum())
    profile = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "missing_cell_rate": round(missing_cells / total_cells, 6) if total_cells else 0.0,
        "columns": columns,
    }
    print(f"  [EDA] Profiled {n_cols} columns over {n_rows:,} rows "
          f"(missing cell rate {profile['missing_cell_rate']:.4f})")
    return profile


def gads_assess_quality(df, profile=None, near_constant_threshold=0.99,
                        high_missing_threshold=0.6, high_cardinality_threshold=50):
    """Data-quality assessment: duplicates, constants, id-like and high-missing columns,
    outlier rates, and repeated-entity candidates (for grouped splitting).

    Returns {duplicate_rows, columns: {col: {flags, outlier_rate, ...}},
    n_flagged_columns, group_candidates}.
    """
    import pandas as pd

    if profile is None:
        profile = gads_profile_dataframe(df)
    n_rows = int(len(df))
    columns = {}
    group_candidates = []

    for col in df.columns:
        s = df[col]
        pstat = profile["columns"].get(str(col), {})
        n_unique = int(pstat.get("n_unique", s.nunique(dropna=True)))
        missing_rate = float(pstat.get("missing_rate", 0.0))
        flags = []

        is_numeric = (pd.api.types.is_numeric_dtype(s)
                      and not pd.api.types.is_bool_dtype(s))
        is_float = pd.api.types.is_float_dtype(s)
        is_datetime = pd.api.types.is_datetime64_any_dtype(s)
        lowered = str(col).lower()
        name_hints_id = any(t in lowered for t in
                            ("id", "uuid", "guid", "key", "index", "_no", "number", "code"))
        # An identifier is nearly unique AND not a continuous measurement. Continuous
        # floats are nearly always fully unique, so uniqueness alone would condemn the
        # most informative features in the dataset — require a non-float dtype, and for
        # integers additionally require the NAME to look like an identifier (an integer
        # measurement such as a timestamp or a count can also be unique per row).
        nearly_unique = bool(n_rows) and n_unique / max(n_rows, 1) >= near_constant_threshold

        if n_unique <= 1:
            flags.append("constant")
        elif is_datetime:
            # A timestamp is unique per row by nature but is never an identifier — and it
            # is very often the column a time-ordered split depends on.
            pass
        elif nearly_unique and not is_float and (not is_numeric or name_hints_id):
            flags.append("id_like")
        else:
            top_share = 0.0
            vc = s.value_counts(dropna=True, normalize=True)
            if len(vc):
                top_share = float(vc.iloc[0])
            if top_share >= near_constant_threshold:
                flags.append("near_constant")

        if missing_rate >= high_missing_threshold:
            flags.append("high_missing")

        outlier_rate = None
        if is_numeric:
            clean = s.dropna()
            if len(clean) > 3:
                q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                    outlier_rate = round(float(((clean < lo) | (clean > hi)).mean()), 6)
                else:
                    outlier_rate = 0.0
            skew = float(pstat.get("skew", 0.0) or 0.0)
            if abs(skew) > 2:
                flags.append("heavy_tailed")
        else:
            if n_unique > high_cardinality_threshold and "id_like" not in flags:
                flags.append("high_cardinality")
            # A repeated entity id: many distinct values but each appearing several times.
            if n_rows and 1 < n_unique < n_rows * 0.5 and n_rows / max(n_unique, 1) >= 2:
                if n_unique >= 10:
                    group_candidates.append(str(col))

        if "constant" in flags or "id_like" in flags or "high_missing" in flags:
            flags.append("drop_suggested")

        columns[str(col)] = {"flags": flags, "outlier_rate": outlier_rate,
                             "n_unique": n_unique, "missing_rate": missing_rate}

    duplicate_rows = int(df.duplicated().sum())
    n_flagged = sum(1 for c in columns.values() if c["flags"])
    print(f"  [EDA] Quality: {duplicate_rows:,} duplicate rows, "
          f"{n_flagged} flagged column(s), {len(group_candidates)} group candidate(s)")
    return {"duplicate_rows": duplicate_rows, "columns": columns,
            "n_flagged_columns": int(n_flagged), "group_candidates": group_candidates}


def gads_recommend_split(df, profile=None, quality=None, target_col=None,
                         ratios=None, random_state=42):
    """Recommend HOW to split a single dataset into train/val/test.

    The default random split is wrong more often than people assume; everything needed to
    know that has already been measured. Precedence is deliberate and documented in
    approach_docs/021 §9.3:

        time_ordered > grouped > stratified > random

    A time-ordered split cannot be traded for stratification without reintroducing
    look-ahead, so it wins outright. Returns a manifest `split` block.
    """
    import pandas as pd

    if profile is None:
        profile = gads_profile_dataframe(df)
    if quality is None:
        quality = gads_assess_quality(df, profile)
    if ratios is None:
        ratios = {"train": 0.7, "val": 0.15, "test": 0.15}

    block = {"applies_to": None, "method": "random", "ratios": ratios,
             "stratify_by": None, "group_by": None, "time_column": None,
             "random_state": random_state, "rationale": ""}

    # 1. Temporal — a datetime column, or a monotonically non-decreasing numeric one.
    time_col = None
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            time_col = str(col)
            break
    if time_col is None:
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                clean = s.dropna()
                lowered = str(col).lower()
                looks_temporal = any(t in lowered for t in
                                     ("date", "time", "year", "month", "day", "ts", "timestamp"))
                if looks_temporal and len(clean) > 2 and clean.is_monotonic_increasing:
                    time_col = str(col)
                    break
    if time_col is not None:
        block["method"] = "time_ordered"
        block["time_column"] = time_col
        block["rationale"] = (
            f"`{time_col}` orders the rows in time — a random split would train on the "
            f"future and test on the past, inflating the score.")
        if quality.get("group_candidates"):
            block["rationale"] += (
                f" NOTE: repeated-entity column(s) {quality['group_candidates'][:3]} also "
                f"suggest a grouped split; temporal takes precedence — review if entity "
                f"leakage matters more than look-ahead here.")
        print(f"  [EDA] Split: time_ordered on `{time_col}`")
        return block

    # 2. Grouped — a repeated entity would otherwise appear in several partitions.
    if quality.get("group_candidates"):
        group_col = quality["group_candidates"][0]
        block["method"] = "grouped"
        block["group_by"] = group_col
        block["rationale"] = (
            f"`{group_col}` repeats across rows — splitting randomly would place the same "
            f"entity in train and test, leaking identity.")
        print(f"  [EDA] Split: grouped on `{group_col}`")
        return block

    # 3. Stratified — a low-cardinality (especially imbalanced) classification target.
    if target_col is not None and str(target_col) in df.columns:
        s = df[str(target_col)].dropna()
        n_unique = int(s.nunique())
        if 1 < n_unique <= 20:
            block["method"] = "stratified"
            block["stratify_by"] = str(target_col)
            minority = float(s.value_counts(normalize=True).min())
            block["rationale"] = (
                f"`{target_col}` is a {n_unique}-class target with a {minority:.1%} minority "
                f"class — stratify so every partition keeps it represented.")
            print(f"  [EDA] Split: stratified on `{target_col}`")
            return block

    block["rationale"] = "No temporal ordering, repeated entity, or discrete target detected."
    print("  [EDA] Split: random")
    return block


def gads_recommend_transformations(df, profile=None, quality=None, target_col=None,
                                   ml_intent=False, source_file="dataset",
                                   write_path="eda_transformations.meta.json",
                                   split=None, merge=False):
    """Deterministic transformation recommendations — the conservative fallback for the
    recipe's judgment node, so a weak model can never block the manifest.

    Heuristics (approach_docs/021 §4.2): missingness drives imputation, skew and outlier
    rate drive scaling, cardinality drives encoding, and structural flags drive dropping.
    Writes the manifest and returns it.

    `.meta.json` is deliberate: any other `.json` written to the workspace is
    auto-registered as an interactive Plotly artifact.
    """
    import json
    import pandas as pd

    if profile is None:
        profile = gads_profile_dataframe(df)
    if quality is None:
        quality = gads_assess_quality(df, profile)

    columns = {}
    for col in df.columns:
        name = str(col)
        s = df[col]
        pstat = profile["columns"].get(name, {})
        qstat = quality["columns"].get(name, {})
        flags = list(qstat.get("flags", []))
        missing_rate = float(pstat.get("missing_rate", 0.0))
        n_unique = int(pstat.get("n_unique", 0))
        is_numeric = (pd.api.types.is_numeric_dtype(s)
                      and not pd.api.types.is_bool_dtype(s))
        is_datetime = pd.api.types.is_datetime64_any_dtype(s)

        impute = None
        scale = None
        encode = None
        reasons = []

        if "drop_suggested" in flags:
            reasons.append("structurally unusable (" + ", ".join(
                f for f in flags if f in ("constant", "id_like", "high_missing")) + ")")
            columns[name] = {
                "dtype": str(s.dtype), "missing_rate": missing_rate, "n_unique": n_unique,
                "outlier_rate": qstat.get("outlier_rate"),
                "skew": pstat.get("skew"),
                "recommended_impute": "drop_column", "recommended_scale": None,
                "recommended_encode": None, "flags": flags,
                "rationale": "; ".join(reasons),
            }
            continue

        if is_datetime:
            # Never encode a timestamp. Frequency- or one-hot-encoding a datetime turns an
            # ordered quantity into meaningless noise (every value is unique, so the codes
            # carry no signal and do not transfer to unseen data). Leave it untouched and
            # tell the analyst to derive calendar features deliberately.
            if "datetime" not in flags:
                flags.append("datetime")
            if missing_rate > 0:
                impute = "forward_fill"
                reasons.append(f"{missing_rate:.1%} missing -> forward fill (time-ordered)")
            reasons.append("datetime left untransformed — derive calendar features "
                           "(year/month/dayofweek) explicitly if needed")
            columns[name] = {
                "dtype": str(s.dtype), "missing_rate": missing_rate, "n_unique": n_unique,
                "outlier_rate": qstat.get("outlier_rate"), "skew": pstat.get("skew"),
                "recommended_impute": impute, "recommended_scale": None,
                "recommended_encode": None, "flags": flags,
                "rationale": "; ".join(reasons),
            }
            continue

        if missing_rate > 0:
            impute = "median" if is_numeric else "mode"
            reasons.append(f"{missing_rate:.1%} missing -> {impute}")

        if is_numeric:
            skew = float(pstat.get("skew", 0.0) or 0.0)
            outlier_rate = float(qstat.get("outlier_rate") or 0.0)
            col_min = pstat.get("min", 0.0)
            if abs(skew) > 2 and col_min is not None and col_min >= 0:
                scale = "log1p"
                reasons.append(f"skew {skew:.2f} with non-negative values -> log1p")
            elif outlier_rate > 0.05:
                scale = "robust"
                reasons.append(f"{outlier_rate:.1%} outliers -> robust scaling")
            else:
                scale = "standard"
                reasons.append("well-behaved -> standard scaling")
        else:
            if n_unique <= 10:
                encode = "onehot"
                reasons.append(f"{n_unique} categories -> one-hot")
            elif n_unique <= 50:
                encode = "frequency"
                reasons.append(f"{n_unique} categories -> frequency encoding")
            else:
                encode = "target" if target_col else "frequency"
                if "high_cardinality" not in flags:
                    flags.append("high_cardinality")
                reasons.append(f"{n_unique} categories -> {encode} encoding")

        if target_col is not None and name == str(target_col):
            impute = None   # never impute a label; modelling drops unlabelled rows
            scale = None
            encode = None
            reasons = ["declared target column — left untransformed"]

        columns[name] = {
            "dtype": str(s.dtype), "missing_rate": missing_rate, "n_unique": n_unique,
            "outlier_rate": qstat.get("outlier_rate"), "skew": pstat.get("skew"),
            "recommended_impute": impute, "recommended_scale": scale,
            "recommended_encode": encode, "flags": flags,
            "rationale": "; ".join(reasons) if reasons else "no transformation needed",
        }

    if ml_intent and split is None:
        split = gads_recommend_split(df, profile, quality, target_col)
    if split is not None and split.get("applies_to") is None:
        split["applies_to"] = source_file

    manifest = {
        "schema_version": "1.0",
        "generated_by": "gads_recommend_transformations",
        "target_column": str(target_col) if target_col is not None else None,
        "split": split,
        "files": {
            source_file: {
                "n_rows": profile["n_rows"], "n_cols": profile["n_cols"],
                "missing_cell_rate": profile["missing_cell_rate"],
                "columns": columns,
            }
        },
    }

    if merge:
        import os as _os_m
        if _os_m.path.exists(write_path):
            try:
                with open(write_path) as _fm:
                    _prev = json.load(_fm)
                _files = dict(_prev.get("files") or {})
                _files.update(manifest["files"])
                manifest["files"] = _files
                if manifest.get("split") is None:
                    manifest["split"] = _prev.get("split")
                if manifest.get("target_column") is None:
                    manifest["target_column"] = _prev.get("target_column")
            except (ValueError, OSError):
                pass
    with open(write_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    n_drop = sum(1 for c in columns.values() if c["recommended_impute"] == "drop_column")
    print(f"  [EDA] Wrote {write_path}: {len(columns)} columns, {n_drop} marked for drop, "
          f"split={(split or {}).get('method', 'none')}")
    return manifest


def gads_write_transformation_manifest(decisions, df=None, target_column=None, split=None,
                                       source_file="dataset", profile=None, quality=None,
                                       write_path="eda_transformations.meta.json", merge=False):
    """Serialize per-column transformation DECISIONS into the canonical manifest.

    The split of labour that matters: choosing a strategy per column is judgment and stays
    with the model; producing the exact on-disk schema is invariant and belongs here. A
    cloud model asked to emit the schema by hand invented its own key names (`impute`
    instead of `recommended_impute`, `strategy`/`train_fraction` instead of
    `method`/`ratios`) and then never wrote the file at all — which is precisely the class
    of failure a native removes.

    `decisions` maps column name -> dict with any of impute / scale / encode / rationale /
    flags (the `recommended_` prefix is optional). Unknown vocabulary values raise, loudly,
    rather than producing a manifest the applier will reject later. Measured statistics are
    filled in from `profile` / `quality` / `df` when available.

    `merge=True` (several files, e.g. the relational EDA recipe: one call per table) keeps
    the other files' entries already in `write_path` and replaces only `source_file`'s; a
    split is kept unless this call supplies one. The default overwrites, as before.
    """
    import json

    # Defined INSIDE the function on purpose: natives are injected by
    # `inspect.getsource`, and the opt-in fallback path injects the function ALONE
    # (NATIVE_SOURCE[name]), without any module-level constants. Referencing a module
    # global here worked under the always-on preamble and NameError'd under the
    # fallback — i.e. it broke in exactly the state the fallback exists for.
    _GADS_IMPUTE_VALUES = ("median", "mean", "mode", "constant", "forward_fill",
                           "drop_rows", "drop_column", None)
    _GADS_SCALE_VALUES = ("standard", "minmax", "robust", "log1p", "quantile_normal", None)
    _GADS_ENCODE_VALUES = ("onehot", "ordinal", "target", "frequency", None)

    # The profiling helpers are fallback-only, so they may not be defined in the kernel.
    # Their absence only costs the enrichment statistics — never the manifest itself.
    try:
        if df is not None and profile is None:
            profile = gads_profile_dataframe(df)
        if df is not None and quality is None:
            quality = gads_assess_quality(df, profile)
    except NameError:
        pass
    pcols = (profile or {}).get("columns", {})
    qcols = (quality or {}).get("columns", {})

    def _pick(d, *names):
        for n in names:
            if n in d and d[n] is not None:
                return d[n]
        return None

    columns = {}
    for name, raw in (decisions or {}).items():
        name = str(name)
        if not isinstance(raw, dict):
            raise ValueError(f"decisions['{name}'] must be a dict, got {type(raw).__name__}")
        impute = _pick(raw, "recommended_impute", "impute")
        scale = _pick(raw, "recommended_scale", "scale")
        encode = _pick(raw, "recommended_encode", "encode")
        for label, val, allowed in (("impute", impute, _GADS_IMPUTE_VALUES),
                                    ("scale", scale, _GADS_SCALE_VALUES),
                                    ("encode", encode, _GADS_ENCODE_VALUES)):
            if val not in allowed:
                raise ValueError(
                    f"column '{name}': {label}={val!r} is not one of "
                    f"{[a for a in allowed if a is not None]} (or null)")
        p = pcols.get(name, {})
        q = qcols.get(name, {})
        flags = _pick(raw, "flags", "quality_flags") or q.get("flags") or []
        columns[name] = {
            "dtype": str(_pick(raw, "dtype", "type") or p.get("dtype", "unknown")),
            "missing_rate": p.get("missing_rate"),
            "n_unique": p.get("n_unique"),
            "outlier_rate": q.get("outlier_rate"),
            "skew": p.get("skew"),
            "recommended_impute": impute,
            "recommended_scale": scale,
            "recommended_encode": encode,
            "flags": list(flags),
            "rationale": str(raw.get("rationale") or ""),
        }

    # Accept the obvious aliases for the split block rather than failing on wording.
    norm_split = None
    if split:
        method = _pick(split, "method", "strategy") or "random"
        ratios = split.get("ratios")
        if not ratios:
            ratios = {
                "train": float(_pick(split, "train_fraction", "train") or 0.7),
                "val": float(_pick(split, "validation_fraction", "val", "valid_fraction") or 0.15),
                "test": float(_pick(split, "test_fraction", "test") or 0.15),
            }
        norm_split = {
            "applies_to": split.get("applies_to") or source_file,
            "method": method,
            "ratios": ratios,
            "stratify_by": _pick(split, "stratify_by", "stratify_on"),
            "group_by": _pick(split, "group_by", "group_on", "group_column", "group_col"),
            "time_column": _pick(split, "time_column", "time_col"),
            "random_state": int(split.get("random_state", 42)),
            "rationale": str(split.get("rationale") or ""),
        }
        # A generic "column" (the EDA recipe asks for "the relevant column") is the key of
        # whichever method was chosen; dropping it left a grouped split with no group column.
        generic = _pick(split, "column", "key", "by")
        if generic is not None:
            slot = {"grouped": "group_by", "time_ordered": "time_column",
                    "stratified": "stratify_by"}.get(method)
            if slot and not norm_split[slot]:
                norm_split[slot] = generic
        if method == "stratified" and not norm_split["stratify_by"]:
            norm_split["stratify_by"] = target_column
        valid = ("time_ordered", "grouped", "stratified", "random")
        if method not in valid:
            raise ValueError(f"split method {method!r} is not one of {list(valid)}")
        # A split that names no key cannot be followed: refuse it HERE, in the stage that
        # decided it, not in a later stage that has to guess the column.
        if method == "grouped" and not norm_split["group_by"]:
            raise ValueError("split method 'grouped' needs the group column: set "
                             "split['group_by'] (or 'group_on'/'group_column') to the repeated-entity column")
        if method == "time_ordered" and not norm_split["time_column"]:
            raise ValueError("split method 'time_ordered' needs the time column: set "
                             "split['time_column'] (or 'time_col')")

    manifest = {
        "schema_version": "1.0",
        "generated_by": "gads_write_transformation_manifest",
        "target_column": str(target_column) if target_column else None,
        "split": norm_split,
        "files": {
            source_file: {
                "n_rows": (profile or {}).get("n_rows"),
                "n_cols": (profile or {}).get("n_cols"),
                "missing_cell_rate": (profile or {}).get("missing_cell_rate"),
                "columns": columns,
            }
        },
    }
    # The target's own state, measured: a later modelling stage drops unlabelled rows and
    # must decide about unexpected labels; the EDA is where a reader should first see both.
    if df is not None and target_column is not None and str(target_column) in getattr(df, "columns", []):
        _t = df[str(target_column)]
        _n_miss = int(_t.isna().sum())
        _vc = _t.dropna().value_counts()
        manifest["target_profile"] = {
            "n_missing": _n_miss,
            "missing_rate": round(_n_miss / max(len(_t), 1), 4),
            "n_classes": int(len(_vc)) if len(_vc) <= 50 else None,
            "class_counts": ({str(k): int(v) for k, v in _vc.items()} if len(_vc) <= 50 else None),
        }
        if _n_miss:
            print(f"  [EDA] Target '{target_column}': {_n_miss:,} missing "
                  f"({_n_miss / max(len(_t), 1):.1%}); a modelling stage will drop these rows.")
        if len(_vc) <= 50:
            print(f"  [EDA] Target '{target_column}' values: "
                  f"{manifest['target_profile']['class_counts']}")
    if merge:
        import os as _os_m
        if _os_m.path.exists(write_path):
            try:
                with open(write_path) as _fm:
                    _prev = json.load(_fm)
                _files = dict(_prev.get("files") or {})
                _files.update(manifest["files"])
                manifest["files"] = _files
                if manifest.get("split") is None:
                    manifest["split"] = _prev.get("split")
                if manifest.get("target_column") is None:
                    manifest["target_column"] = _prev.get("target_column")
            except (ValueError, OSError):
                pass
    with open(write_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"  [EDA] Wrote {write_path}: {len(columns)} columns, "
          f"split={(norm_split or {}).get('method', 'none')}")
    return manifest


def gads_apply_transformations(df, manifest, source_file=None, apply_flags=True,
                               reuse_params_from=None,
                               provenance_path="transformation_provenance.meta.json",
                               out_prefix="transformed"):
    """Apply a transformation manifest deterministically.

    THE ORDER IS THE POINT. When the manifest carries a `split` block, this splits FIRST,
    fits every imputer/scaler/encoder on the TRAINING partition only, then applies those
    fitted parameters to train, val and test. Fitting before splitting would leak held-out
    statistics (the median, the category map, the scaler centre would all have seen the
    test rows) — which is exactly the mistake this native exists to make impossible.

    Fitted values are written to `provenance_path`, so a later call can pass
    `reuse_params_from=<that file>` to transform another file with identical parameters
    instead of refitting.

    `apply_flags=True` (default) drops columns flagged `drop_suggested`; every drop is
    recorded with its causing flag. Returns a dict of counts and the written paths.
    """
    import json
    import numpy as np
    import pandas as pd

    # Defined INSIDE the function on purpose: natives are injected by
    # `inspect.getsource`, and the opt-in fallback path injects the function ALONE
    # (NATIVE_SOURCE[name]), without any module-level constants. Referencing a module
    # global here worked under the always-on preamble and NameError'd under the
    # fallback — i.e. it broke in exactly the state the fallback exists for.
    _GADS_IMPUTE_VALUES = ("median", "mean", "mode", "constant", "forward_fill",
                           "drop_rows", "drop_column", None)
    _GADS_SCALE_VALUES = ("standard", "minmax", "robust", "log1p", "quantile_normal", None)
    _GADS_ENCODE_VALUES = ("onehot", "ordinal", "target", "frequency", None)

    if isinstance(manifest, str):
        with open(manifest) as f:
            manifest = json.load(f)

    files = manifest.get("files") or {}
    # The target is never transformed (no imputation: a filled label is a made-up label),
    # whatever its column entry recommends.
    _target = manifest.get("target_column")
    if source_file is None:
        source_file = next(iter(files), None)
    spec = files.get(source_file) or {}
    col_specs = spec.get("columns") or {}
    if not col_specs:
        raise ValueError(f"manifest has no column spec for '{source_file}' "
                         f"(available: {list(files)})")

    for name, cs in col_specs.items():
        if cs.get("recommended_impute") not in _GADS_IMPUTE_VALUES:
            raise ValueError(f"{name}: bad recommended_impute {cs.get('recommended_impute')!r}")
        if cs.get("recommended_scale") not in _GADS_SCALE_VALUES:
            raise ValueError(f"{name}: bad recommended_scale {cs.get('recommended_scale')!r}")
        if cs.get("recommended_encode") not in _GADS_ENCODE_VALUES:
            raise ValueError(f"{name}: bad recommended_encode {cs.get('recommended_encode')!r}")

    params = {}
    if reuse_params_from:
        with open(reuse_params_from) as f:
            params = (json.load(f) or {}).get("fitted_params", {})
        print(f"  [EDA] Reusing fitted parameters from {reuse_params_from}")

    # Columns the split depends on must survive the drop pass — dropping the time column
    # of a time-ordered split would silently degrade it to "first N rows in whatever order
    # they happen to be", which looks like it worked and is not reproducible.
    _split = manifest.get("split") or {}
    split_columns = {_split.get(k) for k in ("time_column", "group_by", "stratify_by")}
    split_columns.discard(None)

    work = df.copy()
    dropped = []
    if apply_flags:
        for name, cs in col_specs.items():
            if name not in work.columns or name in split_columns:
                continue
            flags = cs.get("flags") or []
            if "drop_suggested" in flags or cs.get("recommended_impute") == "drop_column":
                cause = ", ".join(f for f in flags if f != "drop_suggested") or "drop_column"
                dropped.append({"column": name, "cause": cause})
                work = work.drop(columns=[name])
        for d in dropped:
            print(f"  [EDA] Dropped `{d['column']}` ({d['cause']})")

    # ---- split FIRST (leakage guard) -------------------------------------------------
    split = manifest.get("split")
    partitions = {}
    if split:
        method = split.get("method", "random")
        ratios = split.get("ratios") or {"train": 0.7, "val": 0.15, "test": 0.15}
        rs = int(split.get("random_state", 42))
        n = len(work)
        if method == "time_ordered":
            tcol = split.get("time_column")
            if tcol not in work.columns:
                raise ValueError(
                    f"time_ordered split needs `{tcol}`, which is not in the data. "
                    f"Refusing to fall back to row order — that would silently produce a "
                    f"non-chronological split that still looks correct.")
            ordered = work.sort_values(tcol)
            i_tr = int(n * ratios.get("train", 0.7))
            i_va = i_tr + int(n * ratios.get("val", 0.0))
            partitions = {"train": ordered.iloc[:i_tr], "val": ordered.iloc[i_tr:i_va],
                          "test": ordered.iloc[i_va:]}
        elif method == "grouped":
            gcol = split.get("group_by")
            if not gcol:
                raise ValueError(
                    "the manifest's split is 'grouped' but names no group column "
                    "(split['group_by'] is empty): the EDA that wrote it must name one; re-run "
                    "that EDA stage.")
            if gcol not in work.columns:
                raise ValueError(
                    f"grouped split needs `{gcol}`, which is not in the data. Refusing to "
                    f"fall back to a random split — the same entity would land in both "
                    f"train and test.")
            groups = pd.Series(work[gcol].unique())
            groups = groups.sample(frac=1.0, random_state=rs)
            g_tr = int(len(groups) * ratios.get("train", 0.7))
            g_va = g_tr + int(len(groups) * ratios.get("val", 0.0))
            s_tr, s_va = set(groups[:g_tr]), set(groups[g_tr:g_va])
            partitions = {
                "train": work[work[gcol].isin(s_tr)],
                "val": work[work[gcol].isin(s_va)],
                "test": work[~work[gcol].isin(s_tr | s_va)],
            }
        elif method == "stratified":
            scol = split.get("stratify_by")
            if scol not in work.columns:
                raise ValueError(
                    f"stratified split needs `{scol}`, which is not in the data. Refusing "
                    f"to fall back to a random split — a minority class could be starved "
                    f"out of a partition without any warning.")
            shuffled = work.sample(frac=1.0, random_state=rs)
            tr_parts, va_parts, te_parts = [], [], []
            for _, grp in shuffled.groupby(scol, dropna=False):
                m = len(grp)
                i_tr = int(m * ratios.get("train", 0.7))
                i_va = i_tr + int(m * ratios.get("val", 0.0))
                tr_parts.append(grp.iloc[:i_tr])
                va_parts.append(grp.iloc[i_tr:i_va])
                te_parts.append(grp.iloc[i_va:])
            partitions = {"train": pd.concat(tr_parts), "val": pd.concat(va_parts),
                          "test": pd.concat(te_parts)}
        else:
            shuffled = work.sample(frac=1.0, random_state=rs)
            i_tr = int(n * ratios.get("train", 0.7))
            i_va = i_tr + int(n * ratios.get("val", 0.0))
            partitions = {"train": shuffled.iloc[:i_tr], "val": shuffled.iloc[i_tr:i_va],
                          "test": shuffled.iloc[i_va:]}
        partitions = {k: v for k, v in partitions.items() if len(v)}
        print("  [EDA] Split (" + str(split.get("method")) + "): "
              + ", ".join(f"{k}={len(v):,}" for k, v in partitions.items()))
    else:
        partitions = {"all": work}

    fit_key = "train" if "train" in partitions else next(iter(partitions))
    fit_df = partitions[fit_key]

    # ---- fit on the training partition only ------------------------------------------
    if not params:
        params = {}
        for name, cs in col_specs.items():
            if name not in fit_df.columns or name == _target:
                continue
            s = fit_df[name]
            p = {}
            imp = cs.get("recommended_impute")
            if imp == "median":
                p["impute_value"] = float(s.median()) if s.notna().any() else 0.0
            elif imp == "mean":
                p["impute_value"] = float(s.mean()) if s.notna().any() else 0.0
            elif imp == "mode":
                m = s.mode(dropna=True)
                p["impute_value"] = (m.iloc[0] if len(m) else "")
            elif imp == "constant":
                p["impute_value"] = 0
            sc = cs.get("recommended_scale")
            clean = s.dropna()
            if sc == "standard" and len(clean):
                p["center"], p["spread"] = float(clean.mean()), float(clean.std() or 1.0)
            elif sc == "minmax" and len(clean):
                p["min"], p["max"] = float(clean.min()), float(clean.max())
            elif sc == "robust" and len(clean):
                q1, q3 = float(clean.quantile(0.25)), float(clean.quantile(0.75))
                p["center"], p["spread"] = float(clean.median()), float((q3 - q1) or 1.0)
            enc = cs.get("recommended_encode")
            if enc == "frequency" and len(clean):
                p["freq_map"] = {str(k): float(v) for k, v in
                                 clean.value_counts(normalize=True).items()}
            elif enc == "ordinal" and len(clean):
                p["ordinal_map"] = {str(v): i for i, v in enumerate(sorted(clean.unique().tolist()))}
            elif enc == "onehot" and len(clean):
                p["categories"] = [str(v) for v in sorted(clean.unique().tolist())]
            if p:
                params[name] = p

    # ---- apply the SAME fitted parameters to every partition -------------------------
    def _apply(frame):
        out = frame.copy()
        for name, cs in col_specs.items():
            if name not in out.columns or name == _target:
                continue
            p = params.get(name, {})
            imp = cs.get("recommended_impute")
            if imp == "drop_rows":
                out = out[out[name].notna()]
            elif imp == "forward_fill":
                out[name] = out[name].ffill()
            elif imp in ("median", "mean", "mode", "constant") and "impute_value" in p:
                out[name] = out[name].fillna(p["impute_value"])
            sc = cs.get("recommended_scale")
            if sc == "log1p":
                out[name] = np.log1p(out[name].clip(lower=0))
            elif sc in ("standard", "robust") and "center" in p:
                out[name] = (out[name] - p["center"]) / (p["spread"] or 1.0)
            elif sc == "minmax" and "min" in p:
                rng = (p["max"] - p["min"]) or 1.0
                out[name] = (out[name] - p["min"]) / rng
            enc = cs.get("recommended_encode")
            if enc == "frequency" and "freq_map" in p:
                out[name] = out[name].astype(str).map(p["freq_map"]).fillna(0.0)
            elif enc == "ordinal" and "ordinal_map" in p:
                out[name] = out[name].astype(str).map(p["ordinal_map"]).fillna(-1).astype(int)
            elif enc == "onehot" and "categories" in p:
                for cat in p["categories"]:
                    out[f"{name}__{cat}"] = (out[name].astype(str) == cat).astype(int)
                out = out.drop(columns=[name])
        return out

    written = {}
    n_rows_out = 0
    n_cols_out = 0
    for part, frame in partitions.items():
        transformed = _apply(frame)
        n_cols_out = int(transformed.shape[1])   # post-transform (one-hot expands columns)
        suffix = "" if part == "all" else f"_{part}"
        path = f"{out_prefix}{suffix}.parquet"
        try:
            transformed.to_parquet(path, index=False)
        except Exception:
            path = f"{out_prefix}{suffix}.csv"
            transformed.to_csv(path, index=False)
        written[part] = path
        n_rows_out += len(transformed)
        print(f"  [EDA] Wrote {path} ({len(transformed):,} rows x {transformed.shape[1]} cols)")

    provenance = {
        "schema_version": "1.0",
        "source_file": source_file,
        "manifest_schema_version": manifest.get("schema_version"),
        "apply_flags": bool(apply_flags),
        "columns_dropped": dropped,
        "split": split,
        "fit_partition": fit_key,
        "fitted_params": params,
        "outputs": written,
    }
    with open(provenance_path, "w") as f:
        json.dump(provenance, f, indent=2, default=str)
    print(f"  [EDA] Wrote {provenance_path} "
          f"(fitted on '{fit_key}', {len(params)} column parameter set(s))")

    return {
        "n_rows_in": int(len(df)),
        "n_rows_out": int(n_rows_out),
        "n_cols_in": int(df.shape[1]),
        "n_cols_out": n_cols_out,
        "columns_dropped": [d["column"] for d in dropped],
        "columns_transformed": len([c for c in col_specs
                                    if c not in [d["column"] for d in dropped]]),
        "outputs": written,
        "provenance_path": provenance_path,
        "n_train_rows": int(len(partitions.get("train", []))) if split else None,
        "n_test_rows": int(len(partitions.get("test", []))) if split else None,
    }


def gads_eda_summary(profile=None, quality=None, manifest=None,
                     write_path="eda_summary.md"):
    """Deterministic EDA narrative — the fallback for the reporting node, which is a
    documented local-model failure mode. Writes Markdown and returns the text."""
    lines = []
    if profile:
        lines.append(f"# Exploratory Data Analysis\n")
        lines.append(f"The dataset has **{profile['n_rows']:,} rows** and "
                     f"**{profile['n_cols']} columns**, with an overall missing-cell rate of "
                     f"**{profile['missing_cell_rate']:.2%}**.\n")
    if quality:
        lines.append(f"## Data quality\n")
        lines.append(f"- Duplicate rows: **{quality['duplicate_rows']:,}**")
        lines.append(f"- Columns carrying a quality flag: **{quality['n_flagged_columns']}**")
        by_flag = {}
        for col, q in (quality.get("columns") or {}).items():
            for f in q.get("flags", []):
                by_flag.setdefault(f, []).append(col)
        for flag, cols in sorted(by_flag.items()):
            lines.append(f"- `{flag}`: {', '.join('`%s`' % c for c in cols[:8])}"
                         + (f" (+{len(cols) - 8} more)" if len(cols) > 8 else ""))
        lines.append("")
    if manifest:
        split = manifest.get("split")
        if split:
            lines.append("## Recommended split\n")
            lines.append(f"**{split.get('method')}** — {split.get('rationale', '')}\n")
        lines.append("## Recommended transformations\n")
        lines.append("| column | impute | scale | encode | flags |")
        lines.append("|---|---|---|---|---|")
        for fname, fspec in (manifest.get("files") or {}).items():
            for col, cs in (fspec.get("columns") or {}).items():
                lines.append(
                    f"| `{col}` | {cs.get('recommended_impute') or '—'} | "
                    f"{cs.get('recommended_scale') or '—'} | "
                    f"{cs.get('recommended_encode') or '—'} | "
                    f"{', '.join(cs.get('flags') or []) or '—'} |")
        lines.append("")
    text = "\n".join(lines)
    with open(write_path, "w") as f:
        f.write(text)
    print(f"  [EDA] Wrote {write_path} ({len(text)} chars)")
    return text


def gads_parse_dates(s, dayfirst=None, min_year=1900, max_year=2100):
    """Parse a date column that mixes representations, and report what it found.

    A correctness primitive for a general class of problem: one column holding ISO dates,
    slash/dot/dash dates in day-month or month-day order, dates with month names, compact
    YYYYMMDD, and Unix timestamps in s/ms/us/ns. `pd.to_datetime` with one `format=`
    fails on such a column, and without one it guesses per value and silently swaps day
    and month. Each value is classified and parsed by its own representation:

    - numbers: Unix epoch, unit chosen by magnitude (10 digits s, 13 ms, 16 us, 19 ns),
      or YYYYMMDD for 8 digits; kept only if the year lies in [min_year, max_year];
    - ISO 8601 (year first): parsed as ISO;
    - numeric day/month/year with / . or - : the order is decided for the WHOLE column
      from evidence (a first part > 12 means day first, a second part > 12 means month
      first). Without evidence `dayfirst` decides (default month first) and the order is
      reported as "ambiguous"; with evidence both ways it is reported as "conflicting"
      and each value with a part > 12 follows its own evidence;
    - anything else (month names, free text): pandas' per-value parser.
    Time-zone-aware values are converted to UTC and made naive.

    Returns (parsed, report): a datetime64 Series on the input's index (NaT where a value
    could not be parsed; the input is not modified) and a dict with n_values, n_parsed,
    n_unparseable, unparseable_examples, formats {representation: count},
    day_month_order (day_first / month_first / ambiguous / conflicting / None),
    n_ambiguous_order, n_tz_converted, n_out_of_range (parsed but outside the year range,
    kept), min, max.
    """
    import re
    import warnings
    import pandas as pd

    s = pd.Series(s)
    if pd.api.types.is_datetime64_any_dtype(s):
        out = s.dt.tz_convert("UTC").dt.tz_localize(None) if getattr(s.dt, "tz", None) else s
        vals = out.dropna()
        return out, {"n_values": int(len(vals)), "n_parsed": int(len(vals)), "n_unparseable": 0,
                     "unparseable_examples": [], "formats": {"datetime": int(len(vals))},
                     "day_month_order": None, "n_ambiguous_order": 0, "n_tz_converted": 0,
                     "n_out_of_range": int(((vals.dt.year < min_year) | (vals.dt.year > max_year)).sum()),
                     "min": str(vals.min()) if len(vals) else None,
                     "max": str(vals.max()) if len(vals) else None}

    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    raw = s.where(s.notna())
    txt = raw.dropna().astype(str).str.strip()
    txt = txt[txt != ""]
    # Floats read from CSV ("1704067200.0") are still integers.
    txt = txt.str.replace(r"^(\d+)\.0+$", r"\1", regex=True)
    formats, n_tz = {}, 0

    def _naive(p):
        nonlocal n_tz
        if getattr(p.dt, "tz", None) is not None:
            n_tz += int(p.notna().sum())
            p = p.dt.tz_convert("UTC").dt.tz_localize(None)
        return p.astype("datetime64[ns]")

    def _put(mask, parsed, name):
        parsed = _naive(parsed)
        ok = parsed.notna()
        if ok.any():
            out.loc[parsed.index[ok]] = parsed[ok]
            formats[name] = formats.get(name, 0) + int(ok.sum())
        return mask

    def _iso(t):
        # Naive and offset-carrying values cannot share one to_datetime call.
        aware = t.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True)
        res = pd.Series(pd.NaT, index=t.index, dtype="datetime64[ns]")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if (~aware).any():
                res[~aware] = pd.to_datetime(t[~aware], format="ISO8601", errors="coerce")
            if aware.any():
                pa = pd.to_datetime(t[aware], format="ISO8601", errors="coerce", utc=True)
                nonlocal n_tz
                n_tz += int(pa.notna().sum())
                res[aware] = pa.dt.tz_localize(None)
        return res

    done = pd.Series(False, index=txt.index)

    # 1. numbers: epoch by magnitude, or YYYYMMDD
    num = txt.str.fullmatch(r"-?\d+")
    if num.any():
        digits = txt[num].str.lstrip("-").str.len()
        for n_dig, unit in ((8, None), (9, "s"), (10, "s"), (12, "ms"), (13, "ms"),
                            (15, "us"), (16, "us"), (18, "ns"), (19, "ns")):
            idx = digits.index[digits == n_dig]
            if not len(idx):
                continue
            if unit is None:
                p = pd.to_datetime(txt[idx], format="%Y%m%d", errors="coerce")
                name = "yyyymmdd"
            else:
                p = pd.to_datetime(pd.to_numeric(txt[idx]), unit=unit, errors="coerce")
                name = f"epoch_{unit}"
            p = p.where((p.dt.year >= min_year) & (p.dt.year <= max_year))
            _put(idx, p, name)
            done[idx[p.notna().to_numpy()]] = True

    # 2. ISO 8601, year first
    iso = ~done & txt.str.match(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}([ T]|$)")
    if iso.any():
        p = _iso(txt[iso].str.replace(r"^(\d{4})[/.](\d{1,2})[/.]", r"\1-\2-", regex=True))
        _put(iso, p, "iso8601")
        done[iso[iso].index[p.notna().to_numpy()]] = True

    # 3. numeric day/month/year: decide the order for the column
    dmy_re = r"^(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2}|\d{4})(?:[ T](.*))?$"
    dmy = ~done & txt.str.match(dmy_re)
    order, n_amb = None, 0
    if dmy.any():
        parts = txt[dmy].str.extract(dmy_re)
        a, b = parts[0].astype(int), parts[1].astype(int)
        day_ev, mon_ev = bool((a > 12).any()), bool((b > 12).any())
        if day_ev and mon_ev:
            order = "conflicting"
        elif day_ev:
            order = "day_first"
        elif mon_ev:
            order = "month_first"
        else:
            order = "ambiguous"
        col_dayfirst = (order == "day_first") or (order in ("ambiguous", "conflicting") and bool(dayfirst))
        per_value_dayfirst = pd.Series(col_dayfirst, index=parts.index)
        if order == "conflicting":
            per_value_dayfirst[a > 12] = True
            per_value_dayfirst[b > 12] = False
        n_amb = int(((a <= 12) & (b <= 12) & (a != b)).sum()) if order in ("ambiguous", "conflicting") else 0
        for df_flag in (True, False):
            idx = per_value_dayfirst.index[per_value_dayfirst == df_flag]
            if not len(idx):
                continue
            d = parts.loc[idx, 0] if df_flag else parts.loc[idx, 1]
            m = parts.loc[idx, 1] if df_flag else parts.loc[idx, 0]
            y = parts.loc[idx, 2].where(parts.loc[idx, 2].str.len() == 4,
                                         ("20" + parts.loc[idx, 2]).where(parts.loc[idx, 2].astype(int) < 70,
                                                                          "19" + parts.loc[idx, 2]))
            rest = parts.loc[idx, 3].fillna("")
            iso_txt = y + "-" + m.str.zfill(2) + "-" + d.str.zfill(2) + rest.where(rest == "", " " + rest)
            p = _iso(iso_txt)
            _put(idx, p, "day_first" if df_flag else "month_first")
            done[idx[p.notna().to_numpy()]] = True

    # 4. everything else: month names, free text
    rest_idx = done.index[~done]
    if len(rest_idx):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                p = pd.to_datetime(txt[rest_idx], format="mixed", errors="coerce",
                                   dayfirst=bool(dayfirst))
            except Exception:
                p = pd.Series([pd.to_datetime(v, errors="coerce") for v in txt[rest_idx]],
                              index=rest_idx)
            if p.dtype == object:  # mixed offsets
                p = pd.to_datetime(txt[rest_idx], format="mixed", errors="coerce", utc=True)
        _put(rest_idx, p, "other")
        done[rest_idx[p.notna().to_numpy()]] = True

    vals = out.loc[txt.index].dropna()
    bad = txt[~done]
    n_oor = int(((vals.dt.year < min_year) | (vals.dt.year > max_year)).sum())
    report = {
        "n_values": int(len(txt)),
        "n_parsed": int(done.sum()),
        "n_unparseable": int((~done).sum()),
        "unparseable_examples": bad.unique()[:5].tolist(),
        "formats": formats,
        "day_month_order": order,
        "n_ambiguous_order": n_amb,
        "n_tz_converted": n_tz,
        "n_out_of_range": n_oor,
        "min": str(vals.min()) if len(vals) else None,
        "max": str(vals.max()) if len(vals) else None,
    }
    print(f"  [Dates] {getattr(s, 'name', '') or 'column'}: {report['n_parsed']}/{report['n_values']} parsed, "
          f"formats={formats}, order={order}, unparseable={report['n_unparseable']}")
    return out, report


def gads_follow_manifest(manifest_path, target_column=None, task="classification",
                         test_size=0.2, random_state=42, keep_classes=None):
    """Follow an earlier EDA's transformation manifest to get modelling partitions.

    The correctness primitive behind "follow the EDA" (approach_docs/042): a later stage
    must apply the EDA's per-column decisions with the leakage-safe order (split first,
    fit on train only) instead of re-deciding them. This:

    1. reads the manifest; picks its source file (the only one, or the one whose columns
       include the target when it describes several tables) and loads it from the
       workspace (or `upstream/`);
    2. if the manifest recommends no split, adds one (stratified on the target for
       classification, random otherwise; `test_size`, `random_state`) so nothing is ever
       fitted on rows that are later used for testing;
    3. calls gads_apply_transformations, which writes transformed_<partition>.parquet;
    4. returns the partitions as X/y.

    The target is `target_column`, else the spec's `target_column` bound in the kernel,
    else the manifest's.

    The TARGET is made consistent here, once, for every later step (baseline, audit, curves):
    - rows whose target is missing are dropped before the split (an unlabelled row can
      neither train nor be scored) and counted;
    - `keep_classes=[a, b, ...]` keeps only those target labels (rows with any other label
      are dropped and counted);
    - when the run's task (`task_type` bound in the kernel) is classification.binary, the
      remaining target must have exactly 2 classes, else it raises GadsInfeasible (a
      ValueError) with the class counts: an extra code (e.g. -1 for "indeterminate") is a
      decision, never merged silently, and the run stops with that statement.

    Returns dict: X_train, y_train, X_test, y_test, X_val, y_val (None without a val
    partition), X, y (train + test, for steps that want the whole modelling table),
    target_column, source_file, split, outputs, n_train_rows, n_features.
    """
    import json
    import os
    import pandas as pd

    with open(manifest_path) as f:
        manifest = json.load(f)
    files = manifest.get("files") or {}
    if not files:
        raise ValueError(f"{manifest_path} describes no files")
    # The stage's own spec wins (bound in the kernel as `target_column`), then the manifest.
    # An EDA without modelling intent (e.g. the relational one) records no target.
    target = (target_column or globals().get("target_column")
              or manifest.get("target_column"))

    def _find(name):
        for p in (name, os.path.join("upstream", name), os.path.basename(name)):
            if os.path.exists(p):
                return p
        return None

    def _read(path):
        if path.endswith(".parquet"):
            return pd.read_parquet(path)
        if path.endswith((".xlsx", ".xls")):
            return pd.read_excel(path)
        return pd.read_csv(path, sep="\t" if path.endswith(".tsv") else ",")

    source, df = None, None
    for name in files:
        path = _find(name)
        if path is None:
            continue
        frame = _read(path)
        if len(files) == 1 or (target and target in frame.columns):
            source, df = name, frame
            break
    if df is None:
        raise FileNotFoundError(
            f"none of the manifest's files {list(files)} (with target '{target}') is in the "
            "workspace")
    if not target or target not in df.columns:
        raise ValueError(f"target column '{target}' not in {source}; pass target_column=")

    n_rows0 = len(df)
    missing = df[target].isna()
    n_missing_target = int(missing.sum())
    if n_missing_target:
        df = df.loc[~missing].copy()
        print(f"  [EDA] Dropped {n_missing_target:,} of {n_rows0:,} rows with a missing target "
              f"'{target}' ({n_missing_target / max(n_rows0, 1):.1%}): unlabelled rows can "
              f"neither train nor be scored.")
    dropped_classes = {}
    # The user's decision, from the spec (`target_classes`, bound in the kernel), when the
    # step passes none: it must hold even when no model writes the call (approach_docs/045).
    if keep_classes is None and globals().get("target_classes") is not None:
        keep_classes = globals().get("target_classes")
        print(f"  [EDA] keep_classes={list(keep_classes)} from the spec's target_classes.")
    if keep_classes is not None:
        keep = list(keep_classes)
        keep_str = {str(k) for k in keep}
        mask = df[target].isin(keep) | df[target].astype(str).isin(keep_str)
        if not mask.any():
            raise ValueError(f"keep_classes={keep} matches no value of '{target}'; its values "
                             f"are {df[target].value_counts().to_dict()}")
        dropped_classes = {str(k): int(v) for k, v in df.loc[~mask, target].value_counts().items()}
        df = df.loc[mask].copy()
        if dropped_classes:
            print(f"  [EDA] keep_classes={keep}: dropped rows with other target labels "
                  f"{dropped_classes}.")
    is_clf = str(task).startswith("classif")
    run_task = str(globals().get("task_type") or "")
    class_counts = ({str(k): int(v) for k, v in df[target].value_counts().items()}
                    if is_clf else {})
    if is_clf and run_task == "classification.binary" and len(class_counts) != 2:
        # Infeasible as asked (approach_docs/045): retrying cannot change the data, so this
        # stops the run with a statement instead of being retried as a code error. The
        # tracing wrapper reports `gads_infeasible`; the message stays readable on its own.
        class GadsInfeasible(ValueError):
            """The data cannot satisfy the request as stated (approach_docs/045)."""
        n_cls = len(class_counts)
        evidence = {"target": target, "classes after dropping missing labels": class_counts,
                    "rows with a missing label (dropped)": n_missing_target}
        if dropped_classes:
            evidence["rows dropped by keep_classes"] = dropped_classes
        asked = f"binary classification (classification.binary) of `{target}`" + (
            ", as your spec's taxonomy states" if globals().get("task_type_source") == "spec"
            else "; GADS inferred this from the objective, it was not stated"
            if globals().get("task_type_source") == "router" else "")
        if n_cls > 2:
            top2 = sorted(class_counts, key=lambda k: -class_counts[k])[:2]
            n_other = sum(v for k, v in class_counts.items() if k not in top2)
            rec = {"code": "target_not_binary", "kind": "needs_decision",
                   "headline": f"the target `{target}` has {n_cls} classes, not 2",
                   "asked": asked, "evidence": evidence,
                   "why": ("a binary classifier needs exactly two classes, and which labels "
                           "form them is a decision about what the labels mean, which GADS "
                           "does not make for you."),
                   "options": [
                       f"Keep two classes and drop the rest: decide `target_classes: [{top2[0]}, "
                       f"{top2[1]}]` (the two most frequent; drops {n_other:,} rows with other "
                       f"labels; or name another pair) and relaunch with it: in the spec's "
                       f"frontmatter, or as the re-run's decision. The step then keeps only "
                       f"those labels (gads_follow_manifest keep_classes).",
                       f"Model all {n_cls} classes: relaunch as multiclass classification.",
                       "Merge a label into one of the classes: say which in the objective "
                       "(GADS never merges labels silently)."]}
        else:
            rec = {"code": "target_constant", "kind": "impossible",
                   "headline": f"the target `{target}` has {n_cls} class after dropping "
                               f"missing labels",
                   "asked": asked, "evidence": evidence,
                   "why": "a classifier needs at least two classes to learn from.",
                   "options": ["Check that the target column is the right one.",
                               "Use data in which both outcomes occur."]}
        err = GadsInfeasible(
            f"{rec['headline']}: {class_counts}. {rec['why']} Ways forward: "
            + " | ".join(rec["options"]))
        err.gads_infeasible = rec
        raise err

    if not manifest.get("split"):
        manifest["split"] = ({"method": "stratified", "stratify_by": target} if is_clf
                             else {"method": "random"})
        manifest["split"].update({"ratios": {"train": 1 - test_size, "val": 0.0, "test": test_size},
                                  "random_state": random_state})
        print(f"  [EDA] Manifest has no split: added {manifest['split']['method']} "
              f"{1 - test_size:.0%}/{test_size:.0%} split (random_state={random_state}).")

    # The applier leaves the manifest's target untouched; make that THIS target (an EDA
    # without one records null, and may still have scaling/encoding decisions for it).
    manifest["target_column"] = target
    result = gads_apply_transformations(df, manifest, source_file=source)
    outs = result["outputs"]

    def _xy(part):
        p = outs.get(part)
        if not p:
            return None, None
        frame = _read(p)
        if len(frame) == 0:
            return None, None
        return frame.drop(columns=[target]), frame[target]

    X_train, y_train = _xy("train")
    X_test, y_test = _xy("test")
    X_val, y_val = _xy("val")
    if X_train is None or X_test is None:
        raise ValueError(f"manifest split produced no train/test partitions: {list(outs)}")
    common = [c for c in X_train.columns if c in X_test.columns]
    X_train, X_test = X_train[common], X_test[common]
    if X_val is not None:
        X_val = X_val.reindex(columns=common)
    print(f"  [EDA] Following {manifest_path} ({source}): X_train={X_train.shape} "
          f"X_test={X_test.shape}" + (f" X_val={X_val.shape}" if X_val is not None else "")
          + f" target='{target}'")
    return {"X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test,
            "X_val": X_val, "y_val": y_val,
            "X": pd.concat([X_train, X_test]), "y": pd.concat([y_train, y_test]),
            "target_column": target, "source_file": source, "split": manifest["split"],
            "outputs": outs, "n_train_rows": int(len(X_train)),
            "n_features": int(X_train.shape[1]),
            "n_missing_target_dropped": n_missing_target, "dropped_classes": dropped_classes,
            "class_counts": class_counts}
