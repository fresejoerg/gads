"""
GADS Native Relational-EDA Nodes

Deterministic primitives for the `tabular_eda.relational.standard` recipe: EDA over a
set of related tables (several files sharing keys) rather than one DataFrame. They are
opt-in *fallbacks* — the model writes each node normally, so its capability stays
measured (approach_docs/019) — for the steps a weak model gets wrong in a way that
silently corrupts everything downstream:

- loading only the first file (the single-table recipe's `_fs[0]` glob did exactly that),
- joining a one-to-many child straight onto another table (row fan-out), or collapsing it
  with an unannounced dedupe (hosted run d9cc90c3 shrank subscriptions 385 -> 277),
- comparing keys that differ only in whitespace or case.

Annotation-free and self-contained (imports and helpers inside each function) so the
source injects verbatim. A native may call another registered native: the fallback
injector adds every native the fallback's source or call references.
"""


def gads_load_tables(directory=".", exclude_prefixes=("transformed", "gads_")):
    """Load EVERY tabular data file in `directory` into a dict {file name: DataFrame}.

    Full data, never sampled, read as-is (a price stored as "$20.00" stays a string so the
    quality step can see it). Files GADS itself writes are excluded by prefix.
    """
    import os
    import pandas as pd

    readers = {".csv": pd.read_csv, ".tsv": lambda p: pd.read_csv(p, sep="\t"),
               ".parquet": pd.read_parquet, ".feather": pd.read_feather,
               ".xlsx": pd.read_excel, ".xls": pd.read_excel}
    tables = {}
    for name in sorted(os.listdir(directory)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in readers or name.startswith(tuple(exclude_prefixes)):
            continue
        tables[name] = readers[ext.lower()](os.path.join(directory, name))
        print(f"  [RelEDA] Loaded {name}: {len(tables[name]):,} rows x "
              f"{tables[name].shape[1]} columns")
    if not tables:
        raise FileNotFoundError(f"no tabular data files found in {directory!r}")
    return tables


def gads_infer_relationships(tables, min_overlap=0.5):
    """Infer keys and foreign-key relationships between tables.

    A column is a candidate KEY of its table when it has no nulls and is unique. A column
    in another table is a FOREIGN KEY to it when at least `min_overlap` of its distinct
    values occur in the key (after trimming whitespace and ignoring case). For each
    relationship: cardinality (1:1 or 1:N from the parent's side), the child rows whose
    key has no parent (orphans), the parent keys never referenced, and how many child
    values match only after normalization (a key-format problem). Two child tables of the
    same parent are reported as `sibling` pairs: N:M through the parent, never to be
    joined to each other directly.
    """
    import pandas as pd

    def _norm(s):
        return s.dropna().astype(str).str.strip().str.upper()

    keys = {}
    for tname, t in tables.items():
        cand = []
        for col in t.columns:
            s = t[col]
            if len(s) and s.notna().all() and _norm(s).is_unique:
                cand.append(str(col))
        keys[tname] = cand

    relationships = []
    for ptable, pkeys in keys.items():
        for pkey in pkeys:
            pvals = set(_norm(tables[ptable][pkey]))
            if not pvals:
                continue
            for ctable, t in tables.items():
                if ctable == ptable:
                    continue
                for col in t.columns:
                    if str(col) in keys[ctable] and str(col) != pkey:
                        continue  # another table's own key, not a reference to this one
                    raw = t[col].dropna().astype(str)
                    if raw.empty:
                        continue
                    normed = raw.str.strip().str.upper()
                    distinct = set(normed)
                    overlap = len(distinct & pvals) / max(len(distinct), 1)
                    if overlap < min_overlap:
                        continue
                    if str(col) != pkey and overlap < 0.9:
                        continue  # different names need near-complete overlap
                    matched = normed.isin(pvals)
                    exact = raw.isin(set(tables[ptable][pkey].dropna().astype(str)))
                    child_unique = normed.is_unique and t[col].notna().all()
                    relationships.append({
                        "parent_table": ptable, "parent_key": pkey,
                        "child_table": ctable, "child_key": str(col),
                        "cardinality": "1:1" if child_unique else "1:N",
                        "child_rows": int(len(t)),
                        "n_child_orphans": int((~matched).sum() + t[col].isna().sum()),
                        "child_orphan_rate": round(float(((~matched).sum() + t[col].isna().sum())
                                                         / max(len(t), 1)), 6),
                        "n_parent_unreferenced": int(len(pvals - distinct)),
                        "n_format_mismatches": int((matched & ~exact).sum()),
                        "max_children_per_parent": int(normed[matched].value_counts().max())
                        if matched.any() else 0,
                    })

    # A 1:1 pair is found from both sides; keep one direction.
    seen, unique_rels = set(), []
    for r in relationships:
        pair = frozenset([(r["parent_table"], r["parent_key"]), (r["child_table"], r["child_key"])])
        if r["cardinality"] == "1:1" and pair in seen:
            continue
        seen.add(pair)
        unique_rels.append(r)
    relationships = unique_rels

    siblings = []
    by_parent = {}
    for r in relationships:
        if r["cardinality"] == "1:N":
            by_parent.setdefault((r["parent_table"], r["parent_key"]), []).append(r)
    for (ptable, pkey), rels in by_parent.items():
        for i in range(len(rels)):
            for j in range(i + 1, len(rels)):
                siblings.append({"via": f"{ptable}.{pkey}",
                                 "tables": [rels[i]["child_table"], rels[j]["child_table"]],
                                 "cardinality": "N:M",
                                 "note": "both are 1:N children of the same parent; join "
                                         "each to the parent, never to each other"})

    n_orphans = sum(r["n_child_orphans"] for r in relationships)
    for r in relationships:
        print(f"  [RelEDA] {r['parent_table']}.{r['parent_key']} -> "
              f"{r['child_table']}.{r['child_key']} ({r['cardinality']}, "
              f"{r['n_child_orphans']} orphan row(s), "
              f"{r['n_format_mismatches']} format mismatch(es))")
    return {"keys": keys, "relationships": relationships, "siblings": siblings,
            "n_relationships": len(relationships), "n_orphan_rows": int(n_orphans)}


def gads_assess_table_quality(tables, table_profiles=None):
    """Per-table data quality plus the format problems that only show up as strings:
    numbers stored with currency symbols or thousands separators, category labels that
    differ only in case or surrounding whitespace, dates written in several formats, and
    negative values in columns whose name says they count or measure something.

    Returns {tables: {name: quality}, format_issues: [...], n_flagged_columns,
    n_format_issues}. Per-table quality comes from gads_assess_quality.
    """
    import re
    import pandas as pd

    # Generic words for quantities that cannot be negative (counts, sizes, durations, money).
    nonneg_hints = ("count", "qty", "quantity", "num_", "n_", "number", "total",
                    "duration", "seconds", "minutes", "hours", "days", "age",
                    "price", "amount", "revenue", "cost", "size", "length", "weight")
    per_table, issues = {}, []
    for tname, t in tables.items():
        prof = (table_profiles or {}).get(tname)
        q = gads_assess_quality(t, prof) if prof else gads_assess_quality(t)
        per_table[tname] = q
        for col in t.columns:
            s = t[col]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                low = str(col).lower()
                n_neg = int((s < 0).sum())
                if n_neg and any(h in low for h in nonneg_hints):
                    issues.append({"table": tname, "column": str(col), "issue": "negative_values",
                                   "n_rows": n_neg})
                continue
            vals = s.dropna().astype(str)
            if vals.empty:
                continue
            numeric_like = vals.str.fullmatch(r"\s*[$€£]?\s*-?[\d,]+(\.\d+)?\s*")
            if numeric_like.mean() > 0.8:
                decorated = vals[numeric_like].str.contains(r"[$€£,]")
                if decorated.any():
                    issues.append({"table": tname, "column": str(col),
                                   "issue": "numbers_stored_as_text",
                                   "n_rows": int(decorated.sum()),
                                   "examples": vals[numeric_like][decorated].unique()[:5].tolist()})
                continue
            # A date column: most values contain a digit and parse as dates.
            if vals.str.contains(r"\d").mean() > 0.8:
                _, dr = gads_parse_dates(s)
                if dr["n_values"] and dr["n_parsed"] >= 0.8 * dr["n_values"]:
                    if len(dr["formats"]) > 1:
                        issues.append({"table": tname, "column": str(col),
                                       "issue": "mixed_date_formats", "formats": dr["formats"],
                                       "n_unparseable": dr["n_unparseable"]})
                    if dr["day_month_order"] in ("ambiguous", "conflicting"):
                        issues.append({"table": tname, "column": str(col),
                                       "issue": f"{dr['day_month_order']}_day_month_order",
                                       "n_rows": dr["n_ambiguous_order"]})
                    continue
            n_distinct = vals.nunique()
            if n_distinct <= 50:
                canon = vals.str.strip().str.lower()
                if canon.nunique() < n_distinct:
                    variants = {}
                    for raw, c in zip(vals, canon):
                        variants.setdefault(c, set()).add(raw)
                    issues.append({"table": tname, "column": str(col),
                                   "issue": "inconsistent_labels",
                                   "n_labels": int(n_distinct),
                                   "n_canonical": int(canon.nunique()),
                                   "variants": {k: sorted(v) for k, v in variants.items()
                                                if len(v) > 1}})
    flagged = sum(q["n_flagged_columns"] for q in per_table.values())
    flagged_cols = {(i["table"], i["column"]) for i in issues}
    for tname, q in per_table.items():
        for col, c in q["columns"].items():
            if c["flags"]:
                flagged_cols.discard((tname, col))
    n_flagged = int(flagged + len(flagged_cols))
    for i in issues:
        print(f"  [RelEDA] {i['table']}.{i['column']}: {i['issue']}")
    return {"tables": per_table, "format_issues": issues,
            "n_flagged_columns": n_flagged, "n_format_issues": len(issues)}


def gads_build_joined_view(tables, relationships, grain_table=None):
    """One analysis table at a stated grain, without fan-out or silent row loss.

    The grain is the largest table that is a child in some relationship (the fact table,
    e.g. one row per event) unless `grain_table` names one. Each parent of the grain is
    attached with a LEFT join on the normalized key (parents are unique on it by
    definition). Each OTHER 1:N child of those parents (a sibling of the grain, e.g.
    subscriptions next to events) is first aggregated to one row per key — row count,
    numeric means, most frequent label — and then attached. The row count must equal the
    grain's at every step; a change raises instead of being dropped or deduplicated.

    Returns (joined, join_log). `join_log` lists every step with rows before and after.
    """
    import pandas as pd

    rels = relationships.get("relationships", relationships) if isinstance(relationships, dict) \
        else relationships
    child_tables = {r["child_table"] for r in rels}
    if grain_table is None:
        candidates = [t for t in tables if t in child_tables] or list(tables)
        grain_table = max(candidates, key=lambda t: len(tables[t]))
    joined = tables[grain_table].copy()
    n_grain = len(joined)
    log = [{"step": f"grain: {grain_table}", "rows_before": n_grain, "rows_after": n_grain}]

    def _stem(name):
        return name.rsplit(".", 1)[0]

    def _attach(frame, right, left_key, right_key, label):
        before = len(frame)
        k = "_gads_key"
        frame = frame.assign(**{k: frame[left_key].astype(str).str.strip().str.upper()
                                .where(frame[left_key].notna())})
        right = right.assign(**{k: right[right_key].astype(str).str.strip().str.upper()})
        right = right.drop(columns=[right_key])
        out = frame.merge(right, on=k, how="left", suffixes=("", f"_{label}"),
                          validate="many_to_one").drop(columns=[k])
        if len(out) != before:
            raise ValueError(f"join with {label} changed the row count {before} -> {len(out)}")
        log.append({"step": f"left join {label} on {left_key}", "rows_before": before,
                    "rows_after": len(out)})
        return out

    attached = {grain_table}
    for r in rels:
        if r["child_table"] != grain_table or r["parent_table"] in attached:
            continue
        parent = tables[r["parent_table"]]
        joined = _attach(joined, parent, r["child_key"], r["parent_key"], _stem(r["parent_table"]))
        attached.add(r["parent_table"])
        for sib in rels:
            if (sib["parent_table"] != r["parent_table"] or sib["parent_key"] != r["parent_key"]
                    or sib["child_table"] in attached or sib["cardinality"] != "1:N"):
                continue
            child = tables[sib["child_table"]]
            key = child[sib["child_key"]].astype(str).str.strip().str.upper()
            label = _stem(sib["child_table"])
            agg = pd.DataFrame({sib["child_key"]: key}).groupby(sib["child_key"]).size() \
                .rename(f"n_{label}").to_frame()
            for col in child.columns:
                if col == sib["child_key"]:
                    continue
                s = child[col]
                if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                    agg[f"{label}_{col}_mean"] = s.groupby(key).mean()
                elif s.nunique(dropna=True) <= 50:
                    agg[f"{label}_{col}_mode"] = s.groupby(key).agg(
                        lambda v: v.mode().iloc[0] if v.notna().any() else None)
            agg = agg.reset_index()
            before = len(joined)
            joined = _attach(joined, agg, r["child_key"], sib["child_key"],
                             f"{label} (aggregated to one row per {sib['child_key']})")
            fill = f"n_{label}"
            if fill in joined:
                joined[fill] = joined[fill].fillna(0).astype(int)
            attached.add(sib["child_table"])
    for step in log:
        print(f"  [RelEDA] {step['step']}: {step['rows_before']:,} -> {step['rows_after']:,} rows")
    return joined, log
