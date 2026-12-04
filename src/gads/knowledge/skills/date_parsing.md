---
id: date_parsing
description: "Parsing date/time columns that mix representations (ISO, day- or month-first, month names, compact YYYYMMDD, Unix epoch, time-zone offsets) with gads_parse_dates instead of one fixed pd.to_datetime format."
triggers: ["date", "dates", "datetime", "timestamp", "timestamps", "to_datetime", "parse dates", "date column", "date format"]
---
# Parsing date columns

Real date columns often mix representations: `2026-01-05`, `05/01/2026`, `Jan 5, 2026`,
`20260105`, `1767571200` (Unix seconds), `2026-01-05T10:00:00+02:00`. Two common mistakes:

- `pd.to_datetime(col, format="%Y-%m-%d")` raises on the first value in another format.
- `pd.to_datetime(col)` without a format guesses per value and silently swaps day and
  month (`03/04/2025` becomes March 4 in one row and April 3 in another), and treats a
  Unix timestamp as a year.

Use the helper instead (it is injected when your code calls it):

```python
parsed, report = gads_parse_dates(df["some_date"])   # returns a NEW Series; df unchanged
df_clean = df.copy()
df_clean["some_date"] = parsed
print(report["formats"], report["day_month_order"], report["n_unparseable"])
```

- `parsed` is datetime64 on the same index; values it cannot parse become NaT — count
  them (`report["n_unparseable"]`, `report["unparseable_examples"]`), never drop rows
  silently.
- `report["day_month_order"]` is decided for the whole column from evidence (a part
  > 12). `"ambiguous"` means no value proves the order: say so, or pass `dayfirst=True`
  when the data's origin is known to be day-first. `"conflicting"` means both orders
  occur: report it as a data-quality finding.
- Offsets are converted to UTC and made naive (`report["n_tz_converted"]`).
- Values outside 1900–2100 are kept and counted in `report["n_out_of_range"]`.
