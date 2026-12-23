# Data notes

The raw data are monthly Hong Kong Environmental Protection Department AQHI
CSV files downloaded by `scripts/download_aqhi.py`.

Important coding rules used by `scripts/build_panel.py`:

- A suffix `*` means the reported station value used a substitute station. The
  numeric value is retained and `substituted=True`.
- `10+` is represented as 10 for numerical modelling and flagged with
  `is_10_plus=True`.
- Empty cells remain missing.
- The hourly label is converted to a timestamp with hour labels 01-24 mapped
  to 00:00-23:00.
- The `Daily Max` row in each monthly file is excluded from the hourly panel.
- Every station is reindexed to one continuous hourly calendar. If the source
  omits whole days, the pipeline inserts empty timestamp rows so that a
  future-hour target always represents the stated number of clock hours.
- Splits are chronological and must remain fixed across experiments.

