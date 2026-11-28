# Data: sources, licensing, provenance

## Bundled in this repository

| File | Description | License / attribution |
|---|---|---|
| `spx_rv5.csv` | S&P 500 daily 5-min realized variance (rv5) and close price, 2000-01-03 to 2022-02-25, derived from the Oxford-Man realized library | Source: Heber, Lunde & Shephard (2009), OMI realized library. See below for snapshot provenance. |
| `vix.csv` | Clean daily CBOE VIX close, 2000-01-03 to 2024-12-31 (6,261 days) | Source: FRED, series VIXCLS (CBOE via FRED, US government data, free with attribution). https://fred.stlouisfed.org/series/VIXCLS |
| `vix_a.csv` … `vix_f.csv`, `vix_fred.csv` | Raw FRED CSV text extractions (provenance of `vix.csv`; contain glued lines and split dates, hence the regex-based parsers in the scripts) | same |
| `make_vix.py` | Converts the raw chunks into `vix.csv` | MIT (repo license) |

## Not bundled (fetch or place manually)

### Oxford-Man realized-volatility library (55 MB)

The Oxford-Man Institute's realized library
(https://realized.oxford-man.ox.ac.uk/) was discontinued; the original download
endpoint no longer exists. This study uses a local snapshot of
`oxfordmanrealizedvolatilityindices.csv` (157k rows; columns include Symbol,
rv5, close_price; daily rows indexed by UTC close time) covering 31 equity
indices through 2022-02-25.

To reproduce, obtain any copy of the widely mirrored dataset and place it at
`data/oxfordmanrealizedvolatilityindices.csv`. The pipeline uses:

- rows with `rv5 > 0` and `close_price > 0`;
- the last 4096 trading days per index (SPX: approx. Nov 2005 to Feb 2022);
- 27 indices (BVLG, FTMIB, OMXC20, STI dropped: fewer than 4096 valid days).

Snapshot checksum (SHA-256), recorded in `results/oxfordman_sha256.txt`:

```
sha256sum data/oxfordmanrealizedvolatilityindices.csv
```

### Kull Mad Money call dataset (CC-BY-4.0)

16,701 unique call signals (78,594 signal x horizon rows) from
https://github.com/andreskull/cramer-mad-money-research, branch `public-main`
(CC-BY-4.0). Download `data/cramer_snapshot_full.csv` from that repository and
place it at:

```
data/external/cramer_snapshot_full.csv
```

(or point the `CRAMER_CALLS` environment variable at it). 59 MB;
redistributable under CC-BY-4.0 with attribution, kept out of this repository
only for size.

### Cramer tweets (never redistributed)

`src/cramer_tweets.py` expects a bz2-compressed pickle of
`[datetime_utc, tweet_id, text, "jimcramer"]` records, as produced by the
scraping pipeline of https://github.com/Coding-for-Finance/Jim-Cramer-Inverse-
Place your copy at:

```
data/external/tweets_cramer.pbz2
```

(or use the `CRAMER_TWEETS` environment variable). Scraped Twitter content is
not committed to this repository, consistent with platform terms of service.

## Notes on the tweets subset

- 28,119 tweets after exact-text deduplication, 2018-01-01 to 2023-03-10;
- yearly counts: 2018: 6,869; 2019: 5,461; 2020: 7,085; 2021: 5,401;
  2022: 3,173; 2023: 380;
- weeks with fewer than 5 tweets are dropped from the weekly aggregation.
