# Data-provider configuration

Astra Quant ships adapters for **Sharadar** (equities, ETFs, corporate actions, fundamentals, reference data)
and **ThetaData** (historical US option chains). Both are paid services; nothing here works without your own
subscription, and Astra never substitutes another source when a request fails.

## Sharadar (Nasdaq Data Link)

1. Subscribe to the Sharadar tables you need on [Nasdaq Data Link](https://data.nasdaq.com/): at minimum
   SEP (equity prices), ACTIONS, TICKERS and SF1 (fundamentals). SFP covers ETF prices.
2. Put the API key in an environment variable (never in a config file; the loader rejects inline keys):
   ```bash
   export ASTRA_SHARADAR_API_KEY=...
   ```
3. Enable it in `config/default.yaml` (or a copy passed with `--config` / `ASTRA_CONFIG`):
   ```yaml
   providers:
     sharadar:
       enabled: true
       kind: sharadar
       rate_limit_per_min: 300
   ```
4. Try a dry run (fetches and checks, writes nothing), then ingest:
   ```bash
   astra ingest equities --symbols AAPL,MSFT --start 2020-01-01 --end 2024-12-31 --dry-run
   astra ingest equities --symbols AAPL,MSFT --start 2020-01-01 --end 2024-12-31
   ```

How Sharadar data is converted (see `astra/data/providers/sharadar.py`):

| Vendor field | Stored as | Why |
| --- | --- | --- |
| SEP `closeunadj` | `close` | Astra stores unadjusted prices and applies adjustments point-in-time |
| SEP `open/high/low/volume` (split-adjusted) | un-split with the cumulative split factor | Factor = `closeunadj/close`, snapped to recorded splits within 0.2%; disagreements are noted on the batch and caught by data-quality checks |
| SEP `closeadj` | `vendor_adj_close` | Used only to reconcile adjustments in data-quality checks |
| ACTIONS split `value` | `ratio` | New shares per old share |
| ACTIONS dividend `value` (split-adjusted) | `amount` x later split ratios | The cash actually paid per share on the ex-date |
| SF1 `datekey` | `filed_at` at 23:59 New York | SEC filing date; the time of day is not published |
| SF1 dimensions | ARQ, ARY, ART only | As-reported values are never restated, so they are point-in-time |
| TICKERS `permaticker` | `ref.security.vendor_ids.sharadar` | Separates companies that reused a ticker |
| TICKERS `lastpricedate` + `isdelisted` | `delisted_at` = next session | Keeps delisted names in historical universes |
| TICKERS `sector/industry` | classification valid from retrieval date | Current values only; not used for earlier dates |

## ThetaData

1. Subscribe to an options plan (and a stock plan for underlying prices) at [ThetaData](https://www.thetadata.net/).
2. Install and run the **Theta Terminal v3** on the same machine; it logs in with your ThetaData account and
   serves the API at `http://127.0.0.1:25503`. No key is sent by Astra.
3. Enable it:
   ```yaml
   providers:
     thetadata:
       enabled: true
       kind: thetadata
       base_url: http://127.0.0.1:25503
   ```
4. Fetch one day's chain:
   ```bash
   astra ingest options --underlying SPY --on 2024-03-05 --max-dte 60 --dry-run
   ```

Conventions (see `astra/data/providers/thetadata.py`):

* Bid/ask are the last NBBO when ThetaData generated its end-of-day report (`created`, about 17:15 New York);
  that time is stored as `quote_time` and `available_at`.
* Open interest comes from the open-interest endpoint and refers to the **previous** session's close
  (OPRA publishes it around 06:30 New York), so `oi_as_of` is the previous session.
* `underlying_price` is the stock end-of-day close from ThetaData. If it is missing the chain is rejected rather
  than stored without an observed underlying price.

## Raw-response archive

Every vendor response is saved under `<data_root>/raw/<provider>/<date>/<sha256>.<ext>`, and each ingest
batch lists the hashes of the responses it was built from, so any stored number can be traced to the bytes the
vendor returned.

## Rate limits and retries

Requests are limited per provider (`rate_limit_per_min`) and retried with exponential backoff on HTTP 429/5xx
and network errors (4 attempts). Other errors (for example 401 for a bad key) fail immediately. Keys are redacted
from every logged URL.
