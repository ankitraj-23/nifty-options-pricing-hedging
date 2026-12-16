# Interest-rate reference data: sources, attribution and terms

Built by `python -m iv.rate_sources` (raw pages stay in the git-ignored `rate_cache/`; RBI's
website policy restricts caching and framing, so raw pages are not redistributed).

## `rbi_tbill_auctions.csv`

* **Source: Reserve Bank of India.** Press releases "Treasury Bills: Full Auction Result" and
  "T-Bill Auction Result: Cut-off", 2023-11 .. 2026-07, from
  https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx (one URL and SHA-256 of the
  extracted release text per release in `rate_sources_provenance.json`).
* Columns `release_date`, `tenor_days`, `cutoff_price` and `quoted_cutoff_yield_pct` reproduce the
  published figures **accurately and without modification**. `recomputed_simple_yield_pct`,
  `continuous_rate`, `doc_type`, `prid` and `text_sha256` are this project's derived fields, not RBI
  data.
* Terms (RBI "Disclaimer and Website Policies", Copyright Policy,
  https://www.rbi.org.in/Scripts/Disclaimer.aspx, read 2026-12-16): material "may be reproduced
  accurately and without modification, subject to appropriate acknowledgement of the RBI as the
  source"; reproduction "shall not be construed as endorsement, sponsorship, affiliation or approval
  by RBI". RBI provides the content "as is" and asks users to check print versions in case of doubt.
* Attribution: *Source: Reserve Bank of India, Treasury Bill auction results (press releases).*
  This project is not endorsed by or affiliated with the RBI.

## `bis_policy_rate_in.csv`

* **Source: Bank for International Settlements**, Central bank policy rates, dataset `WS_CBPOL`,
  series `D.IN` (India, daily; RBI repo rate from 3 Apr 2001), retrieved from
  https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/D.IN (URL, retrieval time and SHA-256 in
  `rate_sources_provenance.json`). Values unmodified (non-observation NaN days omitted).
* Terms ("Terms of permitted use of BIS statistics", https://data.bis.org/help/legal, read
  2026-12-16): use is unrestricted provided the BIS is cited as the source and the use is not
  misleading (no implied endorsement); the BIS does not warrant accuracy or fitness for purpose.
* Attribution: *Source: BIS, Central bank policy rates (WS_CBPOL, D.IN).* Used in this project only as
  a labelled sensitivity proxy, not as a risk-free curve.
