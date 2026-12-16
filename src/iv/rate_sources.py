"""Acquire historical INR discount-rate inputs from official sources.

Run::

    PYTHONPATH=src python -m iv.rate_sources            # download (polite, cached) and parse
    PYTHONPATH=src python -m iv.rate_sources --offline  # re-parse the local cache only

Sources
-------
1. **RBI Treasury Bill auction results** (primary).  Every weekly auction of
   91-, 182- and 364-day T-bills is announced in an RBI press release titled
   "Treasury Bills: Full Auction Result" with the cut-off price per 100 face
   value and the yield at that price; a shorter "T-Bill Auction Result:
   Cut-off" release with the same cut-off is published earlier the same day.
   Both are parsed (one CSV row per document and tenor, ``doc_type``) so they
   cross-check each other; cancellation notices are recorded too.  The release list is read from RBI's
   monthly press-release archive
   (``https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx``, form fields
   ``hdnYear``/``hdnMonth``) and each release from
   ``BS_PressReleaseDisplay.aspx?prid=<id>``.
2. **BIS central bank policy rate, India, daily** (labelled proxy only):
   ``https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/D.IN`` -- the
   RBI repo rate as compiled by the BIS.  A policy rate is an overnight
   administered rate, not a term risk-free zero rate; it is used only for a
   sensitivity comparison.

Outputs (committed, small): ``data/reference/rbi_tbill_auctions.csv`` (one row
per auction and tenor, rate conventions preserved), ``data/reference/
bis_policy_rate_in.csv`` and ``data/reference/rate_sources_provenance.json``
(URL, retrieval time and SHA-256 of every parsed document).  Raw HTML/CSV is
cached in the git-ignored ``data/reference/rate_cache/``.

The SHA-256 of an RBI release is taken over the *extracted release text*
(the HTML page around it carries per-request tokens and is not stable); the
BIS hash is over the raw CSV bytes.

Quoted T-bill yield convention (verified on every row, not assumed):
``y = (100 / P - 1) * 365 / D`` -- simple interest, ACT/365, ``D`` the tenor in
days.  The continuously compounded zero rate over the bill's life is
``r = ln(100 / P) * 365 / D``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import re
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REFERENCE = REPO_ROOT / "data/reference"
CACHE = REFERENCE / "rate_cache"
TBILL_CSV = REFERENCE / "rbi_tbill_auctions.csv"
BIS_CSV = REFERENCE / "bis_policy_rate_in.csv"
PROVENANCE_JSON = REFERENCE / "rate_sources_provenance.json"

RBI_LIST_URL = "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx"
RBI_RELEASE_URL = "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid={prid}"
BIS_URL = ("https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/D.IN"
           "?startPeriod={start}&endPeriod={end}&format=csv")
USER_AGENT = "Mozilla/5.0 (compatible; research-script; historical rates)"
TITLE = "Treasury Bills: Full Auction Result"
TENORS = (91, 182, 364)
PARSER_VERSION = "rbi-tbill-v2"
#: Maximum |quoted - recomputed| yield, percentage points (quotes have 4 decimals).
YIELD_CHECK_TOL_PCT = 6e-4

TBILL_FIELDS = ("release_date", "doc_type", "prid", "tenor_days", "cutoff_price", "quoted_cutoff_yield_pct",
                "recomputed_simple_yield_pct", "continuous_rate", "text_sha256")


def _fetch(url: str, data: dict | None = None, retries: int = 3) -> bytes:
    body = None if data is None else urllib.parse.urlencode(data).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))
    raise AssertionError("unreachable")


def _form_value(page: str, name: str) -> str:
    m = re.search(r'name="%s"[^>]*value="([^"]*)"' % re.escape(name), page)
    return m.group(1) if m else ""


def classify_title(title: str) -> str | None:
    """Document type of an RBI press-release title, or None if irrelevant."""
    if title == TITLE:
        return "full_result"
    if re.search(r"T-Bill Auction Result: Cut-off$", title):
        return "cutoff"
    if title.startswith("Cancellation of Auction") and "Treasury Bills" in title:
        return "cancellation"
    return None


def list_auction_releases(year: int, month: int, landing: str) -> list[tuple[int, str, str]]:
    """``(prid, doc_type, title)`` of every relevant T-bill release in a month."""
    cached = CACHE / f"rbi_list_{year}{month:02d}.html"
    if cached.exists():
        page = cached.read_text(encoding="utf-8")
    else:
        data = {name: _form_value(landing, name)
                for name in ("__VIEWSTATE", "__VIEWSTATEGENERATOR", "__EVENTVALIDATION")}
        data.update({"hdnYear": str(year), "hdnMonth": str(month), "__EVENTTARGET": "",
                     "__EVENTARGUMENT": ""})
        page = _fetch(RBI_LIST_URL, data).decode("utf-8", "ignore")
        cached.write_text(page, encoding="utf-8")
        time.sleep(1.0)
    out = []
    for prid, title in re.findall(r"href=['\"]?BS_PressReleaseDisplay\.aspx\?prid=(\d+)['\"]?>"
                                  r"(.*?)</a>", page, flags=re.S | re.I):
        title = html.unescape(re.sub(r"<[^>]+>", "", title)).strip()
        kind = classify_title(title)
        if kind:
            out.append((int(prid), kind, title))
    return out


def release_text(prid: int, offline: bool) -> str:
    """The release's own text (title through the press-release number), whitespace-normalised."""
    cached = CACHE / f"rbi_release_{prid}.html"
    if not cached.exists():
        if offline:
            raise FileNotFoundError(f"{cached} missing (run without --offline)")
        cached.write_bytes(_fetch(RBI_RELEASE_URL.format(prid=prid)))
        time.sleep(1.0)
    page = cached.read_text(encoding="utf-8", errors="ignore")
    start = page.find("Date :")
    end = page.find("Press Release:", start)
    if start < 0 or end < 0:
        raise ValueError(f"prid {prid}: release body not found")
    end = page.find("<", end)
    body = page[start:end]
    body = re.sub(r"</t[dh]>", " | ", body)
    body = re.sub(r"</tr>|<br\s*/?>", "\n", body)
    body = html.unescape(re.sub(r"<[^>]+>", " ", body))
    return "\n".join(re.sub(r"\s+", " ", line).strip() for line in body.splitlines()
                     if line.strip())


def _release_date(prid: int, text: str) -> date:
    m = re.search(r"Date\s*:\s*([A-Z][a-z]{2})\w*\s+(\d{1,2}),\s*(\d{4})", text)
    if not m:
        raise ValueError(f"prid {prid}: no release date")
    return datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%b %d %Y").date()


def _tenors(prid: int, cells: str) -> list[int]:
    tenors = [int(x) for x in re.findall(r"(\d+)[\s-]*[Dd]ays?", cells)]
    if not tenors or any(d not in TENORS for d in tenors):
        raise ValueError(f"prid {prid}: unexpected tenor header {cells!r}")
    return tenors


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.split("|") if c.strip()]


def parse_release(prid: int, text: str, doc_type: str) -> tuple[str, str, list[dict], list[int]]:
    """``(release_date, text_sha256, rows, tenors_without_cutoff)`` of one release.

    ``doc_type`` ``"full_result"`` (Treasury Bills: Full Auction Result) or
    ``"cutoff"`` (T-Bill Auction Result: Cut-off, released earlier the same
    day).  One row per tenor with a cut-off; a tenor whose bids were all
    rejected shows "-" or "NA" and is listed in ``tenors_without_cutoff``.
    """
    released = _release_date(prid, text)
    if doc_type == "full_result":
        header = re.search(r"Auction Results\s*\|(.*)", text)
        # "Cut-off price / Yield" (2024-25) or "Cut-off price (₹) / Yield" (2026).
        line = re.search(r"Cut-off [Pp]rice[^/|\n]*/\s*Yield\s*\|(.*)\n(.*)", text)
        if not header or not line:
            raise ValueError(f"prid {prid}: full-result table not recognised")
        pairs = list(zip(_cells(line.group(1)), _cells(line.group(2))))
    elif doc_type == "cutoff":
        header = re.search(r"T-Bill\s*\|(.*)", text)
        # The cell text may wrap: "98.3200\n(YTM: 6.8536%) | ..." or "98.37 / (YTM: ...)".
        line = re.search(r"Implicit Yield at Cut-Off Price\s*\|(.*?)\n[^\n]*Face Value Accepted",
                         text, flags=re.I | re.S)
        if not header or not line:
            raise ValueError(f"prid {prid}: cut-off table not recognised")
        pairs = []
        for cell in _cells(line.group(1).replace("\n", " / ")):
            parts = [x.strip() for x in cell.split("/")]
            pairs.append((parts[0], parts[1] if len(parts) > 1 else parts[0]))
    else:
        raise ValueError(f"unknown doc_type {doc_type!r}")
    tenors = _tenors(prid, header.group(1))
    if len(tenors) != len(pairs):
        raise ValueError(f"prid {prid}: {tenors} vs {pairs} do not align")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    rows, no_cutoff = [], []
    for d, (pc_, yc) in zip(tenors, pairs):
        if pc_ in ("-", "NA") and yc in ("-", "NA"):
            no_cutoff.append(d)
            continue
        p = float(re.fullmatch(r"\d+\.\d+", pc_).group(0))
        y = float(re.fullmatch(r"\(YTM\s*:\s*(\d+\.\d+)\s*%\)", yc).group(1))
        if not 0 < p < 100:
            raise ValueError(f"prid {prid}: unexpected price {d} {p}")
        simple = (100.0 / p - 1.0) * 365.0 / d * 100.0
        if abs(simple - y) > YIELD_CHECK_TOL_PCT:
            raise ValueError(f"prid {prid} {d}d: quoted {y}% vs recomputed {simple:.5f}%")
        rows.append({"release_date": released.isoformat(), "doc_type": doc_type, "prid": prid,
                     "tenor_days": d, "cutoff_price": p, "quoted_cutoff_yield_pct": y,
                     "recomputed_simple_yield_pct": round(simple, 6),
                     "continuous_rate": round(math.log(100.0 / p) * 365.0 / d, 10),
                     "text_sha256": digest})
    return released.isoformat(), digest, rows, no_cutoff


def acquire_tbills(start: date, end: date, offline: bool) -> tuple[list[dict], dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    landing = "" if offline else _fetch(RBI_LIST_URL).decode("utf-8", "ignore")
    releases: dict[int, str] = {}
    cancellations = []
    months = []
    y, mo = start.year, start.month
    while (y, mo) <= (end.year, end.month):
        months.append((y, mo))
        y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
    per_month = {}
    for y, mo in months:
        if offline and not (CACHE / f"rbi_list_{y}{mo:02d}.html").exists():
            raise FileNotFoundError(f"archive list {y}-{mo:02d} not cached")
        found = list_auction_releases(y, mo, landing)
        per_month[f"{y}-{mo:02d}"] = {k: sum(1 for f in found if f[1] == k)
                                      for k in ("full_result", "cutoff", "cancellation")}
        releases.update({prid: kind for prid, kind, _ in found})
    rows, docs = [], []
    for prid in sorted(releases):
        text = release_text(prid, offline)
        if releases[prid] == "cancellation":
            cancellations.append({"prid": prid, "url": RBI_RELEASE_URL.format(prid=prid),
                                  "release_date": _release_date(prid, text).isoformat(),
                                  "text": text.split("|", 2)[-1].split("(")[0].strip()[:600],
                                  "text_sha256": hashlib.sha256(text.encode()).hexdigest()})
            continue
        released, digest, parsed, no_cutoff = parse_release(prid, text, releases[prid])
        rows.extend(parsed)
        docs.append({"prid": prid, "doc_type": releases[prid],
                     "url": RBI_RELEASE_URL.format(prid=prid), "release_date": released,
                     "text_sha256": digest, "tenors_without_cutoff": no_cutoff})
    rows.sort(key=lambda r: (r["release_date"], r["tenor_days"], r["doc_type"], r["prid"]))
    meta = {"archive_url": RBI_LIST_URL, "months_scanned": per_month,
            "releases": len(docs), "documents": docs, "cancellations": cancellations, "parser_version": PARSER_VERSION}
    return rows, meta


def acquire_bis(start: date, end: date, offline: bool) -> tuple[list[dict], dict]:
    url = BIS_URL.format(start=start.isoformat(), end=end.isoformat())
    cached = CACHE / f"bis_cbpol_D_IN_{start:%Y%m%d}_{end:%Y%m%d}.csv"
    if not cached.exists():
        if offline:
            raise FileNotFoundError(f"{cached} missing")
        cached.write_bytes(_fetch(url))
    raw = cached.read_bytes()
    rows = []
    for rec in csv.DictReader(raw.decode("utf-8").splitlines()):
        value = rec["OBS_VALUE"].strip()
        if value in ("", "NaN"):
            continue
        rows.append({"date": rec["TIME_PERIOD"], "policy_rate_pct": float(value),
                     "obs_status": rec["OBS_STATUS"]})
    meta = {"url": url, "raw_sha256": hashlib.sha256(raw).hexdigest(), "rows": len(rows),
            "series": "BIS WS_CBPOL D.IN (RBI repo rate from 3 Apr 2001), percent per annum",
            "missing_or_nan_dates_skipped": "BIS publishes NaN on non-observation days"}
    return rows, meta


def write_csv(path: Path, rows: list[dict], fields) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="start", type=date.fromisoformat, default=date(2023, 11, 1))
    parser.add_argument("--to", dest="end", type=date.fromisoformat, default=date(2026, 7, 31))
    parser.add_argument("--offline", action="store_true", help="parse the local cache only")
    args = parser.parse_args(argv)
    retrieved = datetime.now(timezone.utc).isoformat(timespec="seconds")
    tbill_rows, tbill_meta = acquire_tbills(args.start, args.end, args.offline)
    bis_rows, bis_meta = acquire_bis(args.start, args.end, args.offline)
    write_csv(TBILL_CSV, tbill_rows, TBILL_FIELDS)
    write_csv(BIS_CSV, bis_rows, ("date", "policy_rate_pct", "obs_status"))
    prov = {"retrieved_utc": retrieved, "range": [args.start.isoformat(), args.end.isoformat()],
            "rbi_tbill": tbill_meta, "bis_policy_rate": bis_meta}
    if PROVENANCE_JSON.exists() and args.offline:
        prov["retrieved_utc"] = json.loads(PROVENANCE_JSON.read_text())["retrieved_utc"]
    PROVENANCE_JSON.write_text(json.dumps(prov, indent=1) + "\n")
    print(f"T-bill: {tbill_meta['releases']} releases, {len(tbill_rows)} tenor rows; "
          f"BIS: {len(bis_rows)} daily values")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
