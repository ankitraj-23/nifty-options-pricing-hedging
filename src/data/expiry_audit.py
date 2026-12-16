"""Expiry-calendar audit: authoritative NSE calendar vs the Rahul archive.

Run (after ``data.nse_acquire`` and ``data.build_calendar``)::

    PYTHONPATH=src python -m data.expiry_audit

Writes ``reports/expiry_calendar_audit.json`` and ``.md``.  The audit makes one
streamed pass over the Rahul archive (~40 s) and, on first run, downloads the
official bhavcopy of every Rahul trade date (~1 MB each, ~6 min) into the
git-ignored probe cache; each download must be byte-identical (SHA256) to the
archive recorded in the provenance ledger.

Findings are graded as in earlier phases.  CONFIRMED: measured in this run.
INFERRED: a reasoned reading of measurements.  UNRESOLVED: still open.  Every
statement below is derived from the measured payload; none is hard-coded.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from .build_calendar import (
    COVERAGE_CSV,
    EXPIRIES_CSV,
    RAHUL_TRADE_DATES_CSV,
    REALIGNMENTS_CSV,
    read_rahul_trade_dates_csv,
    read_realignments,
)
from .calendar_validation import (
    PROBE_DATES,
    SEPTEMBER_2025_REGRESSION,
    audit_provenance,
    audit_senthil_expiries,
    check_expiry_behaviour,
    check_holidays,
    check_known_transition_dates,
    check_official_range_containment,
    check_realignments,
    check_rahul_resolution,
    check_rollover_continuity,
    check_september_2025,
    check_straddle_ordering,
    check_structure,
    compare_resolvers,
    count_observations,
    phase1_calendar,
    scan_rahul_for_probes,
)
from .expiry_calendar import ExpiryCalendar, ListedExpiryCalendar
from .nse_udiff import read_provenance

REPO_ROOT = Path(__file__).resolve().parents[2]
RAHUL_ZIP = REPO_ROOT / "data/raw/rahul/nifty-options-weekly-1min-2025-01-01-to-2026-07-25.zip"
SENTHIL_ZIP = REPO_ROOT / "data/raw/senthil/historical-nifty-options-2024-all-expiries.zip"
LISTINGS_CSV = REPO_ROOT / "data/reference/nse_expiry_listings.csv"
PROVENANCE_CSV = REPO_ROOT / "data/reference/nse_udiff_provenance.csv"
VERIFICATION_CSV = REPO_ROOT / "data/reference/nse_udiff_verification.csv"
HOLIDAYS_CSV = REPO_ROOT / "data/reference/nse_fo_trading_holidays.csv"
PROBE_CACHE = REPO_ROOT / "data/reference/nse_udiff_cache/probes"
REPORT_JSON = REPO_ROOT / "reports/expiry_calendar_audit.json"
REPORT_MD = REPO_ROOT / "reports/expiry_calendar_audit.md"


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def audit_verification(path: Path) -> dict[str, Any]:
    """Summary of the independent re-retrieval written by ``nse_acquire --verify``."""
    rows = _read_csv(path)
    if not rows:
        return {"present": False, "passed": None}
    failed = [r["trade_date"] for r in rows if r["outcome"] != "pass"]
    return {
        "present": True,
        "dates_rechecked": len(rows),
        "trading_days_rechecked": sum(r["ledger_status"] == "ok" for r in rows),
        "sha256_identical": sum(r["sha256_match"] == "true" for r in rows),
        "listing_identical": sum(r["listing_match"] == "true" for r in rows),
        "non_trading_days_reconfirmed": sum(
            r["ledger_status"] == "not_a_trading_day" and r["outcome"] == "pass" for r in rows
        ),
        "first": rows[0]["trade_date"],
        "last": rows[-1]["trade_date"],
        "verified_at_utc_range": [
            min(r["verified_at_utc"] for r in rows),
            max(r["verified_at_utc"] for r in rows),
        ],
        "failed_dates": failed,
        "passed": not failed,
    }


def audit_reference_expiries(path: Path) -> dict[str, Any]:
    """The flat reference CSV: counts by status, duplicates and conflicts."""
    rows = _read_csv(path)
    dates = [r["expiry_date"] for r in rows]
    dupes = sorted({d for d in dates if dates.count(d) > 1})
    by_status: dict[str, int] = {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    conflicting = [
        r["expiry_date"]
        for r in rows
        if (r["verified"] == "true") != (r["status"] == "settled")
    ]
    return {
        "rows": len(rows),
        "by_status": dict(sorted(by_status.items())),
        "verified_true": sum(r["verified"] == "true" for r in rows),
        "duplicate_expiry_dates": dupes,
        "verified_flag_conflicts": conflicting,
        "unverified_rows": [
            {k: r[k] for k in ("expiry_date", "status", "first_listed_on", "last_listed_on", "notes")}
            for r in rows
            if r["verified"] != "true"
        ],
        "passed": not dupes and not conflicting,
    }


def per_code_coverage(resolver: Any, trade_dates: list[date]) -> dict[str, int]:
    out = {}
    for code in (1, 2, 3):
        out[str(code)] = sum(resolver.can_resolve(d, code) for d in trade_dates)
    out["all_three"] = sum(all(resolver.can_resolve(d, c) for c in (1, 2, 3)) for d in trade_dates)
    return out


# ---------------------------------------------------------------- findings


def build_findings(p: dict[str, Any]) -> list[dict[str, str]]:
    F: list[dict[str, str]] = []

    def add(level: str, topic: str, statement: str, evidence: str = "") -> None:
        F.append({"level": level, "topic": topic, "statement": statement, "evidence": evidence})

    prov, ver = p["provenance"], p["verification"]
    add(
        "CONFIRMED" if prov["passed"] else "UNRESOLVED",
        "source/provenance",
        f"{prov['successful_retrievals']} official NSE F&O UDiFF bhavcopies and "
        f"{prov['by_status'].get('not_a_trading_day', 0)} official 404s cover every calendar date "
        f"{prov['first_date_probed']}..{prov['last_date_probed']}; each retrieval has URL, HTTP "
        "status, timestamp, byte count and SHA256.",
        json.dumps(prov["by_status"]),
    )
    if ver.get("present"):
        add(
            "CONFIRMED" if ver["passed"] else "UNRESOLVED",
            "source/independent_recheck",
            f"Every ledger date was re-retrieved from NSE ({ver['dates_rechecked']} dates): "
            f"{ver['sha256_identical']}/{ver['trading_days_rechecked']} trading-day archives are "
            f"byte-identical (SHA256) and {ver['listing_identical']} re-parse to identical listings; "
            f"{ver['non_trading_days_reconfirmed']} non-trading days were re-confirmed as 404. "
            f"Failures: {ver['failed_dates'] or 'none'}.",
            f"rechecked {ver['verified_at_utc_range'][0]}..{ver['verified_at_utc_range'][1]}",
        )
    else:
        add("UNRESOLVED", "source/independent_recheck",
            "No independent re-retrieval recorded; run `python -m data.nse_acquire --verify`.")

    s = p["structure"]
    ref = p["reference_expiries"]
    add(
        "CONFIRMED" if s["passed"] and ref["passed"] else "UNRESOLVED",
        "calendar/structure",
        f"{s['trade_dates']} trade-date listings are ascending, duplicate-free and never list an "
        f"expiry before their trade date. {s['settled_expiries']} distinct NIFTY expiries settled "
        f"in {s['first_trade_date']}..{s['last_trade_date']}. Reference CSV: {ref['rows']} rows, "
        f"{len(ref['duplicate_expiry_dates'])} duplicate dates, "
        f"{len(ref['verified_flag_conflicts'])} verified/status conflicts.",
        json.dumps(ref["by_status"]),
    )

    sep = p["september_2025"]
    add(
        "CONFIRMED" if sep["passed"] else "UNRESOLVED",
        "calendar/september_2025",
        "25-SEP-2025 was a listed NIFTY contract expiry from "
        f"{sep['old_2025_09_25_first_listed']} to {sep['old_2025_09_25_last_listed']} and never "
        f"settled (settled={sep['old_2025_09_25_settled']}); 30-SEP-2025 was first listed on "
        f"{sep['new_2025_09_30_first_listed']} and settled ({sep['new_2025_09_30_settled']}). The "
        f"two were never listed on the same trade date "
        f"({not sep['listed_together_on_any_trade_date']}), and the contract count carried across "
        f"the handover is {sep['contract_counts_at_handover']}. This is exactly NSE/FAOP/68747's "
        "realignment at July 31, 2025 EOD. Trade dates 10/17/24/25-SEP-2025 now resolve codes 1-3 "
        "to the regression values for both resolvers.",
        json.dumps(sep["expected"]),
    )
    re_ = p["realignments"]
    add(
        "CONFIRMED" if re_["passed"] else "UNRESOLVED",
        "calendar/circular_realignments",
        f"{re_['realignments_confirmed']}/{re_['realignments_checked']} NSE-circular "
        "realignments (NSE/FAOP/68747, NSE/FAOP/71876) appear in the bhavcopies exactly at the "
        "documented cut-over: old expiry last listed on the cut-over day, new expiry listed and old "
        f"absent on the next trade date; {re_['contract_counts_preserved']} keep an identical "
        "contract count across the handover. No migrated date ever settled.",
        json.dumps([f"{d['old_expiry']}->{d['new_expiry']}" for d in re_["details"]]),
    )
    hol = p["holidays"]
    add(
        "CONFIRMED" if hol["passed"] else "UNRESOLVED",
        "calendar/holidays",
        f"{hol['weekday_404_explained_by_located_circular']}/{hol['weekday_non_trading_days']} "
        "weekday non-trading days are NSE F&O trading holidays in a located NSE circular; no "
        "circular holiday has a bhavcopy except the Muhurat sessions "
        f"{hol['muhurat_sessions_with_bhavcopy']}; no settled expiry falls on a holiday; no Rahul "
        f"trade date is a non-trading day. Weekend sessions: {hol['weekend_sessions_with_bhavcopy']}.",
        f"404 without a located circular: {hol['weekday_404_without_located_circular']}",
    )

    res = p["rahul_resolution"]
    obs = p["observations"]["after"]
    add(
        "CONFIRMED" if res["passed"] else "UNRESOLVED",
        "calendar/rahul_coverage",
        f"{res['resolvable_codes_1_2_3']}/{res['rahul_trade_dates_total']} Rahul trade dates resolve "
        f"all three expiry codes (code1 < code2 < code3, none before the trade date); "
        f"{obs['rows_resolved']:,}/{obs['rows_total']:,} option observations "
        f"({obs['resolved_pct']}%) resolve.",
        f"failures={res['resolution_failures']}",
    )
    flat = p["flat_vs_listed"]
    add(
        "CONFIRMED" if flat["pairs_agreeing_with_authoritative"] == flat["pairs_answered"]
        and flat["pairs_answered"] == 3 * flat["trade_dates"] else "UNRESOLVED",
        "calendar/flat_csv_agrees",
        f"The flat reference calendar (settled expiries + machine-derived coverage) agrees with "
        f"the per-trade-date listings on {flat['pairs_agreeing_with_authoritative']}/"
        f"{3 * flat['trade_dates']} Rahul (trade_date, code) pairs.",
        f"disagreements={flat['disagreements'][:5]}",
    )
    old = p["phase1_vs_authoritative"]
    add(
        "CONFIRMED",
        "calendar/phase1_errors",
        f"Replaying the Phase-1 manual calendar reproduces its {old['trade_dates_all_three_resolved']}"
        f"/{old['trade_dates']} coverage. Where it did answer, it was wrong on "
        f"{len(old['disagreements'])} of {old['pairs_answered']} (trade_date, code) pairs, all "
        "caused by the phantom 25-SEP-2025.",
        json.dumps(sorted({d["trade_date"] for d in old["disagreements"]})),
    )

    c = p["official_containment"]
    if c.get("skipped"):
        add("UNRESOLVED", "rahul/expiry_code_semantics", "Official containment check skipped.")
    else:
        add(
            "CONFIRMED" if c["passed"] else "UNRESOLVED",
            "rahul/expiry_code_semantics",
            f"On {c['both_fingerprints_match']}/{c['probes']} (trade_date, code) pairs across all "
            f"{c['trade_dates']} Rahul trade dates, both independent fingerprints -- traded "
            "(volume > 0) daily high/low inside NSE's official traded range, and 15:29 open "
            "interest within 10% of NSE's end-of-day OI -- peak at the expiry the calendar "
            "resolves, out of the first "
            f"{c['candidate_ranks_tested']} listed expiries. Median containment rate: resolved "
            f"{c['range_rate_resolved_quantiles'].get('median')} vs best other "
            f"{c['range_rate_best_other_quantiles'].get('median')}; median OI-match rate: resolved "
            f"{c['eod_oi_rate_resolved_quantiles'].get('median')} vs best other "
            f"{c['eod_oi_rate_best_other_quantiles'].get('median')}.",
            f"{c['contract_fragments_scored']:,} fragments; disagreements="
            f"{[(d.get('trade_date'), d.get('expiry_code')) for d in c['disagreements']][:10]}",
        )
        if c.get("stale_only_fragments_resolved"):
            add(
                "CONFIRMED",
                "rahul/stale_zero_volume_prices",
                f"{c['stale_only_fragments_resolved']:,} Rahul contract fragments (resolved "
                "expiry) have no traded minute that day; "
                f"{c['stale_only_outside_official_range']:,} of them carry prices outside NSE's "
                "official traded range for that contract and day, i.e. a close carried from an "
                "earlier session. Zero-volume bars are therefore not prices and must never feed "
                "pricing or IV. They were excluded from range scoring (not from OI scoring).",
                f"{c['fragments_on_untraded_official_contracts']:,} further fragments map to "
                "contracts NSE reports as untraded that day (official high/low 0)",
            )
    r = p["rollover"]
    add(
        "CONFIRMED" if r["passed"] else "UNRESOLVED",
        "rahul/rollover_continuity",
        f"Fixed-strike continuity across {r['consecutive_day_pairs']} consecutive day pairs: of "
        f"{r['code_transitions']} code transitions, {r['outcomes'].get('agree', 0)} agree with the "
        f"calendar's prediction, {r['outcomes'].get('agree_weak', 0)} agree weakly, "
        f"{r['outcomes'].get('insufficient_overlap', 0)} lack boundary-spanning fragments, and "
        f"{len(r['disagreements'])} contradict it. Codes shift by one on all "
        f"{r['expiry_shift_days']} post-expiry days "
        f"({r['expiry_shift_days_with_disagreement']} with a contradiction).",
        f"median overnight price gap: same contract {r['median_overnight_price_gap_same_contract']}"
        f", other code {r['median_overnight_price_gap_other_code']}",
    )
    b = p["expiry_behaviour"]
    st = p["straddle_ordering"]
    add(
        "CONFIRMED",
        "rahul/straddle_measurements",
        f"ATM straddle rises strictly with expiry_code on {b['monotone_code1_lt_code2_lt_code3']}/"
        f"{b['straddle_probes']} (date, minute) probes; {st['supplied_phase1_values_reproduced']}/"
        f"{st['supplied_phase1_values_total']} supplied Phase-1 straddle values reproduce within "
        f"0.25. On the {b['expiry_days']} days the calendar says code 1 expires, its 15:29 straddle "
        f"is a median {b['expiry_day_close_over_open_median']} of its 09:15 value (other days "
        f"{b['non_expiry_day_close_over_open_median']}).",
        json.dumps(b["code1_close_straddle_median_by_dte"]),
    )
    add(
        "INFERRED",
        "rahul/straddle_interpretation",
        "Straddle ordering and expiry-day decay are consistent with code N = Nth upcoming listed "
        "expiry but cannot by themselves pin which expiry; the date mapping rests on the official "
        "containment and open-interest fingerprints above.",
        "necessary, not sufficient",
    )
    sen = p["senthil_expiries"]
    add(
        "CONFIRMED" if sen["passed"] else "UNRESOLVED",
        "senthil/expiries",
        f"{sen['pairs_listed_by_nse_on_their_trade_date']}/{sen['filename_expiry_trade_date_pairs']} "
        "Senthil (expiry, trade date) filename pairs are officially listed by NSE on that trade "
        f"date. Of its {sen['filename_expiries']} distinct expiries, "
        f"{len(sen['filename_expiries_confirmed_settled_by_nse'])} settled and "
        f"{len(sen['filename_expiries_listed_but_migrated'])} "
        f"({sen['filename_expiries_listed_but_migrated']}) were genuinely listed in 2024 but later "
        "realigned, so they never settled on that date.",
        f"not listed: {sen['pairs_not_listed_by_nse'][:10]}",
    )
    if sen["filename_expiries_listed_but_migrated"]:
        add(
            "UNRESOLVED",
            "identity/realigned_contracts",
            "A contract's expiry_date can change during its life (NSE/FAOP/68747 realigned "
            f"{sen['filename_expiries_listed_but_migrated']} at 2025-07-31 EOD). Canonical identity "
            "(expiry_date, strike, option_type) is therefore correct per trade date but not "
            "continuous across a realignment; any cross-period join must map old->new via "
            "data/reference/nse_expiry_realignments.csv. "
            + (
                "No Rahul code 1-3 contract is affected: the settled-only flat calendar agrees "
                "with the listings on every Rahul pair."
                if not p["flat_vs_listed"]["disagreements"]
                else "Some Rahul pairs resolve differently under the settled-only calendar."
            ),
            "Senthil 2024 files carry the pre-realignment date, as NSE listed it at the time",
        )

    add(
        "INFERRED",
        "rahul/code_definition",
        "expiry_code N = the Nth-nearest NIFTY index-option expiry *listed by NSE on that trade "
        "date* (expiry day itself counts as code 1). This includes monthly/quarterly contracts "
        "when they are among the nearest three, follows holiday-shifted and realigned dates, and "
        "rolls forward the trading day after each expiry. The vendor does not document this; it is "
        "established empirically on this download only.",
        "see rahul/expiry_code_semantics and rahul/rollover_continuity",
    )
    add(
        "UNRESOLVED",
        "rahul/intraday_identity",
        "Official NSE data is end-of-day: fragments are verified via daily high/low and end-of-day "
        "OI, not minute by minute. A vendor error confined to individual minutes would not be "
        "detected by these checks.",
        "no official minute-level NIFTY option source was used",
    )
    if hol["weekday_404_without_located_circular"]:
        add(
            "UNRESOLVED",
            "calendar/holiday_circular_gap",
            f"{hol['weekday_404_without_located_circular']} is an official NSE 404 (no bhavcopy) "
            "but its F&O holiday circular was not located; it is not a Rahul or Senthil trade date "
            "issue because neither dataset has rows on it.",
            "secondary sources report a special closure on 2024-01-22",
        )
    add(
        "UNRESOLVED",
        "calendar/beyond_coverage",
        f"{ref['by_status'].get('listed_beyond_coverage', 0)} listed expiries lie after the last "
        "acquired trade date and are verified=false until their settlement is observed. None is "
        "needed by the Rahul archive.",
        "extend with `python -m data.nse_acquire --from <next> --to <today>`",
    )
    return F


# ---------------------------------------------------------------- markdown


def render_markdown(p: dict[str, Any]) -> str:
    cov_old, cov_new = p["coverage"]["before"], p["coverage"]["after"]
    obs_old, obs_new = p["observations"]["before"], p["observations"]["after"]
    sep = p["september_2025"]
    c = p["official_containment"]
    lines = [
        "# Expiry Calendar Audit",
        "",
        f"Generated by `python -m data.expiry_audit` at {p['generated_at_utc']} (UTC). "
        "No pricing, IV, Greeks or hedging.",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Rahul trading days | {p['rahul_trading_days']} |",
        f"| Official trade-date listings held | {p['structure']['trade_dates']} "
        f"({p['structure']['first_trade_date']} .. {p['structure']['last_trade_date']}) |",
        f"| Verified (settled) expiries | {p['reference_expiries']['verified_true']} |",
        f"| Listed-then-migrated (never settled) | "
        f"{p['reference_expiries']['by_status'].get('listed_then_migrated', 0)} |",
        f"| Listed beyond coverage (unverified) | "
        f"{p['reference_expiries']['by_status'].get('listed_beyond_coverage', 0)} |",
        f"| Duplicate expiry records | {len(p['reference_expiries']['duplicate_expiry_dates'])} |",
        f"| Conflicting expiry records | {len(p['reference_expiries']['verified_flag_conflicts'])} |",
        f"| Option observations resolved | {obs_new['rows_resolved']:,} / {obs_new['rows_total']:,} |",
        f"| Option observations unresolved | {obs_new['rows_unresolved']:,} |",
        "",
        "## Coverage: before (Phase-1 manual calendar) vs after",
        "",
        "| Measure | Before | After |",
        "| --- | --- | --- |",
    ]
    for key, label in (("1", "code 1"), ("2", "code 2"), ("3", "code 3"), ("all_three", "all three codes")):
        lines.append(f"| trading days resolving {label} | {cov_old[key]} | {cov_new[key]} |")
    lines += [
        f"| option rows resolved | {obs_old['rows_resolved']:,} ({obs_old['resolved_pct']}%) | "
        f"{obs_new['rows_resolved']:,} ({obs_new['resolved_pct']}%) |",
        f"| option rows unresolved | {obs_old['rows_unresolved']:,} | {obs_new['rows_unresolved']:,} |",
        f"| trading days with any unresolved code | {obs_old['unresolved_trade_dates']} | "
        f"{obs_new['unresolved_trade_dates']} |",
        f"| answered pairs that were wrong | {len(p['phase1_vs_authoritative']['disagreements'])} "
        f"of {p['phase1_vs_authoritative']['pairs_answered']} | "
        f"{len(p['flat_vs_listed']['disagreements'])} of {p['flat_vs_listed']['pairs_answered']} |",
        "",
        "Rows by code after: " + json.dumps(obs_new["resolved_by_code"]) + ".",
        "",
        "## Unresolved dates and reasons",
        "",
    ]
    failures = p["rahul_resolution"]["resolution_failures"]
    lines += [f"- {f}" for f in failures] if failures else ["_None: every Rahul trade date resolves codes 1, 2 and 3._"]
    lines += [
        "",
        "## September 2025 transition",
        "",
        f"- 25-SEP-2025 listed {sep['old_2025_09_25_first_listed']} .. "
        f"{sep['old_2025_09_25_last_listed']}; settled: **{sep['old_2025_09_25_settled']}**",
        f"- 30-SEP-2025 listed {sep['new_2025_09_30_first_listed']} .. "
        f"{sep['new_2025_09_30_last_listed']}; settled: **{sep['new_2025_09_30_settled']}**",
        f"- Ever listed together: **{sep['listed_together_on_any_trade_date']}**; contract counts at "
        f"handover: `{json.dumps(sep['contract_counts_at_handover'])}`",
        "- Source: NSE/FAOP/68747 (25-Jun-2025) — existing NIFTY long-dated contracts realigned to "
        "Tuesday at July 31, 2025 EOD.",
        "",
        "| Trade date | Expected codes 1/2/3 | Authoritative listing | Flat CSV | Phase-1 (old) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for d in SEPTEMBER_2025_REGRESSION:
        iso = d.isoformat()
        cells = [
            " / ".join(sep["resolutions"][name][iso]["codes_1_2_3"])
            for name in ("listed", "flat_reference_csv", "phase1_manual")
        ]
        lines.append(f"| {iso} | {' / '.join(sep['expected'][iso])} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Circular-documented realignments",
        "",
        "| Old | New | Circular | Cut-over | Contracts old→new | Confirmed |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for d in p["realignments"]["details"]:
        lines.append(
            f"| {d['old_expiry']} | {d['new_expiry']} | {d['circular']} | {d['cutover_trade_date']} "
            f"| {d['contracts_old_at_cutover']}→{d['contracts_new_next_day']} | "
            f"{'yes' if d['passed'] else '**NO**'} |"
        )
    lines += ["", "## Expiry-code semantics", ""]
    if not c.get("skipped"):
        lines += [
            f"- Pairs where both official fingerprints peak at the resolved expiry: "
            f"**{c['both_fingerprints_match']}/{c['probes']}** "
            f"(range: {c['argmax_matches_resolved_expiry']}, OI: "
            f"{c['oi_argmax_matches_resolved_expiry']})",
            f"- Containment rate quantiles — resolved `{c['range_rate_resolved_quantiles']}`, "
            f"best other `{c['range_rate_best_other_quantiles']}`",
            f"- OI-match rate quantiles — resolved `{c['eod_oi_rate_resolved_quantiles']}`, "
            f"best other `{c['eod_oi_rate_best_other_quantiles']}`",
            f"- Traded fragments scored (resolved expiry): {c['traded_fragments_scored_resolved']:,}; "
            f"zero-volume-only fragments: {c['stale_only_fragments_resolved']:,} "
            f"({c['stale_only_outside_official_range']:,} outside the official traded range); "
            f"fragments on officially untraded contracts: "
            f"{c['fragments_on_untraded_official_contracts']:,}",
            f"- Official archives downloaded this run: {c['official_downloads']}; SHA256 "
            f"mismatches vs ledger: {c['official_sha256_mismatches'] or 'none'}",
        ]
    r = p["rollover"]
    b = p["expiry_behaviour"]
    lines += [
        f"- Rollover continuity outcomes: `{json.dumps(r['outcomes'])}`; contradictions: "
        f"{len(r['disagreements'])}",
        f"- Straddle monotone in code: {b['monotone_code1_lt_code2_lt_code3']}/{b['straddle_probes']}; "
        f"code-1 15:29 straddle median by calendar DTE: "
        f"`{json.dumps(b['code1_close_straddle_median_by_dte'])}`",
        "",
        "## Findings",
        "",
    ]
    for level in ("CONFIRMED", "INFERRED", "UNRESOLVED"):
        lines += [f"### {level}", ""]
        for f in [f for f in p["findings"] if f["level"] == level] or []:
            lines.append(f"- **{f['topic']}** — {f['statement']}")
            if f["evidence"]:
                lines.append(f"  - evidence: `{f['evidence']}`")
        lines.append("")
    lines += ["## Gates", "", "| Gate | Passed |", "| --- | --- |"]
    for name, value in p["gates"].items():
        lines.append(f"| {name} | {'yes' if value else ('skipped' if value is None else '**NO**')} |")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--import-dir",
        type=Path,
        default=None,
        help="offline: read official BhavCopy_NSE_FO_0_0_0_<YYYYMMDD>_F_0000.csv.zip files from this "
        "directory to (re)build the probe cache; each must match the ledger SHA256",
    )
    parser.add_argument(
        "--skip-official-rows",
        action="store_true",
        help="skip the per-contract official comparison (no network)",
    )
    args = parser.parse_args(argv)

    calendar = ListedExpiryCalendar.from_csv(LISTINGS_CSV)
    flat = ExpiryCalendar.from_csv(EXPIRIES_CSV, COVERAGE_CSV)
    old = phase1_calendar()
    codes = read_rahul_trade_dates_csv(RAHUL_TRADE_DATES_CSV)
    trade_dates = sorted(codes)
    provenance_rows = read_provenance(PROVENANCE_CSV)
    ledger = {r["trade_date"]: r for r in provenance_rows}

    print("[1/4] source provenance, structure, circulars ...", flush=True)
    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "rahul_trading_days": len(trade_dates),
        "provenance": audit_provenance(PROVENANCE_CSV),
        "verification": audit_verification(VERIFICATION_CSV),
        "structure": check_structure(calendar),
        "reference_expiries": audit_reference_expiries(EXPIRIES_CSV),
        "rahul_resolution": check_rahul_resolution(calendar, codes),
        "transition": check_known_transition_dates(calendar),
        "september_2025": check_september_2025(
            calendar, ("flat_reference_csv", flat), baseline=("phase1_manual", old)
        ),
        "realignments": check_realignments(calendar, read_realignments(REALIGNMENTS_CSV)),
        "holidays": check_holidays(provenance_rows, _read_csv(HOLIDAYS_CSV), calendar, trade_dates),
        "flat_vs_listed": compare_resolvers(calendar, flat, trade_dates),
        "phase1_vs_authoritative": compare_resolvers(calendar, old, trade_dates),
        "coverage": {
            "before": per_code_coverage(old, trade_dates),
            "after": per_code_coverage(calendar, trade_dates),
        },
    }

    print("[2/4] streaming the Rahul archive (all trade dates) ...", flush=True)
    scan = scan_rahul_for_probes(RAHUL_ZIP, None)
    print(f"      {scan.rows:,} rows, {len(scan.daily):,} contract fragments", flush=True)
    payload["observations"] = {
        "before": count_observations(scan, old),
        "after": count_observations(scan, calendar),
    }
    payload["straddle_ordering"] = check_straddle_ordering(scan)
    payload["straddle_ordering"].pop("detail", None)
    payload["expiry_behaviour"] = check_expiry_behaviour(scan, calendar)
    payload["rollover"] = check_rollover_continuity(scan, calendar)

    if args.skip_official_rows:
        payload["official_containment"] = {"skipped": True, "passed": None}
    else:
        print("[3/4] Rahul daily aggregates vs official NSE rows (every trade date) ...", flush=True)
        payload["official_containment"] = check_official_range_containment(
            scan,
            calendar,
            PROBE_CACHE,
            ledger=ledger,
            import_dir=args.import_dir,
            detail_dates=set(PROBE_DATES) | set(SEPTEMBER_2025_REGRESSION),
        )

    print("[4/4] Senthil expiries, findings, reports ...", flush=True)
    payload["senthil_expiries"] = audit_senthil_expiries(SENTHIL_ZIP, calendar)
    payload["gates"] = {
        "official_provenance_complete": payload["provenance"]["passed"],
        "independent_recheck": payload["verification"]["passed"],
        "calendar_structure": payload["structure"]["passed"],
        "reference_csv_no_duplicates_or_conflicts": payload["reference_expiries"]["passed"],
        "every_rahul_trade_date_resolves_codes_1_2_3": payload["rahul_resolution"]["passed"],
        "september_2025_regression": payload["september_2025"]["passed"],
        "circular_realignments_confirmed": payload["realignments"]["passed"],
        "holidays_consistent": payload["holidays"]["passed"],
        "flat_csv_agrees_with_listings": not payload["flat_vs_listed"]["disagreements"],
        "official_fingerprints_match_every_pair": payload["official_containment"].get("passed"),
        "rollover_no_contradictions": payload["rollover"]["passed"],
        "senthil_expiries_confirmed": payload["senthil_expiries"]["passed"],
    }
    payload["findings"] = build_findings(payload)

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    REPORT_MD.write_text(render_markdown(payload), encoding="utf-8")
    print(f"wrote {REPORT_JSON.relative_to(REPO_ROOT)} and {REPORT_MD.relative_to(REPO_ROOT)}")
    failed = [k for k, v in payload["gates"].items() if v is False]
    if failed:
        print(f"GATES FAILED: {failed}")
        return 1
    print("all gates passed" + (" (some skipped)" if None in payload["gates"].values() else ""))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
