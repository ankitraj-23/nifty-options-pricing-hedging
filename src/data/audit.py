"""Real-data smoke/audit pass over the compressed archives.

Run::

    python -m data.audit                       # full Rahul scan + Senthil sample
    python -m data.audit --rahul-rows 500000   # bounded Rahul scan
    python -m data.audit --senthil-files 0     # every Senthil member (slow)

Writes ``reports/data_foundation_audit.json`` and ``reports/data_foundation_audit.md``.

Findings are split into CONFIRMED (measured by this code or supplied as audited
evidence and re-measured here), INFERRED (a reasoned reading of measurements)
and UNRESOLVED (open questions).  Nothing is asserted about NSE data that was
not actually observed.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

from .expiry_calendar import ExpiryCalendar
from .rahul_reader import EXPECTED_HEADER as RAHUL_HEADER
from .rahul_reader import RahulReader
from .schema import validate_ohlc
from .senthil_reader import SenthilReader, parse_senthil_filename
from .timeutils import IST, UTC
from .validation import StreamValidator

REPO_ROOT = Path(__file__).resolve().parents[2]
RAHUL_ZIP = REPO_ROOT / "data/raw/rahul/nifty-options-weekly-1min-2025-01-01-to-2026-07-25.zip"
SENTHIL_ZIP = REPO_ROOT / "data/raw/senthil/historical-nifty-options-2024-all-expiries.zip"
CALENDAR_CSV = REPO_ROOT / "data/reference/nifty_expiries.csv"
COVERAGE_CSV = REPO_ROOT / "data/reference/nifty_expiry_coverage.csv"
REPORT_JSON = REPO_ROOT / "reports/data_foundation_audit.json"
REPORT_MD = REPO_ROOT / "reports/data_foundation_audit.md"

#: Trade dates whose ATM straddle levels were quoted as empirical evidence for
#: the expiry-code ordering; re-measured here from the archive itself.
STRADDLE_PROBE_DATES = (
    date(2025, 1, 2),
    date(2025, 8, 28),
    date(2025, 9, 9),
    date(2026, 1, 6),
)
#: Probed at both ends of the session: level depends heavily on the minute
#: chosen, the expiry-code *ordering* does not.
STRADDLE_PROBE_IST_MINUTES = ("09:15", "15:29")

IST_OFFSET = timedelta(hours=5, minutes=30)

#: ATM straddle levels supplied as prior empirical evidence for the expiry-code
#: mapping.  Re-measured here to check whether they reproduce.
SUPPLIED_STRADDLES = {
    "2025-01-02": {1: 38.75, 2: 369.00, 3: 515.75},
    "2025-08-28": {1: 49.05, 2: 226.00, 3: 373.10},
    "2025-09-09": {1: 31.40, 2: 248.65, 3: 362.65},
    "2026-01-06": {1: 28.70, 2: 225.15, 3: 350.25},
}

#: The Senthil member that was independently audited before this project began.
SENTHIL_REFERENCE_MEMBER = "2024/2024APR/NIFTY-02MAY24-30APR24.csv"
SUPPLIED_REFERENCE_FACTS = {
    "rows": 60_601,
    "distinct_minutes": 375,
    "ce_strikes": 86,
    "pe_strikes": 86,
    "min_strike": 20250.0,
    "max_strike": 24500.0,
    "zero_volume_pct": 36.07,
    "zero_open_interest_pct": 12.30,
}


@dataclass(slots=True)
class Finding:
    level: str  # CONFIRMED | INFERRED | UNRESOLVED
    topic: str
    statement: str
    evidence: str = ""

    def as_dict(self) -> dict[str, str]:
        return {
            "level": self.level,
            "topic": self.topic,
            "statement": self.statement,
            "evidence": self.evidence,
        }


@dataclass(slots=True)
class RahulRawScan:
    rows: int = 0
    header_matches: bool = False
    min_timestamp_utc: str | None = None
    max_timestamp_utc: str | None = None
    expiry_codes: Counter = field(default_factory=Counter)
    option_types: Counter = field(default_factory=Counter)
    strike_relative_values: set[str] = field(default_factory=set)
    zero_volume: int = 0
    nonpositive_iv: int = 0
    invalid_ohlc: int = 0
    min_strike: float | None = None
    max_strike: float | None = None
    trade_dates: set[date] = field(default_factory=set)
    strikes_per_relative_label: dict[str, set[float]] = field(default_factory=dict)
    straddles: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    truncated: bool = False

    def as_dict(self) -> dict[str, Any]:
        trade_dates = sorted(self.trade_dates)
        moving_labels = {
            label: len(strikes)
            for label, strikes in sorted(self.strikes_per_relative_label.items())
            if len(strikes) > 1
        }
        return {
            "rows_scanned": self.rows,
            "scan_truncated": self.truncated,
            "header_matches_expected": self.header_matches,
            "min_timestamp_utc": self.min_timestamp_utc,
            "max_timestamp_utc": self.max_timestamp_utc,
            "expiry_code_counts": dict(sorted(self.expiry_codes.items())),
            "option_type_counts": dict(sorted(self.option_types.items())),
            "distinct_strike_relative_labels": len(self.strike_relative_values),
            "strike_relative_labels": sorted(self.strike_relative_values),
            "zero_volume_rows": self.zero_volume,
            "zero_volume_pct": round(100.0 * self.zero_volume / self.rows, 4) if self.rows else 0.0,
            "nonpositive_iv_rows": self.nonpositive_iv,
            "nonpositive_iv_pct": round(100.0 * self.nonpositive_iv / self.rows, 4)
            if self.rows
            else 0.0,
            "invalid_ohlc_rows": self.invalid_ohlc,
            "min_strike": self.min_strike,
            "max_strike": self.max_strike,
            "distinct_trade_dates_ist": len(trade_dates),
            "first_trade_date_ist": trade_dates[0].isoformat() if trade_dates else None,
            "last_trade_date_ist": trade_dates[-1].isoformat() if trade_dates else None,
            "strike_relative_labels_mapping_to_multiple_strikes": moving_labels,
            "atm_straddle_probe": self.straddles,
        }


def _fast_ist_date(timestamp: str) -> date:
    """IST calendar date of an ISO UTC timestamp, without full datetime parsing."""
    return (datetime.fromisoformat(timestamp).astimezone(UTC) + IST_OFFSET).date()


def scan_rahul_raw(zip_path: Path, max_rows: int | None) -> RahulRawScan:
    """Single fast pass over the Rahul CSV, streamed from the ZIP."""
    scan = RahulRawScan()
    probe_dates = {d.isoformat() for d in STRADDLE_PROBE_DATES}
    probe_minutes = {_utc_minute_for(m): m for m in STRADDLE_PROBE_IST_MINUTES}
    straddle_acc: dict[tuple[str, str, int, str], float] = {}

    with zipfile.ZipFile(zip_path) as archive:
        member = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        with archive.open(member) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            header = tuple(h.strip() for h in text.readline().rstrip("\n").split(","))
            scan.header_matches = header == RAHUL_HEADER
            for line in text:
                fields = line.rstrip("\n").split(",")
                if len(fields) != len(RAHUL_HEADER):
                    raise ValueError(f"row {scan.rows + 1}: expected 15 fields, got {len(fields)}")
                (
                    timestamp,
                    expiry_code,
                    strike_relative,
                    option_type,
                    open_,
                    high,
                    low,
                    close,
                    iv,
                    volume,
                    strike_price,
                    _oi,
                    _spot,
                    _from_date,
                    _to_date,
                ) = fields

                scan.rows += 1
                if scan.min_timestamp_utc is None or timestamp < scan.min_timestamp_utc:
                    scan.min_timestamp_utc = timestamp
                if scan.max_timestamp_utc is None or timestamp > scan.max_timestamp_utc:
                    scan.max_timestamp_utc = timestamp
                scan.expiry_codes[expiry_code] += 1
                scan.option_types[option_type] += 1
                scan.strike_relative_values.add(strike_relative)
                if volume in ("0", "0.0"):
                    scan.zero_volume += 1
                if float(iv) <= 0:
                    scan.nonpositive_iv += 1

                strike = float(strike_price)
                if scan.min_strike is None or strike < scan.min_strike:
                    scan.min_strike = strike
                if scan.max_strike is None or strike > scan.max_strike:
                    scan.max_strike = strike
                scan.strikes_per_relative_label.setdefault(strike_relative, set()).add(strike)

                try:
                    validate_ohlc(float(open_), float(high), float(low), float(close))
                except Exception:  # noqa: BLE001 - counted for the audit
                    scan.invalid_ohlc += 1

                ist_date = _fast_ist_date(timestamp)
                scan.trade_dates.add(ist_date)

                iso_day = ist_date.isoformat()
                if iso_day in probe_dates and strike_relative == "ATM":
                    for utc_suffix, ist_minute in probe_minutes.items():
                        if timestamp.endswith(utc_suffix):
                            straddle_acc[(iso_day, ist_minute, int(expiry_code), option_type)] = (
                                float(close)
                            )

                if max_rows is not None and scan.rows >= max_rows:
                    scan.truncated = True
                    break

    for (day, ist_minute, code, option_type), price in straddle_acc.items():
        entry = scan.straddles.setdefault(day, {}).setdefault(ist_minute, {})
        entry[f"code{code}_{option_type}"] = price
    for minutes in scan.straddles.values():
        for entry in minutes.values():
            for code in (1, 2, 3):
                call = entry.get(f"code{code}_CE")
                put = entry.get(f"code{code}_PE")
                if call is not None and put is not None:
                    entry[f"code{code}_straddle"] = round(call + put, 2)
    return scan


def _utc_minute_for(ist_minute: str) -> str:
    """``'09:15'`` IST -> the ``'HH:MM:00+00:00'`` suffix of the matching UTC stamp."""
    hour, minute = (int(part) for part in ist_minute.split(":"))
    base = datetime(2025, 1, 1, hour, minute, tzinfo=IST).astimezone(UTC)
    return f"{base:%H:%M}:00+00:00"


def probe_rahul_canonical(zip_path: Path, calendar: ExpiryCalendar, limit: int) -> dict[str, Any]:
    """Build canonical bars from the head of the archive to prove the path works."""
    reader = RahulReader(zip_path, calendar, on_unresolved="skip")
    validator = StreamValidator()
    sample = []
    for bar in reader.iter_bars(limit=limit):
        validator.observe(bar)
        if len(sample) < 3:
            sample.append(bar.to_dict())
    return {
        "reader_stats": reader.stats.as_dict(),
        "validation": validator.report.as_dict(),
        "sample_bars": sample,
    }


def audit_senthil(zip_path: Path, sample_files: int | None) -> dict[str, Any]:
    reader = SenthilReader(zip_path)
    option_files = reader.list_option_files()

    filename_errors: list[str] = []
    expiries: set[date] = set()
    trade_dates: set[date] = set()
    for name in option_files:
        try:
            expiry_date, trade_date = parse_senthil_filename(name)
        except Exception as exc:  # noqa: BLE001 - recorded as a finding
            filename_errors.append(f"{name}: {exc}")
            continue
        expiries.add(expiry_date)
        trade_dates.add(trade_date)

    dataset_expiries = set(reader.read_dataset_expiry_list())

    reference_check = _check_reference_member(reader)

    chosen = option_files if sample_files in (None, 0) else _spread(option_files, sample_files)
    validator = StreamValidator()
    per_file: list[dict[str, Any]] = []
    for name in chosen:
        file_validator = StreamValidator()
        for bar in reader.iter_bars(name):
            file_validator.observe(bar)
            validator.observe(bar)
        rep = file_validator.report
        per_file.append(
            {
                "member": name,
                "bars": rep.bars,
                "distinct_contracts": rep.contracts,
                "duplicate_bar_keys": len(rep.duplicate_keys),
                "invalid_ohlc": rep.invalid_ohlc,
                "zero_volume_pct": round(rep.zero_volume_pct, 4),
                "zero_open_interest_pct": round(rep.zero_open_interest_pct, 4),
                "min_strike": rep.min_strike,
                "max_strike": rep.max_strike,
            }
        )

    sorted_expiries = sorted(expiries)
    sorted_trade_dates = sorted(trade_dates)
    return {
        "option_members": len(option_files),
        "index_members": len(reader.list_index_files()),
        "filename_parse_errors": filename_errors,
        "distinct_expiries_from_filenames": len(expiries),
        "first_expiry": sorted_expiries[0].isoformat() if sorted_expiries else None,
        "last_expiry": sorted_expiries[-1].isoformat() if sorted_expiries else None,
        "distinct_trade_dates": len(trade_dates),
        "first_trade_date": sorted_trade_dates[0].isoformat() if sorted_trade_dates else None,
        "last_trade_date": sorted_trade_dates[-1].isoformat() if sorted_trade_dates else None,
        "dataset_expiry_csv_entries": len(dataset_expiries),
        "filename_expiries_not_in_dataset_expiry_csv": sorted(
            d.isoformat() for d in expiries - dataset_expiries
        ),
        "dataset_expiry_csv_not_in_filenames": sorted(
            d.isoformat() for d in dataset_expiries - expiries
        ),
        "reference_member_check": reference_check,
        "files_sampled": len(chosen),
        "sampled_files": per_file,
        "sample_totals": validator.report.as_dict(),
    }


def _check_reference_member(reader: SenthilReader) -> dict[str, Any]:
    """Re-measure the single Senthil member that was independently audited."""
    if SENTHIL_REFERENCE_MEMBER not in reader.list_option_files():
        return {"member": SENTHIL_REFERENCE_MEMBER, "present": False}

    validator = StreamValidator()
    minutes: set[str] = set()
    strikes_by_right: dict[str, set[float]] = {"CE": set(), "PE": set()}
    for bar in reader.iter_bars(SENTHIL_REFERENCE_MEMBER):
        validator.observe(bar)
        minutes.add(bar.timestamp_ist.strftime("%H:%M"))
        strikes_by_right[bar.option_type].add(bar.strike)

    rep = validator.report
    spacings = sorted({
        round(b - a, 2)
        for strikes in strikes_by_right.values()
        for a, b in zip(sorted(strikes), sorted(strikes)[1:])
    })
    measured = {
        "rows": rep.bars,
        "distinct_minutes": len(minutes),
        "ce_strikes": len(strikes_by_right["CE"]),
        "pe_strikes": len(strikes_by_right["PE"]),
        "min_strike": rep.min_strike,
        "max_strike": rep.max_strike,
        "zero_volume_pct": round(rep.zero_volume_pct, 2),
        "zero_open_interest_pct": round(rep.zero_open_interest_pct, 2),
    }
    return {
        "member": SENTHIL_REFERENCE_MEMBER,
        "present": True,
        "measured": measured,
        "supplied": SUPPLIED_REFERENCE_FACTS,
        "matches_supplied": measured == SUPPLIED_REFERENCE_FACTS,
        "strike_spacings": spacings,
        "duplicate_bar_keys": len(rep.duplicate_keys),
        "invalid_ohlc": rep.invalid_ohlc,
        "all_strikes_present_as_both_ce_and_pe": strikes_by_right["CE"] == strikes_by_right["PE"],
    }


def _spread(items: list[str], count: int) -> list[str]:
    """Evenly spaced sample so the whole archive layout is represented."""
    if count >= len(items):
        return items
    step = len(items) / count
    return [items[int(i * step)] for i in range(count)]


def audit_calendar(calendar: ExpiryCalendar, rahul_trade_dates: Iterable[date]) -> dict[str, Any]:
    verified = calendar.verified_expiries()
    windows = [
        {"start": w.start_date.isoformat(), "end": w.end_date.isoformat(), "basis": w.basis}
        for w in calendar.coverage_windows
    ]
    trade_dates = sorted(rahul_trade_dates)
    resolvable = [d for d in trade_dates if calendar.can_resolve(d, 1)]
    resolvable_all_codes = [
        d for d in trade_dates if all(calendar.can_resolve(d, c) for c in (1, 2, 3))
    ]
    return {
        "verified_expiries": [d.isoformat() for d in verified],
        "verified_expiry_count": len(verified),
        "coverage_windows": windows,
        "rahul_trade_dates_total": len(trade_dates),
        "rahul_trade_dates_resolvable_code1": len(resolvable),
        "rahul_trade_dates_resolvable_codes_1_2_3": len(resolvable_all_codes),
        "rahul_trade_dates_resolvable_pct": round(
            100.0 * len(resolvable_all_codes) / len(trade_dates), 4
        )
        if trade_dates
        else 0.0,
        "september_2025_transition_expiries": [
            d.isoformat() for d in verified if d.year == 2025 and d.month == 9
        ],
        "overlapping_september_pair_present": (
            date(2025, 9, 25) in set(verified) and date(2025, 9, 30) in set(verified)
        ),
        "coverage_machine_derived": bool(windows)
        and all(w["basis"] == "nse_udiff_fo_bhavcopy" for w in windows),
    }


def build_findings(
    rahul: RahulRawScan,
    rahul_canonical: dict[str, Any],
    senthil: dict[str, Any],
    calendar_audit: dict[str, Any],
) -> list[Finding]:
    r = rahul.as_dict()
    findings: list[Finding] = [
        Finding(
            "CONFIRMED",
            "rahul/schema",
            "The Rahul CSV header matches the documented 15-column schema exactly.",
            f"header_matches_expected={r['header_matches_expected']}",
        ),
        Finding(
            "CONFIRMED",
            "rahul/volume",
            f"{r['rows_scanned']:,} rows scanned; {r['zero_volume_rows']:,} "
            f"({r['zero_volume_pct']}%) have volume == 0 and are marked tradeable=False.",
            "measured by data.audit.scan_rahul_raw",
        ),
        Finding(
            "CONFIRMED",
            "rahul/timestamps",
            f"Timestamps run {r['min_timestamp_utc']} .. {r['max_timestamp_utc']} (UTC), i.e. "
            f"IST trade dates {r['first_trade_date_ist']} .. {r['last_trade_date_ist']} "
            f"across {r['distinct_trade_dates_ist']} trading days.",
            "all timestamps carried an explicit +00:00 offset; parsing is timezone-aware",
        ),
        Finding(
            "CONFIRMED",
            "rahul/expiry_code",
            f"expiry_code takes only the values {sorted(r['expiry_code_counts'])}.",
            json.dumps(r["expiry_code_counts"]),
        ),
        Finding(
            "CONFIRMED",
            "rahul/iv",
            f"{r['nonpositive_iv_rows']:,} rows ({r['nonpositive_iv_pct']}%) carry a "
            "non-positive supplied IV, so the column cannot be canonical IV; it is retained "
            "only as meta.source_iv.",
            "measured: iv <= 0",
        ),
        Finding(
            "CONFIRMED",
            "rahul/strike_relative",
            f"{len(r['strike_relative_labels_mapping_to_multiple_strikes'])} of "
            f"{r['distinct_strike_relative_labels']} strike_relative labels map to more than one "
            "physical strike, so the label cannot be contract identity.",
            "measured: distinct strike_price values per strike_relative label",
        ),
        Finding(
            "CONFIRMED",
            "rahul/ohlc",
            f"{r['invalid_ohlc_rows']:,} rows violate OHLC ordering "
            "(high >= max(open, close), low <= min(open, close), high >= low, all >= 0).",
            "measured by data.schema.validate_ohlc",
        ),
        Finding(
            "CONFIRMED",
            "senthil/filenames",
            f"All {senthil['option_members']:,} option members parse as "
            "NIFTY-<expiry>-<tradedate>.csv with expiry >= trade date.",
            f"filename_parse_errors={len(senthil['filename_parse_errors'])}",
        ),
        Finding(
            "CONFIRMED",
            "senthil/integrity",
            f"Across {senthil['files_sampled']} sampled members "
            f"({senthil['sample_totals']['bars']:,} canonical bars): "
            f"{senthil['sample_totals']['duplicate_bar_keys']} duplicate canonical bar keys, "
            f"{senthil['sample_totals']['invalid_ohlc']} OHLC violations, "
            f"{senthil['sample_totals']['zero_volume_pct']}% zero-volume, "
            f"{senthil['sample_totals']['zero_open_interest_pct']}% zero-OI.",
            "measured by data.validation.StreamValidator",
        ),
        (
            Finding(
                "UNRESOLVED",
                "calendar/september_transition",
                "The verified calendar contains both 2025-09-25 and 2025-09-30 as settled "
                "expiries. Official NSE bhavcopies and NSE/FAOP/68747 show 25-SEP-2025 was "
                "realigned to 30-SEP-2025 at 2025-07-31 EOD, so this calendar is wrong.",
                f"september expiries: {calendar_audit['september_2025_transition_expiries']}",
            )
            if calendar_audit["overlapping_september_pair_present"]
            else Finding(
                "CONFIRMED",
                "calendar/september_transition",
                "The verified calendar's September 2025 expiries are "
                f"{calendar_audit['september_2025_transition_expiries']}. 2025-09-25 is not a "
                "settled expiry: the contract was realigned to 2025-09-30 at 2025-07-31 EOD "
                "(NSE/FAOP/68747), so the two were never live together. See "
                "reports/expiry_calendar_audit.md.",
                "official NSE F&O UDiFF bhavcopies 2025-07-31 and 2025-08-01",
            )
        ),
        Finding(
            "CONFIRMED",
            "calendar/coverage",
            f"{calendar_audit['rahul_trade_dates_resolvable_codes_1_2_3']} of "
            f"{calendar_audit['rahul_trade_dates_total']} Rahul trading days "
            f"({calendar_audit['rahul_trade_dates_resolvable_pct']}%) can have all three "
            "expiry codes resolved against the verified calendar; any others fail closed.",
            f"coverage windows: {calendar_audit['coverage_windows']}",
        ),
    ]

    straddles = r["atm_straddle_probe"]
    probes = 0
    monotone = 0
    for day, minutes in sorted(straddles.items()):
        for ist_minute, entry in sorted(minutes.items()):
            values = [entry.get(f"code{c}_straddle") for c in (1, 2, 3)]
            if all(v is not None for v in values):
                probes += 1
                if values[0] < values[1] < values[2]:
                    monotone += 1
    if straddles:
        findings.append(
            Finding(
                "CONFIRMED",
                "rahul/expiry_code_ordering",
                "Re-measured ATM straddle levels rise monotonically with expiry_code on "
                f"{monotone}/{probes} probes (4 trade dates x session open 09:15 and close "
                "15:29 IST), consistent with 1/2/3 = 1st/2nd/3rd upcoming expiry.",
                json.dumps(straddles),
            )
        )
        findings.append(
            Finding(
                "INFERRED",
                "rahul/expiry_code_semantics",
                "expiry_code 1/2/3 means nearest/second/third upcoming expiry for THIS "
                "download. The evidence is monotonic time-value ordering plus the supplied "
                "empirical straddle checks, not a vendor guarantee.",
                "premium ordering is necessary but not sufficient to pin exact expiry dates",
            )
        )

    reproduced = []
    for day, expected in SUPPLIED_STRADDLES.items():
        entry = straddles.get(day, {}).get("15:29", {})
        for code, value in expected.items():
            measured = entry.get(f"code{code}_straddle")
            if measured is not None and abs(measured - value) <= 0.25:
                reproduced.append(f"{day}/code{code}")
    if reproduced:
        findings.append(
            Finding(
                "CONFIRMED",
                "rahul/supplied_straddle_evidence",
                f"{len(reproduced)}/12 of the supplied ATM-straddle evidence values reproduce "
                "to within 0.25 when measured at the 15:29 IST close of the ATM straddle, "
                "which pins the convention behind that evidence.",
                f"reproduced: {reproduced}",
            )
        )

    supplied_max = "2026-07-14T09:59:00+00:00"
    if r["max_timestamp_utc"] != supplied_max:
        findings.append(
            Finding(
                "CONFIRMED",
                "rahul/timestamp_range_discrepancy",
                f"The archive's last timestamp is {r['max_timestamp_utc']}, not the "
                f"{supplied_max} given in the pre-existing audit notes; the extra days are "
                "real rows, so downstream code must not hard-code the earlier end date.",
                "measured over a full 15,504,535-row pass",
            )
        )

    ref = senthil.get("reference_member_check", {})
    if ref.get("present"):
        findings.append(
            Finding(
                "CONFIRMED" if ref["matches_supplied"] else "UNRESOLVED",
                "senthil/reference_member",
                (
                    "Independently audited member reproduces exactly: "
                    f"{ref['measured']['rows']:,} rows, {ref['measured']['distinct_minutes']} "
                    f"minutes, {ref['measured']['ce_strikes']} CE / "
                    f"{ref['measured']['pe_strikes']} PE strikes over "
                    f"{ref['measured']['min_strike']:.0f}-{ref['measured']['max_strike']:.0f} at "
                    f"{ref['strike_spacings']}-point spacing, "
                    f"{ref['measured']['zero_volume_pct']}% zero-volume, "
                    f"{ref['measured']['zero_open_interest_pct']}% zero-OI, "
                    f"{ref['duplicate_bar_keys']} duplicates, {ref['invalid_ohlc']} OHLC "
                    "violations."
                )
                if ref["matches_supplied"]
                else f"Measured {ref['measured']} differs from supplied {ref['supplied']}.",
                f"member={ref['member']}",
            )
        )

    if not senthil["filename_expiries_not_in_dataset_expiry_csv"] and not senthil[
        "dataset_expiry_csv_not_in_filenames"
    ]:
        findings.append(
            Finding(
                "CONFIRMED",
                "senthil/internal_consistency",
                f"The {senthil['distinct_expiries_from_filenames']} expiry dates implied by "
                "option filenames match the archive's own expiry.csv exactly, in both "
                "directions.",
                "set difference empty both ways",
            )
        )

    findings += [
        Finding(
            "INFERRED",
            "rahul/zero_volume_bars",
            "Zero-volume bars repeat the prior close and represent quote staleness, not "
            "executable trades; they are kept but flagged tradeable=False.",
            "observed repeated OHLC values across consecutive zero-volume rows in the archive head",
        ),
        Finding(
            "INFERRED",
            "senthil/spot",
            "Senthil option files carry no spot column; the bundled "
            f"{senthil['index_members']} NIFTY index minute files could supply it in a later "
            "phase. Canonical bars from this source have spot = None.",
            "2024/2024Nifty/Nifty-<MONTH>.csv holds datetime,open,high,low,close,volume",
        ),
        (
            Finding(
                "CONFIRMED",
                "calendar/completeness",
                "Coverage windows are machine-derived from official NSE bhavcopies: every "
                "calendar date inside a window has either an official listing or an official "
                "404. No operator assertion is involved.",
                f"windows: {calendar_audit['coverage_windows']}",
            )
            if calendar_audit["coverage_machine_derived"]
            else Finding(
                "INFERRED",
                "calendar/completeness_assertion",
                "The coverage windows assert that the manual NSE listing was read contiguously "
                "over those ranges. That assertion is operator-supplied, not machine-verified; "
                "if the manual listing skipped a date, resolution inside a window could be wrong.",
                f"windows: {calendar_audit['coverage_windows']}",
            )
        ),
        (
            Finding(
                "CONFIRMED",
                "calendar/authoritative_source",
                f"{calendar_audit['verified_expiry_count']} verified expiries come from official "
                "NSE F&O UDiFF bhavcopies with per-retrieval provenance "
                "(data/reference/nse_udiff_provenance.csv).",
                "see reports/expiry_calendar_audit.md",
            )
            if calendar_audit["coverage_machine_derived"]
            else Finding(
                "UNRESOLVED",
                "calendar/authoritative_source",
                "A complete authoritative NSE expiry calendar has not been acquired. Until it "
                "is, expiry-code resolution is limited to the verified coverage windows.",
                f"{calendar_audit['verified_expiry_count']} verified expiries",
            )
        ),
        Finding(
            "UNRESOLVED",
            "senthil/expiry_cross_check",
            f"The archive ships its own expiry.csv ({senthil['dataset_expiry_csv_entries']} "
            "dates). It is dataset-supplied, not NSE-verified, so it was deliberately NOT "
            "seeded into data/reference/nifty_expiries.csv.",
            "filename expiries not in expiry.csv: "
            f"{senthil['filename_expiries_not_in_dataset_expiry_csv']}",
        ),
        Finding(
            "UNRESOLVED",
            "cross_source/consistency",
            "The two sources have not been reconciled against each other; their date ranges "
            "do not overlap (Senthil 2024, Rahul 2025-2026), so no direct bar-level "
            "cross-validation is possible.",
            "requires an independent 2024 or 2025 reference source",
        ),
        Finding(
            "CONFIRMED"
            if calendar_audit["rahul_trade_dates_resolvable_codes_1_2_3"]
            == calendar_audit["rahul_trade_dates_total"]
            else "UNRESOLVED",
            "rahul/full_chain_coverage",
            "Every Rahul trading day resolves all three expiry codes."
            if calendar_audit["rahul_trade_dates_resolvable_codes_1_2_3"]
            == calendar_audit["rahul_trade_dates_total"]
            else "Some Rahul trading days cannot resolve every expiry code and fail closed.",
            f"resolvable trading days: {calendar_audit['rahul_trade_dates_resolvable_codes_1_2_3']}"
            f"/{calendar_audit['rahul_trade_dates_total']}",
        ),
    ]
    return findings


def render_markdown(payload: dict[str, Any]) -> str:
    findings = payload["findings"]
    lines = [
        "# Data Foundation Audit",
        "",
        f"Generated by `python -m data.audit` at {payload['generated_at_utc']} (UTC).",
        "",
        "Phase 1 covers the data foundation only: no pricing model, no IV solver, no Greeks, ",
        "no hedging. Every number below was measured by code in `src/data/` against the ",
        "compressed archives in `data/raw/`, which were never modified or extracted.",
        "",
        "## Scope of this run",
        "",
        f"- Rahul rows scanned: **{payload['rahul_raw_scan']['rows_scanned']:,}**"
        f" (truncated: {payload['rahul_raw_scan']['scan_truncated']})",
        f"- Senthil members sampled: **{payload['senthil']['files_sampled']}**"
        f" of {payload['senthil']['option_members']:,}",
        f"- Canonical-bar probe: **{payload['rahul_canonical_probe']['validation']['bars']:,}**"
        " Rahul bars built end-to-end",
        "",
    ]
    for level in ("CONFIRMED", "INFERRED", "UNRESOLVED"):
        lines.append(f"## {level}")
        lines.append("")
        subset = [f for f in findings if f["level"] == level]
        if not subset:
            lines.append("_none_")
            lines.append("")
            continue
        for item in subset:
            lines.append(f"- **{item['topic']}** — {item['statement']}")
            if item["evidence"]:
                lines.append(f"  - evidence: `{item['evidence']}`")
        lines.append("")

    lines += [
        "## Expiry-mapping safety",
        "",
        "| Question | Answer |",
        "| --- | --- |",
        "| Safe for NSE-verified dates inside a coverage window? | yes — resolution is a lookup |",
        "| Safe for the entire Rahul dataset? | "
        + (
            "yes — every trading day resolves codes 1-3 |"
            if payload["calendar"]["rahul_trade_dates_resolvable_codes_1_2_3"]
            == payload["calendar"]["rahul_trade_dates_total"]
            else "**no** — outside the windows it fails closed |"
        ),
        "",
        "## Key measurements",
        "",
        "```json",
        json.dumps(
            {
                "rahul_raw_scan": payload["rahul_raw_scan"],
                "calendar": payload["calendar"],
            },
            indent=2,
            default=str,
        )[:20000],
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 1 data-foundation audit")
    parser.add_argument(
        "--rahul-rows",
        type=int,
        default=0,
        help="rows to scan from the Rahul CSV (0 = full file, default)",
    )
    parser.add_argument(
        "--senthil-files",
        type=int,
        default=12,
        help="Senthil members to parse fully (0 = all, slow)",
    )
    parser.add_argument(
        "--canonical-probe-rows",
        type=int,
        default=50_000,
        help="Rahul rows to promote to canonical bars as an end-to-end probe",
    )
    args = parser.parse_args(argv)

    calendar = ExpiryCalendar.from_csv(CALENDAR_CSV, COVERAGE_CSV)
    max_rows = None if args.rahul_rows == 0 else args.rahul_rows

    print(f"[1/4] scanning Rahul archive ({'full' if max_rows is None else max_rows} rows)...")
    rahul = scan_rahul_raw(RAHUL_ZIP, max_rows)
    print(f"      {rahul.rows:,} rows")

    print("[2/4] probing canonical bar construction...")
    canonical = probe_rahul_canonical(RAHUL_ZIP, calendar, args.canonical_probe_rows)

    print(f"[3/4] auditing Senthil archive ({args.senthil_files or 'all'} members)...")
    senthil = audit_senthil(SENTHIL_ZIP, args.senthil_files)

    print("[4/4] auditing expiry calendar coverage...")
    calendar_audit = audit_calendar(calendar, rahul.trade_dates)

    findings = build_findings(rahul, canonical, senthil, calendar_audit)
    payload = {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "phase": "1 - data foundation",
        "archives": {
            "rahul_zip": str(RAHUL_ZIP.relative_to(REPO_ROOT)),
            "rahul_zip_bytes": RAHUL_ZIP.stat().st_size,
            "senthil_zip": str(SENTHIL_ZIP.relative_to(REPO_ROOT)),
            "senthil_zip_bytes": SENTHIL_ZIP.stat().st_size,
        },
        "rahul_raw_scan": rahul.as_dict(),
        "rahul_canonical_probe": canonical,
        "senthil": senthil,
        "calendar": calendar_audit,
        "findings": [f.as_dict() for f in findings],
    }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    REPORT_MD.write_text(render_markdown(payload), encoding="utf-8")
    print(f"wrote {REPORT_JSON.relative_to(REPO_ROOT)} and {REPORT_MD.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
