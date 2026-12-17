"""Tests of the publication layer (src/publication): aggregate-only report generation and checks.

None of these tests reads market data or touches the holdout evaluation; the clean-environment test
builds the report in a temporary directory that contains no ``data/`` tree at all.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from publication import build, checks, values

ROOT = Path(__file__).resolve().parents[1]
HAVE_PANDOC = shutil.which("pandoc") is not None
HAVE_LATEX = shutil.which("pdflatex") is not None
HAVE_PDFTOTEXT = shutil.which("pdftotext") is not None


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def V():
    return values.collect(ROOT)


# --------------------------------------------------------------------------- frozen evidence
def test_frozen_digests_are_the_recorded_ones():
    assert _sha(ROOT / "reports/hedging_holdout.json") == \
        "d5a364b6d90d01fe7ce473a1f270e13ffcbb7e6aa2439c11e8c497f68b76f308"
    assert _sha(ROOT / "reports/hedging_development_final.json") == \
        "716e73d8ecec8c88f8bcfa69471ff3f2153cf4672c8f8895e50b087302a9ba30"
    values.verify_integrity(ROOT)


def test_material_files_and_development_results_unchanged():
    assert checks.frozen_integrity(ROOT) == []


def test_tampered_holdout_result_is_refused(tmp_path):
    for rel in values.EXPECTED_SHA256:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, tmp_path / rel)
    target = tmp_path / "reports/hedging_holdout.json"
    target.write_bytes(target.read_bytes().replace(b'"holdout_evaluated": true', b'"holdout_evaluated":  true'))
    with pytest.raises(values.IntegrityError):
        values.verify_integrity(tmp_path)


# --------------------------------------------------------------------------- headline values
REFERENCE = {   # independently stated reference values (task specification), checked against JSON
    "data.raw_rows": "70,991,605", "data.canonical_rows": "70,514,807", "data.quarantined_rows": "476,798",
    "data.unique_physical_contracts": "17,224", "iv.candidates": "40,491,907",
    "iv.positive_maturity": "40,487,587", "iv.reliable": "37,593,857",
    "dev.rahul.completed": "18,288", "dev.senthil.completed": "14,498", "dev.completed_total": "32,786",
    "ho.days": "78", "ho.initiated": "5,064", "ho.completed": "3,896", "ho.broken": "1,168",
    "ho.completion": "76.9%", "ho.atm.initiated": "1,732", "ho.atm.completed": "1,408",
    "ho.hourly_static.pct_range": "19.7–45.0%", "ho.hourly_static.abs_range": "5.05–26.39",
    "ho.he_hourly_or_finer": "0.902–0.943",
    "ho.rmse_net_5bp:15min-30min.range": "+0.75 to +5.97",
    "ho.rmse_net_10bp:15min-30min.range": "+3.17 to +13.59",
    "ho.n_replicated": "3", "ho.n_inconclusive": "2", "ho.n_contradicted": "0",
}


@pytest.mark.parametrize("key", sorted(REFERENCE))
def test_reference_values_recomputed_from_json(V, key):
    assert checks.norm(V.f[key]) == REFERENCE[key]


def test_primary_classifications(V):
    expected = {"sd_gross:60min-static": "replicated", "sd_gross:30min-60min": "inconclusive",
                "sd_gross:15min-30min": "inconclusive", "rmse_net_5bp:15min-30min": "replicated",
                "rmse_net_10bp:15min-30min": "replicated"}
    for fam, cls in expected.items():
        assert V.f[f"ho.{fam}.class"] == cls
        cells = V.v["ho.fam_cells"][fam]
        assert len(cells) == 8


def test_holm_adjustment_recomputed(V):
    for fam in values.PRIMARY:
        cells = sorted(V.v["ho.fam_cells"][fam].values(), key=lambda c: c["p"])
        m, running = len(cells), 0.0
        for k, c in enumerate(cells):
            running = max(running, min(1.0, (m - k) * c["p"]))
            assert abs(running - c["p_holm"]) < 1e-12


def test_reconciliation_identities(V):
    assert V.v["data.raw_rows"] == V.v["data.canonical_rows"] + V.v["data.quarantined_rows"] + V.v["data.rejected_rows"]
    assert V.v["ho.initiated"] == V.v["ho.completed"] + V.v["ho.broken"]
    for s in ("rahul", "senthil"):
        assert V.v[f"dev.{s}.initiated"] == V.v[f"dev.{s}.completed"] + V.v[f"dev.{s}.broken"]
    assert V.v["iv.positive_maturity"] == V.v["iv.candidates"] - V.v["iv.zero_maturity"]


# --------------------------------------------------------------------------- documents
def test_relative_links_resolve():
    assert checks.relative_links(ROOT) == []


def test_headline_values_consistent_across_documents(V):
    assert checks.headline_consistency(ROOT, V) == []


def test_no_absolute_paths_secrets_or_emails():
    assert checks.hygiene(ROOT) == []


def test_publication_layer_imports_no_market_or_holdout_code():
    assert checks.isolation(ROOT) == []


def test_source_renders_without_unresolved_references(V):
    raw = (ROOT / build.SOURCE).read_text()
    abstract, body = build.split_abstract(build.substitute(raw, V))
    nums = build.number_labels(body)
    for variant in ("latex", "gfm"):
        out = build.render_variant(body, nums, variant, ROOT)
        assert "{{" not in out
        assert not build.REF_RE.search(out)
        assert "[[" not in out
    # figure, table and equation numbers are consecutive from 1
    for kind in ("fig", "tbl", "eq"):
        got = sorted(int(v) for k, v in nums.items() if k.startswith(kind + ":"))
        assert got == list(range(1, len(got) + 1))


def test_committed_markdown_has_no_minute_level_observations():
    text = (ROOT / "reports/research_report.md").read_text()
    assert not re.search(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}", text)


def test_publication_figures_exist_in_both_formats():
    out = ROOT / "reports/figures/publication"
    names = {p.stem for p in out.glob("*.png")}
    assert names == {p.stem for p in out.glob("*.pdf")}
    assert {"fig_readme_summary", "fig_pipeline", "fig_timeline", "fig_effects_sd", "fig_effects_rmse",
            "fig_sd_frequency", "fig_rmse_cost", "fig_survivorship", "fig_crr", "fig_vr", "fig_skew"} <= names


# --------------------------------------------------------------------------- bibliography
def test_every_bibliography_entry_is_cited_and_rendered():
    src = (ROOT / build.SOURCE).read_text()
    cited = set(re.findall(r"@([a-z]+\d{4}|quantlib)\b", src))
    bib = set(re.findall(r"@\w+\{(\w+),", (ROOT / build.BIB).read_text()))
    rendered = set(re.findall(r'id="ref-([A-Za-z0-9]+)"', (ROOT / build.OUT_MD).read_text()))
    assert cited == bib == rendered, (bib - cited, cited - bib, bib ^ rendered)


# --------------------------------------------------------------------------- claims written in prose
#: literal statements in the paper source, checked against the stage report that records them
STAGE_FACTS = [
    ("1,402 expiry-day files", "reports/data_foundation_audit.md", r"All 1,402 option members"),
    ("of the 249 trading days of 2024", "reports/hedging_development.md", r"249 official days, 4 missing"),
    ("within $\\pm 0.5\\%$ of the parity forward", "PROJECT_STATUS.md", r"within ±0\.5%"),
    ("moves it by 3.65 percentage points", "reports/implied_volatility_review.md", r"T = 1 d: 3\.65% per 1 bp"),
    ("two of the twelve days used to calibrate", "reports/phase5_protocol.md", r"2 of its days were among the 12"),
    ("in all six multi-day cells", "reports/hedging_holdout.md", r"lies below zero in 6 of 6 multi-day cells"),
    ("from 2024-01-01 to 2026-08-21", "reports/expiry_calendar_audit.md", r"2024-01-01 \.\. 2026-08-21"),
    ("2026-02-01 Union Budget session", "reports/hedging_development.md", r"2026-02-01"),
    ("the two that miss by slightly more than half a unit", "reports/pricing_model_validation.md",
     r"\*\*52 of 54\*\* published values"),
]


@pytest.mark.parametrize("phrase,report,pattern", STAGE_FACTS)
def test_literal_statement_matches_stage_report(phrase, report, pattern):
    assert phrase in (ROOT / build.SOURCE).read_text(), phrase
    assert re.search(pattern, (ROOT / report).read_text()), (report, pattern)


def test_qualitative_holdout_statements_against_json(V):
    atm, dev = V.v["ho.atm"], V.v["dev.atm"]
    # "the hourly schedule has the lowest point net RMSE among hedged strategies in all eight cells" (5 bp)
    for c in atm.values():
        r = {s: values.rmse(c, s, 5.0) for s in ("daily", "60min", "30min", "15min")}
        assert min(r, key=r.get) == "60min"
    # "unadjusted intervals [60 min - daily] lie below zero in all six multi-day cells"
    multi = [c for (h, t), c in atm.items() if h > 1]
    assert len(multi) == 6 and all(c["bootstrap"]["d_sd_gross"]["60min-daily"][1] < 0 for c in multi)
    # "the static-to-hourly reduction was larger at five days and smaller at two"
    for t in values.TYPES:
        for h, larger in ((5, True), (2, False)):
            ho = values.sd(atm[(h, t)], "60min") - values.sd(atm[(h, t)], "static")
            dv = values.sd(dev[(h, t)], "60min") - values.sd(dev[(h, t)], "static")
            assert (abs(ho) > abs(dv)) == larger
    # "the mean P&L of hedged long puts was more negative at every horizon" (15 min, gross)
    for h in values.HORIZONS:
        assert values.by_cost(atm[(h, "PE")], "15min")["mean"] < values.by_cost(dev[(h, "PE")], "15min")["mean"]
    # "about eight non-overlapping ten-day windows"
    assert 7 <= V.v["ho.primary_dates"] / 10 < 8.5
    # "at blocks of 5 and 20 days the replicated families keep all eight cells significant" and
    # "one 30-against-60-minute cell becomes Holm-significant at block length 20"
    for fam in ("sd_gross:60min-static", "rmse_net_5bp:15min-30min", "rmse_net_10bp:15min-30min"):
        for b in ("5", "20"):
            h_ = V.v[f"ho.{fam}.by_block"][b]["holm"]
            assert h_["negative"] + h_["positive"] == 8
    assert V.v["ho.sd_gross:30min-60min.by_block"]["20"]["holm"]["negative"] == 1
    # "the 15-minute cost penalty is significant in seven or eight of eight cells at 5-10 bp" (OTM, ITM)
    for mny in ("OTM", "ITM"):
        for fam in ("rmse_net_5bp:15min-30min", "rmse_net_10bp:15min-30min"):
            assert V.v["ho.secondary"][mny][fam]["by_block"]["10"]["summary"]["holm"]["positive"] in (7, 8)


def test_qualitative_development_statements_against_json(V):
    for s_ in ("rahul", "senthil"):
        for h in values.HORIZONS:
            for t in values.TYPES:
                c = V.v[f"dev.{s_}.cells"][(h, t, "ATM", "baseline")]
                hourly = values.sd(c, "60min")
                assert hourly < values.sd(c, "static") and hourly < values.sd(c, "daily")
    for t in values.TYPES:     # "in the Rahul five-day cells the 15-minute SD exceeds the 30-minute SD"
        c = V.v["dev.rahul.cells"][(5, t, "ATM", "baseline")]
        assert values.sd(c, "15min") > values.sd(c, "30min")


def test_pricing_experiment_constants_against_json(V):
    p = V.raw["pricing"]
    assert (p["synthetic_inputs"]["S"], p["synthetic_inputs"]["r"], p["synthetic_inputs"]["q"]) == (24000, 0.065, 0.012)
    assert p["relations"]["contracts"] == 250 and p["greek_review"]["cases"] == 600
    assert min(p["grid"]["days"]) == 1 and max(p["grid"]["days"]) == 90
    assert min(p["grid"]["sigmas"]) == 0.10 and max(p["grid"]["sigmas"]) == 0.40
    assert len(p["monte_carlo"]["variance_reduction_n100k"]) == 30


def test_readme_figure_intervals_are_the_saved_intervals_reversed(V):
    """Panel A plots the reduction -D with interval [-hi, -lo] of the saved interval [lo, hi] of D."""
    fc = V.v["ho.fam_cells"]["sd_gross:60min-static"]
    for c in fc.values():
        lo, hi = c["ci95"]
        red, red_lo, red_hi = -c["diff"], -hi, -lo
        assert red_lo <= red <= red_hi and red_lo > 0


# --------------------------------------------------------------------------- toolchain scenarios
def _clean_tree(dst: Path) -> None:
    def ignore(d, names):
        return [n for n in names if n in ("research_report.md", "research_report.pdf", "__pycache__")]
    shutil.copytree(ROOT / "reports", dst / "reports", ignore=ignore)
    shutil.copytree(ROOT / "docs", dst / "docs")
    shutil.copytree(ROOT / "src/publication", dst / "src/publication", ignore=ignore)
    shutil.copy2(ROOT / "PROJECT_STATUS.md", dst / "PROJECT_STATUS.md")


def _run_build(root: Path, path_env: str | None = None, *extra: str):
    env = dict(os.environ, PYTHONPATH=str(root / "src"), MPLBACKEND="Agg")
    if path_env is not None:
        env["PATH"] = path_env
    return subprocess.run([sys.executable, "-m", "publication.build", "--root", str(root), *extra],
                          cwd=root, env=env, capture_output=True, text=True)


def _toolchain():
    """(pandoc version or None, pdftex version or None) for the tools on this machine."""
    try:
        pv = build.pandoc_version()[0]
    except build.BuildError:
        return None, None
    try:
        tv = build.latex_preflight()
    except build.BuildError:
        tv = None
    return pv, tv


def _fake_bin(tmp: Path, scripts: dict[str, str], link_pandoc: bool) -> Path:
    b = tmp / "bin"
    b.mkdir()
    if link_pandoc:
        os.symlink(shutil.which("pandoc"), b / "pandoc")
    for name, body in scripts.items():
        f = b / name
        f.write_text("#!/bin/sh\n" + body + "\n")
        f.chmod(0o755)
    return b


def test_build_without_pandoc_fails_with_actionable_message(tmp_path):
    _clean_tree(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    r = _run_build(tmp_path, str(empty), "--no-pdf")
    assert r.returncode == 1
    assert "pandoc not found" in r.stderr and "Traceback" not in r.stderr
    assert not (tmp_path / build.OUT_MD).exists()


@pytest.mark.skipif(not HAVE_PANDOC, reason="pandoc not installed")
def test_pandoc_without_latex_builds_markdown_and_explains_pdf_failure(tmp_path):
    _clean_tree(tmp_path)
    b = _fake_bin(tmp_path, {}, link_pandoc=True)
    r = _run_build(tmp_path, str(b), "--no-pdf")
    assert r.returncode == 0, r.stderr
    assert checks.semantic_report((tmp_path / build.OUT_MD).read_text(), tmp_path) == []
    r = _run_build(tmp_path, str(b))
    assert r.returncode == 1 and "pdflatex not found" in r.stderr and "Traceback" not in r.stderr


@pytest.mark.skipif(not HAVE_PANDOC, reason="pandoc not installed")
def test_incomplete_latex_installation_reports_the_missing_format(tmp_path):
    _clean_tree(tmp_path)
    b = _fake_bin(tmp_path, {"pdflatex": 'echo "I can\'t find the format file pdflatex.fmt"; exit 1',
                             "kpsewhich": "exit 1"}, link_pandoc=True)
    r = _run_build(tmp_path, str(b))
    assert r.returncode == 1 and "pdflatex.fmt" in r.stderr and "Traceback" not in r.stderr


@pytest.mark.skipif(not HAVE_PANDOC, reason="pandoc not installed")
def test_pdflatex_failure_without_log_keeps_its_own_diagnostics(tmp_path):
    _clean_tree(tmp_path)
    b = _fake_bin(tmp_path, {
        "kpsewhich": 'echo "/usr/share/texmf/$1"',
        "pdflatex": 'if [ "$1" = "--version" ]; then echo "pdfTeX 3.1-2.6-1.40.29"; exit 0; fi\n'
                    'echo "fatal: font metric files missing" >&2; exit 3'}, link_pandoc=True)
    r = _run_build(tmp_path, str(b))
    assert r.returncode == 1
    assert "without writing a log" in r.stderr and "font metric files missing" in r.stderr
    assert "FileNotFoundError" not in r.stderr and "Traceback" not in r.stderr


@pytest.mark.skipif(not HAVE_PANDOC, reason="pandoc not installed")
def test_report_builds_in_clean_directory_without_market_data(tmp_path):
    """Reference toolchain: byte-identical Markdown and identical PDF text; other versions: content checks."""
    pv, tv = _toolchain()
    _clean_tree(tmp_path)
    assert not (tmp_path / "data").exists()
    before = {p: _sha(p) for p in (tmp_path / "reports").glob("*.json")}
    r = _run_build(tmp_path, None, *([] if tv else ["--no-pdf"]))
    assert r.returncode == 0, r.stderr + r.stdout
    assert not (tmp_path / "data").exists()
    assert {p: _sha(p) for p in (tmp_path / "reports").glob("*.json")} == before
    md_new = (tmp_path / build.OUT_MD).read_text()
    assert checks.semantic_report(md_new, tmp_path) == []
    if pv == build.REFERENCE_TOOLCHAIN["pandoc"]:
        assert md_new == (ROOT / build.OUT_MD).read_text()
    if tv and HAVE_PDFTOTEXT:
        text = checks.pdf_text(tmp_path / build.OUT_PDF)
        for value in values.headline_registry(values.collect(ROOT)).values():
            assert checks.norm(value) in checks.norm(text) or value.replace("−", "-") in text
        if tv == build.REFERENCE_TOOLCHAIN["pdftex"] and pv == build.REFERENCE_TOOLCHAIN["pandoc"]:
            assert text == checks.pdf_text(ROOT / build.OUT_PDF)
        assert checks.hygiene(tmp_path) == []


# --------------------------------------------------------------------------- final correction pass
def test_control_variate_bias_estimates(V):
    """Paired estimate (pricing validation convention) is principal; the direct estimate is a cross-check."""
    cv = V.v["pr.cv_bias"]
    assert round(100 * cv["paired_ge1000"], 1) == 4.2 and round(100 * cv["paired_100"], 1) == 13.4
    assert round(100 * cv["direct_ge1000"], 1) == 4.5 and round(100 * cv["direct_100"], 1) == 13.0
    pv = (ROOT / "reports/pricing_model_validation.md").read_text()
    assert "| 1,000 | 0.0416 |" in pv          # the stage report's paired maximum at n = 1,000
    md = checks.norm((ROOT / build.OUT_MD).read_text()).replace("\u2019", "'")
    assert "13.4% of one run's SD" in md and "4.2% at" in md and "direct mean-error estimate 13.0% and 4.5%" in md


def test_holdout_family_counts_against_json(V):
    expected = {"sd_gross:60min-static": (8, 0, 8), "sd_gross:30min-60min": (8, 0, 0),
                "sd_gross:15min-30min": (7, 1, 0), "rmse_net_5bp:15min-30min": (0, 8, 8),
                "rmse_net_10bp:15min-30min": (0, 8, 8)}
    for fam, (lower, higher, holm) in expected.items():
        cells = V.v["ho.fam_cells"][fam].values()
        assert sum(c["diff"] < 0 for c in cells) == lower
        assert sum(c["diff"] > 0 for c in cells) == higher
        assert sum(c["p_holm"] < 0.05 for c in cells) == holm


def test_readme_states_the_full_half_tick_width_rule():
    text = " ".join((ROOT / "README.md").read_text().split())
    assert "full width between the implied volatilities at the observed price minus and plus half a tick" in text
    assert "forward's own uncertainty" in text


@pytest.mark.parametrize("phrase", ["net loss", "pay for themselves", "defensible reading", "precise one",
                                    "low power", "limited power", "15:15 decisions"])
def test_unsupported_or_imprecise_wording_is_absent(phrase):
    for rel in ("README.md", "reports/paper/research_report.src.md", "docs/methodology.md", "docs/reproducibility.md"):
        assert phrase not in (ROOT / rel).read_text().lower(), (rel, phrase)
