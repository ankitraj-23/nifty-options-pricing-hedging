"""Corrective review of 96b20af: holdout inference design, degenerate inference, replication
scoring, deterministic Parquet schemas, strengthened freeze verification, strict JSON and a
synthetic end-to-end holdout pipeline (temporary directories only; the real holdout is never run
and no real holdout partition is opened)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hedging import engine, experiment, freeze, holdout, inference, jsonio, replication, stats
from hedging.experiment import PATH_SCHEMA, RESULT_FIELDS, RESULT_SCHEMA, to_table, write_outputs
from hedging.guard import HOLDOUT_START
from hedging.market import EPOCH, SESSION_MINUTES
from hedging.synthetic import SyntheticMarket, gbm_spot, make_day, weekdays

REPO = Path(__file__).resolve().parents[1]
S5 = ("static", "daily", "60min", "30min", "15min")
FAM = [f[0] for f in inference.FAMILIES]


# ------------------------------------------------------------------ synthetic inference cells
def cell(src="rahul", h=2, ot="CE", mny="ATM", n=240, nd=120, seed=0, effects=None, first_date=738000):
    """Synthetic cell; ``effects`` = per-strategy noise SD (smaller = better hedge)."""
    rng = np.random.default_rng(seed)
    dates = np.sort(rng.integers(0, nd, n)) + first_date
    base = rng.normal(0, 20, n)
    eff = {"static": 30.0, "daily": 25.0, "60min": 10.0, "30min": 8.0, "15min": 8.0, **(effects or {})}
    gross = {s: base + rng.normal(0, eff[s], n) for s in S5}
    turn = {s: np.full(n, 1e4 * (i + 1)) for i, s in enumerate(S5)}
    return {"cell": {"source": src, "horizon": h, "option_type": ot, "moneyness": mny}, "dates": dates,
            "gross": gross, "turn": turn, "n_paths": n, "n_dates": int(np.unique(dates).size)}


def all_cells(src, seed0=0, **kw):
    return [cell(src, h, ot, mny, seed=seed0 + 7 * i, **kw)
            for i, (h, ot, mny) in enumerate((h, ot, m) for h in engine.HORIZONS for ot in ("CE", "PE")
                                             for m in engine.MONEYNESS)]


def holdout_cells(**kw):
    return all_cells("rahul", **kw)


def test_development_inference_uses_48_cells():
    res = inference.analyse({"rahul": all_cells("rahul"), "senthil": all_cells("senthil", 100)},
                            reps=199, blocks=(10,))
    for name, fam in res["families"].items():
        m = fam["by_block"]["10"]["summary"]["m"]
        assert m == (36 if "daily" in name else 48), name
        assert len(fam["by_block"]["10"]["cells"]) == m


def test_holdout_primary_inference_uses_exactly_8_atm_cells_and_5_families():
    res = inference.analyse_holdout(holdout_cells(), reps=199, blocks=(10,))
    assert set(res["primary"]) == set(inference.HOLDOUT_PRIMARY_FAMILIES) and len(res["primary"]) == 5
    for name, fam in res["primary"].items():
        rows = fam["by_block"]["10"]["cells"]
        assert len(rows) == 8 and fam["by_block"]["10"]["summary"]["m"] == 8
        assert {r["moneyness"] for r in rows} == {"ATM"}
        assert sorted((r["horizon"], r["option_type"]) for r in rows) == sorted(inference.HOLDOUT_CELLS)
    for mny in ("OTM", "ITM"):
        for fam in res["secondary"][mny].values():
            rows = fam["by_block"]["10"]["cells"]
            assert len(rows) == 8 and {r["moneyness"] for r in rows} == {mny} and fam["role"] == "secondary"


def test_secondary_observations_cannot_change_primary_inference():
    base = holdout_cells()
    r1 = inference.analyse_holdout(base, reps=299, blocks=(10,))
    # remove all secondary cells, then add extra secondary paths on new dates
    atm_only = [c for c in base if c["cell"]["moneyness"] == "ATM"]
    r2 = inference.analyse_holdout(atm_only, reps=299, blocks=(10,))
    more = [c if c["cell"]["moneyness"] == "ATM" else cell("rahul", c["cell"]["horizon"], c["cell"]["option_type"],
                                                           c["cell"]["moneyness"], n=500, nd=400, seed=99,
                                                           first_date=737000) for c in base]
    r3 = inference.analyse_holdout(more, reps=299, blocks=(10,))
    for r in (r2, r3):
        assert r["primary"] == r1["primary"]                    # identical p, CIs, draws-based results
    assert r3["secondary"] != r1["secondary"]


def test_five_primary_families_behave():
    res = inference.analyse_holdout(holdout_cells(effects={"60min": 4.0, "30min": 4.0, "15min": 4.0}),
                                    reps=999, blocks=(10,))
    p = res["primary"]
    s = lambda f: p[f]["by_block"]["10"]["summary"]
    assert s("sd_gross:60min-static")["holm"]["negative"] == 8       # hourly far better than static
    assert s("sd_gross:15min-30min")["holm"] == {"negative": 0, "positive": 0}   # same noise: no effect
    for f in ("rmse_net_5bp:15min-30min", "rmse_net_10bp:15min-30min"):
        rows = p[f]["by_block"]["10"]["cells"]
        assert all(r["diff"] > 0 for r in rows)                       # 15 min trades more -> higher net RMSE


def test_insufficient_primary_cell_keeps_family_size():
    cells = holdout_cells()
    cells = [c for c in cells if not (c["cell"]["moneyness"] == "ATM" and c["cell"]["horizon"] == 5
                                      and c["cell"]["option_type"] == "PE")]               # missing cell
    small = cell("rahul", 3, "CE", "ATM", n=10, nd=10, seed=5)
    cells = [small if (c["cell"]["moneyness"], c["cell"]["horizon"], c["cell"]["option_type"]) == ("ATM", 3, "CE")
             else c for c in cells]
    res = inference.analyse_holdout(cells, reps=199, blocks=(10,))
    fam = res["primary"]["sd_gross:60min-static"]["by_block"]["10"]
    assert fam["summary"]["m"] == 8 and fam["summary"]["testable"] == 6
    bad = [r for r in fam["cells"] if r["status"] != inference.TESTABLE]
    assert {(r["horizon"], r["option_type"]) for r in bad} == {(5, "PE"), (3, "CE")}
    assert all(r["p"] == r["p_holm"] == r["p_rw"] == 1.0 for r in bad)


# ------------------------------------------------------------------ degenerate inference
def _family(cells, name="sd_gross:15min-30min", reps=999):
    r = inference.analyse({"x": cells}, reps=reps, blocks=(10,))
    return r["families"][name]["by_block"]["10"]


def test_identical_strategies_are_never_significant():
    c = cell()
    c["gross"]["15min"] = c["gross"]["30min"].copy()
    c["turn"]["15min"] = c["turn"]["30min"].copy()
    for name in ("sd_gross:15min-30min", "rmse_net_5bp:15min-30min", "rmse_net_10bp:15min-30min"):
        row = _family([c], name, reps=10_000)["cells"][0]
        assert row["status"] == "zero_difference_zero_se" and row["diff"] == 0.0
        assert row["p"] == row["p_holm"] == row["p_bh"] == row["p_rw"] == 1.0


def test_constant_pnl_and_nonzero_difference_with_zero_se():
    c = cell()
    n = c["n_paths"]
    c["gross"]["15min"], c["gross"]["30min"] = np.full(n, 3.0), np.full(n, 3.0)
    assert _family([c])["cells"][0]["status"] == "zero_difference_zero_se"
    c["gross"]["15min"], c["gross"]["30min"] = np.full(n, 5.0), np.full(n, 2.0)
    c["turn"]["15min"] = c["turn"]["30min"] = np.zeros(n)
    row = _family([c], "rmse_net_5bp:15min-30min")["cells"][0]           # RMSE 5 vs 2, every replicate
    assert row["status"] == "degenerate_nonzero_zero_se" and row["diff"] == pytest.approx(3.0)
    assert row["p"] == 1.0 and row["p_holm"] == 1.0


def test_sparse_dates_empty_bootstrap_samples_and_nonfinite_statistics():
    big = cell(seed=1)
    sparse = cell(h=3, n=40, nd=120, seed=2)
    sparse["dates"] = np.array([738000] * 20 + [738119] * 20)            # two dates of a 120-date universe
    sparse["n_dates"] = 2
    fam = _family([big, sparse], "sd_gross:60min-static")
    st = {r["horizon"]: r for r in fam["cells"]}
    assert st[3]["status"] == "insufficient_observations" and st[3]["p_holm"] == 1.0
    # a cell on few dates that passes the date filter but is often absent from replicates
    thin = cell(h=5, n=40, nd=120, seed=3)
    thin["dates"] = np.repeat(np.arange(738000, 738120, 6), 2)            # 20 dates spread out
    thin["n_dates"] = 20
    r = inference.analyse({"x": [big, thin]}, reps=500, blocks=(10,))
    row = [c for c in r["families"]["sd_gross:60min-static"]["by_block"]["10"]["cells"] if c["horizon"] == 5][0]
    assert row["valid_replicates"] <= 500 and row["status"] in (inference.TESTABLE, "insufficient_bootstrap")
    bad = cell(seed=4)
    bad["gross"]["15min"][0] = np.inf
    row = _family([bad])["cells"][0]
    assert row["status"] == "nonfinite_estimate" and row["p"] == 1.0


def test_test_family_ignores_invalid_replicates_and_keeps_m():
    rng = np.random.default_rng(0)
    d_star = rng.normal(-1.0, 0.2, 1000)
    d_star[:100] = np.nan                                                  # invalid replicates
    entries = [{"source": "x", "horizon": 1, "d_hat": -1.0, "d_star": d_star, "base": 10.0, "insufficient": False},
               {"source": "x", "horizon": 2, "d_hat": math.nan, "d_star": None, "base": math.nan, "insufficient": True}]
    rows, summary = inference.test_family(entries, 1000)
    assert summary["m"] == 2 and summary["testable"] == 1
    assert rows[0]["valid_replicates"] == 900 and rows[0]["p"] < 0.01
    assert rows[0]["p_holm"] == pytest.approx(min(1.0, 2 * rows[0]["p"]))   # m = 2 kept
    assert rows[1]["p"] == rows[1]["p_rw"] == 1.0


def test_valid_nondegenerate_case_is_significant():
    row = _family([cell(effects={"15min": 2.0})], reps=999)["cells"][0]
    assert row["status"] == inference.TESTABLE and row["diff"] < 0 and row["p"] < 0.01


# ------------------------------------------------------------------ replication scoring
def _rows(diffs, p_holm, status=None):
    return [{"horizon": h, "option_type": ot, "diff": d, "p_holm": p, "p_rw": p,
             "status": (status or {}).get((h, ot), inference.TESTABLE)}
            for (h, ot), d, p in zip(inference.HOLDOUT_CELLS, diffs, p_holm)]


REF_NEG = {k: -1.0 for k in inference.HOLDOUT_CELLS}


def test_replicated_contradicted_inconclusive():
    r = replication.score("f", _rows([-1] * 8, [0.01] * 4 + [0.2] * 4), REF_NEG)
    assert r["classification"] == "replicated" and r["agrees"] == 8 and r["significant_same_direction"] == 4
    r = replication.score("f", _rows([1] * 8, [0.01] * 4 + [0.2] * 4), REF_NEG)
    assert r["classification"] == "contradicted" and r["significant_opposite_direction"] == 4
    r = replication.score("f", _rows([-1] * 5 + [1] * 3, [0.01] * 8), REF_NEG)
    assert r["classification"] == "inconclusive"                          # only 5 agree
    assert len(r["cells"]) == 8 and all("development_diff" in c and "p_holm" in c for c in r["cells"])


def test_replication_edge_cases():
    # exact threshold: p_holm == 0.05 is not significant
    r = replication.score("f", _rows([-1] * 8, [0.05] * 8), REF_NEG)
    assert r["significant_same_direction"] == 0 and r["classification"] == "inconclusive"
    # mixed development signs are matched cell by cell
    mixed = {k: (-1.0 if i % 2 else 2.0) for i, k in enumerate(inference.HOLDOUT_CELLS)}
    hold = [mixed[k] * 0.5 for k in inference.HOLDOUT_CELLS]
    r = replication.score("f", _rows(hold, [0.001] * 8), mixed)
    assert r["agrees"] == 8 and r["classification"] == "replicated"
    # zero development difference: no reference direction; zero holdout difference: no agreement
    ref = dict(REF_NEG)
    ref[inference.HOLDOUT_CELLS[0]] = 0.0
    rows = _rows([-1] * 7 + [0.0], [0.001] * 8)
    r = replication.score("f", rows, ref)
    assert r["no_reference_direction"] == 1 and r["agrees"] == 6 and r["classification"] == "replicated"
    # missing and non-testable cells stay in the denominator of 8
    rows = _rows([-1] * 8, [0.001] * 8, {inference.HOLDOUT_CELLS[1]: "insufficient_observations"})[:-1]
    r = replication.score("f", rows, REF_NEG)
    assert r["planned_cells"] == 8 and r["agrees"] == 6 and r["testable"] == 6
    assert {c["holdout_status"] for c in r["cells"]} >= {"missing", "insufficient_observations"}


# ------------------------------------------------------------------ Parquet schemas
DAYS = weekdays(date(2025, 1, 6), 8)
EXP = DAYS[3]


def flat(day, expiry=EXP):
    return make_day(day, np.full(SESSION_MINUTES, 24000.0), (23900.0, 24000.0, 24100.0), expiry,
                    sigma=0.15, r=0.065, q=0.0)


def _flatten(recs, eid):
    paths, results = [], []
    for rec in recs:
        p = {**rec["path"], "entry_id": eid, "lagged_rv": 0.1, "regime": None}
        paths.append(p)
        for s, by in rec["results"].items():
            for sc, res in by.items():
                results.append({"entry_id": eid, "horizon": p["horizon"], "exit_rule": p["exit_rule"],
                                "strategy": s, "scenario": sc, **{f: res[f] for f in RESULT_FIELDS}})
    return paths, results


def outcome_records():
    sim = engine.simulate_entry
    out = {}
    m = SyntheticMarket([flat(d) for d in DAYS[:3]], trading_days=DAYS)
    out["completed"] = _flatten(sim(m, 0, 1, True, "ATM", horizons=(1,), exit_rules=("baseline",)), "c")
    mb = SyntheticMarket([flat(d) for d in DAYS[:3]], trading_days=DAYS)
    mb.days[DAYS[0]].contracts[((EXP - EPOCH).days, 24000.0, True)].traded[361:] = False
    out["broken"] = _flatten(sim(mb, 0, 1, True, "ATM", horizons=(1,), exit_rules=("baseline",)), "b")
    mn = SyntheticMarket([flat(d) for d in DAYS[:3]], trading_days=DAYS)
    for leg in mn.days[DAYS[0]].iv.values():
        leg.iv[:1] = np.nan
    out["eligible_not_initiated"] = _flatten(sim(mn, 0, 1, True, "ATM", horizons=(1,), exit_rules=("baseline",)), "n")
    late = SyntheticMarket([flat(d, DAYS[6]) for d in DAYS[:3]], trading_days=DAYS[:3])
    out["excluded_sample_end"] = _flatten(sim(late, 1, 1, True, "ATM", horizons=(3,), exit_rules=("baseline",)), "x")
    gap = SyntheticMarket([flat(d) for d in DAYS[1:3]], trading_days=DAYS)
    out["no_entry"] = _flatten(sim(gap, 0, 1, True, "ATM", horizons=(1,), exit_rules=("baseline",)), "e")
    for k, (ps, _) in out.items():
        assert ps[0]["outcome"] == k, (k, ps[0]["outcome"])
    return out


@pytest.mark.parametrize("first", ["no_entry", "eligible_not_initiated", "excluded_sample_end", "broken", "completed"])
def test_parquet_schema_independent_of_first_record(first, tmp_path):
    recs = outcome_records()
    order = [first] + [k for k in recs if k != first]
    paths = [p for k in order for p in recs[k][0]]
    results = [r for k in order for r in recs[k][1]]
    pt, rt = write_outputs(tmp_path / "x", paths, results)
    assert pt.schema.equals(PATH_SCHEMA) and rt.schema.equals(RESULT_SCHEMA)
    back = pq.read_table(tmp_path / "x/paths.parquet")
    assert back.schema.equals(PATH_SCHEMA) and back.num_rows == len(paths)
    comp = [p for p in back.to_pylist() if p["outcome"] == "completed"][0]
    assert comp["P1"] is not None and comp["exit_date"] is not None and comp["S1"] is not None
    canonical = sorted(back.to_pylist(), key=lambda p: (p["entry_id"], p["horizon"]))
    ref = to_table(sorted(paths, key=lambda p: (p["entry_id"], p["horizon"])), PATH_SCHEMA).to_pylist()
    assert canonical == ref
    # downstream statistics are identical whatever the record order
    idx, cols = stats.result_index(pq.read_table(tmp_path / "x/results.parquet"))
    att = stats.cell_stats(back.to_pylist(), idx, cols, "synthetic", 1, "baseline", "CE", "ATM")["attrition"]
    assert att["completed"] == 1 and att["broken"] == 1 and att["eligible_not_initiated"] == 1


def test_inferred_schema_would_have_dropped_columns_and_unknown_fields_are_refused():
    recs = outcome_records()
    paths = recs["no_entry"][0] + recs["completed"][0]
    assert "P1" not in pa.Table.from_pylist(paths).column_names           # the defect
    assert "P1" in to_table(paths, PATH_SCHEMA).column_names              # the fix
    with pytest.raises(ValueError):
        to_table([{**paths[0], "unexpected": 1}], PATH_SCHEMA)


# ------------------------------------------------------------------ strict JSON
def test_committed_reports_are_strict_json():
    for f in freeze.DEV_RESULTS + ("reports/hedging_development_freeze_candidate.json",):
        text = (REPO / f).read_text()
        jsonio.loads_strict(text)
        assert "Infinity" not in text and "NaN" not in text, f
    dev = jsonio.loads_strict((REPO / "reports/hedging_development.json").read_text())
    ivs = [iv for s in dev["sources"].values() for c in s["cells"] for p in c.get("break_even", {}).values()
           for r in p.values() for iv in r["intervals"]]
    assert any(iv["to_unbounded"] and iv["to_bp"] is None for iv in ivs)
    assert all((iv["to_bp"] is None) == iv["to_unbounded"] for iv in ivs)


def test_strict_writer_rejects_nonfinite(tmp_path):
    with pytest.raises(ValueError):
        jsonio.write_json(tmp_path / "x.json", {"a": float("inf")})
    with pytest.raises(ValueError):
        jsonio.write_json(tmp_path / "x.json", {"a": float("nan")})
    jsonio.write_json(tmp_path / "x.json", {"a": None, "b": 1.5})
    assert jsonio.loads_strict((tmp_path / "x.json").read_text()) == {"a": None, "b": 1.5}


# ------------------------------------------------------------------ freeze verification
@pytest.fixture
def frozen_root(tmp_path):
    for f in freeze.MATERIAL + freeze.DEV_RESULTS:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / f, tmp_path / f)
    m = freeze.build()
    m["development_result_hashes"] = {k: v for k, v in m["development_result_hashes"].items()
                                      if not k.endswith(freeze.LOCAL_TAG)}      # tmp root has no local data
    return tmp_path, m


def test_freeze_verify_detects_every_change(frozen_root):
    root, m = frozen_root
    assert freeze.verify(m, root=root) == []
    cases = {
        "reports/hedging_review.json": "development result",
        "reports/phase5_protocol.md": "protocol",
        "src/hedging/engine.py": "engine.py",
        "src/pricing/greeks.py": "greeks.py",
        "data/reference/nse_fo_trading_holidays.csv": "holidays",
    }
    for rel, word in cases.items():
        orig = (root / rel).read_bytes()
        (root / rel).write_bytes(orig + b"\n")
        assert any(word in p or rel in p for p in freeze.verify(m, root=root)), rel
        (root / rel).write_bytes(orig)
    assert freeze.verify(m, root=root) == []
    for path, value in ((("holdout_plan", "statistics"), "B = 999"), (("config", "multiplicity", "alpha"), 0.1),
                        (("data_boundaries", "holdout_start"), "2026-05-01"), (("iv_config_digest",), "x")):
        bad = json.loads(json.dumps(m))
        tgt = bad
        for k in path[:-1]:
            tgt = tgt[k]
        tgt[path[-1]] = value
        assert freeze.verify(bad, root=root), path


def test_final_manifest_must_match_candidate_and_carry_authorisation(frozen_root):
    root, cand = frozen_root
    final = json.loads(json.dumps(cand))
    problems = freeze.verify(final, root=root, candidate=cand, require_authorisation=True)
    assert any("authorised" in p for p in problems) and any("reviewer" in p for p in problems)
    created = date.fromisoformat(cand["created_utc"][:10])
    final["authorisation"].update(authorised=True, reviewer="  ", date=created.isoformat())
    assert any("reviewer" in p for p in freeze.verify(final, root=root, candidate=cand, require_authorisation=True))
    final["authorisation"]["reviewer"] = "A. Reviewer"
    final["status"] = "AUTHORISED"
    assert freeze.verify(final, root=root, candidate=cand, require_authorisation=True, today=created) == []
    for bad_date in ("2026-13-01", None, (created - timedelta(days=1)).isoformat(),
                     (created + timedelta(days=400)).isoformat()):
        final["authorisation"]["date"] = bad_date
        assert any("date" in p for p in freeze.verify(final, root=root, candidate=cand, require_authorisation=True,
                                                     today=created + timedelta(days=30)))
    final["authorisation"]["date"] = created.isoformat()
    final["outstanding_limitations"] = final["outstanding_limitations"][:-1]
    assert any("outstanding_limitations" in p for p in freeze.verify(final, root=root, candidate=cand,
                                                                      require_authorisation=True, today=created))


def test_material_list_covers_the_holdout_import_closure():
    code = ("import sys, pathlib, importlib\n"
            "for m in ('hedging.holdout','hedging.experiment','hedging.stats','hedging.inference',"
            "'hedging.replication','hedging.review','hedging.freeze','hedging.jsonio','hedging.market'):\n"
            "    importlib.import_module(m)\n"
            "src = pathlib.Path('src').resolve()\n"
            "print('\\n'.join(sorted(str(pathlib.Path(x.__file__).resolve().relative_to(src.parent)) "
            "for x in list(sys.modules.values()) if getattr(x, '__file__', None) "
            "and pathlib.Path(x.__file__).resolve().is_relative_to(src))))")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                         env={"PYTHONPATH": str(REPO / "src"), "PATH": ""}, check=True).stdout.split()
    assert set(out) <= set(freeze.MATERIAL), sorted(set(out) - set(freeze.MATERIAL))


def test_candidate_limitations_are_current():
    cand = jsonio.loads_strict((REPO / "reports/hedging_development_freeze_candidate.json").read_text())
    text = " ".join(cand["outstanding_limitations"])
    assert "dominated by overnight gaps" not in text and "vega" in text
    assert cand["authorisation"]["authorised"] is False


# ------------------------------------------------------------------ synthetic end-to-end pipeline
def synthetic_holdout_market(n_days=30, seed=3):
    days = [d for d in weekdays(HOLDOUT_START, n_days)]
    rng = np.random.default_rng(seed)
    spots = gbm_spot(days, 24000.0, 0.12, 0.0, rng)
    thursdays = [d for d in weekdays(days[0], n_days + 25) if d.weekday() == 3]
    strikes = np.arange(22000.0, 26050.0, 100.0)
    dds = []
    for d in days:
        merged = None
        for e in [e for e in thursdays if e >= d][:3]:
            dd = make_day(d, spots[d], strikes, e, sigma=0.12, r=0.065, q=0.0)
            if merged is None:
                merged = dd
            else:
                merged.contracts.update(dd.contracts)
                merged.iv.update(dd.iv)
        dds.append(merged)
    m = SyntheticMarket(dds, trading_days=days, source="rahul", calendar=days)
    m.allow_holdout = True
    rv = {}
    for d in days:
        r = np.diff(np.log(spots[d][::5]))
        rv[d] = (float(np.sum(r * r)), int(r.size))
    return m, days, rv


def synthetic_dev_reference():
    fams = {}
    for i, f in enumerate(inference.HOLDOUT_PRIMARY_FAMILIES):
        cells = [{"source": "rahul", "moneyness": "ATM", "horizon": h, "option_type": ot, "diff": -1.0 - i}
                 for h, ot in inference.HOLDOUT_CELLS]
        fams[f] = {"by_block": {"10": {"cells": cells}}}
    return {"multiplicity": {"primary_block": 10, "families": fams}}


def test_synthetic_end_to_end_holdout_pipeline(tmp_path, monkeypatch):
    real = (holdout.HOLDOUT_OUT, holdout.HOLDOUT_JSON, holdout.FINAL_MARKER)
    before = [p.exists() for p in real]
    m, days, rv = synthetic_holdout_market()
    out_root, report = tmp_path / "hold_out", tmp_path / "hold.json"
    summary = holdout.run_pipeline(m, days, out_root, report, rv=rv, history_days=[], dev_json=synthetic_dev_reference(),
                                   allow_holdout=True, reps=299)
    assert all(summary["required_outputs"].values()), summary["required_outputs"]
    on_disk = jsonio.loads_strict(report.read_text())
    assert on_disk["holdout_evaluated"] is True
    for f in inference.HOLDOUT_PRIMARY_FAMILIES:
        assert len(on_disk["holdout_inference"]["primary"][f]["by_block"]["10"]["cells"]) == 8
        assert on_disk["replication"][f]["planned_cells"] == 8
    assert pq.read_schema(out_root / "rahul/paths.parquet").equals(PATH_SCHEMA)
    assert [p.exists() for p in real] == before                          # real holdout paths untouched
    with pytest.raises(FileExistsError):                                  # outputs are written once
        holdout.run_pipeline(m, days, out_root, report, rv=rv, history_days=[], dev_json=synthetic_dev_reference(),
                             allow_holdout=True, reps=99)
