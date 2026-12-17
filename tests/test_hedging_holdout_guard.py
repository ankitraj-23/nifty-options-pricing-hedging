"""The development experiment can never reach holdout dates; the holdout command is locked."""

from __future__ import annotations

import inspect
from datetime import date

import pytest

from hedging import engine, experiment, holdout, market, stats
from hedging.guard import HOLDOUT_START, HoldoutViolation, assert_development


def test_development_modules_never_enable_holdout():
    for mod in (experiment, stats, engine, market):
        assert "allow_holdout=True" not in inspect.getsource(mod)


def test_experiment_chunk_uses_development_market_only():
    src = inspect.getsource(experiment._chunk)
    assert "Market(source)" in src


def test_holdout_command_refuses_without_confirmation(capsys):
    assert holdout.main([]) == 2
    err = capsys.readouterr().err
    assert "--confirm-single-holdout-evaluation" in err
    assert not holdout.HOLDOUT_OUT.exists()


def test_holdout_command_refuses_without_final_marker():
    problems = holdout.preconditions(True)
    if not holdout.FINAL_MARKER.exists():
        assert any("not frozen" in p for p in problems)
    assert holdout.preconditions(False)


def test_holdout_period_days_are_disjoint_and_guarded():
    dev = market.official_trading_days("rahul")
    hold = market.official_trading_days("rahul", period="holdout")
    assert max(dev) < HOLDOUT_START <= min(hold)
    assert len(hold) == 78
    with pytest.raises(HoldoutViolation):
        assert_development(hold)
    assert_development(hold, allow_holdout=True)


def test_written_development_results_contain_no_holdout_dates():
    root = experiment.OUT
    for source in ("rahul", "senthil"):
        if not (root / source / "paths.parquet").exists():
            pytest.skip("development results not built (python -m hedging.experiment)")
        import pyarrow.parquet as pq
        t = pq.read_table(root / source / "paths.parquet", columns=["entry_date", "planned_exit_date", "exit_date"])
        for col in t.column_names:
            vals = [d for d in t.column(col).to_pylist() if d is not None]
            assert all(d < HOLDOUT_START for d in vals), (source, col)
