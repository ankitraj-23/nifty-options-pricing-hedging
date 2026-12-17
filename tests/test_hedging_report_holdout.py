"""Phase 5B reporting (hedging.report_holdout): aggregate-only, deterministic, never touches the evaluation.

These tests never run, and cannot trigger, the holdout evaluation: the reporting module imports no
project module, and report generation writes only to pytest's temporary directories.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hedging import report_holdout as RH

ROOT = RH.REPO_ROOT
HAVE_INPUTS = all((ROOT / rel).exists() for rel in RH.INPUTS.values())
needs_inputs = pytest.mark.skipif(not HAVE_INPUTS, reason="saved aggregate inputs not present")
ALLOWED_IMPORT_ROOTS = {"__future__", "argparse", "hashlib", "json", "math", "os", "sys", "pathlib", "matplotlib"}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _protected_files() -> list[Path]:
    files = [ROOT / rel for rel in RH.INPUTS.values()]
    out = ROOT / "data/derived/hedging_holdout/rahul"
    if out.exists():
        files += sorted(out.iterdir())
    return [f for f in files if f.exists()]


# ----------------------------------------------------------------------------- isolation from the evaluation
def test_module_imports_no_project_or_market_data_code():
    tree = ast.parse(Path(RH.__file__).read_text())
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative (project) import in the reporting module"
            roots.add(node.module.split(".")[0])
    assert roots <= ALLOWED_IMPORT_ROOTS, roots - ALLOWED_IMPORT_ROOTS


def test_fresh_interpreter_import_loads_no_other_project_module():
    code = ("import sys, hedging.report_holdout\n"
            "print(sorted(m for m in sys.modules if m.split('.')[0] in "
            "('hedging', 'data', 'iv', 'pricing', 'pyarrow', 'pandas', 'scipy')))")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True).stdout
    assert out.strip() == "['hedging', 'hedging.report_holdout']"


def test_source_has_no_evaluation_or_market_data_hooks():
    src = Path(RH.__file__).read_text()
    for token in ("allow_holdout", "run_pipeline", "simulate_days", "Market(", "read_parquet", "parquet.",
                  "confirm_single", "import hedging.holdout", "from .holdout", "subprocess"):
        assert token not in src, token
    # the CLI offers no way to run anything but report generation / verification
    import re
    assert set(re.findall(r'add_argument\("(--[a-z-]+)"', src)) == {"--root", "--out-md", "--fig-dir", "--verify-only"}
    assert "--confirm" not in src[src.index("def main("):]


def test_mirrored_constants_equal_frozen_modules():
    from hedging import inference, replication, stats
    assert RH.BASE_SEED == inference.SEED == stats.SEED
    assert RH.HOLDOUT_REPS == inference.B and RH.FROZEN_CELL_REPS == stats.REPS
    assert RH.BLOCKS == inference.BLOCKS and RH.PRIMARY_BLOCK == inference.PRIMARY_BLOCK
    assert RH.ALPHA == inference.ALPHA and RH.MIN_PATHS == inference.MIN_PATHS
    assert RH.SEED_OFFSET == inference.HOLDOUT_SEED_OFFSET
    assert RH.CELLS == inference.HOLDOUT_CELLS and RH.FAM_NAMES == inference.HOLDOUT_PRIMARY_FAMILIES
    assert (RH.MIN_AGREE, RH.MIN_SIGNIFICANT, RH.PLANNED) == (replication.MIN_AGREE, replication.MIN_SIGNIFICANT,
                                                             replication.PLANNED_CELLS)
    spec = {f[0]: f[1:] for f in inference.FAMILIES}
    for name, _, metric, a, b, bp in RH.FAMILIES:
        assert spec[name][:4] == (metric, a, b, bp)
    assert tuple(str(c) for c in stats.COSTS_BP) == RH.COSTS


def test_effective_seed_formula_matches_implementation():
    from hedging import inference
    for blk in inference.BLOCKS:
        for mny, off in inference.HOLDOUT_SEED_OFFSET.items():
            assert RH.effective_seed(blk, mny) == inference.SEED + 1000 * blk + off


# ----------------------------------------------------------------------------- primitives
def test_strict_loader_rejects_non_finite_tokens():
    for bad in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
        with pytest.raises(ValueError):
            RH.loads_strict(bad)
    assert RH.loads_strict('{"a": null}') == {"a": None}


def test_missing_non_finite_and_unbounded_values_are_explicit():
    assert RH.f(None) == "n/a" and RH.f(float("nan")) == "n/a" and RH.f(float("inf")) == "n/a"
    assert RH.fci(None) == "n/a" and RH.fp(None) == "n/a" and RH.pct(None) == "n/a"
    unb = {"ci95": [0.0, None], "ci95_upper_unbounded": True, "poorly_identified": True}
    assert RH.be_boot(unb) == "[0.00, unbounded] poorly identified"
    assert RH.be_boot({"ci95": [1.0, 2.0], "ci95_upper_unbounded": False, "poorly_identified": False}) == "[1.00, 2.00]"
    not_better = {"break_even_bp": None, "intervals": [{"from_bp": 0.0, "to_bp": None, "better": "b"}]}
    always = {"break_even_bp": None, "intervals": [{"from_bp": 0.0, "to_bp": None, "better": "a"}]}
    assert RH.be_point(not_better).startswith("none") and RH.be_point(always).startswith("unbounded")
    assert RH.be_point({"break_even_bp": 1.234, "intervals": []}) == "1.23"


def test_holm_matches_hand_example_and_frozen_implementation():
    assert RH.holm([0.01, 0.04, 0.03, 0.2]) == pytest.approx([0.04, 0.09, 0.09, 0.2])
    from hedging import inference
    rng = np.random.default_rng(7)
    for _ in range(50):
        p = rng.uniform(0, 0.2, 8)
        assert RH.holm(list(p)) == pytest.approx(list(inference.holm(p)), abs=1e-15)


def _cells(diffs, p_holm, status="testable"):
    return [{"horizon": h, "option_type": ot, "diff": d, "p_holm": q, "status": status}
            for (h, ot), d, q in zip(RH.CELLS, diffs, p_holm)]


def test_replication_rule_edges():
    ref = {k: -1.0 for k in RH.CELLS}
    assert RH.replicate(_cells([-1] * 8, [0.01] * 4 + [0.5] * 4), ref)["classification"] == "replicated"
    assert RH.replicate(_cells([-1] * 8, [0.01] * 3 + [0.05] + [0.5] * 4), ref)["classification"] == "inconclusive"
    assert RH.replicate(_cells([1] * 8, [0.01] * 4 + [0.5] * 4), ref)["classification"] == "contradicted"
    assert RH.replicate(_cells([-1] * 8, [0.01] * 8, status="insufficient_observations"), ref)["agrees"] == 0
    mixed = {k: (1.0 if k[0] > 1 else -1.0) for k in RH.CELLS}
    r = RH.replicate(_cells([-1] * 8, [0.5] * 8), mixed)
    assert r["agrees"] == 2 and r["classification"] == "inconclusive"


def test_refuses_to_overwrite_an_input(tmp_path):
    with pytest.raises(ValueError):
        RH.generate(ROOT, out_md=ROOT / RH.INPUTS["holdout"], fig_dir=tmp_path / "f")


# ----------------------------------------------------------------------------- real saved outputs
@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    if not HAVE_INPUTS:
        pytest.skip("saved aggregate inputs not present")
    before = {p: _sha(p) for p in _protected_files()}
    base = tmp_path_factory.mktemp("report")
    runs = []
    for name in ("a", "b"):
        res = RH.generate(ROOT, out_md=base / name / "hedging_holdout.md",
                          fig_dir=base / name / "figures/hedging_holdout")
        runs.append(res)
    after = {p: _sha(p) for p in _protected_files()}
    return {"base": base, "runs": runs, "before": before, "after": after, "I": RH.load(ROOT)}


@needs_inputs
def test_all_verification_checks_pass():
    checks = RH.verify(RH.load(ROOT))
    assert len(checks) >= 25
    assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]


@needs_inputs
def test_holdout_json_digest_is_the_recorded_one():
    assert _sha(ROOT / RH.INPUTS["holdout"]) == RH.EXPECTED_SHA256["reports/hedging_holdout.json"]


@needs_inputs
def test_generation_does_not_change_any_original_output(generated):
    assert generated["before"] == generated["after"]
    assert generated["before"]  # something was checked


@needs_inputs
def test_generation_is_deterministic(generated):
    a, b = (generated["base"] / n for n in ("a", "b"))
    assert (a / "hedging_holdout.md").read_bytes() == (b / "hedging_holdout.md").read_bytes()
    for name, _, _ in RH.FIGURES:
        fa, fb = a / "figures/hedging_holdout" / name, b / "figures/hedging_holdout" / name
        assert fa.stat().st_size > 20_000
        assert fa.read_bytes() == fb.read_bytes(), name


@needs_inputs
def test_report_contains_every_family_cell_and_section(generated):
    md = (generated["base"] / "a/hedging_holdout.md").read_text()
    for i in range(1, 19):
        assert f"\n## {i}. " in md, i
    for name in RH.FAM_NAMES:
        assert f"(`{name}`)" in md
    for h, ot in RH.CELLS:
        assert f"| {RH.cl(h, ot)} |" in md
    for name, _, _ in RH.FIGURES:
        assert f"](figures/hedging_holdout/{name})" in md
    assert str(ROOT) not in md and "/home/" not in md and "/tmp/" not in md


@needs_inputs
def test_primary_tables_match_source_json(generated):
    md = (generated["base"] / "a/hedging_holdout.md").read_text()
    I = generated["I"]
    for name in RH.FAM_NAMES:
        for c in RH.fam_cells(I, name):
            r = RH.rep_cell(I, name, c["horizon"], c["option_type"])
            row = (f"| {c['horizon']} | {c['option_type']} | {c['n_paths']} | {c['n_dates']} | "
                   f"{RH.f(r['development_diff'], 3, True)} | {RH.f(c['diff'], 3, True)} | {RH.fci(c['ci95'])} | "
                   f"{RH.fp(c['p'])} | {RH.fp(c['p_holm'])} | {RH.fp(c['p_rw'])} | "
                   f"{'yes' if r['agrees'] else 'no'} | {c['status']} |")
            assert row in md, row
        rep = I["holdout"]["replication"][name]
        assert f"(`{name}`): {rep['classification']}" in md


@needs_inputs
def test_replication_classifications_match_frozen_output():
    I = RH.load(ROOT)
    for name in RH.FAM_NAMES:
        ref = {(r["horizon"], r["option_type"]): r["development_diff"] for r in I["final"]["replication_reference"][name]}
        mine = RH.replicate(RH.fam_cells(I, name), ref)
        saved = I["holdout"]["replication"][name]
        for k, v in mine.items():
            assert saved[k] == v, (name, k)


@needs_inputs
def test_missing_es5_is_reported_as_na(generated):
    I = generated["I"]
    c = RH.cell(I["holdout"], 2, "CE")
    assert "es5" not in c["strategies"]["unhedged"]["by_cost"]["0.0"]          # n < 200: not computed
    assert "es5" in RH.cell(I["holdout"], 1, "CE")["strategies"]["unhedged"]["by_cost"]["0.0"]
    md = (generated["base"] / "a/hedging_holdout.md").read_text()
    block = md[md.index("**H2 CE**: n ="):md.index("**H2 PE**: n =")]
    unhedged = next(line for line in block.splitlines() if line.startswith("| Unhedged |"))
    assert unhedged.split(" | ")[6].startswith("n/a (")


@needs_inputs
def test_generation_in_clean_environment_without_market_data(generated, tmp_path):
    env_root = tmp_path / "clean"
    (env_root / "src/hedging").mkdir(parents=True)
    for f in ("__init__.py", "report_holdout.py"):
        shutil.copy(ROOT / "src/hedging" / f, env_root / "src/hedging" / f)
    for rel in RH.INPUTS.values():
        (env_root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, env_root / rel)
    assert not (env_root / "data").exists()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(env_root / "src")
    res = subprocess.run([sys.executable, "-m", "hedging.report_holdout"], cwd=env_root, env=env,
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    ref = generated["base"] / "a"
    assert (env_root / RH.OUT_MD).read_bytes() == (ref / "hedging_holdout.md").read_bytes()
    for name, _, _ in RH.FIGURES:
        assert (env_root / RH.FIG_DIR / name).read_bytes() == (ref / "figures/hedging_holdout" / name).read_bytes()
    assert sorted(p.name for p in (env_root / "reports").iterdir()) == sorted(
        [Path(r).name for r in RH.INPUTS.values()] + ["figures", "hedging_holdout.md"])
