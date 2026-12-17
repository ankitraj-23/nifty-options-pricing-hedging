"""Consistency and hygiene checks for the public documentation and the consolidated report.

    PYTHONPATH=src python -m publication.checks

Checks (each returns a list of problems; an empty list passes):

* frozen research outputs have their recorded SHA-256 and every material file of the authorised
  manifest is unchanged (:func:`frozen_integrity`);
* every relative link and image in the public Markdown documents resolves (:func:`relative_links`);
* headline values quoted in README, docs and the report equal the values computed from the
  committed JSON (:func:`headline_consistency`);
* no absolute local path, credential-like string or e-mail address appears in public documents or
  in the PDF text (:func:`hygiene`);
* the publication package imports no market-data, simulation or holdout code (:func:`isolation`).
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .values import ROOT, collect, headline_registry, sha256, verify_integrity

PUBLIC_DOCS = ("README.md", "PROJECT_STATUS.md", "docs/methodology.md", "docs/reproducibility.md",
               "reports/research_report.md")

#: headline values each public document must quote (keys of values.headline_registry)
REQUIRED = {
    "README.md": (
        "raw observations", "canonical observations", "quarantined observations", "reliable IVs",
        "development completed total", "holdout trading days", "holdout initiated", "holdout completed",
        "holdout completion", "hourly vs static SD reduction (%)", "HE hourly or finer",
        "15 vs 30 net RMSE 5 bp", "15 vs 30 net RMSE 10 bp", "max sub-hourly gross SD change"),
    "reports/research_report.md": (
        "raw observations", "canonical observations", "IV candidates", "positive-maturity IV candidates",
        "reliable IVs", "Rahul development completed", "Senthil development completed",
        "development completed total", "holdout trading days", "holdout initiated", "holdout completed",
        "holdout broken", "holdout completion", "primary ATM initiated", "primary ATM completed",
        "hourly vs static SD reduction (%)", "hourly vs static SD reduction (points)", "HE hourly or finer",
        "15 vs 30 net RMSE 5 bp", "15 vs 30 net RMSE 10 bp"),
    "PROJECT_STATUS.md": (
        "holdout trading days", "holdout initiated", "holdout completed", "holdout completion",
        "hourly vs static SD reduction (%)", "15 vs 30 net RMSE 5 bp", "15 vs 30 net RMSE 10 bp"),
    "docs/reproducibility.md": ("raw observations", "canonical observations", "reliable IVs"),
}

#: (document, headline key, words that must occur in the same paragraph or table row as the value)
CONTEXT = (
    ("README.md", "hourly vs static SD reduction (%)", ("hourly", "static")),
    ("README.md", "15 vs 30 net RMSE 5 bp", ("5 bp", "15 min", "30 min")),
    ("README.md", "15 vs 30 net RMSE 10 bp", ("10 bp", "15 min", "30 min")),
    ("README.md", "HE hourly or finer", ("effectiveness", "hourly")),
    ("README.md", "holdout completion", ("completed", "initiated")),
    ("README.md", "max sub-hourly gross SD change", ("beyond hourly", "holm")),
    ("reports/research_report.md", "max sub-hourly gross SD change", ("30", "15", "holm")),
    ("reports/research_report.md", "hourly vs static SD reduction (%)", ("static", "hourly")),
    ("reports/research_report.md", "hourly vs static SD reduction (points)", ("static", "index points")),
    ("reports/research_report.md", "15 vs 30 net RMSE 5 bp", ("15-minute", "30-minute", "5")),
    ("reports/research_report.md", "HE hourly or finer", ("effectiveness", "hourly or finer")),
    ("reports/research_report.md", "holdout completion", ("initiated", "completed")),
    ("reports/research_report.md", "reliable IVs", ("reliable", "implied volatilit")),
    ("PROJECT_STATUS.md", "holdout completion", ("initiated", "completed")),
)

#: README sections, in order, and first-screen requirements
README_SECTIONS = ("## Key results", "## Data and method", "## Installation and quick start", "## Reproducibility",
                   "## Limitations", "## Repository")

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
ABS_PATH_RE = re.compile(r"(/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|[A-Z]:\\\\Users|/tmp/claude)")
SECRET_RE = re.compile(r"(?i)(api[_-]?key\s*[:=]|secret\s*[:=]|password\s*[:=]|token\s*[:=]\s*[A-Za-z0-9]|"
                       r"BEGIN (RSA|OPENSSH) PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
FORBIDDEN_IMPORTS = ("data", "hedging", "iv", "pricing", "pyarrow", "pandas")


def norm(s: str) -> str:
    """Normalise non-breaking spaces and en dashes for value matching."""
    return s.replace(" ", " ")


def frozen_integrity(root: Path = ROOT) -> list[str]:
    problems = []
    try:
        verify_integrity(root)
    except Exception as e:  # noqa: BLE001 - report every failure as a problem
        problems.append(str(e))
    manifest = json.loads((root / "reports/hedging_development_final.json").read_text())
    for rel, want in manifest["material_hashes"].items():
        p = root / rel
        if not p.exists():
            problems.append(f"material file missing: {rel}")
        elif sha256(p) != want:
            problems.append(f"material file changed since authorisation: {rel}")
    for rel, want in manifest["development_result_hashes"].items():
        if "(local" in rel:
            continue
        if sha256(root / rel) != want:
            problems.append(f"development result changed: {rel}")
    if manifest.get("authorisation", {}).get("reviewer") != "ChatGPT (AI code and statistical review)":
        problems.append("reviewer declaration in the final manifest differs from the frozen record")
    return problems


def relative_links(root: Path = ROOT, docs=PUBLIC_DOCS) -> list[str]:
    problems = []
    for rel in docs:
        path = root / rel
        if not path.exists():
            problems.append(f"missing document: {rel}")
            continue
        text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
        for target in LINK_RE.findall(text):
            if re.match(r"^[a-z]+:", target) or target.startswith("#"):
                continue
            t = target.split("#")[0]
            if not t:
                continue
            if not (path.parent / t).exists():
                problems.append(f"{rel}: broken relative link {target}")
    return problems


def headline_consistency(root: Path = ROOT, V=None) -> list[str]:
    V = V or collect(root)
    reg = headline_registry(V)
    problems = []
    for rel, keys in REQUIRED.items():
        p = root / rel
        if not p.exists():
            problems.append(f"missing document: {rel}")
            continue
        text = norm(p.read_text())
        for k in keys:
            if norm(reg[k]) not in text:
                problems.append(f"{rel}: headline '{k}' = {norm(reg[k])!r} not found")
    return problems


def blocks(text: str) -> list[str]:
    """Paragraphs (blank-line separated) and individual table rows, normalised."""
    out = []
    for par in re.split(r"\n\s*\n", norm(text)):
        rows = [ln for ln in par.splitlines() if ln.lstrip().startswith("|")]
        out.extend(rows if rows else [" ".join(par.split())])
    return out


def contextual_consistency(root: Path = ROOT, V=None) -> list[str]:
    """Each value must occur at least once in a paragraph or table row that also names what it measures."""
    V = V or collect(root)
    reg = headline_registry(V)
    problems = []
    cache: dict[str, list[str]] = {}
    for rel, key, words in CONTEXT:
        if rel not in cache:
            cache[rel] = blocks((root / rel).read_text()) if (root / rel).exists() else []
        val = norm(reg[key])
        hits = [bl for bl in cache[rel] if val in bl]
        if not hits:
            problems.append(f"{rel}: {key} = {val!r} not found")
        elif not any(all(w.lower() in bl.lower() for w in words) for bl in hits):
            problems.append(f"{rel}: {key} = {val!r} never appears together with {words}")
    return problems


def readme_structure(root: Path = ROOT) -> list[str]:
    text = (root / "README.md").read_text()
    problems = []
    pos = [text.find(h + "\n") for h in README_SECTIONS]
    for h, p_ in zip(README_SECTIONS, pos):
        if p_ < 0:
            problems.append(f"README.md: missing section {h!r}")
    found = [p_ for p_ in pos if p_ >= 0]
    if found != sorted(found):
        problems.append("README.md: sections out of order")
    first = "\n".join(text.splitlines()[:25])
    if "reports/research_report.pdf" not in first:
        problems.append("README.md: the paper is not linked on the first screen")
    if not re.search(r"\d+(\.\d)?\u2013\d+(\.\d)?%", norm(first)):
        problems.append("README.md: no quantitative main result on the first screen")
    inst = text[text.find("## Installation"):text.find("## Reproducibility")]
    for need in ("--no-pdf", "pandoc", "pdfLaTeX"):
        if need not in inst:
            problems.append(f"README.md: installation section lacks {need!r}")
    prose = re.sub(r"```.*?```", "", text, flags=re.S)
    words = len("\n".join(ln for ln in prose.splitlines() if not ln.lstrip().startswith("|")).split())
    if not 600 <= words <= 1200:
        problems.append(f"README.md: {words} words of prose (expected roughly 700-1,000)")
    return problems


def semantic_report(md_text: str, root: Path = ROOT, V=None) -> list[str]:
    """Content checks for a Markdown edition built with any supported pandoc version."""
    V = V or collect(root)
    problems = []
    text = norm(md_text)
    for key in REQUIRED["reports/research_report.md"]:
        if norm(headline_registry(V)[key]) not in text:
            problems.append(f"missing headline value {key}")
    src = (root / "reports/paper/research_report.src.md").read_text()
    heads = [h for h in re.findall(r"^# (.+?) \{#(?:sec|app):", src, flags=re.M)]
    for h in heads:
        if h not in text:
            problems.append(f"missing section {h!r}")
    n_fig = len(re.findall(r"\{#fig:", src))
    n_tbl = len(re.findall(r"\{#tbl:", src))
    for kind, n in (("Figure", n_fig), ("Table", n_tbl)):
        if f"{kind} {n}." not in text or f"{kind} {n + 1}." in text:
            problems.append(f"{kind} numbering does not run 1..{n}")
    cited = set(re.findall(r"@([a-z]+\d{4}|quantlib)\b", src))
    rendered = set(re.findall(r'id="ref-([A-Za-z0-9]+)"', md_text))
    if rendered and cited != rendered:
        problems.append(f"cited vs rendered references differ: {sorted(cited ^ rendered)}")
    for bad in ("{{", "@fig:", "@tbl:", "@eq:", "@sec:", "@app:", "[["):
        if bad in md_text:
            problems.append(f"unresolved token {bad!r}")
    return problems


def pdf_text(pdf: Path) -> str | None:
    tool = shutil.which("pdftotext")
    if not tool or not pdf.exists():
        return None
    return subprocess.run([tool, "-layout", str(pdf), "-"], capture_output=True, text=True).stdout


def hygiene(root: Path = ROOT) -> list[str]:
    problems = []
    texts = {rel: (root / rel).read_text() for rel in PUBLIC_DOCS if (root / rel).exists()}
    texts.update({str(p.relative_to(root)): p.read_text() for p in (root / "reports/paper").glob("*") if p.is_file()})
    t = pdf_text(root / "reports/research_report.pdf")
    if t is not None:
        texts["reports/research_report.pdf (text)"] = t
    pdf = root / "reports/research_report.pdf"
    if pdf.exists():
        raw = pdf.read_bytes()
        for pat in (b"/home/", b"/Users/", b"/tmp/"):
            if pat in raw:
                problems.append(f"reports/research_report.pdf: embedded path fragment {pat.decode()}")
    for rel, text in texts.items():
        for rx, what in ((ABS_PATH_RE, "absolute local path"), (SECRET_RE, "credential-like string"),
                         (EMAIL_RE, "e-mail address")):
            for m in rx.finditer(text):
                problems.append(f"{rel}: {what}: {m.group(0)[:40]!r}")
    return problems


def isolation(root: Path = ROOT) -> list[str]:
    problems = []
    for py in sorted((root / "src/publication").glob("*.py")):
        tree = ast.parse(py.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for n in names:
                if n.split(".")[0] in FORBIDDEN_IMPORTS:
                    problems.append(f"{py.relative_to(root)} imports {n}")
        if py.name != "checks.py" and re.search(r"read_parquet|\.parquet|allow_holdout|run_pipeline|confirm-single", py.read_text()):
            problems.append(f"{py.relative_to(root)} references market-data or holdout machinery")
    return problems


def run_all(root: Path = ROOT) -> dict[str, list[str]]:
    V = collect(root)
    return {"frozen_integrity": frozen_integrity(root), "relative_links": relative_links(root),
            "headline_consistency": headline_consistency(root, V),
            "contextual_consistency": contextual_consistency(root, V), "readme_structure": readme_structure(root),
            "report_semantics": semantic_report((root / "reports/research_report.md").read_text(), root, V),
            "hygiene": hygiene(root), "isolation": isolation(root)}


def main(argv: list[str] | None = None) -> int:
    res = run_all()
    bad = 0
    for name, problems in res.items():
        print(f"{name}: {'pass' if not problems else f'{len(problems)} problem(s)'}")
        for p in problems:
            print(f"  - {p}")
        bad += len(problems)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
