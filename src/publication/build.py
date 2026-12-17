"""Build the consolidated research report from committed aggregates only.

    PYTHONPATH=src python -m publication.build            # figures + Markdown + PDF
    PYTHONPATH=src python -m publication.build --no-pdf   # figures + Markdown (no LaTeX needed)

Single source: ``reports/paper/research_report.src.md`` (pandoc Markdown).  The build

1. verifies the SHA-256 of the frozen holdout result and manifests (:mod:`publication.values`);
2. computes every headline value and numerical table from ``reports/*.json``;
3. draws the summary figures (:mod:`publication.figures`) into ``reports/figures/publication/``;
4. expands placeholders and cross-references into two variants of the same text and renders
   ``reports/research_report.md`` (GitHub Markdown, pandoc + citeproc) and
   ``reports/research_report.pdf`` (pandoc -> LaTeX -> pdflatex, A4).

Source conventions (all resolved here, so both outputs carry identical numbers):

* ``{{key}}`` - a formatted value from :class:`publication.values.Values`; ``{{table:name}}`` - a table.
* ``![Caption](figures/...png){#fig:id width=...}`` on its own line - a numbered figure.
* ``: Caption {#tbl:id}`` - a numbered table caption (placed before the table).
* ``$$ ... $$ {#eq:id}`` - a numbered display equation.
* ``# Heading {#sec:id}`` - numbered section; after ``<!-- appendix -->`` headings are appendices
  (``{#app:id}``).  ``@fig:id``, ``@tbl:id``, ``@eq:id``, ``@sec:id``, ``@app:id`` - references.
* ``[[path]]`` / ``[[path|label]]`` - a repository file: relative link in Markdown, GitHub URL in PDF.

Nothing here reads market data or any holdout code path.  External tools: pandoc >= 3 (both outputs)
and pdflatex with the packages listed in ``docs/reproducibility.md`` (PDF only).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .values import ROOT, Values, collect

SOURCE = Path("reports/paper/research_report.src.md")
BIB = Path("reports/paper/references.bib")
PREAMBLE = Path("reports/paper/preamble.tex")
OUT_MD = Path("reports/research_report.md")
OUT_PDF = Path("reports/research_report.pdf")
FIG_DIR = Path("reports/figures/publication")
REPO_URL = "https://github.com/ankitraj-23/nifty-options-pricing-hedging"

TITLE = ("Dynamic Delta Hedging of NIFTY Index Options: Rebalancing Frequency, "
         "Transaction Costs and Hedging Effectiveness")
AUTHOR = "Ankit Raj"
AFFILIATION = "Independent research"
DATE = "December 2026"
SOURCE_DATE_EPOCH = "1797465600"   # 2026-12-17T00:00:00Z: fixed PDF timestamps (reproducible output)

#: toolchain on which the committed outputs were produced and are reproduced byte for byte
REFERENCE_TOOLCHAIN = {"pandoc": "3.11", "pdftex": "1.40.29"}
MIN_PANDOC = (3, 0)
#: LaTeX packages the PDF needs beyond pandoc's default template (checked with kpsewhich first)
LATEX_PACKAGES = ("XCharter.sty", "mathdesign.sty", "beramono.sty", "microtype.sty", "titlesec.sty",
                  "fancyhdr.sty", "caption.sty", "float.sty", "placeins.sty", "needspace.sty", "booktabs.sty",
                  "longtable.sty", "etoolbox.sty", "hyperref.sty", "xurl.sty", "amsmath.sty", "bookmark.sty")

REF_RE = re.compile(r"@(fig|tbl|eq|sec|app):([A-Za-z0-9_-]+)")
FIG_RE = re.compile(r"^!\[(?P<cap>.*)\]\((?P<path>[^)\s]+)\)\{#(?P<id>fig:[A-Za-z0-9_-]+)(?P<attrs>[^}]*)\}\s*$")
TBL_RE = re.compile(r"^: (?P<cap>.+?) \{#(?P<id>tbl:[A-Za-z0-9_-]+)\}\s*$")
EQ_RE = re.compile(r"^\$\$\n(?P<body>.*?)\n\$\$ \{#(?P<id>eq:[A-Za-z0-9_-]+)\}\s*$", re.S | re.M)
HEAD_RE = re.compile(r"^(?P<h>#{1,3}) (?P<title>.+?)(?: \{(?P<attr>[^}]*)\})?\s*$")
PLACE_RE = re.compile(r"\{\{([^{}]+)\}\}")
LINK_RE = re.compile(r"\[\[([^\]|\\]+)(?:\\?\|([^\]]+))?\]\]")   # [[path]] or [[path|label]] ("\|" in tables)


class BuildError(RuntimeError):
    pass


# --------------------------------------------------------------------------- source handling
def split_abstract(text: str) -> tuple[str, str]:
    m = re.search(r"<!-- abstract -->\n(.*?)\n<!-- /abstract -->\n", text, re.S)
    if not m:
        raise BuildError("abstract markers not found")
    return m.group(1).strip(), text[:m.start()] + text[m.end():]


def substitute(text: str, V: Values) -> str:
    # editorial comments are dropped; structural markers are kept
    text = re.sub(r"<!--(?! abstract -->| /abstract -->| appendix -->).*?-->\n?", "", text, flags=re.S)

    def rep(m):
        key = m.group(1).strip()
        if key.startswith("table:"):
            name = key[6:]
            if name not in V.tables:
                raise BuildError(f"unknown table placeholder {name!r}")
            return V.tables[name]
        if key not in V.f:
            raise BuildError(f"unknown value placeholder {key!r}")
        return V.f[key]
    return PLACE_RE.sub(rep, text)


def number_labels(text: str) -> dict[str, str]:
    """Numbers of every label in document order (mirrors LaTeX counters)."""
    nums: dict[str, str] = {}
    counters = {"fig": 0, "tbl": 0, "eq": 0}
    sec = [0, 0, 0]
    appendix = False
    app = 0
    for line in text.split("\n"):
        if line.strip() == "<!-- appendix -->":
            appendix = True
            sec = [0, 0, 0]
            continue
        m = FIG_RE.match(line)
        if m:
            counters["fig"] += 1
            nums[m.group("id")] = str(counters["fig"])
            continue
        m = TBL_RE.match(line)
        if m:
            counters["tbl"] += 1
            nums[m.group("id")] = str(counters["tbl"])
            continue
        m = HEAD_RE.match(line)
        if m and not line.startswith("#!"):
            attr = m.group("attr") or ""
            if "-" in attr.split() or ".unnumbered" in attr:
                continue
            lvl = len(m.group("h"))
            if appendix and lvl == 1:
                app += 1
                sec = [app, 0, 0]
            else:
                sec[lvl - 1] += 1
                for k in range(lvl, 3):
                    sec[k] = 0
            first = chr(ord("A") + sec[0] - 1) if appendix else str(sec[0])
            number = ".".join([first] + [str(x) for x in sec[1:lvl]])
            ida = re.search(r"#((?:sec|app):[A-Za-z0-9_-]+)", attr)
            if ida:
                nums[ida.group(1)] = number
    for k, m in enumerate(EQ_RE.finditer(text), 1):
        nums[m.group("id")] = str(k)
    return nums


def heading_numbers(text: str) -> list[tuple[int, str]]:
    """(line index, number string) for numbered headings, for the Markdown variant."""
    out = []
    sec = [0, 0, 0]
    appendix = False
    app = 0
    for idx, line in enumerate(text.split("\n")):
        if line.strip() == "<!-- appendix -->":
            appendix = True
            continue
        m = HEAD_RE.match(line)
        if not m:
            continue
        attr = m.group("attr") or ""
        if "-" in attr.split() or ".unnumbered" in attr:
            continue
        lvl = len(m.group("h"))
        if appendix and lvl == 1:
            app += 1
            sec = [app, 0, 0]
        else:
            sec[lvl - 1] += 1
            for k in range(lvl, 3):
                sec[k] = 0
        first = chr(ord("A") + sec[0] - 1) if appendix else str(sec[0])
        num = ".".join([first] + [str(x) for x in sec[1:lvl]])
        out.append((idx, ("Appendix " + num + "." if appendix and lvl == 1 else num)))
    return out


def in_code(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"```.*?```", text, re.S)]


def render_variant(text: str, nums: dict[str, str], variant: str, root: Path = ROOT) -> str:
    """Resolve figures, tables, equations, headings, references and links for 'latex' or 'gfm'."""
    assert variant in ("latex", "gfm")
    # equations
    def eq(m):
        body, lid = m.group("body"), m.group("id")
        if variant == "latex":
            return f"\\begin{{equation}}\\label{{{lid}}}\n{body}\n\\end{{equation}}"
        return f"$$\n{body} \\tag{{{nums[lid]}}}\n$$"
    text = EQ_RE.sub(eq, text)

    lines = text.split("\n")
    heads = dict(heading_numbers(text)) if variant == "gfm" else {}
    out: list[str] = []
    for idx, line in enumerate(lines):
        if line.strip() == "<!-- appendix -->":
            out.append("\\appendix" if variant == "latex" else "")
            continue
        m = FIG_RE.match(line)
        if m:
            path, cap, lid, attrs = m.group("path"), m.group("cap"), m.group("id"), m.group("attrs")
            if variant == "latex":
                if path.startswith("figures/publication/") and path.endswith(".png"):
                    path = path[:-4] + ".pdf"
                out.append(f"![{cap}]({path}){{#{lid}{attrs}}}")
            else:
                out.append(f"![Figure {nums[lid]}]({path})\n\n*Figure {nums[lid]}. {cap}*")
            continue
        m = TBL_RE.match(line)
        if m:
            cap, lid = m.group("cap"), m.group("id")
            if variant == "latex":
                out.append(f": {cap} \\label{{{lid}}}")
            else:
                out.append(f"**Table {nums[lid]}.** {cap}")
            continue
        m = HEAD_RE.match(line)
        if m and variant == "gfm":
            title = m.group("title")
            if idx in heads:
                title = f"{heads[idx]} {title}"
            out.append(f"{m.group('h')} {title}")
            continue
        out.append(line)
    text = "\n".join(out)

    def ref(m):
        kind, key = m.group(1), m.group(2)
        lid = f"{kind}:{key}"
        if lid not in nums:
            raise BuildError(f"undefined reference {lid}")
        word = {"fig": "Figure", "tbl": "Table", "sec": "Section", "app": "Appendix"}.get(kind)
        if variant == "latex":
            return f"\\eqref{{{lid}}}" if kind == "eq" else f"{word}\\ \\ref{{{lid}}}"
        return f"({nums[lid]})" if kind == "eq" else f"{word} {nums[lid]}"
    text = REF_RE.sub(ref, text)

    def link(m):
        path, label = m.group(1).strip(), m.group(2)
        label = label or f"`{path}`"
        if not (root / path).exists():
            raise BuildError(f"linked repository path does not exist: {path}")
        if variant == "latex":
            kind = "tree" if (root / path).is_dir() else "blob"
            if m.group(2) is None:   # monospace path with permitted line breaks after / and _
                esc = path.replace("_", "\\_\\allowbreak{}").replace("/", "/\\allowbreak{}")
                label = f"\\texttt{{{esc}}}"
            return f"[{label}]({REPO_URL}/{kind}/main/{path})"
        return f"[{label}]({os.path.relpath(path, 'reports')})"
    text = LINK_RE.sub(link, text)
    if variant == "latex":
        text = breakable_code(text)
    return text


def breakable_code(text: str) -> str:
    """LaTeX variant: long inline code spans become \\texttt with permitted breaks (outside code blocks)."""
    esc = {"\\": "\\textbackslash{}", "_": "\\_", "#": "\\#", "%": "\\%", "&": "\\&", "$": "\\$",
           "{": "\\{", "}": "\\}", "~": "\\textasciitilde{}", "^": "\\textasciicircum{}"}

    def conv(m):
        s = m.group(1)
        if len(s) <= 30:
            return m.group(0)
        out = []
        for ch in s:
            out.append(esc.get(ch, ch))
            if ch in "/_-.=":
                out.append("\\allowbreak{}")
        return "\\texttt{" + "".join(out).replace("-\\allowbreak{}-", "-{}-\\allowbreak{}") + "}"
    parts = re.split(r"(```.*?```)", text, flags=re.S)
    return "".join(p if p.startswith("```") else re.sub(r"(?<!`)`([^`\n]+)`(?!`)", conv, p) for p in parts)


def _braced(s: str, i: int) -> int:
    """Index just after the brace group opening at s[i] == '{'."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return j + 1
    raise BuildError("unbalanced braces in table caption")


def float_tables(tex: str) -> str:
    """Turn pandoc's page-breaking longtables into floating tables (no table here exceeds a page).

    Floats keep each table on one page and let LaTeX fill pages; captions stay above the table.
    """
    pat = re.compile(r"(\{\\def\\LTcaptype\{none\} % do not increment counter\n)?"
                     r"\\begin\{longtable\}\[\]\{(?P<spec>.*?)\}\n(?P<body>.*?)\\end\{longtable\}\n?(\})?", re.S)

    def conv(m):
        spec, body = m.group("spec"), m.group("body")
        caption = ""
        k = body.find("\\caption{")
        if k >= 0:
            e = _braced(body, k + len("\\caption"))
            caption = body[k:e]
            body = body[:k] + body[e:].replace("\\tabularnewline", "", 1)
        a, b = body.find("\\endfirsthead"), body.find("\\endhead")
        if a >= 0 and b >= 0:
            body = body[:a] + body[b + len("\\endhead"):]
        body = body.replace("\\endfirsthead", "").replace("\\endhead", "")
        body = body.replace("\\bottomrule\\noalign{}\n\\endlastfoot\n", "")
        body = body.replace("\\endlastfoot", "").rstrip() + "\n\\bottomrule\n"
        tab = f"\\begin{{tabular}}{{{spec}}}\n{body}\\end{{tabular}}\n"
        tail = "}" if (m.group(4) and not m.group(1)) else ""   # a brace that was not the wrapper's
        if caption:
            return ("\\begin{table}[!htbp]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n"
                    f"{caption}\n{tab}\\end{{table}}\n" + tail)
        return "\\begin{center}\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n" + tab + "\\end{center}\n" + tail
    out, n = pat.subn(conv, tex)
    if "\\begin{longtable}" in out:
        raise BuildError("a longtable could not be converted to a float")
    return out


# --------------------------------------------------------------------------- external tools
def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
    try:
        r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    except OSError as e:     # executable vanished or is not runnable
        raise BuildError(f"could not run {cmd[0]}: {e}") from None
    if r.returncode != 0:
        raise BuildError(f"command failed ({r.returncode}): {' '.join(cmd)}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r


def require(tool: str) -> str:
    path = shutil.which(tool)
    if not path:
        raise BuildError(f"{tool} not found on PATH (see docs/reproducibility.md, section 1)")
    return path


def pandoc_version() -> tuple[str, tuple[int, ...]]:
    out = run([require("pandoc"), "--version"]).stdout.splitlines()[0]
    m = re.search(r"(\d+(?:\.\d+)+)", out)
    if not m:
        raise BuildError(f"cannot parse the pandoc version from {out!r}")
    ver = m.group(1)
    if tuple(int(x) for x in ver.split(".")[:2]) < MIN_PANDOC:
        raise BuildError(f"pandoc {ver} is too old; pandoc >= {'.'.join(map(str, MIN_PANDOC))} is required")
    return ver, tuple(int(x) for x in ver.split("."))


def latex_preflight() -> str:
    """Check pdflatex, its format file and the required packages before compiling; return the pdfTeX version."""
    pdflatex = require("pdflatex")
    kpse = shutil.which("kpsewhich")
    if not kpse:
        raise BuildError("kpsewhich not found: the TeX installation is incomplete (install a TeX Live distribution "
                         "or build the Markdown edition only with --no-pdf)")
    fmt = subprocess.run([kpse, "-engine=pdftex", "pdflatex.fmt"], capture_output=True, text=True)
    if fmt.returncode != 0 or not fmt.stdout.strip():
        raise BuildError("the pdflatex format file (pdflatex.fmt) is missing: run 'fmtutil-user --byfmt pdflatex' "
                         "or reinstall TeX Live; alternatively build with --no-pdf")
    missing = [pkg for pkg in LATEX_PACKAGES
               if subprocess.run([kpse, pkg], capture_output=True, text=True).returncode != 0]
    if missing:
        raise BuildError("missing LaTeX packages or fonts: " + ", ".join(missing) +
                         " (TeX Live collections: fontsextra, latexextra, fontsrecommended); "
                         "alternatively build with --no-pdf")
    out = subprocess.run([pdflatex, "--version"], capture_output=True, text=True).stdout
    m = re.search(r"pdfTeX\s+\S*?-?(\d+\.\d+\.\d+)", out) or re.search(r"(\d+\.\d+\.\d+)", out)
    return m.group(1) if m else "unknown"


def build_markdown(gfm_text: str, abstract: str, root: Path, tmp: Path) -> Path:
    pandoc = require("pandoc")
    src = tmp / "gfm.md"
    src.write_text(gfm_text)
    r = run([pandoc, str(src), "-f", "markdown-implicit_figures", "-t", "gfm", "--wrap=none",
             "--citeproc", f"--bibliography={root / BIB}", "--shift-heading-level-by=1",
             "--metadata=link-citations:true", "--metadata=reference-section-title:"])
    body = r.stdout
    abs_file = tmp / "abstract.md"
    abs_file.write_text(abstract)
    abstract_gfm = run([pandoc, str(abs_file), "-f", "markdown", "-t", "gfm", "--wrap=none"]).stdout.strip()
    header = (
        f"# {TITLE}\n\n"
        f"**{AUTHOR}** · {AFFILIATION} · {DATE}\n\n"
        "> Markdown edition of [`research_report.pdf`](research_report.pdf). Both editions are generated from "
        "[`paper/research_report.src.md`](paper/research_report.src.md) by `python -m publication.build`; every "
        "number and table is read from the committed JSON outputs in this directory. Mathematical notation "
        "renders on GitHub; equation, figure and table numbers match the PDF.\n\n"
        f"**Abstract.** {abstract_gfm}\n\n"
    )
    out = root / OUT_MD
    out.write_text(header + body.rstrip() + "\n")
    return out


def build_pdf(latex_text: str, abstract: str, root: Path, tmp: Path) -> tuple[Path, list[str]]:
    pandoc = require("pandoc")
    pdflatex = require("pdflatex")
    src = tmp / "latex.md"
    src.write_text(latex_text)
    meta = {"title": TITLE, "author": [AUTHOR], "date": f"{AFFILIATION} \u00b7 {DATE}",
            "abstract": abstract, "link-citations": True, "lang": "en-GB",
            "keywords": ["delta hedging", "NIFTY options", "implied volatility", "transaction costs",
                         "block bootstrap", "multiple testing"]}
    meta_file = tmp / "meta.json"
    meta_file.write_text(json.dumps(meta))
    tex = tmp / "research_report.tex"
    run([pandoc, str(src), "-f", "markdown", "-t", "latex", "--standalone", "--citeproc",
         f"--bibliography={root / BIB}", f"--metadata-file={meta_file}", f"--include-in-header={root / PREAMBLE}",
         "-V", "documentclass=article", "-V", "fontsize=11pt", "-V", "papersize=a4",
         "-V", "geometry=top=27mm,bottom=27mm,left=25mm,right=25mm,headsep=8mm",
         "-V", "numbersections", "-V", "colorlinks=true", "-V", "linkcolor=blue!45!black",
         "-V", "citecolor=blue!45!black", "-V", "urlcolor=blue!45!black",
         "-V", "pdf-trailer-id=<8A3C5E1D0B7F49A2B6C4D2E0F1A3B5C7> <8A3C5E1D0B7F49A2B6C4D2E0F1A3B5C7>",
         "-o", str(tex)])
    tex.write_text(float_tables(tex.read_text()))
    env = dict(os.environ, SOURCE_DATE_EPOCH=SOURCE_DATE_EPOCH, FORCE_SOURCE_DATE="1")
    log = ""
    logfile = tmp / "research_report.log"
    for _ in range(3):
        try:
            r = subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error",
                                f"-output-directory={tmp}", str(tex)], cwd=root / "reports", env=env,
                               capture_output=True, text=True)
        except OSError as e:
            raise BuildError(f"could not run pdflatex: {e}") from None
        if not logfile.exists():
            # pdflatex stopped before writing a log (for example a missing format file): report its own output
            raise BuildError(f"pdflatex exited with status {r.returncode} without writing a log:\n"
                             f"{(r.stdout or '')[-2000:]}\n{(r.stderr or '')[-2000:]}")
        log = logfile.read_text(errors="replace")
        if r.returncode != 0:
            lines = log.splitlines()
            errs = [ln for ln in lines if ln.startswith("!")]
            ctx = "\n".join(lines[max(0, lines.index(errs[0]) - 3):][:12]) if errs else "\n".join(lines[-20:])
            raise BuildError("pdflatex failed:\n" + "\n".join(errs[:5]) + "\n" + ctx)
    warnings = [ln for ln in log.splitlines() if re.search(r"LaTeX Warning|Overfull \\hbox|Missing character", ln)]
    out = root / OUT_PDF
    shutil.copyfile(tmp / "research_report.pdf", out)
    return out, warnings


# --------------------------------------------------------------------------- main
def build(root: Path = ROOT, pdf: bool = True, figures: bool = True, keep: Path | None = None) -> dict:
    # fail fast, before any output is written, if a required external tool is missing
    pver, _ = pandoc_version()
    toolchain = {"pandoc": pver}
    if pdf:
        toolchain["pdftex"] = latex_preflight()
    V = collect(root)
    if figures:
        from .figures import generate
        cwd = os.getcwd()
        os.chdir(root)
        try:
            generate(V, FIG_DIR)
        finally:
            os.chdir(cwd)
    raw = (root / SOURCE).read_text()
    abstract, body = split_abstract(substitute(raw, V))
    nums = number_labels(body)
    latex_text = render_variant(body, nums, "latex", root)
    gfm_text = render_variant(body, nums, "gfm", root)
    abstract_l = render_variant(abstract, nums, "latex", root)
    abstract_g = render_variant(abstract, nums, "gfm", root)
    result: dict = {"labels": len(nums), "toolchain": toolchain,
                    "reference_toolchain": all(toolchain.get(k) == v for k, v in REFERENCE_TOOLCHAIN.items()
                                               if k in toolchain)}
    with tempfile.TemporaryDirectory(prefix="research_report_") as td:
        tmp = Path(td)
        result["markdown"] = str(build_markdown(gfm_text, abstract_g, root, tmp))
        if pdf:
            out, warnings = build_pdf(latex_text, abstract_l, root, tmp)
            result["pdf"], result["latex_warnings"] = str(out), warnings
        if keep:
            keep.mkdir(parents=True, exist_ok=True)
            for f in tmp.iterdir():
                if f.suffix in (".tex", ".log", ".md"):
                    shutil.copy2(f, keep / f.name)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-pdf", action="store_true", help="skip the LaTeX/PDF step")
    ap.add_argument("--no-figures", action="store_true", help="reuse existing publication figures")
    ap.add_argument("--root", type=Path, default=ROOT, help="repository root (default: this checkout)")
    ap.add_argument("--keep-intermediates", type=Path, default=None, help="copy .tex/.log here")
    a = ap.parse_args(argv)
    try:
        res = build(a.root.resolve(), pdf=not a.no_pdf, figures=not a.no_figures, keep=a.keep_intermediates)
    except BuildError as e:
        print(f"build failed: {e}", file=sys.stderr)
        return 1
    for k, v in res.items():
        if k == "latex_warnings":
            print(f"LaTeX warnings: {len(v)}")
            for w in v:
                print("  " + w)
        else:
            print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
