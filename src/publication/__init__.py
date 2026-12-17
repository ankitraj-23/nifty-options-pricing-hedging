"""Research publication layer: consolidated report, summary figures and consistency checks.

Everything in this package reads committed aggregate outputs only (``reports/*.json``).  It never
loads market data, never imports the holdout evaluation code path and never writes to an existing
research output.  Entry points::

    python -m publication.build     # figures + reports/research_report.{md,pdf}
    python -m publication.checks    # links, headline values, hygiene
"""
