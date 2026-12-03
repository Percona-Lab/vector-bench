"""The report's opening line names the engines the run measured.

It read "MariaDB vs AliSQL vs PostgreSQL + pgvector" whatever ran, so
best-of-both-20261124 -- Percona alone, after every MariaDB unit failed to
start -- opened by naming three engines it never measured, and §4 explained
a MariaDB figure the run did not contain.
"""
from report import render

MANIFEST = {"run_id": "r", "engines": {"percona": {}, "mariadb123": {}},
            "config": {"profile": {"name": "best-of-both"}}}
PERCONA_ONLY = [{"engine": "percona", "phase": "recall_qps"}]


def test_only_measured_engines_are_named():
    line = render._engines_compared(MANIFEST, PERCONA_ONLY)
    assert line == render._label("percona")
    assert "MariaDB" not in line and "AliSQL" not in line


def test_both_engines_in_manifest_order():
    recs = PERCONA_ONLY + [{"engine": "mariadb123", "phase": "recall_qps"}]
    assert render._engines_compared(MANIFEST, recs) == (
        f"{render._label('percona')} vs {render._label('mariadb123')}")


def test_no_records_says_so():
    assert "No engine" in render._engines_compared(MANIFEST, [])


def test_the_fixed_three_engine_line_and_mariadb_example_are_gone():
    import inspect
    source = inspect.getsource(render)
    assert "MariaDB vs AliSQL vs PostgreSQL" not in source
    assert "already returns 0.956, with three" not in source
