"""The §10 cross-check must not pair two different builds.

best-of-both-20261124 swept Percona at ef_construction 200, 400 and 800 on
the recall path, and the ops pass calibrated one build, M=32 efC=200. The
match key has no ef_construction, so each ops point was set against all
three ann points at its (M, ef_search): six "agrees" rows of which four
compared the ops build with an index it never measured (0.6392 at efC=800
against 0.6540 at efC=200, for one). They all passed, which is the danger --
a gap between two DIFFERENT indexes reads as a gap between the two paths.

ef_construction is matched only where both records declare it. MHNSW and
VIDX have no such knob and declare none on either path, and an engine whose
recall path is silent about a value its ops path used must keep matching
rather than lose the check (the same reasoning as the build-mode axis).
"""
from report.crosscheck import RECALL_DISTANCE_THRESHOLD, consistency_checks


def _ann(efc, recall, engine="percona"):
    return {"phase": "recall_qps", "engine": engine, "dataset": "d",
            "resource_pass": "tuned", "m": 32, "ef_search": 10,
            "ef_construction": efc, "build_mode": None,
            "storage_engine": "InnoDB", "recall_at_k": recall, "qps": 1.0}


def _ops(efc, recall, engine="percona"):
    return {"phase": "ef_calibration", "engine": engine, "dataset": "d",
            "resource_pass": "tuned", "m": 32, "ef_search": 10,
            "ef_construction": efc, "build_mode": "post",
            "storage_engine": "InnoDB", "recall_at_k": recall, "qps": 1.0,
            "extra": {"recall_kind": RECALL_DISTANCE_THRESHOLD}}


def _pairs(records):
    return [(m["recall_ann"], m["recall_ops"])
            for m in consistency_checks(records)["matches"]]


def test_an_ops_build_is_paired_only_with_its_own_ef_construction():
    recs = [_ann(200, 0.6546), _ann(400, 0.6554), _ann(800, 0.6392),
            _ops(200, 0.6540)]
    assert _pairs(recs) == [(0.6546, 0.6540)]


def test_an_engine_with_no_knob_still_matches():
    recs = [_ann(None, 0.95, "mariadb123"), _ops(None, 0.951, "mariadb123")]
    assert _pairs(recs) == [(0.95, 0.951)]


def test_a_side_that_does_not_declare_it_does_not_veto_the_match():
    recs = [_ann(None, 0.95), _ops(200, 0.951)]
    assert _pairs(recs) == [(0.95, 0.951)]


def test_candidate_counts_describe_the_pairs_actually_made():
    recs = [_ann(200, 0.6546), _ann(400, 0.6554), _ops(200, 0.6540)]
    (row,) = consistency_checks(recs)["matches"]
    assert (row["ann_candidates"], row["ops_candidates"]) == (1, 1)


def test_an_undeclared_ops_build_is_not_guessed_among_several_curves():
    """Review H1: Valkey's ops pass leaves ef_construction to the server
    default and stamps None, while the tuned pass sweeps 64/200/400 on the
    ann side. A None wildcard paired the one ops build with all three. With
    several candidates and nothing to choose by, no row is made -- and the
    report says so rather than showing fewer rows unexplained."""
    recs = [_ann(64, 0.80, "valkey"), _ann(200, 0.90, "valkey"),
            _ann(400, 0.91, "valkey"), _ops(None, 0.90, "valkey")]
    out = consistency_checks(recs)
    assert out["matches"] == []
    (gap,) = out["unpaired_ef_construction"]
    assert gap["engine"] == "valkey" and gap["ann_ef_construction"] == [
        64, 200, 400] and gap["ops_ef_construction"] == [None]


def test_a_key_whose_builds_never_meet_is_listed_not_dropped():
    """Review M1: an ops build at efC=200 beside ann curves at 400 and 800
    only. Coverage still reads matched on the strength of another M, so the
    missing rows need their own line."""
    recs = [_ann(400, 0.65), _ann(800, 0.64), _ops(200, 0.654)]
    out = consistency_checks(recs)
    assert out["matches"] == []
    (gap,) = out["unpaired_ef_construction"]
    assert gap["ann_ef_construction"] == [400, 800]
    assert gap["ops_ef_construction"] == [200]


def test_a_malformed_value_does_not_crash_report_generation():
    """Review M3: it runs at the end of a long run."""
    recs = [_ann("x", 0.95), _ops(200, 0.951)]
    assert _pairs(recs) == [(0.95, 0.951)]


def test_the_report_lists_the_unpaired_build_once_per_build():
    from report import render
    recs = [_ann(64, 0.80, "valkey"), _ann(200, 0.90, "valkey")]
    ops = [_ops(None, 0.90, "valkey")]
    for ef in (20, 40):
        recs += [{**r, "ef_search": ef} for r in recs[:2]]
        ops += [{**ops[0], "ef_search": ef}]
    summary = {"consistency": consistency_checks(recs + ops)}
    text = render._consistency_section(summary)
    assert "Points not paired because the builds differ" in text
    line = [ln for ln in text.splitlines() if "| 10, 20, 40 |" in ln]
    assert len(line) == 1 and "64, 200" in line[0] and "not recorded" in line[0]
