"""
unit_tests.py - small tests with hand-built inputs for the helper functions of exp18-exp25 (seconds)
=====================================================================================================
    python scripts/unit_tests.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import exp19_seeds_and_unseen_policies as E19  # noqa: E402
import exp20_equivalence_and_vehicle_level as E20  # noqa: E402
import exp21_shortcut_cause as E21  # noqa: E402
import exp22_receiver_burst_loss as E22  # noqa: E402
import exp23_deletion_replacement as E23  # noqa: E402
import exp24_bounded_runtime as E24  # noqa: E402
import nextgen as N  # noqa: E402


def test_gilbert():
    rng = np.random.default_rng(0)
    n = 400_000
    for loss in (0.1, 0.3):
        bad = E22.gilbert_bad(np.zeros(n, np.int64), rng.random(n), loss, 5.0)
        runs = np.diff(np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0])))[::2]
        assert abs(bad.mean() - loss) < 0.01, bad.mean()
        assert abs(runs.mean() - 5.0) < 0.25, runs.mean()
    # two links: the chain restarts for each sender, whatever the order of the messages
    s = np.array([1, 2, 1, 2, 1, 2])
    u = np.array([0.05, 0.9, 0.9, 0.9, 0.9, 0.9])
    bad = E22.gilbert_bad(s, u, 0.1, 5.0)
    assert bad.tolist() == [True, False, True, False, True, False]         # link 1 starts bad and stays bad (u >= 1/5); link 2 stays good


def test_tost():
    assert E20.tost(0.0, 0.001, 0.005) < 1e-4
    assert E20.tost(0.01, 0.001, 0.005) > 0.99
    assert E20.tost(0.004, 0.0, 0.005) == 0.0 and E20.tost(0.006, 0.0, 0.005) == 1.0


def test_vehicle_level():
    y = np.array([0, 0, 0, 0, 0, 0, 5, 5])
    p = np.array([0, 3, 0, 0, 2, 2, 0, 5])
    snd = np.array([1, 1, 2, 2, 3, 3, 4, 4])
    v = E20.vehicle_level(y, p, snd)
    assert v["honest_test_vehicles"] == 3 and abs(v["message_false_alarm_pct"] - 50.0) < 1e-9
    assert abs(v["vehicles_with_any_flag_pct"] - 200 / 3) < 1e-9 and abs(v["vehicles_majority_flagged_pct"] - 100 / 3) < 1e-9
    assert v["vehicles_with_3_or_more_flags_pct"] == 0.0


def test_synchronized():
    df = pd.DataFrame({"senderPseudo": [7] * 6 + [8] * 3, "sendTime": [50.0, 59.0, 60.5, 64.9, 65.0, 121.0, 61.0, 62.0, 66.0]})
    keep, ps = E19.synchronized(df)
    assert keep.tolist() == [True, True, False, False, True, False, True, True, True]   # pseudonym 8 starts at 61 s: no change yet
    assert ps[0] == ps[1] and ps[1] != ps[4] and ps[4] != ps[6]


def test_first_later():
    y = np.array([0, 0, 0, 0, 3])
    p = np.array([1, 0, 0, 2, 3])
    first = np.array([True, True, False, False, False])
    r = E21.first_later(y, p, first)
    assert r["genuine_false_alarm_pct"] == 50.0 and r["fa_first_message_of_pseudonym_pct"] == 50.0 and r["fa_later_messages_pct"] == 50.0


def test_receiver_level():
    D = {"y": np.zeros(60, int), "rec": np.repeat([0, 1, 2], 20), "k": np.r_[np.zeros(20, int), np.ones(2, int), np.zeros(18, int), np.ones(20, int)]}
    r = E22.receiver_level(D, "k")
    assert r["receivers"] == 3 and abs(r["receiver_median_pct"] - 10.0) < 1e-9 and abs(r["receiver_max_pct"] - 100.0) < 1e-9
    assert abs(r["receivers_without_false_alarm_pct"] - 100 / 3) < 1e-9


def test_replace():
    X = np.arange(12, dtype=np.float32).reshape(3, 4)
    mask = np.zeros((3, 4), bool); mask[:, 1] = True
    Z = E23.replace(X, mask, "missing", None, None)
    assert np.isnan(Z[:, 1]).all() and (Z[:, [0, 2, 3]] == X[:, [0, 2, 3]]).all()
    donors = np.full((5, 4), -1.0, np.float32)
    Z = E23.replace(X, mask, "genuine training values", donors, np.random.default_rng(0))
    assert (Z[:, 1] == -1).all() and (Z[:, [0, 2, 3]] == X[:, [0, 2, 3]]).all() and (X[:, 1] == [1, 5, 9]).all()


def test_idmap():
    m = E24.IdMap()
    m.append("a"); m.append("b")
    dict.pop(m, 0)
    m.append("c")
    assert len(m) == 3 and dict.__len__(m) == 2 and m[2] == "c" and 0 not in m
    assert E24.RowMap()[5] == -1


def test_nextgen():
    M = pd.DataFrame({"sid": ["a", "g1", "g2", "g3"], "cls": [0, N.SYB, N.SYB, N.SYB]})
    assert len(N.sybil_share(M, 0)) == 1 and len(N.sybil_share(M, 8)) == 4
    d = pd.DataFrame({"sender": [0], "alias": [5], "snd": [1.0], "gid": [0], "cls": [0], "px": [1.0], "py": [2.0], "pxn": [0.1], "pyn": [0.1],
                      "spd": [10.0], "spdn": [0.1], "acl": [1.0], "acln": [0.1], "hed": [90.0], "hedn": [1.0]})
    o = N.to_core(d, "snd")
    assert abs(o.spdx[0] - 10.0) < 1e-5 and abs(o.spdy[0]) < 1e-5 and abs(o.hedx[0] - 1.0) < 1e-6     # 90 degrees = east
    assert N._vec("1.5, -2.0, 0.0") == [1.5, -2.0, 0.0]
    assert hasattr(N, "performance") and len(N.COLS_B) == 38 and len(N.COLS_P) == 44 and "posx" not in N.COLS_P


def _msgs(rows):
    """rows: (time, pseudonym, x, y, message id[, speed]) -> message table with the raw columns of core.py."""
    d = pd.DataFrame({c: np.zeros(len(rows), np.float32) for c in C.RAW})
    d["sendTime"] = [r[0] for r in rows]
    d["posx"] = np.float32([r[2] for r in rows]); d["posy"] = np.float32([r[3] for r in rows])
    d["spdx"] = np.float32([r[5] if len(r) > 5 else i + 1 for i, r in enumerate(rows)])     # distinct content by default
    d["messageID"] = [r[4] for r in rows]
    return d, np.array([r[1] for r in rows], np.int64)


def _count(rows):
    d, p = _msgs(rows)
    return C.cross_identity_features(d, p)[0].n_ids_nearby.to_numpy()[-1]


def test_identity_count_and_proposition_2():
    q = (11.2, 99, 7.0, 7.0, 900)                      # the scored message, one second later, in cell (0, 0)
    # one vehicle, two messages in the counted second, same cell: a pseudonym change adds one identity
    assert _count([(10.1, 1, 5.0, 5.0, 1), (10.9, 1, 6.0, 5.0, 2), q]) == 1
    assert _count([(10.1, 1, 5.0, 5.0, 1), (10.9, 2, 6.0, 5.0, 2), q]) == 2
    # two messages in two neighbouring cells: one pseudonym per cell with and without the change
    assert _count([(10.1, 1, 5.0, 5.0, 1), (10.9, 1, 20.0, 5.0, 2), q]) == 2
    assert _count([(10.1, 1, 5.0, 5.0, 1), (10.9, 2, 20.0, 5.0, 2), q]) == 2
    # four messages in one second that revisit two cells lie outside Proposition 2(b): the count can rise by two
    assert _count([(10.1, 1, 5.0, 5.0, 1), (10.3, 1, 20.0, 5.0, 2), (10.6, 1, 5.0, 5.0, 3), (10.8, 1, 20.0, 5.0, 4), q]) == 2
    assert _count([(10.1, 1, 5.0, 5.0, 1), (10.3, 1, 20.0, 5.0, 2), (10.6, 2, 5.0, 5.0, 3), (10.8, 2, 20.0, 5.0, 4), q]) == 4
    # a silent vehicle contributes nothing, and messages of the same second as the scored one are not counted
    assert _count([(11.0, 1, 5.0, 5.0, 1), q]) == 0


def test_distinct_count_and_cache_expiry():
    import exp18_cache_and_count_check as E18
    rows = [(10.1, 1, 5.0, 5.0, 1), (10.9, 1, 20.0, 5.0, 2), (11.2, 99, 7.0, 7.0, 900)]
    d, p = _msgs(rows)
    f = C.cross_identity_features(d, p)[0]
    tab = pd.concat([d, f], axis=1).assign(_pseudo=p)
    out, _, _ = E18.corrected(tab)
    assert f.n_ids_nearby.iloc[-1] == 2 and out.n_ids_nearby.iloc[-1] == 1         # one pseudonym in two cells counts once
    for lag, exp_all, exp_600 in ((500.0, 1, 1), (1000.0, 1, 0)):
        d, p = _msgs([(10.0, 1, 5.0, 5.0, 1, 3.0), (10.0 + lag, 2, 5.0, 5.0, 2, 3.0)])    # same content, other pseudonym
        f = C.cross_identity_features(d, p)[0]
        out, _, _ = E18.corrected(pd.concat([d, f], axis=1).assign(_pseudo=p), ttl=600.0)
        assert f.copy_other_id.iloc[-1] == exp_all and out.copy_other_id.iloc[-1] == exp_600


def test_simultaneous_messages():
    # identical content at the same instant under two pseudonyms: exactly one of the two is the copy
    d, p = _msgs([(10.0, 1, 5.0, 5.0, 1, 3.0), (10.0, 2, 5.0, 5.0, 2, 3.0)])
    f = C.cross_identity_features(d, p)[0]
    assert f.copy_other_id.sum() == 1
    # the same pseudonym or the same message identifier is never a copy
    d, p = _msgs([(10.0, 1, 5.0, 5.0, 1, 3.0), (11.0, 1, 5.0, 5.0, 2, 3.0), (12.0, 2, 5.0, 5.0, 1, 3.0)])
    assert C.cross_identity_features(d, p)[0].copy_other_id.sum() == 0


class _Road:
    class tree:
        @staticmethod
        def query(xy):
            return 0.0, 0


def test_stream_retention_is_enforced_per_message():
    from collections import defaultdict
    def run(rows, **kw):
        on = E24.Bounded(_Road(), kw.get("ttl", 600.0), kw.get("horizon", 600.0))
        d, p = _msgs(rows); d["_obs"] = p
        res = []
        for i in range(len(d)):
            r = {c: d[c].iloc[i].item() for c in ["sendTime", "_obs", "messageID"] + C.RAW}
            res.append(on.process(i, r, defaultdict(list)))
        return res, on
    # a replay 602 s after the first broadcast is outside the 600 s cache although no sweep has run since
    res, _ = run([(10.0, 1, 5.0, 5.0, 1, 3.0), (612.0, 2, 5.0, 5.0, 2, 3.0)])
    assert res[1]["copy_other_id"] == 0.0
    res, _ = run([(10.0, 1, 5.0, 5.0, 1, 3.0), (608.0, 2, 5.0, 5.0, 2, 3.0)])
    assert res[1]["copy_other_id"] == 1.0
    # a pseudonym that returns after 4 s starts a new track when tracks are kept for 3 s, and continues it otherwise
    rows = [(10.0, 1, 5.0, 5.0, 1), (11.0, 1, 6.0, 5.0, 2), (15.0, 1, 9.0, 5.0, 3)]
    res, on = run(rows, horizon=3.0)
    assert res[2]["msg_index"] == 0.0 and on.peak_tracks == 1
    res, on = run(rows, horizon=600.0)
    assert res[2]["msg_index"] == 2.0


def test_changed_data_file_is_rejected():
    """A data file changed in place (same name, same size) must not reuse the cache."""
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        csv = d / "data.csv"
        csv.write_bytes(b"a,b\n1,2\n")
        C.check_cache_source(csv, d)
        C.check_cache_source(csv, d)                      # unchanged file: accepted
        csv.write_bytes(b"a,b\n1,3\n")                   # same name and size, other content
        try:
            C.check_cache_source(csv, d)
        except SystemExit:
            return
        raise AssertionError("changed data file accepted")


def test_nextgen_caches_carry_the_scenario():
    """Tables and models of two NextGen scenarios must not share cache files."""
    import inspect
    from pathlib import Path
    import nextgen as N
    assert "mixed_{scenario}_{part}" in inspect.getsource(N.mixed)
    a, b = (N.model_file(Path("c"), f"{s}_s64_P_M") for s in ("InTAS_urban_2", "InTAS_urban_7"))
    assert a != b
    src = Path(__file__).with_name("exp25_nextgen_audit.py").read_text()
    assert 'tag = f"{a.scenario}_s{k}_"' in src


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"passed  {t.__name__}")
    print(f"{len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
