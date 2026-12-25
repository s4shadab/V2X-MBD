"""
exp01_linker_tests.py - correctness tests of the motion-continuity linker (seconds; no dataset needed)
======================================================================================================

Each scenario is run through the linker (core.MotionLinker) and through a brute-force reference that
applies the same gates to every track without the spatial index.

  T1 high speed        35 m/s vehicle with a 3 s gap at a pseudonym change: the new position is 105 m
                       (two 50 m cells) away and must still be linked (gate-complete search).
  T2 eviction          a claimant takes a silent track, the rightful pseudonym returns, and the claimant
                       then changes pseudonym: its new pseudonym must link to the claimant's own track.
  T3 stale re-index    a stopped vehicle is silent longer than the maximum gap, resumes in the same cell
                       and later changes pseudonym: the change must be found.
  T4 completeness      random traffic (2,000 vehicles, rotation and short silences): the linker equals the
                       brute-force reference for every message, for cell sizes of 25, 50 and 100 m.
Output: <out>/R00_linker_tests.csv (also printed). Exit code 1 if a test fails.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

def frame(rows):
    d = pd.DataFrame(rows, columns=["t", "p", "x", "y", "vx", "vy", "who"])
    return d


def run_new(d, **cfg):
    out = C.link_tracks(d.t.to_numpy(float), d.p.to_numpy(np.int64), d.x.to_numpy(float), d.y.to_numpy(float),
                        d.vx.to_numpy(float), d.vy.to_numpy(float), **cfg)
    return out["track"], out["linked"], out["resid"]


def continued(out, d, b):
    """True if pseudonym b's first message continued the track of its own vehicle. In these scenarios
    the vehicle's true motion is exact, so the right continuation has a dead-reckoning residual of 0 m."""
    tr, linked, res = out
    ib = d.index[d.p == b][0]
    return bool(linked[ib] == 1 and res[ib] < 0.5)


def t1():
    rows = [(t, 1, 35.0 * t, 0.0, 35.0, 0.0, "A") for t in range(0, 11)]
    rows += [(t, 2, 35.0 * t, 0.0, 35.0, 0.0, "A") for t in range(13, 20)]
    d = frame(rows)
    return d, (1, 2), True


def t2():
    rows = [(float(t), 10, 10.0 * t, 0.0, 10.0, 0.0, "B") for t in range(0, 6)]             # b1 until t=5
    rows += [(6.5, 20, 65.0, 0.0, 10.0, 0.0, "C"), (7.5, 20, 75.0, 3.0, 10.0, 3.0, "C"),   # c1 claims B
             (8.5, 20, 85.0, 6.0, 10.0, 3.0, "C")]
    rows += [(9.0, 10, 90.0, -60.0, 10.0, 0.0, "B")]                                          # b1 returns
    rows += [(t, 10, 10.0 * t, -60.0, 10.0, 0.0, "B") for t in (10.0, 11.0, 12.0, 13.0)]
    rows += [(10.0, 30, 100.0, 10.5, 10.0, 3.0, "C"), (11.0, 30, 110.0, 13.5, 10.0, 3.0, "C")]  # c2
    d = frame(rows).sort_values("t", kind="stable").reset_index(drop=True)
    return d, (20, 30), True


def t3():
    rows = [(float(t), 40, 500.0, 500.0, 0.0, 0.0, "D") for t in range(0, 6)]               # d1 stopped
    rows += [(float(t), 41, 520.0, 500.0, 0.0, 0.0, "E") for t in range(9, 26)]             # E probes the cell
    rows += [(float(t), 40, 500.0, 500.0, 0.0, 0.0, "D") for t in range(16, 21)]            # d1 resumes
    rows += [(float(t), 42, 500.0, 500.0, 0.0, 0.0, "D") for t in range(22, 26)]            # d2
    d = frame(rows).sort_values("t", kind="stable").reset_index(drop=True)
    return d, (40, 42), True


def random_traffic(n_veh=2000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    pid = 0
    for v in range(n_veh):
        x, y = rng.uniform(0, 4000, 2)
        sp = rng.uniform(0, 38)
        ang = rng.choice([0, np.pi / 2, np.pi, 3 * np.pi / 2])
        vx, vy = sp * np.cos(ang), sp * np.sin(ang)
        t0 = rng.uniform(0, 300)
        dur = rng.uniform(30, 200)
        t = t0
        pid += 1
        next_change = t0 + rng.uniform(5, 60)
        while t < t0 + dur:
            rows.append((t, pid, x + rng.normal(0, 1), y + rng.normal(0, 1), vx + rng.normal(0, .3),
                         vy + rng.normal(0, .3), v))
            t += 1.0
            x, y = x + vx, y + vy
            if t >= next_change:
                pid += 1
                sil = rng.choice([0.0, 0.0, 1.0, 2.0])
                t += sil; x, y = x + vx * sil, y + vy * sil
                next_change = t + rng.uniform(5, 60)
    return frame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=C.DEFAULT_OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = []
    for name, fn, what in (("T1 high-speed vehicle (105 m in a 3 s gap)", t1, "change linked"),
                           ("T2 evicted claimant keeps its own state", t2, "claimant's next pseudonym linked to its own track"),
                           ("T3 stale track re-indexed when it transmits again", t3, "later change linked")):
        d, (pa, pb), expected = fn()
        res.append({"test": name, "expected": what, "linker": continued(run_new(d), d, pb),
                    "brute_force_reference": continued(run_new(d, cell=1e9), d, pb)})
    d = random_traffic()
    o = d.sort_values(["t"], kind="stable").index
    bf, bfl, _ = run_new(d, cell=1e9)
    for cell in (25.0, 50.0, 100.0):
        tr, li, _ = run_new(d, cell=cell)
        res.append({"test": f"T4 completeness, cell {cell:.0f} m ({len(d):,} msgs)",
                    "expected": "identical to brute force",
                    "linker": bool((li == bfl).all() and
                    (pd.Series(tr).groupby(bf).nunique() == 1).all()), "brute_force_reference": True})
    r = pd.DataFrame(res)
    r.to_csv(a.out / "R00_linker_tests.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print(r.to_string(index=False))
    ok = r.linker.astype(bool).all()
    C.log("All linker tests passed." if ok else "A linker test FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
