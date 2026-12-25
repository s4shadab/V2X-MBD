"""
exp00_synthetic_data.py - small synthetic data set in the exact VeReMi Extension CSV layout
===========================================================================================
Used only to smoke-test the experiment scripts end to end in a few minutes before the real run
(for testing only). Vehicles drive on a 200 m road grid with 1 Hz beacons,
two time windows (07:00 and 14:00) and all 20 F2MD classes in a simplified form.

    python scripts/exp00_synthetic_data.py --out synthetic_test.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("synthetic_test.csv"))
    ap.add_argument("--genuine", type=int, default=1000)
    ap.add_argument("--per-attack", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    classes = [0] * a.genuine + [c for c in range(1, 20) for _ in range(a.per_attack)]
    rng.shuffle(classes)
    trajs = []
    for v, cls in enumerate(classes):
        scen = 25200.0 if rng.random() < 0.5 else 50400.0
        t0 = scen + rng.uniform(0, 1500)
        dur = rng.uniform(60, 220)
        horiz = rng.random() < 0.5
        lane = rng.integers(0, 20) * 200.0
        s0 = rng.uniform(0, 4000)
        sp = rng.uniform(4, 30) * rng.choice([-1, 1])
        ts = t0 + np.arange(0, dur, 1.0) + rng.uniform(0, 0.05)
        s = s0 + sp * (ts - t0) + np.cumsum(rng.normal(0, 0.2, len(ts)))
        x, y = (s, np.full(len(ts), lane)) if horiz else (np.full(len(ts), lane), s)
        vx, vy = (np.full(len(ts), sp), np.zeros(len(ts))) if horiz else (np.zeros(len(ts)), np.full(len(ts), sp))
        trajs.append(dict(v=v, cls=cls, t=ts, x=x, y=y, vx=vx, vy=vy))
    gen_pool = pd.concat([pd.DataFrame(dict(t=tr["t"], x=tr["x"], y=tr["y"], vx=tr["vx"], vy=tr["vy"], v=tr["v"]))
                          for tr in trajs if tr["cls"] == 0], ignore_index=True).sort_values("t").reset_index(drop=True)
    gt = gen_pool.t.to_numpy()

    def recent_other(t, v, target=None):
        if target is not None:
            m = gen_pool[(gen_pool.v == target) & (gen_pool.t <= t)]
            if len(m):
                return m.iloc[-1]
        lo = np.searchsorted(gt, t - 2.0)
        hi = np.searchsorted(gt, t)
        if hi <= lo:
            return None
        return gen_pool.iloc[rng.integers(lo, hi)]

    rows = []
    pseudo = 1000
    mid = 1
    for tr in trajs:
        cls, v = tr["cls"], tr["v"]
        pseudo += 1
        base_p = pseudo
        target = int(rng.choice(gen_pool.v.unique())) if cls in (11, 17) else None
        stop_at = len(tr["t"]) // 2
        cpos = (rng.uniform(0, 4000), rng.uniform(0, 4000))
        coff = rng.uniform(-60, 60, 2)
        cspd = rng.uniform(-30, 30, 2)
        hist = []
        rate = 5 if cls in (13, 14, 15, 18, 19) else 1
        for i in range(len(tr["t"])):
            for r in range(rate):
                t = tr["t"][i] + r / rate
                x, y, vx, vy = tr["x"][i], tr["y"][i], tr["vx"][i], tr["vy"][i]
                x += rng.normal(0, 0.3); y += rng.normal(0, 0.3)
                ax, ay = rng.normal(0, 0.2, 2)
                p = base_p
                if cls == 1: x, y = cpos
                elif cls == 2: x, y = x + coff[0], y + coff[1]
                elif cls == 3: x, y = rng.uniform(0, 4000, 2)
                elif cls == 4: x, y = x + rng.uniform(-70, 70), y + rng.uniform(-70, 70)
                elif cls == 5: vx, vy = cspd
                elif cls == 6: vx, vy = vx + coff[0] / 5, vy + coff[1] / 5
                elif cls in (7, 14, 18): vx, vy = rng.uniform(-30, 30, 2)
                elif cls == 8: vx, vy = vx + rng.uniform(-6, 6), vy + rng.uniform(-6, 6)
                elif cls == 9 and i >= stop_at: x, y, vx, vy, ax, ay = tr["x"][stop_at], tr["y"][stop_at], 0, 0, 0, 0
                if cls in (14, 18):
                    x, y = rng.uniform(0, 4000, 2)
                payload = [x, y, vx, vy, ax, ay]
                if cls in (10, 11, 15, 17, 19):
                    m = recent_other(t, v, target if cls in (11, 17) else None)
                    if m is not None:
                        payload = [m.x, m.y, m.vx, m.vy, 0.0, 0.0]
                if cls == 12 and len(hist) > 5:
                    payload = hist[-5]
                hist.append(payload)
                if cls == 16:
                    p = base_p + (i % 4)
                    payload[0] += 8 * (i % 4)
                if cls in (17, 18, 19):
                    pseudo += 1
                    p = pseudo
                hx, hy = (np.sign(payload[2]) or 1.0, 0.0) if abs(payload[2]) >= abs(payload[3]) else (0.0, np.sign(payload[3]) or 1.0)
                rows.append([t, v, p, mid, cls, payload[0], payload[1], 3.0, 3.0, payload[2], payload[3], 0.2, 0.2,
                             payload[4], payload[5], 0.1, 0.1, hx, hy, 2.0, 2.0])
                mid += 1
        if cls == 16:
            pseudo += 4
    cols = ["sendTime", "sender", "senderPseudo", "messageID", "class", "posx", "posy", "posx_n", "posy_n",
            "spdx", "spdy", "spdx_n", "spdy_n", "aclx", "acly", "aclx_n", "acly_n", "hedx", "hedy", "hedx_n", "hedy_n"]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(a.out, index=False)
    print(f"{len(df):,} messages, {df.sender.nunique():,} vehicles -> {a.out}")


if __name__ == "__main__":
    main()
