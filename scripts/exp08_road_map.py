"""
exp08_road_map.py - road-map construction check and traffic periods (run after exp02)
=====================================================================================

Road map   built only from genuine vehicles of the training partition (asserted here); reports its size and
           how test messages fall on it. The road-map ablation of the main model is in exp13.
Periods    the combined data covers one continuous day of the LuST scenario, so vehicles are grouped by
           departure time (before / after 12:00; separate recording windows are used instead if present).
           scenarios() is used by the cross-period test in exp13; this script describes the two periods.
Outputs: R22_road_map_audit.csv, R24b_period_description.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

TARGET = C.TARGET


def scenarios(df):
    """Traffic periods by vehicle departure time. Separate recording windows are used if the data has
    them (gaps > 30 min); otherwise (one continuous day) vehicles departing before 12:00 form period 0
    and the rest period 1."""
    t = np.sort(df.sendTime.unique())
    gaps = np.flatnonzero(np.diff(t) > 1800)
    cuts = t[gaps] + np.diff(t)[gaps] / 2
    kind = "recording windows"
    if len(cuts) == 0:
        cuts = np.array([43200.0])
        kind = "departure before / after 12:00"
    first_t = df.groupby("sender").sendTime.min()
    lab = np.searchsorted(cuts, first_t.to_numpy())
    return pd.Series(lab, index=first_t.index), cuts, kind


def main() -> int:
    ap = C.base_parser(__doc__)
    a = ap.parse_args()
    ctx = C.Ctx(a)
    df, split = ctx.df, ctx.split

    # ---------------- road map
    road = ctx.road
    tr_gen = df.loc[ctx.rows["train"]]
    tr_gen = tr_gen[tr_gen[TARGET] == 0]
    assert set(tr_gen.sender.unique()) <= set(df.sender[split == "train"]), "road map uses non-training vehicles"
    rows = [{"item": "road-map cells (5 m)", "value": road.cells},
            {"item": "genuine training vehicles used", "value": road.n_vehicles},
            {"item": "genuine training messages used", "value": road.n_messages},
            {"item": "validation or test messages used", "value": 0}]
    te = df.loc[ctx.rows["test"]]
    dist = road.distance(te.posx.to_numpy(), te.posy.to_numpy())
    for lab, m in (("genuine test messages", te[TARGET].to_numpy() == 0), ("attack test messages", te[TARGET].to_numpy() != 0)):
        rows.append({"item": f"{lab}: share within 5 m of the map (%)", "value": 100 * float((dist[m] <= 5).mean())})
        rows.append({"item": f"{lab}: median distance (m)", "value": float(np.median(dist[m]))})
    pd.DataFrame(rows).round(4).to_csv(a.out / "R22_road_map_audit.csv", index=False)
    C.log("Road-map audit written.")

    # ---------------- traffic periods
    scen, cuts, kind = scenarios(df)
    n_s = int(scen.max()) + 1
    C.log(f"{n_s} traffic periods ({kind}); cut times {np.round(cuts, 1).tolist()}")
    if n_s < 2:
        C.log("Only one period found.")
    else:
        dens_rows = []
        clean_full = C.get_full_table(ctx, "mix", "track")
        ps = clean_full.sender.map(scen).to_numpy()
        for p_ in range(n_s):
            g = clean_full[(ps == p_) & (clean_full[TARGET].to_numpy() == 0)]
            dens_rows.append({"period": p_, "vehicles": int((scen == p_).sum()),
                              "messages": int((ps == p_).sum()),
                              "attack_share_pct": 100 * float((clean_full[TARGET].to_numpy()[ps == p_] != 0).mean()),
                              "genuine_identity_density_mean": float(g.n_ids_nearby.mean())})
        pd.DataFrame(dens_rows).round(4).to_csv(a.out / "R24b_period_description.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.read_csv(a.out / "R22_road_map_audit.csv").to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
