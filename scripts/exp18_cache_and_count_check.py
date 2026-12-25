"""
exp18_cache_and_count_check.py - sensitivity of the cross-identity evidence to two implementation choices (run after exp02)
===========================================================================================================================

The experiments compute the cross-identity evidence as follows (core.cross_identity_features):
  * exact copies are matched against all earlier content of the channel (the reported lag is capped at 600 s);
  * the identity count sums, over the 3 x 3 block of cells around a message, the distinct pseudonyms seen in
    each cell during the previous second, so a pseudonym that appears in two of these cells is counted twice.
This script recomputes the three features with
  * a replay cache bounded to 600 s (an entry expires 600 s after its first broadcast; the next message with
    that content starts a new entry), and
  * each pseudonym counted once per block,
retrains the proposed detector (P_M, same hyper-parameters) on the corrected features and scores both versions
on the released traces, 60 s rotation, 60 s rotation with 10 s silent periods and the mixed-policy fleet.
Outputs: R70_cache_count_check.csv (macro-F1, genuine false alarms and class F1 of both versions),
         R71_cache_count_feature_shift.csv (share of messages whose features change, per policy)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

POLICIES = ("none", "60", "60s10", "mix")
NAME = "P_M_cache600_distinct"


def corrected(tab: pd.DataFrame, ttl: float = 600.0, cell: float = 15.0):
    """Returns (table with the three corrected features, share of changed flags %, share of changed counts %)."""
    n = len(tab)
    t, p, mid = tab.sendTime.to_numpy(), tab._pseudo.to_numpy(), tab.messageID.to_numpy()
    key = pd.util.hash_pandas_object(tab[C.KIN], index=False).to_numpy()
    o = np.lexsort((np.arange(n), t, key))
    ks, ts, ps, ms = key[o], t[o], p[o], mid[o]
    start = np.r_[True, ks[1:] != ks[:-1]]
    a = np.flatnonzero(start)[np.cumsum(start) - 1]          # cache entry of each message (first broadcast)
    while True:                                              # expire entries older than ttl
        bad = np.flatnonzero((ts - ts[a]) > ttl)
        if len(bad) == 0:
            break
        a[bad] = pd.Series(bad).groupby(a[bad]).min().reindex(a[bad]).to_numpy()
    cp = (ps != ps[a]) & (ms != ms[a])
    lag = np.where(cp, np.minimum(ts - ts[a], 600.0), np.nan)
    copy = np.empty(n, np.float32); copy[o] = cp
    clag = np.empty(n, np.float32); clag[o] = lag
    tb = np.floor(t).astype(np.int64)
    cx = np.floor(tab.posx.to_numpy() / cell).astype(np.int64)
    cy = np.floor(tab.posy.to_numpy() / cell).astype(np.int64)
    occ = pd.DataFrame({"tb": tb, "cx": cx, "cy": cy, "p": p}).drop_duplicates()
    k = occ.groupby(["tb", "p"]).size()
    multi = occ.merge(k[k > 1].rename("k").reset_index(), on=["tb", "p"])
    q = pd.DataFrame({"tb": tb - 1, "cx": cx, "cy": cy, "r": np.arange(n)})
    parts = [q.assign(cx=q.cx + dx, cy=q.cy + dy).merge(multi[["tb", "cx", "cy", "p"]], on=["tb", "cx", "cy"])[["r", "p"]]
             for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    cnt = pd.concat(parts).groupby(["r", "p"]).size()
    over = (cnt - 1).groupby(level=0).sum()
    ov = np.zeros(n, np.float32); ov[over.index.to_numpy()] = over.to_numpy()
    out = tab.copy()
    flag_changed = 100 * float((copy != tab.copy_other_id.to_numpy()).mean())
    out["copy_other_id"], out["copy_lag"] = copy, clag
    out["n_ids_nearby"] = (tab.n_ids_nearby.to_numpy() - ov).astype(np.float32)
    return out, flag_changed, 100 * float((ov > 0).mean())


def main() -> int:
    ap = C.base_parser(__doc__)
    a = ap.parse_args()
    ctx = C.Ctx(a)
    b0, it0, cols = C.load_model(a.out, "P_M")
    params = C.tuned_params(a.out, "X", a.seed)
    full, _, _ = corrected(C.get_full_table(ctx, "mix", "track", aug=True))
    sp = full._split.to_numpy()
    b1, it1 = C.train_xgb(NAME, full[sp == "train"], full[sp == "val"], cols, ctx.cache, params, a.max_rounds)
    del full
    rows, shift = [], []
    for pol in POLICIES:
        raw = C.get_full_table(ctx, pol, "track")
        te = raw._split.to_numpy() == "test"
        y = raw[C.TARGET].to_numpy()[te]
        cor, fc, cc = corrected(raw)
        shift.append({"policy": pol, "messages": len(raw), "replay_flag_changed_pct": fc, "identity_count_changed_pct": cc})
        for name, b, it, tab in (("as computed in the experiments", b0, it0, raw),
                                 ("cache 600 s and distinct count, retrained", b1, it1, cor)):
            m = C.metrics(y, C.predict_proba(b, it, tab.loc[te, cols]).argmax(1))
            rows.append({"model": name, "policy": pol, "macro_f1": m["macro_f1"],
                         "genuine_false_alarm_pct": m["genuine_false_alarm_pct"], "sybil_mean_f1": m["sybil_mean_f1"],
                         "mcc": m["mcc"], "f1_delayed_messages": m["f1_c12"], "f1_grid_sybil": m["f1_c16"],
                         "f1_data_replay": m["f1_c11"]})
        del raw, cor
    pd.DataFrame(rows).round(4).to_csv(a.out / "R70_cache_count_check.csv", index=False)
    pd.DataFrame(shift).round(4).to_csv(a.out / "R71_cache_count_feature_shift.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(pd.DataFrame(shift).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
