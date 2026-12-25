"""
exp06_kalman_frontend.py - Kalman-filter linking front-end under the same split and policies (run after exp02)
=============================================================================================================

K_M uses the proposed features (47), but its tracks come from a Kalman-filter / global-nearest-neighbour
(Hungarian) multi-object tracker instead of the motion-continuity linker (1 s assignment window; offline
knowledge of pseudonym ends, which favours this front-end). It is trained on the same mixed-policy,
replay-noise-augmented training vehicles (features from the full channel), selected on the same validation
vehicles and tested on the same test vehicles and policies as Proposed-M (P_M).
Outputs: R18_competitors.csv (metrics with 95% CI) and R19_competitors_paired.csv (vs Proposed-M).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

TARGET = C.TARGET
SETTINGS = ["none", "60", "60s10", "mix"]


# ------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = C.base_parser(__doc__)
    a = ap.parse_args()
    ctx = C.Ctx(a)
    res = C.results_dir(a)
    W = C.acc_windows(a.out)
    KNAME, KSET = "K_M", "K"
    preds = {}

    # ---- Kalman / GNN linker with the proposed features
    hf = ctx.cache / f"model_{KNAME}_history.json"
    if not (hf.exists() and '"done": true' in hf.read_text()):
        tr, va = C.get_table(ctx, "train", "mix", "kf", aug=True), C.get_table(ctx, "val", "mix", "kf", aug=True)
        C.train_xgb(KNAME, tr, va, C.FEATURE_SETS[KSET][1], ctx.cache, C.tuned_params(a.out, "X", a.seed), a.max_rounds)
        del tr, va
    b, it, cols = C.load_model(a.out, KNAME)
    for s in SETTINGS:
        f = ctx.cache / f"pred_{KNAME}_{s}.npz"
        if not f.exists():
            tab = C.get_table(ctx, "test", s, "kf")
            pr = C.predict_proba(b, it, tab[cols])
            np.savez_compressed(f, raw=pr.argmax(1).astype(np.int8),
                                acc=C.accumulate(pr, tab._track.to_numpy(), tab.sendTime.to_numpy(), W["track"]))
        d = np.load(f)
        preds[(KNAME, s, "raw")], preds[(KNAME, s, "acc")] = d["raw"], d["acc"]
    C.log("Kalman/GNN competitor done.")

    # ---- reference models from exp02
    for m in (a.main, "B_M"):
        for s in SETTINGS:
            f = ctx.cache / f"pred_{m}_{s}.npz"
            if f.exists():
                d = np.load(f)
                preds[(m, s, "raw")], preds[(m, s, "acc")] = d["raw"], d["acc"]

    rows, pr_rows = [], []
    for s in SETTINGS:
        Lb = np.load(ctx.cache / f"labels_test_{s}.npz")
        st = C.Setting(Lb["y"], Lb["sender"], a.boot, a.seed)
        models = sorted({m for (m, ss, v) in preds if ss == s})
        for m in models:
            for v in ("raw", "acc"):
                st.add(f"{m}|{v}", preds[(m, s, v)])
                pt, bs = st.point(f"{m}|{v}"), st.boot(f"{m}|{v}")
                row = {"setting": s, "model": m, "variant": v}
                for k in ("macro_f1", "sybil_mean_f1", "genuine_false_alarm_pct", "binary_f1"):
                    lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
                    row.update({k: float(pt[k]), f"{k}_ci": f"{lo:.4f}-{hi:.4f}"})
                rows.append(row)
        if a.main in models:
            for m in models:
                if m == a.main:
                    continue
                for v in ("raw", "acc"):
                    for k in ("macro_f1", "sybil_mean_f1", "genuine_false_alarm_pct"):
                        pr_rows.append({"setting": s, "model": a.main, "versus": m, "variant": v, "metric": k,
                                        **C.paired_test(st, f"{a.main}|{v}", f"{m}|{v}", k)})
    R = pd.DataFrame(rows)
    R.round(5).to_csv(res / "R18_competitors.csv", index=False)
    P = pd.DataFrame(pr_rows)
    if len(P):
        P["p_holm"] = np.nan
        for k, g in P.groupby("metric"):
            P.loc[g.index, "p_holm"] = C.holm(g.p_value.to_numpy())
        P.round(6).to_csv(res / "R19_competitors_paired.csv", index=False)
    pd.set_option("display.width", 250)
    print(R[["setting", "model", "variant", "macro_f1", "macro_f1_ci", "sybil_mean_f1",
             "genuine_false_alarm_pct"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
