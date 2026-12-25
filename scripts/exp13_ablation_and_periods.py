"""
exp13_ablation_and_periods.py - main-model tables: ablation, metrics, per class, road map, periods, link errors
===============================================================================================================

Run after exp02. The main model is P_M (Proposed-M): published features + channel-level cross-identity
evidence + motion-continuity linking, trained on mixed pseudonym policies; P_S and P_R are the same detector
trained on the released traces and on 60 s rotation.

1  Trains the cross-identity-only cell of the 2 x 2 ablation (published features + cross-identity evidence,
   keyed by pseudonym, regime M) and predicts all policies.
2  Ablation under every test policy: baseline, + linking, + cross-identity evidence, + both, with paired
   vehicle-bootstrap differences and Holm-adjusted p-values.
3  Full metric table (accuracy, macro precision / recall / F1, weighted F1, balanced accuracy, MCC, binary
   precision / recall / F1, vehicle-level macro-F1, Sybil F1, genuine false alarms) with 95% intervals for
   Baseline-S/R/M and Proposed-S/R/M under every policy.
4  Per-class precision, recall, F1 (with 95% intervals) and support; confusion matrices.
5  Road-map ablation (proposed features without road_dist, regime M).
6  Cross-period test (vehicles departing before / after 12:00).
7  Effect of link errors on false alarms (60 s rotation, mixed policies).
Outputs in <out>: R40_factorial_main.csv, R41_main_metrics.csv, R42_main_per_class.csv, R43_main_confusion.csv,
R44_main_no_road.csv, R45_main_cross_period.csv, R46_main_link_error_effect.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

TARGET = C.TARGET
MAIN = {"Baseline-S": "B_S_pub", "Baseline-R": "B_R", "Baseline-M": "B_M",
        "Proposed-S": "P_S", "Proposed-R": "P_R", "Proposed-M": "P_M"}
FACT = {"published features": "B_M", "+ motion linking": "noCross_M",
        "+ cross-identity evidence": "crossOnly_M", "+ both (Proposed-M)": "P_M"}


def extra_metrics(y, p, sender):
    from sklearn.metrics import f1_score, precision_score, recall_score
    labels = sorted(np.unique(y))
    m = C.metrics(y, p, sender)
    m["macro_precision"] = precision_score(y, p, labels=labels, average="macro", zero_division=0)
    m["macro_recall"] = recall_score(y, p, labels=labels, average="macro", zero_division=0)
    m["weighted_f1"] = f1_score(y, p, labels=labels, average="weighted", zero_division=0)
    return m


def train_if_needed(ctx, a, name, fs, tr_fn):
    hf = ctx.cache / f"model_{name}_history.json"
    if not (hf.exists() and '"done": true' in hf.read_text()):
        tr, va = tr_fn()
        C.train_xgb(name, tr, va, C.FEATURE_SETS[fs][1], ctx.cache, C.tuned_params(a.out, "X", a.seed), a.max_rounds)
    return C.load_model(a.out, name)


def extras(ctx, a, res, W):
    from exp08_road_map import scenarios
    from exp03_linkability import pseudonym_link_status
    # ---- 5 road-map ablation
    b, it, cols = train_if_needed(ctx, a, "PnoRoad_M", "PnoRoad",
                                  lambda: (C.get_table(ctx, "train", "mix", "track", aug=True),
                                           C.get_table(ctx, "val", "mix", "track", aug=True)))
    rows = []
    for s in ("none", "60", "60s10", "mix"):
        L = np.load(ctx.cache / f"labels_test_{s}.npz")
        st = C.Setting(L["y"], L["sender"], a.boot, a.seed)
        tab = C.get_table(ctx, "test", s, "track")
        st.add("without", C.predict_proba(b, it, tab[cols]).argmax(1))
        st.add("with", np.load(ctx.cache / f"pred_P_M_{s}.npz")["raw"])
        for k in ("macro_f1", "genuine_false_alarm_pct", "sybil_mean_f1"):
            rows.append({"setting": s, "metric": k, "with_road": float(st.point("with")[k]),
                         "without_road": float(st.point("without")[k]), **C.paired_test(st, "with", "without", k)})
    pd.DataFrame(rows).round(5).to_csv(res / "R44_main_no_road.csv", index=False)
    C.log("Road-map ablation done.")
    # ---- 6 cross-period
    df, split = ctx.df, ctx.split
    scen, cuts, kind = scenarios(df)
    out = []
    if scen.max() >= 1:
        veh_s = df.sender.map(scen).to_numpy()
        for A in range(int(scen.max()) + 1):
            trg = df[(split == "train") & (veh_s == A)]
            roadA = C.RoadMap(trg[trg[TARGET] == 0])
            fa = C.get_full_table(ctx, "mix", "track", aug=True)
            ma = fa.sender.map(scen).to_numpy() == A
            name = f"P_M_period{A}"
            b, it, cols = train_if_needed(ctx, a, name, "P",
                                          lambda: (C.get_table(ctx, "train", "mix", "track", aug=True, road=roadA, mask=ma),
                                                   C.get_table(ctx, "val", "mix", "track", aug=True, road=roadA, mask=ma)))
            for tgt in range(int(scen.max()) + 1):
                fc = C.get_full_table(ctx, "mix", "track")
                tab = C.get_table(ctx, "test", "mix", "track", road=roadA, mask=fc.sender.map(scen).to_numpy() == tgt)
                p = C.predict_proba(b, it, tab[cols]).argmax(1)
                st = C.Setting(tab[TARGET].to_numpy(), tab.sender.to_numpy(), a.boot, a.seed)
                st.add("m", p)
                pt, bs = st.point("m"), st.boot("m")
                row = {"train_period": A, "test_period": tgt, "kind": "within" if A == tgt else "cross",
                       "split_rule": kind, "test_messages": len(p)}
                for k in ("macro_f1", "genuine_false_alarm_pct", "sybil_mean_f1"):
                    lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
                    row.update({k: float(pt[k]), f"{k}_ci_low": lo, f"{k}_ci_high": hi})
                out.append(row)
    pd.DataFrame(out).round(5).to_csv(res / "R45_main_cross_period.csv", index=False)
    C.log("Cross-period test done.")
    # ---- 7 link errors and false alarms
    eff = []
    for pol in ("60", "mix"):
        d = C.get_table(ctx, "test", pol, "track")
        status, f = pseudonym_link_status(d)
        y = d[TARGET].to_numpy()
        p = np.load(ctx.cache / f"pred_P_M_{pol}.npz")["raw"]
        for stt in np.unique(status):
            m = status == stt
            g, at = m & (y == 0), m & (y != 0)
            eff.append({"policy": pol, "track_status": stt, "messages": int(m.sum()), "genuine_messages": int(g.sum()),
                        "genuine_false_alarm_pct": 100 * float((p[g] != 0).mean()) if g.any() else np.nan,
                        "attack_messages": int(at.sum()),
                        "attack_recall_pct": 100 * float((p[at] != 0).mean()) if at.any() else np.nan})
    pd.DataFrame(eff).round(4).to_csv(res / "R46_main_link_error_effect.csv", index=False)


def main() -> int:
    ap = C.base_parser(__doc__)
    a = ap.parse_args()
    a.main = "P_M"
    ctx = C.Ctx(a)
    res = C.results_dir(a)
    W = C.acc_windows(a.out)

    # ---- 1 the missing factorial cell
    name = "crossOnly_M"
    hf = ctx.cache / f"model_{name}_history.json"
    if not (hf.exists() and '"done": true' in hf.read_text()):
        tr = C.get_table(ctx, "train", "mix", "pseudo", aug=True)
        va = C.get_table(ctx, "val", "mix", "pseudo", aug=True)
        C.train_xgb(name, tr, va, C.FEATURE_SETS["crossOnly"][1], ctx.cache, C.tuned_params(a.out, "X", a.seed),
                    a.max_rounds)
        del tr, va
    b, it, cols = C.load_model(a.out, name)
    for s in C.TEST_POLICIES:
        f = ctx.cache / f"pred_{name}_{s}.npz"
        if not f.exists():
            tab = C.get_table(ctx, "test", s, "pseudo")
            pr = C.predict_proba(b, it, tab[cols])
            np.savez_compressed(f, raw=pr.argmax(1).astype(np.int8),
                                acc=C.accumulate(pr, tab._track.to_numpy(), tab.sendTime.to_numpy(), W["pseudo"]))
    C.log("Cross-identity-only model done.")

    fac, met, pcl, cms = [], [], [], []
    for s in C.TEST_POLICIES:
        L = np.load(ctx.cache / f"labels_test_{s}.npz")
        y, snd = L["y"], L["sender"]
        st = C.Setting(y, snd, a.boot, a.seed)
        preds = {}
        for lab, m in {**MAIN, **FACT}.items():
            if m not in preds:
                preds[m] = {v: np.load(ctx.cache / f"pred_{m}_{s}.npz")[v] for v in ("raw", "acc")}
                for v in ("raw", "acc"):
                    st.add(f"{m}|{v}", preds[m][v])
        # ---- 2 factorial
        for lab, m in FACT.items():
            if m == "B_M":
                continue
            for k in ("macro_f1", "sybil_mean_f1", "genuine_false_alarm_pct"):
                r = C.paired_test(st, f"{m}|raw", "B_M|raw", k)
                fac.append({"setting": s, "variant": lab, "model": m, "metric": k,
                            "value": float(st.point(f"{m}|raw")[k]), "baseline_M": float(st.point("B_M|raw")[k]), **r})
        for k in ("macro_f1", "sybil_mean_f1", "genuine_false_alarm_pct"):
            for other in ("noCross_M", "crossOnly_M"):
                r = C.paired_test(st, "P_M|raw", f"{other}|raw", k)
                fac.append({"setting": s, "variant": f"both vs {other}", "model": "P_M", "metric": k,
                            "value": float(st.point("P_M|raw")[k]), "baseline_M": float(st.point(f"{other}|raw")[k]), **r})
        # ---- 3 metrics with intervals
        for lab, m in MAIN.items():
            for v in ("raw", "acc"):
                pm = extra_metrics(y, preds[m][v], snd)
                bs = st.boot(f"{m}|{v}")
                row = {"setting": s, "configuration": lab, "model": m, "variant": v}
                for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "balanced_acc",
                          "mcc", "binary_precision", "binary_recall", "binary_f1", "vehicle_macro_f1",
                          "sybil_mean_f1", "genuine_false_alarm_pct"):
                    row[k] = pm[k]
                    if k in bs:
                        lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
                        row[f"{k}_ci"] = f"{lo:.4f}-{hi:.4f}"
                met.append(row)
                # ---- 4 per class and confusion (released, 60 s, 60 s + 10 s, mixed)
                if s in ("none", "60", "60s10", "mix"):
                    pt = st.point(f"{m}|{v}")
                    cm = st.M[f"{m}|{v}"].sum(0).reshape(C.N_CLASSES, C.N_CLASSES)
                    for c in range(C.N_CLASSES):
                        if cm[c].sum() == 0:
                            continue
                        lo, hi = np.nanpercentile(bs["_f1"][:, c], [2.5, 97.5])
                        pcl.append({"setting": s, "configuration": lab, "variant": v, "class": c,
                                    "class_name": C.CLASS_NAMES[c], "support": int(cm[c].sum()),
                                    "precision": float(pt["_prec"][c]), "recall": float(pt["_rec"][c]),
                                    "f1": float(pt["_f1"][c]), "f1_ci_low": lo, "f1_ci_high": hi})
                    for i, j in np.argwhere(cm > 0):
                        cms.append({"setting": s, "configuration": lab, "variant": v, "true": int(i), "pred": int(j),
                                    "count": int(cm[i, j])})
        C.log(f"  {s} done")
    F = pd.DataFrame(fac)
    F["p_holm"] = np.nan
    for k, g in F.groupby("metric"):
        F.loc[g.index, "p_holm"] = C.holm(g.p_value.to_numpy())
    F.round(6).to_csv(res / "R40_factorial_main.csv", index=False)
    pd.DataFrame(met).round(5).to_csv(res / "R41_main_metrics.csv", index=False)
    pd.DataFrame(pcl).round(5).to_csv(res / "R42_main_per_class.csv", index=False)
    pd.DataFrame(cms).to_csv(res / "R43_main_confusion.csv", index=False)
    extras(ctx, a, res, W)
    pd.set_option("display.width", 250)
    print(F[F.metric == "macro_f1"][["setting", "variant", "value", "baseline_M", "difference", "ci_low", "ci_high",
                                     "p_holm"]].round(4).to_string(index=False))
    C.log(f"Outputs in {res}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
