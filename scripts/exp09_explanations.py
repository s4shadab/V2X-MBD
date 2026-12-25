"""
exp09_explanations.py - validation of the mechanism-level explanations (run after exp02)
==========================================================================================

Explanation definition
  Model output explained: the raw margin (log-odds before softmax) of the PREDICTED class.
  Method: XGBoost TreeSHAP (path-dependent; the background distribution is the training data as
  represented by the trees' cover). Signed feature attributions phi_j sum exactly to the margin
  minus the expected margin (checked numerically below).
  Group attribution: the SIGNED sum of phi_j over the features of a mechanism group. Because signed
  sums are additive, group attributions also sum exactly to the margin. Group importance shares
  are reported from |signed group sum| (what the group contributed net) and, separately, from the
  sum of |phi_j| (how much the group moved the output in either direction).

Checks
  1 additivity         max |sum(phi) + bias - margin|
  2 deletion fidelity  set the features of the top-attributed group (or top-5 features) to missing
                       and measure the drop in the predicted-class probability and the share of
                       changed decisions; compare with a random group / random 5 features and with
                       the lowest-attributed group
  3 seed stability     Proposed-M retrained with a different random seed: Spearman correlation of
                       group rankings per class, overlap (Jaccard) of the top-10 features
  4 policy consistency same model on the released data, 60 s rotation and 60 s + 10 s silence:
                       Spearman correlation of group rankings with the mixed-policy ranking
  5 errors             group shares for correct decisions, genuine false alarms and missed attacks
  6 examples           signed per-decision explanations (correct and wrong) for key classes
  7 concentration      how many features vs how many groups cover 80% of the attribution
Outputs: R25_shap_groups.csv, R26_shap_fidelity.csv, R27_shap_stability.csv, R28_shap_errors.csv,
         R29_shap_examples.csv, F5_shap_examples.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

TARGET = C.TARGET
EX_CLASSES = [0, 11, 12, 16, 17]


def sample(tab, per_class, seed):
    parts = [g.sample(min(len(g), per_class), random_state=seed) for _, g in tab.groupby(TARGET)]
    return pd.concat(parts)


class Explainer:
    def __init__(self, booster, it, cols):
        self.b, self.it, self.cols = booster, it, cols
        self.gidx = {g: [cols.index(c) for c in cs if c in cols] for g, cs in C.GROUPS.items()}
        self.gidx = {g: ix for g, ix in self.gidx.items() if ix}

    def explain(self, X):
        import xgboost as xgb
        dm = xgb.DMatrix(X[self.cols])
        ir = (0, self.it + 1)
        contrib = self.b.predict(dm, pred_contribs=True, iteration_range=ir)        # (n, K, F+1)
        margin = self.b.predict(dm, output_margin=True, iteration_range=ir)          # (n, K)
        prob = self.b.predict(dm, iteration_range=ir)
        pred = prob.argmax(1)
        add_err = float(np.abs(contrib.sum(2) - margin).max())
        phi = contrib[np.arange(len(pred)), pred, :-1]
        G = np.column_stack([phi[:, ix].sum(1) for ix in self.gidx.values()])
        Gabs = np.column_stack([np.abs(phi[:, ix]).sum(1) for ix in self.gidx.values()])
        return dict(phi=phi, G=G, Gabs=Gabs, pred=pred, prob=prob, add_err=add_err)

    def prob_with_missing(self, X, mask):
        """Predicted probabilities when the features where mask is True are set to missing."""
        Z = X[self.cols].to_numpy(np.float32).copy()
        Z[mask] = np.nan
        return C.predict_proba(self.b, self.it, pd.DataFrame(Z, columns=self.cols))


def shares(M):
    s = np.abs(M) / np.maximum(np.abs(M).sum(1, keepdims=True), 1e-12)
    return s


def group_table(E, y, groups, label):
    rows = []
    for name, M in (("net |signed group sum|", E["G"]), ("sum of |phi|", E["Gabs"])):
        S = shares(M)
        for c in ["all"] + sorted(np.unique(y).tolist()):
            m = np.ones(len(y), bool) if c == "all" else (y == c)
            for gi, g in enumerate(groups):
                rows.append({"model": label, "share_type": name, "class": "All" if c == "all" else C.CLASS_NAMES[c],
                             "group": g, "share_pct": 100 * float(S[m, gi].mean())})
    return rows


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)


def main() -> int:
    ap = C.base_parser(__doc__)
    ap.add_argument("--per-class", type=int, default=300)
    a = ap.parse_args()
    ctx = C.Ctx(a)
    if a.quick:
        a.per_class = min(a.per_class, 60)
    rng = np.random.default_rng(a.seed)
    res = C.results_dir(a)
    M = a.main
    b, it, cols = C.load_model(a.out, M)
    EX = Explainer(b, it, cols)
    groups = list(EX.gidx)
    tab = C.get_table(ctx, "test", "mix", "track")
    S = sample(tab, a.per_class, a.seed)
    y = S[TARGET].to_numpy()
    E = EX.explain(S)
    C.log(f"Additivity: max |sum(phi) - margin| = {E['add_err']:.2e}")
    rows_g = group_table(E, y, groups, M)

    # ---- 2 deletion fidelity
    n = len(S)
    p0 = E["prob"][np.arange(n), E["pred"]]
    gp = {}
    for gi, g in enumerate(groups):
        mask = np.zeros((n, len(cols)), bool)
        mask[:, EX.gidx[g]] = True
        gp[g] = EX.prob_with_missing(S, mask)
    G = E["G"]
    top, bot = G.argmax(1), G.argmin(1)

    def after(choice):
        P = np.stack([gp[groups[c]][i] for i, c in enumerate(choice)])
        return P[np.arange(n), E["pred"]], P.argmax(1) != E["pred"]
    fid = []
    for lab, choice in (("top group (largest positive signed attribution)", top),
                        ("lowest group (most negative signed attribution)", bot)):
        pa, flip = after(choice)
        fid.append({"intervention": lab, "mean_prob_drop": float((p0 - pa).mean()), "decisions_changed_pct": 100 * flip.mean()})
    drops, flips = [], []
    for g in groups:
        P = gp[g]
        drops.append((p0 - P[np.arange(n), E["pred"]]).mean()); flips.append((P.argmax(1) != E["pred"]).mean())
    fid.append({"intervention": "random group (average over groups)", "mean_prob_drop": float(np.mean(drops)),
                "decisions_changed_pct": 100 * float(np.mean(flips))})
    phi = E["phi"]
    k = 5
    topk = np.argsort(-phi, 1)[:, :k]
    mask = np.zeros_like(phi, bool); mask[np.arange(n)[:, None], topk] = True
    P = EX.prob_with_missing(S, mask)
    fid.append({"intervention": f"top-{k} features", "mean_prob_drop": float((p0 - P[np.arange(n), E['pred']]).mean()),
                "decisions_changed_pct": 100 * float((P.argmax(1) != E["pred"]).mean())})
    dr, fl = [], []
    for r in range(5):
        rk = np.argsort(rng.random(phi.shape), 1)[:, :k]
        mask = np.zeros_like(phi, bool); mask[np.arange(n)[:, None], rk] = True
        P = EX.prob_with_missing(S, mask)
        dr.append((p0 - P[np.arange(n), E["pred"]]).mean()); fl.append((P.argmax(1) != E["pred"]).mean())
    fid.append({"intervention": f"random {k} features (5 draws)", "mean_prob_drop": float(np.mean(dr)),
                "decisions_changed_pct": 100 * float(np.mean(fl))})
    fid.append({"intervention": "additivity check: max |sum(phi)+bias - margin|", "mean_prob_drop": E["add_err"],
                "decisions_changed_pct": np.nan})
    # concentration
    a_abs = np.abs(phi)
    srt = -np.sort(-a_abs, 1)
    nf = (np.cumsum(srt, 1) / np.maximum(a_abs.sum(1, keepdims=True), 1e-12) < 0.8).sum(1) + 1
    ga = np.abs(E["G"])
    sg = -np.sort(-ga, 1)
    ng = (np.cumsum(sg, 1) / np.maximum(ga.sum(1, keepdims=True), 1e-12) < 0.8).sum(1) + 1
    fid.append({"intervention": "features needed for 80% of |attribution| (median)", "mean_prob_drop": float(np.median(nf)),
                "decisions_changed_pct": np.nan})
    fid.append({"intervention": "groups needed for 80% of |net group attribution| (median)", "mean_prob_drop": float(np.median(ng)),
                "decisions_changed_pct": np.nan})
    pd.DataFrame(fid).round(5).to_csv(res / "R26_shap_fidelity.csv", index=False)
    C.log("Deletion fidelity written.")

    # ---- 3 seed stability
    stab = []
    hf = ctx.cache / f"model_{M}_seed7_history.json"
    if not (hf.exists() and '"done": true' in hf.read_text()):
        tr, va = C.get_table(ctx, "train", "mix", "track", aug=True), C.get_table(ctx, "val", "mix", "track", aug=True)
        C.train_xgb(f"{M}_seed7", tr, va, cols, ctx.cache, C.tuned_params(a.out, "X", 7), a.max_rounds)
        del tr, va
    b2, it2, _ = C.load_model(a.out, f"{M}_seed7")
    E2 = Explainer(b2, it2, cols).explain(S)
    rows_g += group_table(E2, y, groups, f"{M} (seed 7)")
    for c in sorted(np.unique(y)):
        m = y == c
        s1, s2 = shares(E["Gabs"])[m].mean(0), shares(E2["Gabs"])[m].mean(0)
        f1, f2 = np.abs(E["phi"][m]).mean(0), np.abs(E2["phi"][m]).mean(0)
        t1, t2 = set(np.argsort(-f1)[:10]), set(np.argsort(-f2)[:10])
        stab.append({"comparison": "seed 42 vs seed 7", "class": C.CLASS_NAMES[c],
                     "group_rank_spearman": spearman(s1, s2), "top10_feature_jaccard": len(t1 & t2) / len(t1 | t2)})
    # ---- 4 policy consistency
    ref = {c: shares(E["Gabs"])[y == c].mean(0) for c in np.unique(y)}
    for s in ("none", "60", "60s10"):
        Ts = sample(C.get_table(ctx, "test", s, "track"), a.per_class, a.seed)
        ys = Ts[TARGET].to_numpy()
        Es = EX.explain(Ts)
        rows_g += group_table(Es, ys, groups, f"{M} on {C.POLICY_LABEL[s]}")
        for c in sorted(np.unique(ys)):
            if c in ref:
                stab.append({"comparison": f"mixed policies vs {C.POLICY_LABEL[s]}", "class": C.CLASS_NAMES[c],
                             "group_rank_spearman": spearman(ref[c], shares(Es["Gabs"])[ys == c].mean(0)),
                             "top10_feature_jaccard": np.nan})
    pd.DataFrame(stab).round(4).to_csv(res / "R27_shap_stability.csv", index=False)
    pd.DataFrame(rows_g).round(3).to_csv(res / "R25_shap_groups.csv", index=False)

    # ---- 5 errors
    err = []
    pred = E["pred"]
    for lab, m in (("correct decisions", pred == y), ("genuine false alarms", (y == 0) & (pred != 0)),
                   ("missed attacks", (y != 0) & (pred == 0)), ("wrong attack class", (y != 0) & (pred != 0) & (pred != y))):
        if m.sum() == 0:
            continue
        sh = shares(E["G"])[m].mean(0)
        err.append({"decisions": lab, "n": int(m.sum()), **{g: 100 * float(v) for g, v in zip(groups, sh)}})
    pd.DataFrame(err).round(2).to_csv(res / "R28_shap_errors.csv", index=False)

    # ---- 6 examples
    ex_rows, picks = [], []
    for c in EX_CLASSES:
        for ok in (True, False):
            idx = np.flatnonzero((y == c) & ((pred == y) == ok))
            for i in idx[:2]:
                picks.append(i)
                order = np.argsort(-np.abs(phi[i]))[:6]
                ex_rows.append({"example": len(picks), "true": C.CLASS_NAMES[c], "predicted": C.CLASS_NAMES[int(pred[i])],
                                "correct": ok, "p_predicted": float(E["prob"][i, pred[i]]),
                                **{f"group: {g}": float(E["G"][i, gi]) for gi, g in enumerate(groups)},
                                **{f"top{j + 1}": f"{cols[f]} ({phi[i, f]:+.3f})" for j, f in enumerate(order)}})
    pd.DataFrame(ex_rows).round(4).to_csv(res / "R29_shap_examples.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        k_ = min(len(picks), 12)
        if k_:
            fig, axes = plt.subplots((k_ + 3) // 4, 4, figsize=(18, 3.2 * ((k_ + 3) // 4)))
            for ax, i, r in zip(np.ravel(axes), picks[:k_], ex_rows[:k_]):
                ax.barh(groups, E["G"][i], color=["#2a6f97" if v > 0 else "#c44536" for v in E["G"][i]])
                ax.set_title(f"true {r['true']} / pred {r['predicted']}", fontsize=8)
                ax.tick_params(labelsize=7); ax.axvline(0, color="k", lw=0.5)
            for ax in np.ravel(axes)[k_:]:
                ax.axis("off")
            fig.tight_layout(); fig.savefig(res / "F5_shap_examples.png", dpi=300); plt.close(fig)
    except Exception as e:  # noqa: BLE001
        C.log(f"(figure skipped: {e})")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(fid).round(4).to_string(index=False))
    print(pd.DataFrame(stab).groupby("comparison")[["group_rank_spearman", "top10_feature_jaccard"]].mean().round(3).to_string())
    print(pd.DataFrame(err).round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
