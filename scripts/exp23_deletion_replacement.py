"""
exp23_deletion_replacement.py - deletion test of the explanations with two replacement rules (run after exp09)
===============================================================================================================

exp09 removes the features of an attributed group by setting them to missing, which each tree routes along its
default branch. This script repeats the deletion test on the same decisions with a second rule: the removed
features take the values of a randomly drawn genuine training message (one donor message per decision, so
the replaced features stay mutually consistent; five draws, averaged). For both rules it reports the mean
drop in the probability of the predicted class and the share of changed decisions when removing
  the top-attributed group, the lowest-attributed group, a random group (average over groups),
  the five top-attributed features and five random features (five draws).
Output: R83_deletion_tests.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import exp09_explanations as E9  # noqa: E402

T = C.TARGET


def replace(X0: np.ndarray, mask: np.ndarray, how: str, donors: np.ndarray, rng) -> np.ndarray:
    """Copy of X0 with the masked entries set to missing or to the values of one random donor row per row."""
    Z = X0.copy()
    if how == "missing":
        Z[mask] = np.nan
    else:
        don = donors[rng.integers(0, len(donors), len(Z))]
        Z[mask] = don[mask]
    return Z


def main() -> int:
    ap = C.base_parser(__doc__)
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--draws", type=int, default=5)
    a = ap.parse_args()
    ctx = C.Ctx(a)
    if a.quick:
        a.per_class = min(a.per_class, 60)
    b, it, cols = C.load_model(a.out, a.main)
    EX = E9.Explainer(b, it, cols)
    groups = list(EX.gidx)
    S = E9.sample(C.get_table(ctx, "test", "mix", "track"), a.per_class, a.seed)
    n = len(S)
    E = EX.explain(S)
    pred, phi, G = E["pred"], E["phi"], E["G"]
    p0 = E["prob"][np.arange(n), pred]
    tr = C.get_table(ctx, "train", "mix", "track")
    donors = tr.loc[tr[T] == 0, cols].to_numpy(np.float32)
    del tr
    X0 = S[cols].to_numpy(np.float32)
    k = 5

    def gmask(choice):
        mk = np.zeros((n, len(cols)), bool)
        for i, c in enumerate(choice):
            mk[i, EX.gidx[groups[c]]] = True
        return mk

    top5 = np.zeros_like(phi, bool)
    top5[np.arange(n)[:, None], np.argsort(-phi, 1)[:, :k]] = True
    rows = []
    for how, reps in (("missing", 1), ("genuine training values", a.draws)):
        rng, rr = np.random.default_rng(a.seed + 1), np.random.default_rng(a.seed)

        def run(mask):
            dr, fl = [], []
            for _ in range(reps):
                P = C.predict_proba(b, it, pd.DataFrame(replace(X0, mask, how, donors, rng), columns=cols))
                dr.append(p0 - P[np.arange(n), pred]); fl.append(P.argmax(1) != pred)
            return float(np.mean(dr)), float(np.mean(fl))

        res = {"top group (largest positive signed attribution)": run(gmask(G.argmax(1))),
               "lowest group (most negative signed attribution)": run(gmask(G.argmin(1)))}
        x = [run(gmask(np.full(n, gi))) for gi in range(len(groups))]
        res["random group (average over groups)"] = tuple(np.mean(x, 0))
        res[f"top-{k} features"] = run(top5)
        x = []
        for _ in range(5):
            mk = np.zeros_like(phi, bool)
            mk[np.arange(n)[:, None], np.argsort(rr.random(phi.shape), 1)[:, :k]] = True
            x.append(run(mk))
        res[f"random {k} features (5 draws)"] = tuple(np.mean(x, 0))
        for lab, (dr, fl) in res.items():
            rows.append({"replacement": how, "intervention": lab, "decisions": n, "mean_prob_drop": dr,
                         "decisions_changed_pct": 100 * fl})
    pd.DataFrame(rows).round(5).to_csv(C.results_dir(a) / "R83_deletion_tests.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
