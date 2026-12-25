"""
exp20_equivalence_and_vehicle_level.py - equivalence test for linking and vehicle-level false alarms (run after exp13)
=====================================================================================================================

1 Equivalence. Proposed-M is compared with the cross-identity-only variant (crossOnly_M: the published
  features and the cross-identity evidence, keyed by pseudonym, no linking) on identical test messages. The
  difference in macro-F1, mean Sybil F1 and genuine false alarms is bootstrapped over test vehicles (paired,
  stratified by class) and tested with two one-sided tests against a margin (0.005 for the F1 metrics, 0.05
  percentage points for false alarms; normal approximation with the bootstrap standard error).
2 Vehicle level. For every honest test vehicle: whether any, three or more, or most of its messages are flagged.
Outputs: R74_linking_equivalence.csv, R75_vehicle_level_false_alarms.csv
"""
from __future__ import annotations

import sys
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

POLICIES = ("none", "60", "60s10", "mix")
MODELS = {"Proposed-M": ("P_M", "track"), "Cross-identity only": ("crossOnly_M", "pseudo"),
          "Baseline-M": ("B_M", "pseudo"), "Published pipeline": ("B_S_pub", "pseudo")}
MARGINS = (("macro_f1", 0.005), ("sybil_mean_f1", 0.005), ("genuine_false_alarm_pct", 0.05))


def tost(diff: float, sd: float, margin: float) -> float:
    """p-value of two one-sided tests for |difference| < margin (normal approximation)."""
    if not sd > 0:
        return 0.0 if abs(diff) < margin else 1.0
    return max(0.5 * erfc((diff + margin) / sd / sqrt(2)), 0.5 * erfc((margin - diff) / sd / sqrt(2)))


def vehicle_level(y, p, sender) -> dict:
    g = y == 0
    df = pd.DataFrame({"s": sender[g], "f": p[g] != 0})
    v = df.groupby("s").f.agg(["sum", "size"])
    return {"honest_test_vehicles": len(v), "message_false_alarm_pct": 100 * float(df.f.mean()),
            "vehicles_with_any_flag_pct": 100 * float((v["sum"] > 0).mean()),
            "vehicles_with_3_or_more_flags_pct": 100 * float((v["sum"] >= 3).mean()),
            "vehicles_majority_flagged_pct": 100 * float((v["sum"] > v["size"] / 2).mean())}


def main() -> int:
    a = C.base_parser(__doc__).parse_args()
    ctx = C.Ctx(a)
    L = {k: C.load_model(a.out, m) for k, (m, _) in MODELS.items()}
    eq, veh = [], []
    for pol in POLICIES:
        P, ref = {}, None
        for fam in ("track", "pseudo"):
            t = C.get_table(ctx, "test", pol, fam)
            o = np.argsort(t.messageID.to_numpy())
            if ref is None:
                ref, y, snd = t.messageID.to_numpy()[o], t[C.TARGET].to_numpy()[o], t.sender.to_numpy()[o]
            assert (t.messageID.to_numpy()[o] == ref).all()
            for k, (_, f) in MODELS.items():
                if f == fam:
                    b, it, cols = L[k]
                    P[k] = C.predict_proba(b, it, t[cols]).argmax(1)[o]
            del t
        st = C.Setting(y, snd, a.boot, a.seed)
        for k, p in P.items():
            st.add(k, p)
        for metric, margin in MARGINS:
            d = st.boot("Proposed-M")[metric] - st.boot("Cross-identity only")[metric]
            x1, x2 = st.point("Proposed-M")[metric], st.point("Cross-identity only")[metric]
            p = tost(x1 - x2, float(np.nanstd(d, ddof=1)), margin)
            lo, hi = np.nanpercentile(d, [5, 95])
            eq.append({"policy": pol, "metric": metric, "proposed_m": x1, "cross_identity_only": x2, "difference": x1 - x2,
                       "ci90_low": lo, "ci90_high": hi, "margin": margin, "p_tost": p, "equivalent_at_0.05": bool(p < 0.05)})
        for k, p in P.items():
            veh.append({"policy": pol, "model": k, **vehicle_level(y, p, snd)})
    E, V = pd.DataFrame(eq).round(5), pd.DataFrame(veh).round(3)
    E.to_csv(a.out / "R74_linking_equivalence.csv", index=False)
    V.to_csv(a.out / "R75_vehicle_level_false_alarms.csv", index=False)
    pd.set_option("display.width", 200)
    print(E.to_string(index=False))
    print(V.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
