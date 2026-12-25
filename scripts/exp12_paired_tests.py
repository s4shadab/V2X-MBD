"""
exp12_paired_tests.py - paired comparisons for the main model (run after exp02_policy_experiment.py)
====================================================================================

Paired vehicle-bootstrap differences (B resamples of whole test vehicles, the same resamples for every
model) between the main configurations, under every test policy, for macro-F1, mean
Sybil F1 and genuine false alarms. p-values come from a normal approximation with the bootstrap standard
error and are Holm-adjusted within each metric (45 comparisons per metric).

    Proposed-S (P_S) vs Baseline-S (B_S_pub, published pipeline)
    Proposed-M (P_M) vs Baseline-M (B_M)
    Proposed-M (P_M) vs Baseline-S (B_S_pub)
    Proposed-M (P_M) vs Proposed-R (P_R)
    Proposed-R (P_R) vs Baseline-S (B_S_pub)

Inputs : <out>/cache/labels_test_<policy>.npz and <out>/cache/pred_<model>_<policy>.npz (written by exp02)
Output : <out>/R39_main_paired.csv
This script needs only the cached predictions, not the dataset.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

PAIRS = [("P_S", "B_S_pub"), ("P_M", "B_M"), ("P_M", "B_S_pub"), ("P_M", "P_R"),
         ("P_R", "B_S_pub")]
METRICS = ["macro_f1", "genuine_false_alarm_pct", "sybil_mean_f1"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=C.DEFAULT_OUT)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    cache = a.out / "cache"
    res = a.out
    res.mkdir(parents=True, exist_ok=True)
    models = sorted({m for p in PAIRS for m in p})
    rows = []
    for s in C.TEST_POLICIES:
        L = np.load(cache / f"labels_test_{s}.npz", allow_pickle=True)
        st = C.Setting(L["y"], L["sender"], a.boot, a.seed)
        for m in models:
            st.add(m, np.load(cache / f"pred_{m}_{s}.npz")["raw"])
        for m1, m2 in PAIRS:
            for k in METRICS:
                rows.append({"setting": s, "model": m1, "versus": m2, "metric": k,
                             "value": float(st.point(m1)[k]), "versus_value": float(st.point(m2)[k]),
                             **C.paired_test(st, m1, m2, k)})
        C.log(f"  {s} done")
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    for _, idx in df.groupby("metric").groups.items():          # Holm within each metric family
        df.loc[idx, "p_holm"] = C.holm(df.loc[idx, "p_value"].to_numpy())
    df.round(6).to_csv(res / "R39_main_paired.csv", index=False)
    C.log(f"Wrote {res / 'R39_main_paired.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
