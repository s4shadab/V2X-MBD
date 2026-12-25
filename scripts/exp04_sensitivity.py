"""
exp04_sensitivity.py - parameter sensitivity of the linker and features (run after exp02)
=========================================================================================

One-at-a-time sweep on the VALIDATION vehicles (mixed policies). For each value the
        validation features are rebuilt and the trained Proposed-M model is applied unchanged, so the
        table shows how sensitive the deployed detector is to each choice:
          position gate base (m), position gate growth (m/s), speed gate base (m/s), speed gate growth,
          minimum silence (s), maximum linking gap (s), spatial cell size (m: must not change results),
          history window (messages), identity-density cell (m).
        Reported: macro-F1 (raw and accumulated), genuine false alarms, Sybil F1, and the
        predecessor-based linking accuracy / precision of honest changes.
Outputs: R14_sensitivity_validation.csv, F3_sensitivity.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

SWEEP = {"gate_base": [4.0, 8.0, 12.0, 16.0], "gate_rate": [2.0, 4.0, 6.0], "spd_tol": [2.0, 4.0, 6.0],
         "spd_rate": [1.5, 3.0, 4.5], "min_silence": [0.2, 0.5, 1.0], "max_gap": [2.0, 3.0, 5.0],
         "cell": [25.0, 50.0, 100.0]}
WINDOWS = [5, 10, 20]
CROSS_CELLS = [10.0, 15.0, 25.0]


def evaluate(ctx, part, policy, b, it, cols, W, **cfg):
    """Detection on one partition plus linking quality of its honest vehicles (all vehicles compete)."""
    full = C.get_full_table(ctx, policy, "track", **cfg)
    m = full._split.to_numpy() == part
    tab = full[m].reset_index(drop=True)
    pr = C.predict_proba(b, it, tab[cols])
    y = tab[C.TARGET].to_numpy()
    raw = C.metrics(y, pr.argmax(1))
    acc = C.metrics(y, C.accumulate(pr, tab._track.to_numpy(), tab.sendTime.to_numpy(), W))
    pm = C.privacy_metrics(full, m)
    return {"macro_f1": raw["macro_f1"], "macro_f1_acc": acc["macro_f1"], "sybil_f1": raw["sybil_mean_f1"],
            "genuine_false_alarm_pct": raw["genuine_false_alarm_pct"],
            "genuine_false_alarm_pct_acc": acc["genuine_false_alarm_pct"],
            "honest_link_accuracy_pct": pm.get("immediate_link_accuracy_pct"),
            "link_precision_pct": pm.get("link_precision_pct")}


def main() -> int:
    ap = C.base_parser(__doc__)
    a = ap.parse_args()
    ctx = C.Ctx(a)
    res = C.results_dir(a)
    b, it, cols = C.load_model(a.out, a.main)
    W = C.acc_windows(a.out)["track"]
    f = res / "R14_sensitivity_validation.csv"
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    have = {(r["parameter"], float(r["value"])) for r in rows}

    def record(param, value, default, **cfg):
        if (param, float(value)) in have:
            return
        rows.append({"parameter": param, "value": value, "is_default": value == default,
                     **evaluate(ctx, "val", "mix", b, it, cols, W, **cfg)})
        pd.DataFrame(rows).round(5).to_csv(f, index=False)
        C.log(f"  {param} = {value}: macro-F1 {rows[-1]['macro_f1']:.4f}")

    for p, vals in SWEEP.items():
        for v in vals:
            if (p, float(v)) not in have:
                record(p, v, C.LINKER_DEFAULT[p], linker_cfg=None if v == C.LINKER_DEFAULT[p] else {p: v})
    for w in WINDOWS:
        if ("history_window", float(w)) not in have:
            record("history_window", w, 10, window=w)
    for cc in CROSS_CELLS:
        if ("density_cell_m", float(cc)) in have:
            continue
        record("density_cell_m", cc, 15.0, cross_cell=cc)
    S = pd.DataFrame(rows)
    cell_rows = S[S.parameter == "cell"]
    if len(cell_rows):
        same = cell_rows[["macro_f1", "honest_link_accuracy_pct"]].nunique().max() == 1
        C.log("Cell size leaves every result unchanged (gate-complete search)." if same else
              "WARNING: results differ across cell sizes.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        params_ = list(S.parameter.unique())
        fig, axes = plt.subplots(2, (len(params_) + 1) // 2, figsize=(4 * ((len(params_) + 1) // 2), 7))
        for ax, p in zip(axes.ravel(), params_):
            g = S[S.parameter == p].sort_values("value")
            ax.plot(g.value, g.macro_f1, marker="o", label="macro-F1")
            ax.plot(g.value, g.macro_f1_acc, marker="s", label="macro-F1, accumulated")
            ax.set_title(p); ax.grid(alpha=0.3)
        axes.ravel()[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(res / "F3_sensitivity.png", dpi=300); plt.close(fig)
    except Exception as e:  # noqa: BLE001
        C.log(f"(figure skipped: {e})")
    pd.set_option("display.width", 250)
    print(S.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
