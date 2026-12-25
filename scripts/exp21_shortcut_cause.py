"""
exp21_shortcut_cause.py - which attack classes induce the identity shortcut (run after exp02)
==============================================================================================

The published pipeline (B_S_pub: 41 pseudonym-keyed features, released traces, depth 6, early stopping after
30 rounds) is retrained on the released traces
  * with all 19 attack classes,
  * without the four Sybil classes (16-19),
  * without the three flooding classes (13-15),
  * without both groups,
and each model is scored on all test vehicles under the released traces, 60 s rotation, 60 s rotation with
10 s silent periods and the mixed-policy fleet. Reported: genuine messages flagged, split into the first
message of a pseudonym and later messages, and macro-F1 over the classes kept in training.
Output: R80_shortcut_cause.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

SETS = {"all 19 attack classes": [], "without Sybil classes (16-19)": [16, 17, 18, 19],
        "without flooding classes (13-15)": [13, 14, 15], "without Sybil and flooding classes": [13, 14, 15, 16, 17, 18, 19]}
POLICIES = ("none", "60", "60s10", "mix")


def first_later(y, p, first) -> dict:
    g = y == 0
    return {"genuine_false_alarm_pct": 100 * float((p[g] != 0).mean()),
            "fa_first_message_of_pseudonym_pct": 100 * float((p[g & first] != 0).mean()) if (g & first).any() else np.nan,
            "fa_later_messages_pct": 100 * float((p[g & ~first] != 0).mean()) if (g & ~first).any() else np.nan}


def main() -> int:
    a = C.base_parser(__doc__).parse_args()
    ctx = C.Ctx(a)
    from sklearn.metrics import f1_score
    h = json.loads((ctx.cache / "model_B_S_pub_history.json").read_text())
    cols, par = h["features"], h["params"]
    tab = C.get_full_table(ctx, "none", "pseudo")
    sp, ycl = tab._split.to_numpy(), tab[C.TARGET].to_numpy()
    models = {}
    for k, (tag, excl) in enumerate(SETS.items()):
        keep = ~np.isin(ycl, excl)
        models[tag] = C.train_xgb(f"cause{k}_B_S", tab[(sp == "train") & keep], tab[(sp == "val") & keep], cols, ctx.cache,
                                  par, min(a.max_rounds, 1500), 30)
    del tab
    rows = []
    for pol in POLICIES:
        t = C.get_table(ctx, "test", pol, "pseudo")
        y, first = t[C.TARGET].to_numpy(), t.msg_index.to_numpy() == 0
        for tag, (b, it) in models.items():
            p = C.predict_proba(b, it, t[cols]).argmax(1)
            kept = ~np.isin(y, SETS[tag])
            rows.append({"training_classes": tag, "policy": pol, **first_later(y, p, first),
                         "macro_f1_on_trained_classes": f1_score(y[kept], p[kept], labels=np.unique(y[kept]), average="macro",
                                                                 zero_division=0)})
        del t
        pd.DataFrame(rows).round(4).to_csv(a.out / "R80_shortcut_cause.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
