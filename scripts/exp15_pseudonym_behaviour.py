"""
exp15_pseudonym_behaviour.py - pseudonym behaviour per class in the released traces (minutes; no model)
=======================================================================================================

Per class: vehicles, messages, share of vehicles that use more than one pseudonym, median pseudonyms per
vehicle, pseudonym changes per 100 messages, share of messages that are the first of their pseudonym,
median pseudonym lifetime and median messages per pseudonym. A change is counted when two consecutive
messages of the same vehicle carry different pseudonyms.
Output: R49_pseudonym_behaviour.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

TARGET = C.TARGET


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=C.DEFAULT_CSV)
    ap.add_argument("--out", type=Path, default=C.DEFAULT_OUT)
    a = ap.parse_args()
    cache = a.out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    d = C.load_messages(a.csv, cache)[["sender", "senderPseudo", "sendTime", TARGET]]   # sorted by sender, time
    p = d.senderPseudo.to_numpy()
    s = d.sender.to_numpy()
    d = d.assign(change=np.r_[False, (p[1:] != p[:-1]) & (s[1:] == s[:-1])])
    veh = d.groupby("sender").agg(cls=(TARGET, "first"), msgs=("sendTime", "size"),
                                  pseudos=("senderPseudo", "nunique"), changes=("change", "sum"))
    life = d.groupby("senderPseudo").agg(cls=(TARGET, "first"), t0=("sendTime", "min"),
                                         t1=("sendTime", "max"), n=("sendTime", "size"))
    life["lifetime"] = life.t1 - life.t0
    rows = []
    for c in sorted(C.CLASS_NAMES):
        v, q = veh[veh.cls == c], life[life.cls == c]
        if len(v) == 0:
            continue
        rows.append({"class_id": c, "class": C.CLASS_NAMES[c], "vehicles": len(v), "messages": int(v.msgs.sum()),
                     "pct_vehicles_with_>1_pseudonym": 100 * (v.pseudos > 1).mean(),
                     "median_pseudonyms_per_vehicle": float(v.pseudos.median()),
                     "pseudonym_changes_per_100_msgs": 100 * v.changes.sum() / v.msgs.sum(),
                     "pct_msgs_first_of_their_pseudonym": 100 * len(q) / v.msgs.sum(),
                     "median_pseudonym_lifetime_s": float(q.lifetime.median()),
                     "median_msgs_per_pseudonym": float(q.n.median())})
    t = pd.DataFrame(rows).round(2)
    t.to_csv(a.out / "R49_pseudonym_behaviour.csv", index=False)
    pd.set_option("display.width", 220)
    print(t.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
