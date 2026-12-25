"""
exp14_protocol_checks.py - evaluation-protocol checks for the comparison with published results (run after exp02)
================================================================================================================

1 Message-level split. The baseline (41 published features, published hyper-parameters) is trained and tested
  on a random message-level 70/15/15 split of the released traces, in which messages of the same vehicle fall
  into training and test data. Preprocessing is matched: features come from the same full-channel table as
  every other experiment and the road map is rebuilt from the genuine training messages of that split, so the
  only difference from Baseline-S (B_S_pub, vehicle-disjoint split) is the partitioning.
2 Identifier inputs. Some published detectors use the sender pseudonym and the message send time as input
  features. The baseline is trained on the released traces with these two inputs added (43 features, published
  hyper-parameters) and tested on the released traces and under rotation every 60 s and 30 s. Under rotation
  each new pseudonym receives a fresh random identifier drawn uniformly from the range of the released
  pseudonym values, as a certificate authority would issue it. Baseline-S without the two inputs is the
  reference.
Outputs: R47_message_split.csv, R48_identifier_inputs.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

TARGET = C.TARGET
KEYS = ("accuracy", "macro_f1", "balanced_acc", "binary_f1", "sybil_mean_f1", "genuine_false_alarm_pct")
ID_FEATS = ["pseudo_id", "send_time"]


def published_fit(name, tr, va, cols, ctx, a):
    """Published training settings, as for Baseline-S: depth 6, at most 1500 rounds, patience 30."""
    return C.train_xgb(name, tr, va, cols, ctx.cache, C.xgb_params(None, a.seed), min(1500, a.max_rounds), 30)


def message_split(ctx, a):
    f = a.out / "R47_message_split.csv"
    allt = C.get_table(ctx, "all", "none", "pseudo")
    u = np.random.default_rng(a.seed).random(len(allt))
    part = np.where(u < 0.70, "train", np.where(u < 0.85, "val", "test"))
    road = C.RoadMap(allt[(part == "train") & (allt[TARGET].to_numpy() == 0)])
    allt = allt.copy()
    allt["road_dist"] = road.distance(allt.posx.to_numpy(), allt.posy.to_numpy())
    cols = C.FEATURE_SETS["B"][1]
    tr, va, te = (allt[part == s] for s in ("train", "val", "test"))
    b, it = published_fit("B_S_msgsplit", tr, va, cols, ctx, a)
    m = C.metrics(te[TARGET].to_numpy(), C.predict_proba(b, it, te[cols]).argmax(1))
    rows = [{"split": "random message-level 70/15/15", "test_messages": len(te), **{k: m[k] for k in KEYS}}]
    r4 = a.out / "R04_results_long.csv"
    if r4.exists():
        r = pd.read_csv(r4)
        r = r[(r.model == "B_S_pub") & (r.setting.astype(str) == "none") & (r.variant == "raw")]
        if len(r):
            rows.append({"split": "vehicle-disjoint 70/15/15 (Baseline-S)", "test_messages": np.nan,
                         **{k: float(r.iloc[0][k]) for k in KEYS}})
    pd.DataFrame(rows).round(5).to_csv(f, index=False)
    C.log("Message-level split written.")


def with_ids(ctx, part_name, policy, lo, hi, seed):
    t = C.get_table(ctx, part_name, policy, "pseudo").copy()
    if policy == "none":
        pid = t._pseudo.to_numpy(np.float64)
    else:
        codes, uniq = pd.factorize(t._pseudo)
        pid = np.random.default_rng(seed + 7).uniform(lo, hi, size=len(uniq))[codes]
    t["pseudo_id"], t["send_time"] = pid, t.sendTime.to_numpy(np.float64)
    return t


def identifier_inputs(ctx, a):
    lo, hi = float(ctx.df.senderPseudo.min()), float(ctx.df.senderPseudo.max())
    cols_id = C.FEATURE_SETS["B"][1] + ID_FEATS
    tr, va = with_ids(ctx, "train", "none", lo, hi, a.seed), with_ids(ctx, "val", "none", lo, hi, a.seed)
    b_id, it_id = published_fit("B_S_ids", tr, va, cols_id, ctx, a)
    del tr, va
    b_pub, it_pub, cols_pub = C.load_model(a.out, "B_S_pub")
    rows = []
    for pol in ("none", "60", "30"):
        te = with_ids(ctx, "test", pol, lo, hi, a.seed)
        y, snd = te[TARGET].to_numpy(), te.sender.to_numpy()
        for name, b, it, cols in (("Baseline-S (41 features)", b_pub, it_pub, cols_pub),
                                  ("Baseline-S + pseudonym and send time (43 features)", b_id, it_id, cols_id)):
            m = C.metrics(y, C.predict_proba(b, it, te[cols]).argmax(1), snd)
            rows.append({"model": name, "test_policy": pol, **{k: m[k] for k in KEYS}})
            C.log(f"  {name:<52} {pol:<5} macro-F1 {m['macro_f1']:.4f}  "
                  f"genuine false alarms {m['genuine_false_alarm_pct']:.2f}%")
        del te
    pd.DataFrame(rows).round(5).to_csv(a.out / "R48_identifier_inputs.csv", index=False)
    C.log("Identifier-input check written.")


def main() -> int:
    ap = C.base_parser(__doc__)
    a = ap.parse_args()
    ctx = C.Ctx(a)
    if not (a.out / "R04_results_long.csv").exists():
        raise SystemExit("Run exp02_policy_experiment.py first.")
    message_split(ctx, a)
    identifier_inputs(ctx, a)
    pd.set_option("display.width", 200)
    print(pd.read_csv(a.out / "R47_message_split.csv").round(4).to_string(index=False))
    print(pd.read_csv(a.out / "R48_identifier_inputs.csv").round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
