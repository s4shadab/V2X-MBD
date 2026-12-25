"""
exp19_seeds_and_unseen_policies.py - training seeds, policy draws and unseen pseudonym policies (run after exp02)
================================================================================================================

1 Seeds and policy draws. Proposed-M and Baseline-M are retrained with three training seeds (same
  hyper-parameters). Each seed also draws its own pseudonym policies (rotation phases and silent periods) for
  the training fleet and for the four test fleets (released traces, 60 s rotation, 60 s rotation with 10 s
  silent periods, mixed policies).
2 Unseen policies. The models of exp02 (Proposed-M, Baseline-M and the published pipeline) are scored on two
  fleets whose policies do not occur in training:
    * every pseudonym draws its own rotation period from 20-120 s and a silent period of 0, 3, 5 or 10 s;
    * all vehicles change pseudonym at the same instants (every 60 s) and stay silent for 5 s.
Outputs: R72_seed_policy_repeats.csv, R73_unseen_policies.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

POLICIES = ("none", "60", "60s10", "mix")
KEYS = ("macro_f1", "genuine_false_alarm_pct", "sybil_mean_f1", "mcc", "accuracy")


def table(ctx, pol, family, aug=False, custom=None):
    """Feature table of the whole channel under a policy drawn with the current ctx.a.seed (not cached)."""
    df = C.augment_replay_noise(ctx.df, ctx.split) if aug else ctx.df
    keep, pseudo = custom(df) if custom else C.apply_policy(df, pol, ctx.a.seed)
    t = C.build_table(df[keep].reset_index(drop=True), pseudo[keep], family, ctx.road, light=(family == "pseudo"))
    t["_split"] = ctx.split[keep]
    return t


def score(b, it, cols, t):
    te = t._split.to_numpy() == "test"
    m = C.metrics(t[C.TARGET].to_numpy()[te], C.predict_proba(b, it, t.loc[te, cols]).argmax(1))
    return {k: m[k] for k in KEYS}


def varperiod(df):
    codes, uniq = pd.factorize(df.senderPseudo)
    rng = np.random.default_rng(4242)
    return C.apply_custom_policy(df, codes, rng.uniform(20, 120, len(uniq)), rng.choice(C.SILENT_CHOICES, len(uniq)), 4243)


def synchronized(df, period=60.0, silent=5.0):
    """All pseudonyms change at multiples of `period`; messages in the first `silent` s after a change are dropped."""
    codes, _ = pd.factorize(df.senderPseudo)
    t = df.sendTime.to_numpy()
    seg = np.floor(t / period).astype(np.int64)
    segmin = pd.Series(seg).groupby(codes).transform("min").to_numpy()
    keep = ~((seg > segmin) & ((t - seg * period) < silent))
    return keep, codes.astype(np.int64) * 10_000_000 + seg


UNSEEN = (("rotation period 20-120 s per pseudonym, silent period 0/3/5/10 s", varperiod),
          ("synchronized change every 60 s, 5 s silent period", synchronized))


def main() -> int:
    ap = C.base_parser(__doc__)
    ap.add_argument("--seeds", default="1,2,3")
    a = ap.parse_args()
    ctx = C.Ctx(a)
    seed0 = a.seed
    P = C.load_model(a.out, "P_M")
    B = C.load_model(a.out, "B_M")
    S = C.load_model(a.out, "B_S_pub")
    f1 = a.out / "R72_seed_policy_repeats.csv"
    rows = pd.read_csv(f1).to_dict("records") if f1.exists() else []
    for seed in [int(s) for s in a.seeds.split(",")]:
        done = {(r["seed"], r["model"], str(r["policy"])) for r in rows}
        if all((seed, mn, p) in done for mn in ("Proposed-M", "Baseline-M") for p in POLICIES):
            continue
        ctx.a.seed = seed
        models = {}
        for mn, fam, cols, letter in (("Proposed-M", "track", P[2], "X"), ("Baseline-M", "pseudo", B[2], "B")):
            name = f"rep{seed}_{'P' if fam == 'track' else 'B'}_M"
            hf = ctx.cache / f"model_{name}_history.json"
            par = C.tuned_params(a.out, letter, seed)
            if hf.exists() and '"done": true' in hf.read_text():
                models[mn] = C.train_xgb(name, None, None, cols, ctx.cache, par) + (cols, fam)
            else:
                tab = table(ctx, "mix", fam, aug=True)
                sp = tab._split.to_numpy()
                models[mn] = C.train_xgb(name, tab[sp == "train"], tab[sp == "val"], cols, ctx.cache, par, a.max_rounds) + (cols, fam)
                del tab
        for pol in POLICIES:
            for mn, (b, it, cols, fam) in models.items():
                if (seed, mn, pol) in done:
                    continue
                rows.append({"seed": seed, "model": mn, "policy": pol, **score(b, it, cols, table(ctx, pol, fam))})
                pd.DataFrame(rows).round(5).to_csv(f1, index=False)
            C.log(f"seed {seed}, policy {pol} scored")
    ctx.a.seed = seed0
    rows2 = []
    for name, fn in UNSEEN:
        for fam, ms in (("track", [("Proposed-M", P)]), ("pseudo", [("Baseline-M", B), ("Baseline-S (published pipeline)", S)])):
            t = table(ctx, None, fam, custom=fn)
            for mn, (b, it, cols) in ms:
                rows2.append({"policy": name, "model": mn, "messages": len(t), **score(b, it, cols, t)})
            del t
            pd.DataFrame(rows2).round(5).to_csv(a.out / "R73_unseen_policies.csv", index=False)
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(R.groupby(["model", "policy"])[["macro_f1", "genuine_false_alarm_pct"]].agg(["mean", "min", "max"]).round(4).to_string())
    print(pd.DataFrame(rows2).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
