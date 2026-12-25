"""
exp07_single_receivers.py - single-receiver view and receiver-diverse training (run after exp02)
=================================================================================================

The main experiments score a global observer. Here each detector instance runs at ONE receiving
vehicle and sees only what that vehicle receives from the full channel (all vehicles transmit):
  * reception probability p(d) = (1 - loss) / (1 + exp((d - R) / (0.08 R))) at sender-receiver distance
    d (smooth range limit R), drawn independently per message; receivers move with their own trips
  * linking, history, replay cache, identity density and accumulation use only received messages
  * classes 1-4 falsify the transmitted position, so their distance to a receiver is unknown; they are
    left out of this analysis (training and test)

Receiver-diverse training. Detectors trained on the global view learn that an honest vehicle
beacons exactly once per second (every honest interval in VeReMi is 1.0 s), so packet loss looks like
an attack. Proposed-Rx and Baseline-Rx are trained on simulated receiver views of the TRAINING vehicles
(1,200 receivers, range drawn from 150/300/500 m and loss from 0/10/30 %; validation: 300 receivers on
validation vehicles). Only messages SENT by training (validation) vehicles are used as labelled rows;
everything else a receiver hears is context. Test receivers are honest TEST vehicles and only messages
sent by test vehicles are scored, so no labelled vehicle is shared between training and test.

Test configurations: R = 300 m with loss 0 / 10 / 30 %, R = 150 m and 500 m with 10 % loss, 200
receivers each. The global-view decisions for the same (receiver, message) pairs are the reference.
95% intervals resample receivers.
Outputs: R20_receiver_view.csv, R21_receiver_view_per_class.csv, R21b_beacon_interval_shortcut.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

TARGET = C.TARGET
TEST_CONFIGS = [(300.0, 0.0), (300.0, 0.1), (300.0, 0.3), (150.0, 0.1), (500.0, 0.1)]
TRAIN_RANGES, TRAIN_LOSSES = [150.0, 300.0, 500.0], [0.0, 0.1, 0.3]
EXCLUDED = [1, 2, 3, 4]
GLOBAL_MODELS = {"B_M": "pseudo", "P_M": "track"}
RX_MODELS = {"B_Rx": ("B", "pseudo"), "P_Rx": ("P", "track")}


class Receivers:
    def __init__(self, ctx, aug):
        part, pseudo, split = C.channel(ctx, "mix", aug)
        part["_obs"], part["_split"] = pseudo, split
        part = part[~part[TARGET].isin(EXCLUDED)]
        o = np.lexsort((np.arange(len(part)), part.sendTime.to_numpy()))
        self.base = part.iloc[o].reset_index(drop=True)
        self.tb = self.base.sendTime.to_numpy()
        self.bx, self.by = self.base.posx.to_numpy(np.float64), self.base.posy.to_numpy(np.float64)
        self.snd = self.base.sender.to_numpy()
        self.ctx = ctx

    def trajectories(self, senders):
        df = self.ctx.df
        g = df[df.sender.isin(senders)]
        return {r: x.sort_values("sendTime") for r, x in g.groupby("sender")}

    def receive(self, tr, r, R, loss, rng):
        t0, t1 = tr.sendTime.iloc[0], tr.sendTime.iloc[-1]
        lo, hi = np.searchsorted(self.tb, t0), np.searchsorted(self.tb, t1, "right")
        idx = np.arange(lo, hi)
        idx = idx[self.snd[idx] != r]
        rx = np.interp(self.tb[idx], tr.sendTime.to_numpy(), tr.posx.to_numpy(np.float64))
        ry = np.interp(self.tb[idx], tr.sendTime.to_numpy(), tr.posy.to_numpy(np.float64))
        d = np.hypot(self.bx[idx] - rx, self.by[idx] - ry)
        p = (1 - loss) / (1 + np.exp(np.clip((d - R) / (0.08 * R), -50, 50)))
        return idx[rng.random(len(idx)) < p]

    def tables(self, idx):
        sub = self.base.iloc[idx].reset_index(drop=True)
        return sub, {"track": C.build_table(sub, sub._obs.to_numpy(), "track", self.ctx.road),
                     "pseudo": C.build_table(sub, sub._obs.to_numpy(), "pseudo", self.ctx.road, light=True)}


def pick_receivers(ctx, part, n, seed):
    df = ctx.df
    gen = df[(ctx.split == part) & (df[TARGET] == 0)]
    span = gen.groupby("sender").sendTime.agg(["min", "max"])
    cand = span[(span["max"] - span["min"]) >= 60].index.to_numpy()
    return np.random.default_rng(seed).permutation(cand)[:n]


def build_training_set(ctx, a, part, n_rx):
    f = {fam: ctx.cache / f"rx_{part}_{fam}.pkl" for fam in ("track", "pseudo")}
    if all(x.exists() for x in f.values()):
        return {fam: pd.read_pickle(x) for fam, x in f.items()}
    C.log(f"Receiver-view {part} set: {n_rx} receivers on {part} vehicles ...")
    RX = Receivers(ctx, aug=True)
    recs = pick_receivers(ctx, part, n_rx, a.seed + (1 if part == "train" else 2))
    traj = RX.trajectories(recs)
    rng = np.random.default_rng(a.seed + 100 + (1 if part == "train" else 2))
    out = {"track": [], "pseudo": []}
    for i, r in enumerate(recs):
        R, loss = rng.choice(TRAIN_RANGES), rng.choice(TRAIN_LOSSES)
        idx = RX.receive(traj[r], r, R, loss, rng)
        if len(idx) < 20:
            continue
        sub, tabs = RX.tables(idx)
        lab = sub._split.to_numpy() == part
        for fam in out:
            t = tabs[fam][lab]
            t = t.assign(_rx=i)
            out[fam].append(t)
        if (i + 1) % 250 == 0:
            C.log(f"  {i + 1}/{len(recs)} receivers")
    res = {}
    for fam in out:
        res[fam] = pd.concat(out[fam], ignore_index=True)
        C.save_pickle(res[fam], f[fam])
    C.log(f"  {len(res['track']):,} labelled receptions")
    return res


def main() -> int:
    ap = C.base_parser(__doc__)
    ap.add_argument("--receivers", type=int, default=200)
    ap.add_argument("--train-receivers", type=int, default=1200)
    ap.add_argument("--val-receivers", type=int, default=300)
    a = ap.parse_args()
    ctx = C.Ctx(a)
    res = C.results_dir(a)
    mtag = ""
    if a.quick:
        a.receivers, a.train_receivers, a.val_receivers = min(a.receivers, 20), min(a.train_receivers, 80), \
            min(a.val_receivers, 30)
    W = C.acc_windows(a.out)

    # ---- receiver-diverse training
    for name, (fs, fam) in RX_MODELS.items():
        hf = ctx.cache / f"model_{name}_history.json"
        if hf.exists() and '"done": true' in hf.read_text():
            continue
        tr = build_training_set(ctx, a, "train", a.train_receivers)[fam]
        va = build_training_set(ctx, a, "val", a.val_receivers)[fam]
        C.train_xgb(name, tr, va, C.FEATURE_SETS[fs][1], ctx.cache, C.tuned_params(a.out, "B" if fs.startswith("B") else "X", a.seed), a.max_rounds)
        del tr, va
    models = {m: C.load_model(a.out, m) for m in list(GLOBAL_MODELS) + list(RX_MODELS)}
    fam_of = {**GLOBAL_MODELS, **{k: v[1] for k, v in RX_MODELS.items()}}

    # ---- global-view reference: exp02 decisions on the full-channel test slice, by message ID
    L = np.load(ctx.cache / "labels_test_mix.npz")
    pos_of = pd.Series(np.arange(len(L["mid"])), index=L["mid"])
    gref = {}
    for m in GLOBAL_MODELS:
        g = np.load(ctx.cache / f"pred_{m}_mix.npz")
        gref[(m, "raw")], gref[(m, "acc")] = g["raw"], g["acc"]

    # ---- test receivers
    RX = Receivers(ctx, aug=False)
    receivers = pick_receivers(ctx, "test", a.receivers, a.seed)
    traj = RX.trajectories(receivers)
    rows, pcls, beacon = [], [], []
    for (R, loss) in TEST_CONFIGS:
        tag = f"R{int(R)}_loss{int(loss * 100)}"
        f = ctx.cache / f"rxtest_{mtag}{tag}.npz"
        if not f.exists():
            rr = np.random.default_rng(a.seed + int(R) + int(loss * 1000))
            rec_id, mids, ys = [], [], []
            local = {(m, v): [] for m in models for v in ("raw", "acc")}
            n_tracks, n_senders, dts = [], [], []
            for i, r in enumerate(receivers):
                idx = RX.receive(traj[r], r, R, loss, rr)
                if len(idx) < 20:
                    continue
                sub, tabs = RX.tables(idx)
                lab = sub._split.to_numpy() == "test"
                if lab.sum() == 0:
                    continue
                for m, (b, it, cols) in models.items():
                    t = tabs[fam_of[m]]
                    pr = C.predict_proba(b, it, t[cols])
                    local[(m, "raw")].append(pr.argmax(1)[lab])
                    local[(m, "acc")].append(C.accumulate(pr, t._track.to_numpy(), t.sendTime.to_numpy(),
                                                          W[fam_of[m]])[lab])
                rec_id.append(np.full(int(lab.sum()), i)); mids.append(sub.messageID.to_numpy()[lab])
                ys.append(sub[TARGET].to_numpy()[lab])
                gt = tabs["pseudo"]
                dts.append(gt.dt.to_numpy()[(gt[TARGET].to_numpy() == 0) & lab])
                n_tracks.append(tabs["track"]._track[lab].nunique()); n_senders.append(sub.sender[lab].nunique())
            np.savez_compressed(f, rec=np.concatenate(rec_id), mid=np.concatenate(mids), y=np.concatenate(ys),
                                dt=np.concatenate(dts), n_tracks=np.array(n_tracks), n_senders=np.array(n_senders),
                                **{f"{m}|{v}": np.concatenate(x) for (m, v), x in local.items()})
        D = np.load(f)
        rec, y = D["rec"], D["y"]
        gpos = pos_of.reindex(D["mid"]).to_numpy()
        ok = ~np.isnan(gpos)
        gpos = np.nan_to_num(gpos).astype(np.int64)
        _, ridx = np.unique(rec, return_inverse=True)
        st = C.Setting(y[ok], ridx[ok], a.boot, a.seed)
        keys = [(m, v) for m in models for v in ("raw", "acc")]
        for (m, v) in keys:
            st.add(f"{m}|{v}|local", D[f"{m}|{v}"][ok])
        for (m, v) in gref:
            st.add(f"{m}|{v}|global", gref[(m, v)][gpos[ok]])
        for key in list(st.M):
            m, v, view = key.split("|")
            pt, bs = st.point(key), st.boot(key)
            row = {"range_m": R, "loss_pct": 100 * loss, "receivers": int(len(np.unique(rec))), "pairs": int(ok.sum()),
                   "mean_tracks_per_sender_seen": float(D["n_tracks"].sum() / max(D["n_senders"].sum(), 1)),
                   "model": m, "training": "receiver views" if m in RX_MODELS else "global view",
                   "variant": v, "view": view}
            for k in ("macro_f1", "sybil_mean_f1", "genuine_false_alarm_pct", "binary_f1"):
                lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
                row.update({k: float(pt[k]), f"{k}_ci_low": lo, f"{k}_ci_high": hi})
            if view == "local":
                ref = f"{m[:-3] + '_M' if m.endswith('_Rx') else m}|{v}|global"
                if ref in st.M:
                    dd = C.paired_test(st, key, ref, "macro_f1")
                    row.update({"local_minus_global_macro_f1": dd["difference"], "diff_ci_low": dd["ci_low"],
                                "diff_ci_high": dd["ci_high"]})
            rows.append(row)
            f1 = pt["_f1"]
            for c in range(C.N_CLASSES):
                if (y[ok] == c).any():
                    pcls.append({"range_m": R, "loss_pct": 100 * loss, "model": m, "variant": v, "view": view,
                                 "class": C.CLASS_NAMES[c], "support": int((y[ok] == c).sum()), "f1": float(f1[c])})
        dt = D["dt"]
        dt = dt[~np.isnan(dt)]
        beacon.append({"view": f"single receiver, R={int(R)} m, loss {int(loss * 100)}%", "intervals": len(dt),
                       "median_s": float(np.median(dt)) if len(dt) else np.nan,
                       "share_within_0.95_1.05_s_pct": 100 * float(((dt >= 0.95) & (dt <= 1.05)).mean()) if len(dt) else np.nan,
                       "share_above_1.5_s_pct": 100 * float((dt > 1.5).mean()) if len(dt) else np.nan})
        C.log(f"Receiver view {tag}: {len(np.unique(rec))} receivers, {ok.sum():,} scored receptions")
        pd.DataFrame(rows).round(5).to_csv(res / "R20_receiver_view.csv", index=False)
        pd.DataFrame(pcls).round(5).to_csv(res / "R21_receiver_view_per_class.csv", index=False)

    # ---- beacon-interval shortcut audit (global view, released data)
    df = ctx.df
    dtg = df.groupby("sender").sendTime.diff()
    for c in range(C.N_CLASSES):
        v = dtg[df[TARGET] == c].dropna().to_numpy()
        if len(v):
            beacon.append({"view": f"global, class {c} {C.CLASS_NAMES[c]}", "intervals": len(v),
                           "median_s": float(np.median(v)),
                           "share_within_0.95_1.05_s_pct": 100 * float(((v >= 0.95) & (v <= 1.05)).mean()),
                           "share_above_1.5_s_pct": 100 * float((v > 1.5).mean())})
    pd.DataFrame(beacon).round(4).to_csv(res / "R21b_beacon_interval_shortcut.csv", index=False)
    S = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(S[["range_m", "loss_pct", "model", "variant", "view", "macro_f1", "genuine_false_alarm_pct",
             "sybil_mean_f1"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
