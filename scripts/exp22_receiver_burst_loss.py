"""
exp22_receiver_burst_loss.py - correlated packet loss, receiver-level false alarms and confusion matrices (run after exp07)
==========================================================================================================================

1 Burst loss. exp07 draws packet loss independently per message. Here the loss on every sender-receiver link
  follows a two-state (Gilbert) chain over the sender's successive messages: a message sent in the bad state
  is lost, the stationary share of the bad state equals the mean loss (10% or 30%), and a loss burst lasts
  five messages on average. The range limit of exp07 is unchanged (R = 300 m), and so are the receivers.
  The four detectors of exp07 are scored without retraining and compared with the independent-loss results.
2 Receiver level. For every receiver with at least 20 genuine receptions: the share of genuine messages it
  flags (median, 90th percentile and maximum over receivers, receivers without any false alarm).
3 Confusion matrices of the proposed detector on the released traces (P_S), the mixed-policy fleet (P_M) and
  at single receivers (P_Rx, R = 300 m, 10% independent loss).
Outputs: R81_receiver_burst_loss.csv, R82_receiver_level_false_alarms.csv, R85_confusion_matrices.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import exp07_single_receivers as E7  # noqa: E402

T = C.TARGET
FAM = {"B_M": "pseudo", "P_M": "track", "B_Rx": "pseudo", "P_Rx": "track"}
NAME = {"B_M": "Baseline-M", "P_M": "Proposed-M", "B_Rx": "Baseline-Rx", "P_Rx": "Proposed-Rx"}
BURST_CONFIGS = [(300.0, 0.1), (300.0, 0.3)]


def gilbert_bad(sender: np.ndarray, u: np.ndarray, loss: float, burst: float = 5.0) -> np.ndarray:
    """Bad-state indicator per message. `sender` gives the link of each message (messages in time order);
    `u` are uniform draws. Stationary share of the bad state = loss, mean burst length = `burst` messages."""
    p_bg, p_gb = 1.0 / burst, loss / (1 - loss) / burst
    o = np.argsort(sender, kind="stable")
    bad = np.zeros(len(sender), bool)
    prev, state = None, False
    so = sender[o]
    for j in range(len(o)):
        if so[j] != prev:
            state, prev = u[o[j]] < loss, so[j]
        else:
            state = (u[o[j]] >= p_bg) if state else (u[o[j]] < p_gb)
        bad[o[j]] = state
    return bad


def receive_burst(RX, tr, r, R, loss, rng, burst=5.0):
    t0, t1 = tr.sendTime.iloc[0], tr.sendTime.iloc[-1]
    lo, hi = np.searchsorted(RX.tb, t0), np.searchsorted(RX.tb, t1, "right")
    idx = np.arange(lo, hi)
    idx = idx[RX.snd[idx] != r]
    rx = np.interp(RX.tb[idx], tr.sendTime.to_numpy(), tr.posx.to_numpy(np.float64))
    ry = np.interp(RX.tb[idx], tr.sendTime.to_numpy(), tr.posy.to_numpy(np.float64))
    d = np.hypot(RX.bx[idx] - rx, RX.by[idx] - ry)
    p = 1.0 / (1 + np.exp(np.clip((d - R) / (0.08 * R), -50, 50)))
    near = p > 1e-4                                   # links that can be heard at all
    idx, p = idx[near], p[near]
    keep = rng.random(len(idx)) < p
    bad = gilbert_bad(RX.snd[idx], rng.random(len(idx)), loss, burst)
    return idx[keep & ~bad], float(bad.mean()) if len(bad) else np.nan


def receiver_level(D, key) -> dict:
    g = D["y"] == 0
    df = pd.DataFrame({"rec": D["rec"][g], "fa": D[key][g] != 0})
    per = df.groupby("rec").fa.agg(["mean", "sum", "size"])
    per = per[per["size"] >= 20]
    if len(per) == 0:
        return {"receivers": 0}
    return {"receivers": len(per), "pooled_false_alarm_pct": 100 * float(df.fa.mean()),
            "receiver_median_pct": 100 * float(per["mean"].median()), "receiver_p90_pct": 100 * float(per["mean"].quantile(0.9)),
            "receiver_max_pct": 100 * float(per["mean"].max()),
            "receivers_without_false_alarm_pct": 100 * float((per["sum"] == 0).mean()),
            "receivers_above_1pct_pct": 100 * float((per["mean"] > 0.01).mean())}


def confusion_rows(label, y, p):
    A = np.zeros((C.N_CLASSES, C.N_CLASSES), np.int64)
    np.add.at(A, (np.asarray(y, int), np.asarray(p, int)), 1)
    return [{"condition": label, "true": t, "pred": q, "count": int(A[t, q])} for t in range(C.N_CLASSES)
            for q in range(C.N_CLASSES) if A[t, q]]


def main() -> int:
    ap = C.base_parser(__doc__)
    ap.add_argument("--receivers", type=int, default=200)
    a = ap.parse_args()
    ctx = C.Ctx(a)
    if a.quick:
        a.receivers = min(a.receivers, 20)
    W = C.acc_windows(a.out)
    models = {m: C.load_model(a.out, m) for m in FAM}
    RX = E7.Receivers(ctx, aug=False)
    receivers = E7.pick_receivers(ctx, "test", a.receivers, a.seed)
    traj = RX.trajectories(receivers)
    rows = []
    for (R, loss) in BURST_CONFIGS:
        tag = f"R{int(R)}_loss{int(loss * 100)}"
        f = ctx.cache / f"rxburst_{tag}.npz"
        if not f.exists():
            rr = np.random.default_rng(a.seed + int(R) + int(loss * 1000) + 7)
            rec_id, mids, ys, bads = [], [], [], []
            local = {(m, v): [] for m in models for v in ("raw", "acc")}
            for i, r in enumerate(receivers):
                idx, share = receive_burst(RX, traj[r], r, R, loss, rr)
                if len(idx) < 20:
                    continue
                sub, tabs = RX.tables(idx)
                lab = sub._split.to_numpy() == "test"
                if lab.sum() == 0:
                    continue
                for m, (b, it, cols) in models.items():
                    t = tabs[FAM[m]]
                    pr = C.predict_proba(b, it, t[cols])
                    local[(m, "raw")].append(pr.argmax(1)[lab])
                    local[(m, "acc")].append(C.accumulate(pr, t._track.to_numpy(), t.sendTime.to_numpy(), W[FAM[m]])[lab])
                rec_id.append(np.full(int(lab.sum()), i)); mids.append(sub.messageID.to_numpy()[lab])
                ys.append(sub[T].to_numpy()[lab]); bads.append(share)
            np.savez_compressed(f, rec=np.concatenate(rec_id), mid=np.concatenate(mids), y=np.concatenate(ys), bad=np.array(bads),
                                **{f"{m}|{v}": np.concatenate(x) for (m, v), x in local.items()})
        for kind, ff in (("independent", ctx.cache / f"rxtest_{tag}.npz"), ("burst (mean length 5 messages)", f)):
            if not ff.exists():
                continue
            D = np.load(ff)
            _, ridx = np.unique(D["rec"], return_inverse=True)
            st = C.Setting(D["y"], ridx, a.boot, a.seed)
            for m in models:
                for v in ("raw", "acc"):
                    key = f"{m}|{v}"
                    st.add(key, D[key])
                    pt, bs = st.point(key), st.boot(key)
                    row = {"range_m": R, "mean_loss_pct": 100 * loss, "loss_model": kind, "model": NAME[m], "variant": v,
                           "receivers": int(len(np.unique(D["rec"]))), "pairs": int(len(D["y"])),
                           "measured_bad_state_share_pct": 100 * float(np.nanmean(D["bad"])) if "bad" in D.files else np.nan}
                    for k in ("macro_f1", "genuine_false_alarm_pct", "sybil_mean_f1"):
                        lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
                        row.update({k: float(pt[k]), f"{k}_ci_low": lo, f"{k}_ci_high": hi})
                    rows.append(row)
    pd.DataFrame(rows).round(5).to_csv(a.out / "R81_receiver_burst_loss.csv", index=False)

    lev = []
    files = [(f"R={int(R)} m, {int(100 * l)}% independent loss", ctx.cache / f"rxtest_R{int(R)}_loss{int(100 * l)}.npz")
             for R, l in E7.TEST_CONFIGS]
    files += [(f"R={int(R)} m, {int(100 * l)}% burst loss", ctx.cache / f"rxburst_R{int(R)}_loss{int(100 * l)}.npz")
              for R, l in BURST_CONFIGS]
    for lab, ff in files:
        if not ff.exists():
            continue
        D = np.load(ff)
        for m in FAM:
            for v in ("raw", "acc"):
                lev.append({"configuration": lab, "model": NAME[m], "variant": v, **receiver_level(D, f"{m}|{v}")})
    pd.DataFrame(lev).round(4).to_csv(a.out / "R82_receiver_level_false_alarms.csv", index=False)

    conf = []
    for label, model, pol in (("released traces, Proposed-S", "P_S", "none"), ("mixed-policy fleet, Proposed-M", "P_M", "mix")):
        fp, fl = ctx.cache / f"pred_{model}_{pol}.npz", ctx.cache / f"labels_test_{pol}.npz"
        if fp.exists() and fl.exists():
            conf += confusion_rows(label, np.load(fl)["y"], np.load(fp)["raw"])
    ff = ctx.cache / "rxtest_R300_loss10.npz"
    if ff.exists():
        D = np.load(ff)
        conf += confusion_rows("single receivers (R = 300 m, 10% loss), Proposed-Rx", D["y"], D["P_Rx|raw"])
    pd.DataFrame(conf).to_csv(a.out / "R85_confusion_matrices.csv", index=False)
    pd.set_option("display.width", 220)
    S = pd.DataFrame(rows)
    if len(S):
        print(S[S.variant == "raw"][["mean_loss_pct", "loss_model", "model", "pairs", "macro_f1", "genuine_false_alarm_pct"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
