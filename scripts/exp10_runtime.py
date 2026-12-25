"""
exp10_runtime.py - online (message-by-message) implementation: equivalence, latency, memory (after exp02)
=========================================================================================================

The batch feature pipeline used for training is re-implemented as a streaming detector that processes
one received message at a time, holding only per-track state. Run over the whole mixed-policy channel
(every vehicle's messages in time order):

1 Equivalence  every online feature is compared with the batch feature table used in the experiments
               (shows the features are causal: nothing uses later messages or is recomputed).
2 Latency      per-stage time per message: linking, history features, replay/density evidence,
               road-map lookup, classification (single message and batches of 100), accumulation,
               and one TreeSHAP explanation. Mean, median, 99th percentile, throughput.
3 Scaling      linking and feature time against traffic density (active pseudonyms in the same second).
4 Memory       state held over time (tracks, history buffers, replay caches, density grid), with an
               unbounded replay cache and with a 600 s retention limit, and how many copy decisions
               the retention limit changes.
Timings are for this computer and Python; they are an upper bound for an optimised implementation.
Outputs: R30_online_equivalence.csv, R31_latency.csv, R32_latency_vs_density.csv, R33_state_size.csv
"""
from __future__ import annotations

import math
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

TARGET = C.TARGET
HIST_COLS = ["dt", "dpos", "spd", "_absres", "spd_resid", "vel_err_x", "vel_err_y", "same_as_prev"]
ROLL = {"r_dt_mean": ("dt", "mean"), "r_dpos_mean": ("dpos", "mean"), "r_spd_std": ("spd", "std"),
        "r_resid_absmean": ("_absres", "mean"), "r_resid_std": ("spd_resid", "std"),
        "r_vel_err_x_mean": ("vel_err_x", "mean"), "r_vel_err_y_mean": ("vel_err_y", "mean"),
        "r_vel_err_x_std": ("vel_err_x", "std"), "r_vel_err_y_std": ("vel_err_y", "std"),
        "r_same_frac": ("same_as_prev", "mean")}
NAN = float("nan")


def fin(v):
    return v if (v == v and v not in (math.inf, -math.inf)) else NAN


def mstat(vals, how):
    v = [x for x in vals if x == x]
    if len(v) < 2:
        return NAN
    m = sum(v) / len(v)
    if how == "mean":
        return m
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


class Online:
    def __init__(self, road, W=10, ttl=None, q_pos=1.0, q_vel=0.5, cross_cell=15.0):
        self.lk = C.MotionLinker(**C.LINKER_DEFAULT)
        self.road, self.W, self.ttl = road, W, ttl
        self.q_pos, self.q_vel, self.cc = q_pos, q_vel, cross_cell
        self.prev = {}                                    # track -> previous message values
        self.count = defaultdict(int)
        self.buf = defaultdict(lambda: deque(maxlen=W))   # track -> rolling records
        self.xbuf = defaultdict(lambda: deque(maxlen=W))  # track -> (copy, self, near3, nids, src)
        self.first = {}                                   # payload -> (t, pseudo, mid, row)
        self.near = [{}, {}]                              # per offset grid: key -> [last, second]
        self.selfseen = {}                                # (track, payload) -> first t
        self.occ = defaultdict(lambda: defaultdict(set))  # second -> cell -> pseudonyms
        self.track_of_row = {}
        self.last_prune = -1e18

    def prune(self, t):
        if self.ttl is None or t - self.last_prune < 10:
            return
        self.last_prune = t
        lim = t - self.ttl
        self.first = {k: v for k, v in self.first.items() if v[0] >= lim}
        self.selfseen = {k: v for k, v in self.selfseen.items() if v >= lim}
        for g in self.near:
            for k in [k for k, v in g.items() if v[0][0] < lim]:
                del g[k]

    def state_size(self):
        return {"tracks": len(self.lk.cur_p), "pseudonyms_known": len(self.lk.track_of),
                "history_buffers": len(self.buf), "exact_copy_cache": len(self.first),
                "near_copy_cache": sum(len(g) for g in self.near), "self_copy_cache": len(self.selfseen),
                "density_seconds_held": len(self.occ)}

    def process(self, row, r, timers):
        """r: dict of the message fields. Returns the feature dict."""
        t, p = r["sendTime"], r["_obs"]
        x, y, vx, vy = r["posx"], r["posy"], r["spdx"], r["spdy"]
        T0 = time.perf_counter()
        k, res, since, ev, linked, prev_row, ncand = self.lk.step(row, t, p, x, y, vx, vy)
        self.track_of_row[row] = k
        T1 = time.perf_counter()
        f = {"link_resid": fin(res), "since_link": fin(since), "evicted": float(ev)}
        # ---- history (identical arithmetic to history_features)
        pv = self.prev.get(k)
        spd, acl = math.hypot(r["spdx"], r["spdy"]), math.hypot(r["aclx"], r["acly"])
        f["spd"], f["acl"] = spd, acl
        if pv is None:
            dt = dx = dy = NAN
            same = NAN
            f.update(dt=NAN, dpos=NAN, v_implied=NAN, spd_resid=NAN, vel_err_x=NAN, vel_err_y=NAN, acl_err_x=NAN,
                     acl_err_y=NAN, hed_disp_cos=NAN, dhed=NAN)
        else:
            dt = t - pv["sendTime"]
            dx, dy = r["posx"] - pv["posx"], r["posy"] - pv["posy"]
            sdt = dt if dt > 1e-6 else NAN
            dpos = math.hypot(dx, dy)
            vi = dpos / sdt if sdt == sdt else NAN
            hn = math.hypot(r["hedx"], r["hedy"])
            f.update(dt=dt, dpos=dpos, v_implied=fin(vi), spd_resid=fin(spd - vi),
                     vel_err_x=fin(r["spdx"] - dx / sdt) if sdt == sdt else NAN,
                     vel_err_y=fin(r["spdy"] - dy / sdt) if sdt == sdt else NAN,
                     acl_err_x=fin(r["aclx"] - (r["spdx"] - pv["spdx"]) / sdt) if sdt == sdt else NAN,
                     acl_err_y=fin(r["acly"] - (r["spdy"] - pv["spdy"]) / sdt) if sdt == sdt else NAN,
                     hed_disp_cos=(r["hedx"] * dx + r["hedy"] * dy) / (hn * dpos) if (dpos > 0.5 and hn > 0) else NAN,
                     dhed=1.0 - (r["hedx"] * pv["hedx"] + r["hedy"] * pv["hedy"]))
            same = float(all(r[c] == pv[c] for c in C.KIN))
        f["same_as_prev"] = same
        f["msg_index"] = float(min(self.count[k], 50))
        self.count[k] += 1
        rec = {"dt": f["dt"], "dpos": f["dpos"], "spd": spd, "_absres": abs(f["spd_resid"]) if f["spd_resid"] == f["spd_resid"] else NAN,
               "spd_resid": f["spd_resid"], "vel_err_x": f["vel_err_x"], "vel_err_y": f["vel_err_y"], "same_as_prev": same}
        b = self.buf[k]
        b.append(rec)
        for name, (col, how) in ROLL.items():
            f[name] = mstat([q[col] for q in b], how)
        self.prev[k] = r
        T2 = time.perf_counter()
        # ---- exact copies and identity density
        pk = tuple(r[c] for c in C.KIN)
        fr = self.first.get(pk)
        if fr is None:
            self.first[pk] = (t, p, r["messageID"], row)
            copy, lag, src_row = 0.0, NAN, -1
        else:
            copy = float(p != fr[1] and r["messageID"] != fr[2])
            lag = min(t - fr[0], 600.0) if copy else NAN
            src_row = fr[3] if copy else -1
        f["copy_other_id"], f["copy_lag"] = copy, lag
        sec = math.floor(t)
        cx, cy = math.floor(x / self.cc), math.floor(y / self.cc)
        prev_sec = self.occ.get(sec - 1)
        nids = 0
        if prev_sec:
            for ddx in (-1, 0, 1):
                for ddy in (-1, 0, 1):
                    s = prev_sec.get((cx + ddx, cy + ddy))
                    if s:
                        nids += len(s)
        f["n_ids_nearby"] = float(nids)
        self.occ[sec][(cx, cy)].add(p)
        for old in [s for s in self.occ if s < sec - 1]:
            del self.occ[old]
        # ---- near copies
        best, best_row = math.inf, -1
        for gi, off in enumerate((0.0, 0.5)):
            key = (math.floor(x / self.q_pos + off), math.floor(y / self.q_pos + off),
                   math.floor(vx / self.q_vel + off), math.floor(vy / self.q_vel + off))
            st = self.near[gi].get(key)
            cand = None
            if st is not None:
                if st[0][1] != p:
                    cand = st[0]
                elif st[1] is not None:
                    cand = st[1]
            if cand is not None and t - cand[0] < best:
                best, best_row = t - cand[0], cand[2]
            if st is None:
                self.near[gi][key] = [(t, p, row), None]
            elif st[0][1] == p:
                st[0] = (t, p, row)
            else:
                st[1], st[0] = st[0], (t, p, row)
        near = best if best <= 600.0 else NAN
        if not best <= 600.0:
            best_row = -1
        f["near_lag"] = near
        # ---- track-level replay evidence
        sk = (k, pk)
        fs = self.selfseen.get(sk)
        if fs is None:
            self.selfseen[sk] = t
            cs, sl = 0.0, NAN
        else:
            cs, sl = 1.0, min(t - fs, 600.0)
        f["copy_self"], f["self_lag"] = cs, sl
        near3 = 1.0 if near == near and near <= 3.0 else 0.0
        if src_row >= 0:
            src = self.track_of_row[src_row]
        elif near3 and best_row >= 0:
            src = self.track_of_row[best_row]
        else:
            src = -1
        xb = self.xbuf[k]
        xb.append((copy, cs, near3, float(nids), src))
        nb = len(xb)
        f["r_copy_frac"] = sum(q[0] for q in xb) / nb
        f["r_self_frac"] = sum(q[1] for q in xb) / nb
        f["r_near_frac"] = sum(q[2] for q in xb) / nb
        f["r_nids_mean"] = sum(q[3] for q in xb) / nb
        f["r_src_div"] = float(len({q[4] for q in xb if q[4] >= 0}))
        T3 = time.perf_counter()
        f["road_dist"] = float(min(self.road.tree.query([x, y])[0], 200.0))
        T4 = time.perf_counter()
        self.prune(t)
        timers["linking"].append(T1 - T0); timers["history features"].append(T2 - T1)
        timers["replay and density evidence"].append(T3 - T2); timers["road-map lookup"].append(T4 - T3)
        f["_track"] = k
        for c in C.RAW:
            f[c] = r[c]
        return f


def main() -> int:
    ap = C.base_parser(__doc__)
    ap.add_argument("--inference-sample", type=int, default=5000)
    a = ap.parse_args()
    ctx = C.Ctx(a)
    res = C.results_dir(a)
    b, it, cols = C.load_model(a.out, a.main)
    Wacc = C.acc_windows(a.out)["track"]
    d, pseudo, _ = C.channel(ctx, "mix")              # the whole broadcast channel (all vehicles)
    d["_obs"] = pseudo
    order = C.time_order(d.sendTime.to_numpy())
    fields = ["sendTime", "_obs", "messageID"] + C.RAW
    arr = {c: d[c].to_numpy().tolist() for c in fields}          # python floats (float32 values preserved)
    active = d.groupby(np.floor(d.sendTime))["_obs"].nunique()
    act = active.reindex(np.floor(d.sendTime)).to_numpy()

    results = {}
    for ttl in (None, 600.0):
        timers = defaultdict(list)
        on = Online(ctx.road, ttl=ttl)
        out_cols = list(C.EXT_SET) + ["_track"]
        feats = {c: np.full(len(d), np.nan) for c in out_cols}
        sizes = []
        t_start = time.perf_counter()
        next_snap = None
        for n_done, i in enumerate(order.tolist()):
            r = {c: arr[c][i] for c in fields}
            f = on.process(i, r, timers)
            for c in out_cols:
                feats[c][i] = f[c]
            tt = r["sendTime"]
            if next_snap is None or tt >= next_snap:
                sizes.append({"retention": "unbounded" if ttl is None else f"{int(ttl)} s", "stream_time_s": tt,
                              "messages_processed": n_done + 1, **on.state_size()})
                next_snap = tt + 60.0
        wall = time.perf_counter() - t_start
        F = pd.DataFrame(feats)
        F["_track"] = F["_track"].astype(np.int64)
        results[ttl] = (F, timers, sizes, wall)
        C.log(f"Online pass ({'unbounded' if ttl is None else '600 s retention'}): {len(d):,} messages in {wall:.1f} s")

    F, timers, sizes, wall = results[None]
    # ---- 1 equivalence with the batch table
    B = C.get_table(ctx, "all", "mix", "track")
    assert (B.messageID.to_numpy() == d.messageID.to_numpy()).all()
    eq = []
    for c in C.EXT_SET:
        o, bb = F[c].to_numpy(np.float64), B[c].to_numpy(np.float64)
        both_nan = np.isnan(o) & np.isnan(bb)
        diff = np.where(both_nan, 0.0, np.abs(o - bb))
        diff = np.where(np.isnan(diff), np.inf, diff)
        tol = 1e-3 * (1 + np.abs(np.nan_to_num(bb)))
        eq.append({"feature": c, "max_abs_difference": float(np.max(diff)) if len(diff) else 0.0,
                   "rows_outside_tolerance_pct": 100 * float((diff > tol).mean())})
    eq.append({"feature": "TRACK ASSIGNMENT", "max_abs_difference": np.nan,
               "rows_outside_tolerance_pct": 100 * float((F._track.to_numpy() != B._track.to_numpy()).mean())})
    Fttl = results[600.0][0]
    for c in ("copy_other_id", "copy_self", "r_src_div"):
        eq.append({"feature": f"{c}: 600 s retention vs unbounded", "max_abs_difference": np.nan,
                   "rows_outside_tolerance_pct": 100 * float((Fttl[c].fillna(-1).to_numpy() != F[c].fillna(-1).to_numpy()).mean())})
    pd.DataFrame(eq).to_csv(res / "R30_online_equivalence.csv", index=False)

    # ---- 2 classification, accumulation and explanation latency
    import xgboost as xgb
    rng = np.random.default_rng(a.seed)
    smp = rng.choice(len(d), size=min(a.inference_sample, len(d)), replace=False)
    X = F.loc[smp, cols].to_numpy(np.float32)
    b.set_param({"nthread": 1})
    ir = (0, it + 1)
    for i in range(len(X)):
        t0 = time.perf_counter()
        pr = b.inplace_predict(X[i:i + 1], iteration_range=ir)
        timers["classification (1 message)"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        lp = np.log(np.clip(pr[0], 1e-6, 1))
        _ = lp.argmax()
        timers["evidence accumulation"].append(time.perf_counter() - t0)
    for s in range(0, len(X) - 100, 100):
        t0 = time.perf_counter()
        b.inplace_predict(X[s:s + 100], iteration_range=ir)
        timers["classification (batch of 100, per message)"].append((time.perf_counter() - t0) / 100)
    for i in range(min(500, len(X))):
        t0 = time.perf_counter()
        b.predict(xgb.DMatrix(X[i:i + 1], feature_names=cols), pred_contribs=True, iteration_range=ir)
        timers["TreeSHAP explanation (1 message)"].append(time.perf_counter() - t0)
    lat = []
    for k, v in timers.items():
        v = np.asarray(v) * 1e6
        lat.append({"stage": k, "mean_us": v.mean(), "median_us": np.median(v), "p99_us": np.percentile(v, 99),
                    "samples": len(v)})
    per_msg = sum(np.mean(timers[k]) for k in ("linking", "history features", "replay and density evidence",
                                                "road-map lookup", "classification (1 message)", "evidence accumulation"))
    lat.append({"stage": "end-to-end per message (features + 1-message classification + accumulation)",
                "mean_us": per_msg * 1e6, "median_us": np.nan, "p99_us": np.nan, "samples": np.nan})
    lat.append({"stage": "throughput, feature extraction only (messages/s)", "mean_us": len(d) / wall,
                "median_us": np.nan, "p99_us": np.nan, "samples": len(d)})
    pd.DataFrame(lat).round(2).to_csv(res / "R31_latency.csv", index=False)

    # ---- 3 latency vs density
    tl = np.empty(len(d)); th = np.empty(len(d)); tr_ = np.empty(len(d))
    tl[order] = timers["linking"]; th[order] = timers["history features"]; tr_[order] = timers["replay and density evidence"]
    bins = pd.qcut(act, 5, duplicates="drop")
    dens = pd.DataFrame({"density_bin": bins, "active": act, "linking_us": tl * 1e6, "history_us": th * 1e6,
                         "replay_density_us": tr_ * 1e6}).groupby("density_bin", observed=True).agg(
        active_pseudonyms_mean=("active", "mean"), linking_us_mean=("linking_us", "mean"),
        linking_us_p99=("linking_us", lambda v: np.percentile(v, 99)), history_us_mean=("history_us", "mean"),
        replay_density_us_mean=("replay_density_us", "mean"), messages=("active", "size"))
    dens.round(2).to_csv(res / "R32_latency_vs_density.csv")

    # ---- 4 state size
    pd.DataFrame(results[None][2] + results[600.0][2]).to_csv(res / "R33_state_size.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(eq).round(6).to_string(index=False))
    print(pd.DataFrame(lat).round(1).to_string(index=False))
    print(dens.round(1).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
