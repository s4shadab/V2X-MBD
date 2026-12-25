"""
exp24_bounded_runtime.py - end-to-end throughput of the streaming detector with bounded state (run after exp10)
================================================================================================================

exp10 times the stages of the online detector separately and keeps every track for the whole run. This script
runs the complete detector as one stream over the mixed-policy channel on one CPU core:
  * features of every message (the online implementation of exp10),
  * classification in batches of 100 messages and evidence accumulation over the last messages of the track,
  * bounded state: replayed content is kept for 600 s, and every structure that belongs to a track (linker
    state, history buffers, accumulation buffer, pseudonym table) is dropped once the track has been silent
    for H seconds (H = 600 s and H = 3 s, the linking horizon). Both limits are checked for every message
    before its features are computed; a sweep every 10 s of stream time frees the memory.
Reported per H: wall time and messages per second for the whole pipeline, the largest number of tracks and
cached contents held after any message, the growth of process memory, the share of
messages whose features or decisions differ from the batch tables used in the experiments, and macro-F1 and
genuine false alarms on the test vehicles.
Outputs: R84_runtime_bounded.csv, R84b_bounded_state_over_time.csv
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import exp10_runtime as E10  # noqa: E402

T = C.TARGET
LISTS = ("cur_p", "prev_p", "last_t", "lx", "ly", "lvx", "lvy", "last_row", "l_res", "l_time", "cellkey", "indexed")


def memory_in_use() -> float:
    """Resident memory of this process in bytes (0 when it cannot be read)."""
    try:
        if sys.platform.startswith("win"):
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + \
                           [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                           "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                           "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
            c = PMC()
            c.cb = ctypes.sizeof(c)
            ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
            return float(c.WorkingSetSize)
        with open("/proc/self/statm") as f:
            import os
            return float(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return 0.0


class IdMap(dict):
    """Per-track store of the linker that can forget tracks: indexed like the linker's lists, new tracks get
    increasing numbers, and len() is the next track number."""

    def __init__(self):
        super().__init__()
        self.n = 0

    def append(self, v):
        self[self.n] = v
        self.n += 1

    def __len__(self):
        return self.n


class _Discard:
    def __getitem__(self, k):
        return self

    def append(self, v):
        pass


class RowMap(dict):
    def __missing__(self, k):
        return -1


class Bounded(E10.Online):
    def __init__(self, road, ttl: float, horizon: float):
        super().__init__(road, ttl=ttl)
        self.H = horizon
        for name in LISTS:
            setattr(self.lk, name, IdMap())
        self.track_of_row = RowMap()
        self.rowq = deque()
        self.accq = {}
        self.peak_tracks = self.peak_cache = 0

    def drop(self, dead):
        lk = self.lk
        for p in [p for p, k in lk.track_of.items() if k in dead]:
            del lk.track_of[p]
            lk.evicted.discard(p)
        for k in dead:
            lk.grid[lk.cellkey[k]].discard(k)
            for name in LISTS:
                dict.pop(getattr(lk, name), k, None)
            for store in (self.prev, self.count, self.buf, self.xbuf, self.accq):
                store.pop(k, None)

    def process(self, row, r, timers):
        # Retention is enforced before any feature of the message is computed: a track silent for more than
        # H seconds and a cached content older than ttl seconds are dropped here, whatever the sweep interval.
        t, lk = r["sendTime"], self.lk
        k = lk.track_of.get(r["_obs"])
        if k is not None and t - lk.last_t[k] > self.H:
            self.drop({k})
        pk = tuple(r[c] for c in C.KIN)
        fr = self.first.get(pk)
        if fr is not None and t - fr[0] > self.ttl:
            del self.first[pk]
        f = super().process(row, r, timers)
        self.rowq.append((t, row))
        self.peak_tracks = max(self.peak_tracks, dict.__len__(lk.last_t))
        self.peak_cache = max(self.peak_cache, len(self.first))
        return f

    def prune(self, t):
        if t - self.last_prune < 10:
            return
        super().prune(t)
        lk, lim = self.lk, t - self.H
        dead = {k for k, lt in dict.items(lk.last_t) if lt < lim}
        if dead:
            self.drop(dead)
        limr = t - self.ttl
        while self.rowq and self.rowq[0][0] < limr:
            self.track_of_row.pop(self.rowq.popleft()[1], None)

    def sizes(self):
        lk = self.lk
        return {"tracks": dict.__len__(lk.last_t), "pseudonyms_known": len(lk.track_of), "history_buffers": len(self.buf),
                "exact_copy_cache": len(self.first), "near_copy_cache": sum(len(g) for g in self.near),
                "self_copy_cache": len(self.selfseen), "row_index": len(self.track_of_row)}


def stream(on: Bounded, booster, ir, cols, arr, fields, order, Wacc, batch_size=100):
    """One pass over the channel. Returns (features, per-message decisions, accumulated decisions, wall time,
    time spent in the classifier, largest state, state snapshots)."""
    n = len(order)
    Fa = np.full((n, len(cols)), np.nan, np.float32)
    raw, acc = np.zeros(n, np.int8), np.zeros(n, np.int8)
    batch, brow, btrk = [], [], []
    peak, snaps, timers = defaultdict(int), [], _Discard()     # stage timings are exp10's job and would grow the measured memory
    t_cls, next_snap = 0.0, None

    def flush():
        nonlocal t_cls
        Xb = np.array(batch, np.float32)
        q0 = time.perf_counter()
        pr = booster.inplace_predict(Xb, iteration_range=ir)
        t_cls += time.perf_counter() - q0
        lp = np.log(np.clip(pr, 1e-6, 1.0))
        for j, (i, k) in enumerate(zip(brow, btrk)):
            dq = on.accq.get(k)
            if dq is None:
                dq = on.accq[k] = deque(maxlen=Wacc)
            dq.append(lp[j])
            acc[i] = int(np.sum(dq, axis=0).argmax())
        raw[brow] = pr.argmax(1)
        Fa[brow] = Xb
        batch.clear(); brow.clear(); btrk.clear()

    mem0 = memory_in_use()
    mem = mem0
    t0 = time.perf_counter()
    for i in order:
        r = {c: arr[c][i] for c in fields}
        fe = on.process(i, r, timers)
        batch.append([fe[c] for c in cols]); brow.append(i); btrk.append(fe["_track"])
        if len(batch) == batch_size:
            flush()
        tt = r["sendTime"]
        if next_snap is None or tt >= next_snap:
            z = on.sizes()
            snaps.append({"stream_time_s": tt, **z})
            next_snap = tt + 60.0
            mem = max(mem, memory_in_use())
            for kk, vv in z.items():
                peak[kk] = max(peak[kk], vv)
    if batch:
        flush()
    wall = time.perf_counter() - t0
    peak = dict(peak)                                       # caches sampled once a minute ...
    peak["tracks"], peak["exact_copy_cache"] = on.peak_tracks, on.peak_cache   # ... tracks and contents after every message
    peak["memory_growth_mb"] = (mem - mem0) / 1e6
    return Fa, raw, acc, wall, t_cls, peak, snaps


def main() -> int:
    ap = C.base_parser(__doc__)
    ap.add_argument("--horizons", default="600,3")
    a = ap.parse_args()
    ctx = C.Ctx(a)
    res = C.results_dir(a)
    import xgboost as xgb
    b, it, cols = C.load_model(a.out, a.main)
    ir, Wacc = (0, it + 1), C.acc_windows(a.out)["track"]
    d, pseudo, split = C.channel(ctx, "mix")
    d["_obs"] = pseudo
    order = C.time_order(d.sendTime.to_numpy()).tolist()
    fields = ["sendTime", "_obs", "messageID"] + C.RAW
    arr = {c: d[c].to_numpy().tolist() for c in fields}
    B = C.get_table(ctx, "all", "mix", "track")
    assert (B.messageID.to_numpy() == d.messageID.to_numpy()).all()
    Bx, y, test = B[cols].to_numpy(np.float32), B[T].to_numpy(), split == "test"
    prB = b.inplace_predict(Bx, iteration_range=ir).astype(np.float32)
    pB, aB = prB.argmax(1), C.accumulate(prB, B._track.to_numpy(), B.sendTime.to_numpy(), Wacc)
    mB, mBa = C.metrics(y[test], pB[test]), C.metrics(y[test], aB[test])
    rows = [{"configuration": "as evaluated (batch tables, no bound)", "test_macro_f1_per_message": mB["macro_f1"],
             "test_false_alarm_pct_per_message": mB["genuine_false_alarm_pct"], "test_macro_f1_accumulated": mBa["macro_f1"],
             "test_false_alarm_pct_accumulated": mBa["genuine_false_alarm_pct"]}]
    b1 = xgb.Booster()
    b1.load_model(ctx.cache / f"model_{C.resolve_model(a.out, a.main)}.ubj")
    b1.set_param({"nthread": 1})
    snaps = []
    for H in [float(h) for h in a.horizons.split(",")]:
        f = ctx.cache / f"online_stream_{a.main}_H{int(H)}.npz"
        if not f.exists():
            Fa, raw, acc, wall, t_cls, peak, sn = stream(Bounded(ctx.road, 600.0, H), b1, ir, cols, arr, fields, order, Wacc)
            np.savez_compressed(f, Fa=Fa, raw=raw, acc=acc, wall=wall, t_cls=t_cls, peak=json.dumps(peak), snaps=json.dumps(sn))
            C.log(f"streaming pass, tracks dropped after {int(H)} s: {len(d):,} messages in {wall:.0f} s")
        Z = np.load(f)
        Fa, raw, acc, wall = Z["Fa"], Z["raw"], Z["acc"], float(Z["wall"])
        snaps += [{"H": H, **s} for s in json.loads(str(Z["snaps"]))]
        both = np.isnan(Fa) & np.isnan(Bx)
        diff = np.where(both, 0.0, np.abs(Fa.astype(np.float64) - Bx))
        diff = np.where(np.isnan(diff), np.inf, diff)
        changed = (diff > 1e-3 * (1 + np.abs(np.nan_to_num(Bx)))).any(1)
        mo, moa = C.metrics(y[test], raw[test]), C.metrics(y[test], acc[test])
        rows.append({"configuration": f"streaming, replay content kept 600 s, tracks dropped after {int(H)} s of silence",
                     "messages": len(d), "wall_s": wall, "throughput_msgs_per_s": len(d) / wall,
                     "ms_per_message": 1000 * wall / len(d), "classification_share_of_time_pct": 100 * float(Z["t_cls"]) / wall,
                     **{f"peak_{k}": v for k, v in json.loads(str(Z["peak"])).items()},
                     "messages_with_changed_feature_pct": 100 * float(changed.mean()),
                     "per_message_decisions_changed_pct": 100 * float((raw != pB).mean()),
                     "accumulated_decisions_changed_pct": 100 * float((acc != aB).mean()),
                     "test_macro_f1_per_message": mo["macro_f1"], "test_false_alarm_pct_per_message": mo["genuine_false_alarm_pct"],
                     "test_macro_f1_accumulated": moa["macro_f1"], "test_false_alarm_pct_accumulated": moa["genuine_false_alarm_pct"]})
    pd.DataFrame(rows).round(5).to_csv(res / "R84_runtime_bounded.csv", index=False)
    pd.DataFrame(snaps).to_csv(res / "R84b_bounded_state_over_time.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).T.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
