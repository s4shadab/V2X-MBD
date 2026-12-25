"""
core.py - shared library of the experiments (exp01 ... exp18)
==============================================================

Every experiment uses the same data, vehicle split, pseudonym policies, linkers, features, models and
statistics, all defined here.

MotionLinker (motion-continuity linking)
  * Gate-complete candidate search. Tracks are indexed by the 50 m cell of their last position. A message
    from an unseen pseudonym searches every cell within
        R = (v_new + spd_tol + spd_rate*G) * G + gate_base + gate_rate*G      (G = max_gap)
    of its own position. Any track that can pass both gates has its last position inside R, so no valid
    candidate is missed, whatever the speed or cell boundary; the cell size affects run time only.
  * Eviction. If the pseudonym that held a track immediately before its most recent link transmits again,
    the claimant moves to a new track that carries the claimant's own last state, and the returning
    pseudonym gets its track back with the link cleared.
  * Re-indexing. A track removed from the index after a long silence is re-inserted when it transmits.
  * Per message the linker returns the track, the residual of the last link, the time since that link,
    the eviction flag, the row of the track's previous message when a link is opened (for scoring links
    against the true predecessor) and the number of candidate tracks that passed the gates.
  Features are causal: a message's features use only messages received before it (exp10 checks that an
  online pass reproduces the batch features exactly).
kf_gnn_link
  Constant-velocity Kalman prediction with Mahalanobis gating and global-nearest-neighbour (Hungarian)
  assignment in 1 s windows. Used as the eavesdropper in the linkability analysis and as an alternative
  linking front-end.
privacy_metrics
  Every link is scored against the true predecessor message of the same vehicle (link accuracy, links
  to another vehicle, identity switches, trajectory reconstruction, anonymity set).
Full broadcast channel
  Every feature is computed from the messages of all vehicles, as a receiver hears them; the vehicle
  partitions only decide which labelled messages are used for fitting, model selection and testing.
Training regimes
  S = released traces, R = 60 s rotation, M = mixed pseudonym policies + replay-noise augmentation of
  the training and validation vehicles.
Models (feature set _ regime)
  B_*   baseline: 41 published per-message, consecutive-message and road-map features, keyed by pseudonym
  P_*   proposed detector: B features + cross-identity evidence + linking features, keyed by track (47)
  X_*   extended variant: P features + near-copy and track-level replay features (55); see exp05
Evidence accumulation (optional): class log-probabilities averaged over the last W messages of the same
identity, W chosen on validation data.

Default paths are relative to the repository root: data/mixalldata_clean.csv, results/, splits/.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CSV = REPO / "data" / "mixalldata_clean.csv"
DEFAULT_OUT = REPO / "results"
DEFAULT_SPLIT_DIR = REPO / "splits"

# --------------------------------------------------------------------------------------------------
# Dataset layout
# --------------------------------------------------------------------------------------------------
ID_COLS = ["sendTime", "sender", "senderPseudo", "messageID"]
TARGET = "class"
RAW = [f"{g}{a}{s}" for g in ("pos", "spd", "acl", "hed") for s in ("", "_n") for a in ("x", "y")]
KIN = ["posx", "posy", "spdx", "spdy", "aclx", "acly", "hedx", "hedy"]
CLASS_NAMES = {
    0: "Genuine", 1: "Constant position", 2: "Constant position offset", 3: "Random position",
    4: "Random position offset", 5: "Constant speed", 6: "Constant speed offset", 7: "Random speed",
    8: "Random speed offset", 9: "Eventual stop", 10: "Disruptive", 11: "Data replay",
    12: "Delayed messages", 13: "DoS", 14: "DoS random", 15: "DoS disruptive", 16: "Grid Sybil",
    17: "Data replay Sybil", 18: "DoS random Sybil", 19: "DoS disruptive Sybil",
}
N_CLASSES = 20
SYBIL = [16, 17, 18, 19]
REPLAY_CLASSES = [10, 11, 15, 17]          # classes whose payloads are copies of other messages

# --------------------------------------------------------------------------------------------------
# Feature groups
# --------------------------------------------------------------------------------------------------
F0 = RAW + ["spd", "acl"]
IDENTITY = ["dt", "msg_index", "r_dt_mean"]
PHYS_CTX = ["dpos", "v_implied", "spd_resid", "vel_err_x", "vel_err_y", "acl_err_x", "acl_err_y",
            "hed_disp_cos", "dhed", "same_as_prev", "r_dpos_mean", "r_spd_std", "r_resid_absmean",
            "r_resid_std", "r_vel_err_x_mean", "r_vel_err_y_mean", "r_vel_err_x_std",
            "r_vel_err_y_std", "r_same_frac"]
ROAD = ["road_dist"]
F2 = F0 + IDENTITY + PHYS_CTX + ROAD                     # published feature set (41)
CROSS = ["copy_other_id", "copy_lag", "n_ids_nearby"]    # cross-identity evidence
NEAR = ["near_lag"]                                      # near-copy replay matching
XC = ["copy_self", "self_lag", "r_copy_frac", "r_self_frac", "r_near_frac", "r_src_div", "r_nids_mean"]
LINK = ["link_resid", "since_link", "evicted"]
XREPLAY = NEAR + XC
PROP = F2 + CROSS + LINK                                 # proposed detector (47)
EXT_SET = PROP + XREPLAY                                 # extended variant (55)

# feature-set name -> (identity family, columns)
FEATURE_SETS = {
    "B":         ("pseudo", F2),                                # baseline: published features per pseudonym
    "P":         ("track", PROP),                               # proposed detector
    "noCross":   ("track", F2 + LINK),                          # ablation: linking only
    "crossOnly": ("pseudo", F2 + CROSS),                        # ablation: cross-identity evidence only
    "PnoRoad":   ("track", [c for c in PROP if c != "road_dist"]),
    "K":         ("kf", PROP),                                  # proposed features, Kalman/GNN linker
    "X":         ("track", EXT_SET),                            # extended variant (near-copy features)
    "XnoLink":   ("pseudo", F2 + CROSS + XREPLAY),
    "XnoRoad":   ("track", [c for c in EXT_SET if c != "road_dist"]),
    "BnoRoad":   ("pseudo", [c for c in F2 if c != "road_dist"]),
    "KX":        ("kf", EXT_SET),
}


def results_dir(a) -> Path:
    """Result files go to <out> for the main model (P_M) and to <out>/main_<model> for another --main
    (the cache is shared)."""
    d = a.out if a.main == "P_M" else a.out / f"main_{a.main}"
    d.mkdir(parents=True, exist_ok=True)
    return d
GROUPS = {"Per-message kinematics": F0, "Identity timing": IDENTITY, "Motion history": PHYS_CTX,
          "Road-map plausibility": ROAD, "Cross-identity evidence": CROSS + NEAR,
          "Track-level replay evidence": XC, "Track linking": LINK}

# training regimes -> policy of the training data
REGIMES = {"S": "none", "R": "60", "M": "mix"}
TEST_POLICIES = ["none", "300", "120", "60", "30", "60s3", "60s5", "60s10", "mix"]
POLICY_LABEL = {"none": "as released", "300": "300 s", "120": "120 s", "60": "60 s", "30": "30 s",
                "60s3": "60 s + 3 s silent", "60s5": "60 s + 5 s silent", "60s10": "60 s + 10 s silent",
                "mix": "mixed policies"}
SILENT_CHOICES = np.array([0.0, 3.0, 5.0, 10.0])

PUBLISHED_XGB = dict(objective="multi:softprob", num_class=N_CLASSES, eta=0.10, max_depth=6, subsample=0.8,
                     colsample_bytree=0.8, min_child_weight=5, tree_method="hist", max_bin=256,
                     eval_metric="mlogloss", seed=42, nthread=-1)
TUNING_GRID = [dict(eta=0.10, max_depth=6), dict(eta=0.10, max_depth=8)]   # searched on validation
MAX_ROUNDS, PATIENCE, CHUNK = 2000, 50, 50
LINKER_DEFAULT = dict(gate_base=8.0, gate_rate=4.0, spd_tol=4.0, spd_rate=3.0, min_silence=0.5,
                      max_gap=3.0, cell=50.0)


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def save_pickle(obj, f: Path) -> None:
    tmp = f.with_suffix(".tmp")
    obj.to_pickle(tmp)
    tmp.replace(f)


def short_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:8]


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------
# Command line and context
# --------------------------------------------------------------------------------------------------
def base_parser(desc: str):
    import argparse
    ap = argparse.ArgumentParser(description=desc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--split", type=Path, default=DEFAULT_SPLIT_DIR / "vehicle_split.csv",
                    help="vehicle split file (default: the split file shipped in splits/); 'none' draws a new split")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    ap.add_argument("--quick", action="store_true", help="smoke test: few rounds, few resamples")
    ap.add_argument("--main", default="P_M", help="main model (default P_M)")
    return ap


class Ctx:
    """Loaded data, split, road map and paths shared by a script run."""

    def __init__(self, a):
        self.a = a
        if a.quick:
            a.max_rounds = min(a.max_rounds, 60)
            a.boot = min(a.boot, 50)
        self.out = a.out
        self.cache = a.out / "cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        if not a.csv.exists():
            raise SystemExit(f"Dataset not found: {a.csv}")
        try:
            import xgboost  # noqa: F401
        except ImportError:
            raise SystemExit("xgboost is missing. Run:  python -m pip install xgboost")
        check_cache_source(a.csv, self.cache)
        self.df = load_messages(a.csv, self.cache)
        self.split = sender_split(self.df, self.cache, a.split, a.seed)
        self.rows = {s: np.flatnonzero(self.split == s) for s in ("train", "val", "test")}
        self._road = None

    @property
    def road(self):
        if self._road is None:
            tr = self.df.loc[self.rows["train"]]
            self._road = RoadMap(tr[tr[TARGET] == 0])
        return self._road

    def part(self, name, rows=None):
        r = self.rows[name] if rows is None else rows
        return self.df.loc[r].reset_index(drop=True)


def check_cache_source(csv: Path, cache: Path) -> None:
    """Ties a cache folder to one data file. The first run stores the SHA-256, size and name of the data file
    in cache/dataset.json; every later run computes the SHA-256 of the data file again and stops if it differs,
    so tables, models and predictions built from another file, or from a changed file of the same name and
    size, are never reused. (Table caches are keyed by policy, feature family and linker or tracker
    configuration; model files store their parameters, seed and feature list.)"""
    f = cache / "dataset.json"
    now = {"name": csv.name, "bytes": csv.stat().st_size, "sha256": sha256_file(csv)}
    if f.exists():
        old = json.loads(f.read_text())
        if old.get("sha256") != now["sha256"]:
            raise SystemExit(f"The cache in {cache} was built from {old.get('name')} ({old.get('bytes')} bytes, SHA-256 "
                             f"{str(old.get('sha256'))[:16]}...), but {csv} has SHA-256 {now['sha256'][:16]}.... "
                             f"Use another --out folder for this data file.")
        return
    f.write_text(json.dumps(now, indent=1))


def load_messages(csv: Path, cache: Path) -> pd.DataFrame:
    f = cache / "messages.pkl"
    if f.exists():
        return pd.read_pickle(f)
    log(f"Reading {csv} ...")
    dtypes = {c: "float32" for c in RAW}
    dtypes.update({"sendTime": "float64", "sender": "int64", "senderPseudo": "int64",
                   "messageID": "int64", TARGET: "int8"})
    df = pd.read_csv(csv, usecols=ID_COLS + [TARGET] + RAW, dtype=dtypes)[ID_COLS + [TARGET] + RAW]
    df = df.sort_values(["sender", "sendTime"], kind="stable").reset_index(drop=True)
    save_pickle(df, f)
    log(f"Loaded {len(df):,} messages, {df.sender.nunique():,} vehicles.")
    return df


def sender_split(df: pd.DataFrame, cache: Path, split_file: Path | None, seed: int = 42) -> np.ndarray:
    """70/15/15 class-stratified split of vehicles (seed 42). The split file shipped in splits/ is used
    when present, so every run uses the same vehicles; otherwise a split is drawn."""
    f = cache / "sender_split.csv"
    if not f.exists() and split_file is not None and str(split_file).lower() != "none" and Path(split_file).exists():
        shutil.copyfile(split_file, f)
        log(f"Using the vehicle split in {split_file}.")
    if not f.exists():
        rng = np.random.default_rng(seed)
        senders = df.groupby("sender")[TARGET].first()
        parts = []
        for cls, idx in senders.groupby(senders).groups.items():
            ids = rng.permutation(np.asarray(idx))
            n_tr, n_va = int(round(0.70 * len(ids))), int(round(0.15 * len(ids)))
            lab = np.array(["train"] * n_tr + ["val"] * n_va + ["test"] * (len(ids) - n_tr - n_va))
            parts.append(pd.DataFrame({"sender": ids, TARGET: cls, "split": lab}))
        pd.concat(parts, ignore_index=True).sort_values("sender").to_csv(f, index=False)
    s = pd.read_csv(f)
    out = df.sender.map(s.set_index("sender").split).to_numpy()
    if pd.isna(out).any():
        raise SystemExit(f"{f} does not match this data set (vehicles missing). For a different data set "
                         f"pass --split none and a new --out folder.")
    return out


class RoadMap:
    """5 m grid cells visited by genuine TRAINING vehicles; distance of a position to the nearest."""

    def __init__(self, genuine_train: pd.DataFrame, cell: float = 5.0):
        from scipy.spatial import cKDTree
        xy = np.unique(np.floor(genuine_train[["posx", "posy"]].to_numpy() / cell).astype(np.int64), axis=0)
        self.cells = len(xy)
        self.n_messages = len(genuine_train)
        self.n_vehicles = int(genuine_train.sender.nunique())
        self.tree = cKDTree((xy + 0.5) * cell)

    def distance(self, x, y, cap: float = 200.0) -> np.ndarray:
        d, _ = self.tree.query(np.column_stack([x, y]), workers=-1)
        return np.minimum(d, cap).astype("float32")


# --------------------------------------------------------------------------------------------------
# Pseudonym policies (random phase per vehicle, fixed seed)
# --------------------------------------------------------------------------------------------------
def policy_params(policy: str):
    if policy == "none":
        return None, None
    if policy == "mix":
        return 60.0, "mix"
    if "s" in policy:
        p, s = policy.split("s")
        return float(p), float(s)
    return float(policy), 0.0


def apply_policy(part: pd.DataFrame, policy: str, seed: int):
    """Returns (keep mask, observable pseudonym). Each ORIGINAL pseudonym (i.e. each identity, so a
    Sybil attacker's identities change independently) rotates every `period` seconds from a random
    phase; with a silent period S the first S seconds after every change are not transmitted."""
    if policy == "none":
        return np.ones(len(part), bool), part.senderPseudo.to_numpy().astype(np.int64)
    period, silent = policy_params(policy)
    codes, uniq = pd.factorize(part.senderPseudo)
    if silent == "mix":
        s_arr = np.random.default_rng(seed + 1).choice(SILENT_CHOICES, size=len(uniq))
    else:
        s_arr = np.full(len(uniq), float(silent))
    return apply_custom_policy(part, codes, np.full(len(uniq), period), s_arr, seed)


def apply_custom_policy(part, codes, period_by_code, silent_by_code, seed):
    """General form: per-pseudonym rotation period and silent period."""
    rng = np.random.default_rng(seed)
    n_codes = len(period_by_code)
    phase01 = rng.uniform(0, 1, size=n_codes)                 # same draws as uniform(0, period)
    period = np.asarray(period_by_code, float)[codes]
    phase = (phase01 * np.asarray(period_by_code, float))[codes]
    silent = np.asarray(silent_by_code, float)[codes]
    t0 = pd.Series(part.sendTime.to_numpy()).groupby(codes).transform("min").to_numpy()
    u = (part.sendTime.to_numpy() - t0 + phase) / period
    seg = np.floor(u).astype(np.int64)
    off = (u - seg) * period
    seg_min = pd.Series(seg).groupby(codes).transform("min").to_numpy()
    keep = ~((seg > seg_min) & (off < silent))
    return keep, codes.astype(np.int64) * 10_000_000 + seg


# --------------------------------------------------------------------------------------------------
# Motion-continuity linker
# --------------------------------------------------------------------------------------------------
class MotionLinker:
    """Causal, message-by-message linker (see module docstring for the corrections)."""

    def __init__(self, gate_base=8.0, gate_rate=4.0, spd_tol=4.0, spd_rate=3.0, min_silence=0.5,
                 max_gap=3.0, cell=50.0):
        self.gb, self.gr, self.st, self.sr = gate_base, gate_rate, spd_tol, spd_rate
        self.min_silence, self.max_gap, self.cell = min_silence, max_gap, cell
        self.R0 = (spd_tol + spd_rate * max_gap) * max_gap + gate_base + gate_rate * max_gap
        self.track_of = {}
        self.cur_p, self.prev_p, self.last_t, self.lx, self.ly = [], [], [], [], []
        self.lvx, self.lvy, self.last_row, self.l_res, self.l_time = [], [], [], [], []
        self.cellkey, self.indexed = [], []
        self.grid = defaultdict(set)
        self.evicted = set()
        self.n_evictions = 0
        self.cells_searched = 0

    def _ck(self, x, y):
        return (math.floor(x / self.cell), math.floor(y / self.cell))

    def _new(self, p, row, t, x, y, vx, vy):
        k = len(self.cur_p)
        self.cur_p.append(p); self.prev_p.append(None); self.last_t.append(t)
        self.lx.append(x); self.ly.append(y); self.lvx.append(vx); self.lvy.append(vy)
        self.last_row.append(row); self.l_res.append(math.nan); self.l_time.append(math.nan)
        ck = self._ck(x, y)
        self.cellkey.append(ck); self.indexed.append(True)
        self.grid[ck].add(k)
        return k

    def _clone(self, k, p):
        """New track for pseudonym p carrying track k's current (i.e. p's own) last state."""
        nk = len(self.cur_p)
        self.cur_p.append(p); self.prev_p.append(None); self.last_t.append(self.last_t[k])
        self.lx.append(self.lx[k]); self.ly.append(self.ly[k]); self.lvx.append(self.lvx[k])
        self.lvy.append(self.lvy[k]); self.last_row.append(self.last_row[k])
        self.l_res.append(math.nan); self.l_time.append(math.nan)
        ck = self.cellkey[k]
        self.cellkey.append(ck); self.indexed.append(True)
        self.grid[ck].add(nk)
        return nk

    def step(self, row, t, p, x, y, vx, vy):
        linked, prev_row, ncand = 0, -1, -1
        k = self.track_of.get(p)
        if k is None:
            sp = math.hypot(vx, vy)
            n = int(math.ceil((self.R0 + sp * self.max_gap) / self.cell))
            cx, cy = self._ck(x, y)
            best, best_r, ncand = -1, math.inf, 0
            last_t, lx, ly, lvx, lvy = self.last_t, self.lx, self.ly, self.lvx, self.lvy
            grid = self.grid
            for dx in range(-n, n + 1):
                for dy in range(-n, n + 1):
                    s = grid.get((cx + dx, cy + dy))
                    if not s:
                        continue
                    self.cells_searched += 1
                    stale = None
                    for c in s:
                        g = t - last_t[c]
                        if g > self.max_gap:
                            if stale is None:
                                stale = []
                            stale.append(c)
                            continue
                        if g < self.min_silence:
                            continue
                        r = math.hypot(x - (lx[c] + lvx[c] * g), y - (ly[c] + lvy[c] * g))
                        if r < self.gb + self.gr * g and \
                                abs(sp - math.hypot(lvx[c], lvy[c])) < self.st + self.sr * g:
                            ncand += 1
                            if r < best_r:
                                best, best_r = c, r
                    if stale:
                        for c in stale:
                            s.discard(c)
                            self.indexed[c] = False
            if best >= 0:
                k = best
                self.prev_p[k] = self.cur_p[k]
                self.cur_p[k] = p
                prev_row = self.last_row[k]
                self.l_res[k], self.l_time[k] = best_r, t
                linked = 1
            else:
                k = self._new(p, row, t, x, y, vx, vy)
            self.track_of[p] = k
        elif self.cur_p[k] != p:
            if self.prev_p[k] == p:
                # the pseudonym that held the track before its latest link is back: the link was wrong
                q = self.cur_p[k]
                nk = self._clone(k, q)
                self.track_of[q] = nk
                self.evicted.add(q)
                self.n_evictions += 1
                self.cur_p[k], self.prev_p[k] = p, None
                self.l_res[k], self.l_time[k] = math.nan, math.nan
            else:
                # an older pseudonym of this track reappears: it continues on a track of its own
                k = self._new(p, row, t, x, y, vx, vy)
                self.track_of[p] = k
        # update the track state with this message
        self.last_t[k], self.lx[k], self.ly[k], self.lvx[k], self.lvy[k] = t, x, y, vx, vy
        self.last_row[k] = row
        ck = self._ck(x, y)
        if ck != self.cellkey[k] or not self.indexed[k]:
            self.grid[self.cellkey[k]].discard(k)
            self.grid[ck].add(k)
            self.cellkey[k] = ck
            self.indexed[k] = True
        lt = self.l_time[k]
        since = math.nan if lt != lt else min(t - lt, 60.0)
        return k, self.l_res[k], since, (1 if p in self.evicted else 0), linked, prev_row, ncand


def time_order(t):
    return np.lexsort((np.arange(len(t)), t))


def link_tracks(t, pid, x, y, vx, vy, **cfg):
    """Runs MotionLinker over a message table in (time, row) order. Returns a dict of arrays."""
    lk = MotionLinker(**{**LINKER_DEFAULT, **cfg})
    n = len(t)
    out = {"track": np.empty(n, np.int64), "resid": np.full(n, np.nan, np.float32),
           "since": np.full(n, np.nan, np.float32), "evicted": np.zeros(n, np.int8),
           "linked": np.zeros(n, np.int8), "prev_row": np.full(n, -1, np.int64),
           "ncand": np.full(n, -1, np.int32)}
    tl, pl, xl, yl = t.tolist(), pid.tolist(), x.tolist(), y.tolist()
    vxl, vyl = vx.tolist(), vy.tolist()
    tr, rs, si, ev, li, pr, nc = ([0] * n for _ in range(7))
    for i in time_order(t).tolist():
        r = lk.step(i, tl[i], pl[i], xl[i], yl[i], vxl[i], vyl[i])
        tr[i], rs[i], si[i], ev[i], li[i], pr[i], nc[i] = r
    out["track"][:] = tr; out["resid"][:] = rs; out["since"][:] = si; out["evicted"][:] = ev
    out["linked"][:] = li; out["prev_row"][:] = pr; out["ncand"][:] = nc
    out["n_evictions"] = lk.n_evictions
    return out


# --------------------------------------------------------------------------------------------------
# Kalman / global-nearest-neighbour linker (eavesdropper baseline and competitor)
# --------------------------------------------------------------------------------------------------
def kf_gnn_link(t, pid, x, y, vx, vy, max_gap=3.0, min_silence=0.5, window=1.0, sig_p=2.0, sig_v=1.0,
                sig_a=2.0, chi2=11.34):
    """Links pseudonym ENDS (last message) to pseudonym STARTS (first message) with a constant-
    velocity Kalman prediction, Mahalanobis gating (3 dof, 99%) and Hungarian assignment of all starts
    falling in the same `window` seconds. Offline: it knows each pseudonym's final message, which
    makes it a strong eavesdropper; as a detector front-end it adds `window` s decision latency."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
    n = len(t)
    o = time_order(t)
    codes, uniq = pd.factorize(pid[o])
    first = np.full(len(uniq), -1, np.int64)
    last = np.full(len(uniq), -1, np.int64)
    rev = np.arange(n)
    first[codes[::-1]] = o[rev[::-1]]
    last[codes] = o
    tf, tl = t[first], t[last]
    starts = np.argsort(tf, kind="stable")
    ends_by_t = np.argsort(tl, kind="stable")
    tl_sorted = tl[ends_by_t]
    link_from = np.full(len(uniq), -1, np.int64)
    cost_of = np.full(len(uniq), np.nan)
    ncand_of = np.zeros(len(uniq), np.int32)
    used_end = np.zeros(len(uniq), bool)
    sp_end = np.hypot(vx[last], vy[last])
    sp_start = np.hypot(vx[first], vy[first])
    w_id = np.floor((tf[starts] - tf[starts[0]]) / window).astype(np.int64) if len(starts) else np.array([])
    bounds = np.flatnonzero(np.r_[True, w_id[1:] != w_id[:-1], True]) if len(starts) else np.array([0])
    vmax = float(np.nanmax(np.r_[sp_end, 0.0])) + 10.0
    for b in range(len(bounds) - 1):
        S = starts[bounds[b]:bounds[b + 1]]
        lo = np.searchsorted(tl_sorted, tf[S].min() - max_gap, "left")
        hi = np.searchsorted(tl_sorted, tf[S].max() - min_silence, "right")
        E = ends_by_t[lo:hi]
        E = E[~used_end[E]]
        if len(E) == 0:
            continue
        reach = vmax * max_gap + 30.0
        tree = cKDTree(np.column_stack([x[last[E]], y[last[E]]]))
        cand = tree.query_ball_point(np.column_stack([x[first[S]], y[first[S]]]), r=reach)
        rows_i, cols_j, costs = [], [], []
        for a, (s, js) in enumerate(zip(S, cand)):
            for j in js:
                e = E[j]
                if e == s:
                    continue
                g = tf[s] - tl[e]
                if g < min_silence or g > max_gap:
                    continue
                le, fs = last[e], first[s]
                px, py = x[le] + vx[le] * g, y[le] + vy[le] * g
                var_p = sig_p ** 2 + (sig_v * g) ** 2 + (0.5 * sig_a * g * g) ** 2
                var_v = sig_v ** 2 + (sig_a * g) ** 2
                d2 = ((x[fs] - px) ** 2 + (y[fs] - py) ** 2) / var_p + (sp_start[s] - sp_end[e]) ** 2 / var_v
                if d2 < chi2:
                    rows_i.append(a); cols_j.append(j); costs.append(d2)
        if not costs:
            continue
        ri, cj = np.array(rows_i), np.array(cols_j)
        for a in np.unique(ri):
            ncand_of[S[a]] = int((ri == a).sum())
        ur, ui = np.unique(ri, return_inverse=True)
        uc, uj = np.unique(cj, return_inverse=True)
        M = np.full((len(ur), len(uc)), 1e6)
        M[ui, uj] = costs
        r_ix, c_ix = linear_sum_assignment(M)
        for a, j in zip(r_ix, c_ix):
            if M[a, j] < chi2:
                s, e = S[ur[a]], E[uc[j]]
                link_from[s] = e
                cost_of[s] = math.sqrt(M[a, j])
                used_end[e] = True
    # chains -> tracks (process starts in time order so the predecessor's root is known)
    root = np.arange(len(uniq))
    for s in starts:
        if link_from[s] >= 0:
            root[s] = root[link_from[s]]
    out = {"track": np.empty(n, np.int64), "resid": np.full(n, np.nan, np.float32),
           "since": np.full(n, np.nan, np.float32), "evicted": np.zeros(n, np.int8),
           "linked": np.zeros(n, np.int8), "prev_row": np.full(n, -1, np.int64),
           "ncand": np.full(n, -1, np.int32), "n_evictions": 0}
    code_row = np.empty(n, np.int64)
    code_row[o] = codes
    out["track"][:] = root[code_row]
    lk = link_from[code_row] >= 0
    out["resid"][lk] = cost_of[code_row[lk]]
    out["since"][lk] = np.minimum(t[lk] - tf[code_row[lk]], 60.0)
    fs = first[link_from >= 0]
    out["linked"][fs] = 1
    out["prev_row"][fs] = last[link_from[link_from >= 0]]
    out["ncand"][first] = ncand_of
    return out


# --------------------------------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------------------------------
def history_features(df: pd.DataFrame, identity: np.ndarray, window: int = 10) -> pd.DataFrame:
    """Per-message + causal history features keyed by `identity` (pseudonym or track).
    Rolling window of the last `window` messages, including the current one."""
    out = df[["sendTime"] + RAW].copy()
    out["_id"] = identity
    out["_row"] = np.arange(len(out))
    out = out.sort_values(["_id", "sendTime", "_row"], kind="stable")
    g = out.groupby("_id", sort=False)
    first = g.cumcount().to_numpy() == 0

    def prev(col):
        return g[col].shift()

    out["spd"] = np.hypot(out.spdx, out.spdy)
    out["acl"] = np.hypot(out.aclx, out.acly)
    dt = out.sendTime - prev("sendTime")
    dx, dy = out.posx - prev("posx"), out.posy - prev("posy")
    safe_dt = dt.where(dt > 1e-6)
    out["dt"] = dt
    out["dpos"] = np.hypot(dx, dy)
    out["v_implied"] = out.dpos / safe_dt
    out["spd_resid"] = out.spd - out.v_implied
    out["vel_err_x"] = out.spdx - dx / safe_dt
    out["vel_err_y"] = out.spdy - dy / safe_dt
    out["acl_err_x"] = out.aclx - (out.spdx - prev("spdx")) / safe_dt
    out["acl_err_y"] = out.acly - (out.spdy - prev("spdy")) / safe_dt
    hn = np.hypot(out.hedx, out.hedy)
    out["hed_disp_cos"] = ((out.hedx * dx + out.hedy * dy) / (hn * out.dpos)).where((out.dpos > 0.5) & (hn > 0))
    out["dhed"] = 1.0 - (out.hedx * prev("hedx") + out.hedy * prev("hedy"))
    same = np.ones(len(out), dtype=bool)
    for c in KIN:
        same &= (out[c] == prev(c)).to_numpy()
    out["same_as_prev"] = np.where(first, np.nan, same.astype(float))
    out["msg_index"] = np.minimum(g.cumcount(), 50).astype("float32")
    out["_absres"] = out.spd_resid.abs()
    roll = {"r_dt_mean": ("dt", "mean"), "r_dpos_mean": ("dpos", "mean"), "r_spd_std": ("spd", "std"),
            "r_resid_absmean": ("_absres", "mean"), "r_resid_std": ("spd_resid", "std"),
            "r_vel_err_x_mean": ("vel_err_x", "mean"), "r_vel_err_y_mean": ("vel_err_y", "mean"),
            "r_vel_err_x_std": ("vel_err_x", "std"), "r_vel_err_y_std": ("vel_err_y", "std"),
            "r_same_frac": ("same_as_prev", "mean")}
    cols = sorted({c for c, _ in roll.values()})
    tmp = out[cols].replace([np.inf, -np.inf], np.nan)
    tmp["_id"] = out["_id"].to_numpy()
    r = tmp.groupby("_id", sort=False)[cols].rolling(window, min_periods=2)
    means, stds = r.mean().reset_index(level=0, drop=True), r.std().reset_index(level=0, drop=True)
    for name, (col, how) in roll.items():
        out[name] = (means if how == "mean" else stds)[col]
    out = out.sort_values("_row")
    feats = ["spd", "acl"] + IDENTITY + PHYS_CTX
    res = out[feats].replace([np.inf, -np.inf], np.nan).astype("float32")
    return res.reset_index(drop=True)


def payload_hash(df: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(df[KIN], index=False).to_numpy()


def cross_identity_features(df: pd.DataFrame, pseudo: np.ndarray, cell: float = 15.0):
    """Exact-copy evidence and identity density, plus the row of the first
    broadcast of each copied payload (used for source diversity)."""
    n = len(df)
    key = payload_hash(df)
    t = df.sendTime.to_numpy()
    o = np.lexsort((np.arange(n), t, key))
    k_s, t_s, p_s, m_s = key[o], t[o], pseudo[o], df.messageID.to_numpy()[o]
    start = np.r_[True, k_s[1:] != k_s[:-1]]
    grp = np.cumsum(start) - 1
    first_idx = np.flatnonzero(start)[grp]
    copy = (p_s != p_s[first_idx]) & (m_s != m_s[first_idx])
    lag = np.where(copy, np.minimum(t_s - t_s[first_idx], 600.0), np.nan)
    copy_other = np.empty(n, np.float32); copy_other[o] = copy
    copy_lag = np.empty(n, np.float32); copy_lag[o] = lag
    src_row = np.full(n, -1, np.int64); src_row[o] = np.where(copy, o[first_idx], -1)

    tb = np.floor(t).astype(np.int64)
    cx = np.floor(df.posx.to_numpy() / cell).astype(np.int64)
    cy = np.floor(df.posy.to_numpy() / cell).astype(np.int64)
    occ = pd.DataFrame({"tb": tb, "cx": cx, "cy": cy, "p": pseudo}).drop_duplicates()
    cnt = occ.groupby(["tb", "cx", "cy"]).size().rename("c").reset_index()
    q = pd.DataFrame({"tb": tb - 1, "cx": cx, "cy": cy, "_r": np.arange(n)})
    total = np.zeros(n, np.float32)
    for ddx in (-1, 0, 1):
        for ddy in (-1, 0, 1):
            qq = q.assign(cx=q.cx + ddx, cy=q.cy + ddy).merge(cnt, on=["tb", "cx", "cy"], how="left")
            total[qq._r.to_numpy()] += qq.c.fillna(0).to_numpy(np.float32)
    feats = pd.DataFrame({"copy_other_id": copy_other, "copy_lag": copy_lag, "n_ids_nearby": total})
    return feats, src_row, key


def near_copy_features(df: pd.DataFrame, pseudo: np.ndarray, q_pos: float = 1.0, q_vel: float = 0.5,
                       max_lag: float = 600.0):
    """near_lag: seconds since the most recent message from a DIFFERENT pseudonym whose position and
    velocity fall in the same quantisation cell (two grids offset by half a cell, minimum taken).
    Returns (near_lag, row of that message)."""
    n = len(df)
    t = df.sendTime.to_numpy()
    x, y = df.posx.to_numpy(np.float64), df.posy.to_numpy(np.float64)
    vx, vy = df.spdx.to_numpy(np.float64), df.spdy.to_numpy(np.float64)
    rows = np.arange(n)
    best = np.full(n, np.inf)
    best_row = np.full(n, -1, np.int64)
    for off in (0.0, 0.5):
        kx = np.floor(x / q_pos + off).astype(np.int64)
        ky = np.floor(y / q_pos + off).astype(np.int64)
        kvx = np.floor(vx / q_vel + off).astype(np.int64)
        kvy = np.floor(vy / q_vel + off).astype(np.int64)
        o = np.lexsort((rows, t, kvy, kvx, ky, kx))
        ks = [k[o] for k in (kx, ky, kvx, kvy)]
        newg = np.r_[True, np.any([k[1:] != k[:-1] for k in ks], axis=0)]
        p_s = pseudo[o]
        newrun = newg | np.r_[True, p_s[1:] != p_s[:-1]]
        idx = np.arange(n)
        gs = np.maximum.accumulate(np.where(newg, idx, 0))
        rs = np.maximum.accumulate(np.where(newrun, idx, 0))
        pd_ = rs - 1
        valid = pd_ >= gs
        lag = np.full(n, np.inf)
        lag[valid] = t[o][valid] - t[o][pd_[valid]]
        lag_r = np.empty(n); lag_r[o] = lag
        src = np.full(n, -1, np.int64); src[o[valid]] = o[pd_[valid]]
        better = lag_r < best
        best[better] = lag_r[better]
        best_row[better] = src[better]
    best[best > max_lag] = np.inf
    near = np.where(np.isfinite(best), best, np.nan).astype(np.float32)
    best_row[~np.isfinite(best)] = -1
    return near, best_row


def _group_starts(key_sorted):
    n = len(key_sorted)
    idx = np.arange(n)
    newg = np.r_[True, key_sorted[1:] != key_sorted[:-1]]
    return np.maximum.accumulate(np.where(newg, idx, 0))


def _roll_mean(vals, gs, W):
    """Mean of the last W values (incl. current) within each group; vals sorted by group then time."""
    v = np.nan_to_num(vals.astype(np.float64))
    cs = np.r_[0.0, np.cumsum(v)]
    idx = np.arange(len(v))
    lo = np.maximum(gs, idx - W + 1)
    return ((cs[idx + 1] - cs[lo]) / (idx + 1 - lo)).astype(np.float32)


def track_replay_features(df, key, cross, src_row, near_lag, near_row, phash, W: int = 10):
    """Track-level replay evidence keyed by `key` (track or pseudonym)."""
    n = len(df)
    t = df.sendTime.to_numpy()
    rows = np.arange(n)
    # copy_self: same payload already sent earlier on the same identity
    o = np.lexsort((rows, t, phash, key))
    ks, hs, ts = key[o], phash[o], t[o]
    newg = np.r_[True, (ks[1:] != ks[:-1]) | (hs[1:] != hs[:-1])]
    gstart = np.maximum.accumulate(np.where(newg, np.arange(n), 0))
    selfc = ~newg
    self_lag = np.where(selfc, np.minimum(ts - ts[gstart], 600.0), np.nan)
    copy_self = np.empty(n, np.float32); copy_self[o] = selfc
    s_lag = np.empty(n, np.float32); s_lag[o] = self_lag
    # source identity of copies: exact copy source, else near copy within 3 s
    near3 = (np.nan_to_num(near_lag, nan=np.inf) <= 3.0)
    src = np.full(n, -1, np.int64)
    ex = src_row >= 0
    src[ex] = key[src_row[ex]]
    nr = (~ex) & near3 & (near_row >= 0)
    src[nr] = key[near_row[nr]]
    # rolling statistics over the identity, in time order
    o2 = np.lexsort((rows, t, key))
    gs = _group_starts(key[o2])
    res = {}
    for name, v in (("r_copy_frac", cross["copy_other_id"].to_numpy()), ("r_self_frac", copy_self),
                    ("r_near_frac", near3.astype(np.float32)),
                    ("r_nids_mean", cross["n_ids_nearby"].to_numpy())):
        r = np.empty(n, np.float32); r[o2] = _roll_mean(v[o2], gs, W); res[name] = r
    # distinct sources among the last W messages
    s2 = src[o2]
    idx = np.arange(n)
    # next occurrence of the same source within the same identity
    o3 = np.lexsort((idx, s2, gs))
    nxt = np.full(n, n + 10, np.int64)
    same = (gs[o3][1:] == gs[o3][:-1]) & (s2[o3][1:] == s2[o3][:-1])
    nxt[o3[:-1][same]] = o3[1:][same]
    cnt = np.zeros(n, np.int32)
    for j in range(W):
        k = idx - j
        ok = k >= gs
        kk = np.where(ok, k, 0)
        cnt += (ok & (s2[kk] >= 0) & (nxt[kk] > idx)).astype(np.int32)
    div = np.empty(n, np.float32); div[o2] = cnt
    res["r_src_div"] = div
    return pd.DataFrame({"copy_self": copy_self, "self_lag": s_lag, **res})[XC]


def build_table(part: pd.DataFrame, pseudo: np.ndarray, family: str, road: RoadMap | None,
                linker_cfg: dict | None = None, window: int = 10, kf_cfg: dict | None = None,
                cross_cell: float = 15.0, light: bool = False) -> pd.DataFrame:
    """Feature table for a message table `part` (already filtered by the policy) whose observable
    pseudonyms are `pseudo`. family: 'pseudo' (history per pseudonym), 'track' (MotionLinker) or
    'kf' (Kalman/GNN linker). light=True (pseudo family only) computes just the published features."""
    part = part.reset_index(drop=True)
    pseudo = np.asarray(pseudo, np.int64)
    base = part[["sender", TARGET, "sendTime", "messageID"] + RAW].reset_index(drop=True)
    args = (part.sendTime.to_numpy(), pseudo, part.posx.to_numpy(np.float64), part.posy.to_numpy(np.float64),
            part.spdx.to_numpy(np.float64), part.spdy.to_numpy(np.float64))
    if family == "pseudo":
        key = pseudo
        meta = pd.DataFrame({"_track": pseudo, "_pseudo": pseudo})
        link = None
    else:
        L = link_tracks(*args, **(linker_cfg or {})) if family == "track" else kf_gnn_link(*args, **(kf_cfg or {}))
        key = L["track"]
        link = pd.DataFrame({"link_resid": L["resid"], "since_link": L["since"],
                             "evicted": L["evicted"].astype(np.float32)})
        pr = L["prev_row"]
        okp = pr >= 0
        mids = part.messageID.to_numpy()
        snd = part.sender.to_numpy()
        meta = pd.DataFrame({"_track": L["track"], "_pseudo": pseudo, "_linked": L["linked"],
                             "_prev_row": pr, "_ncand": L["ncand"],
                             "_prev_mid": np.where(okp, mids[np.maximum(pr, 0)], -1),
                             "_prev_sender": np.where(okp, snd[np.maximum(pr, 0)], -1)})
    hist = history_features(part, key, window)
    parts = [base, hist]
    if light and family == "pseudo":
        parts.append(pd.DataFrame(np.nan, index=base.index, columns=CROSS + NEAR + XC, dtype=np.float32))
    else:
        cross, src_row, phash = cross_identity_features(part, pseudo, cross_cell)
        near_lag, near_row = near_copy_features(part, pseudo)
        xc = track_replay_features(part, key, cross, src_row, near_lag, near_row, phash)
        parts += [cross, pd.DataFrame({"near_lag": near_lag}), xc]
    if link is not None:
        parts.append(link)
    parts.append(meta)
    out = pd.concat(parts, axis=1)
    out["road_dist"] = road.distance(out.posx.to_numpy(), out.posy.to_numpy()) if road is not None else np.nan
    return out


# --------------------------------------------------------------------------------------------------
# The broadcast channel: every vehicle's messages, as a receiver hears them
# --------------------------------------------------------------------------------------------------
SAVE_POLICIES = {"none", "60", "60s10", "mix"}
_MEMO: "dict" = {}


def augment_replay_noise(df: pd.DataFrame, split: np.ndarray, seed: int = 11, share: float = 0.5,
                         max_sigma: float = 1.0) -> pd.DataFrame:
    """Replay-noise augmentation of the TRAINING and VALIDATION vehicles only: a share of the
    replay-class messages get Gaussian noise (position sigma ~ U(0, max_sigma) m, speed sigma/2,
    acceleration sigma/5). Test vehicles are never modified."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    m = d[TARGET].isin(REPLAY_CLASSES).to_numpy() & np.isin(split, ["train", "val"]) & (rng.random(len(d)) < share)
    k = int(m.sum())
    sig = rng.uniform(0, max_sigma, k)
    for c, div in (("posx", 1), ("posy", 1), ("spdx", 2), ("spdy", 2), ("aclx", 5), ("acly", 5)):
        d.loc[m, c] = d.loc[m, c].to_numpy() + (rng.normal(0, 1, k) * sig / div).astype(np.float32)
    return d


def channel(ctx: "Ctx", policy: str, aug: bool = False):
    """All messages of all vehicles under a pseudonym policy. Returns (messages, observable pseudonym,
    partition label per message). Features are computed on this channel; partitions only decide which
    labelled messages are used for fitting, selection and testing."""
    df = ctx.df
    if aug:
        df = augment_replay_noise(df, ctx.split)
    keep, pseudo = apply_policy(df, policy, ctx.a.seed)
    return df[keep].reset_index(drop=True), pseudo[keep], ctx.split[keep]


def get_full_table(ctx: "Ctx", policy: str, family: str, linker_cfg: dict | None = None, window: int = 10,
                   kf_cfg: dict | None = None, aug: bool = False, save: bool | None = None,
                   light: bool = False, cross_cell: float = 15.0) -> pd.DataFrame:
    cfg = {"policy": policy, "family": family, "linker": {**LINKER_DEFAULT, **(linker_cfg or {})}
           if family == "track" else None, "kf": {**(kf_cfg or {})} if family == "kf" else None,
           "window": window, "aug": aug, "light": light, "cross_cell": cross_cell, "v": 3}
    key = short_hash(cfg)
    if key in _MEMO:
        return _MEMO[key]
    f = ctx.cache / f"full_{policy}_{family}{'_aug' if aug else ''}_{key}.pkl"
    if f.exists():
        tab = pd.read_pickle(f)
    else:
        log(f"Features (all vehicles): policy={policy}, {family}-keyed{', replay-noise augmented' if aug else ''} ...")
        t0 = time.time()
        part, pseudo, split = channel(ctx, policy, aug)
        tab = build_table(part, pseudo, family, ctx.road, linker_cfg, window, kf_cfg, cross_cell, light)
        tab["_split"] = split
        if save is None:
            save = policy in SAVE_POLICIES and window == 10 and not light and cross_cell == 15.0 and \
                (family == "pseudo" or (family == "track" and not linker_cfg) or (family == "kf" and not kf_cfg))
        if save:
            save_pickle(tab, f)
        log(f"  {len(tab):,} messages in {(time.time() - t0) / 60:.1f} min")
    while len(_MEMO) >= 2:
        _MEMO.pop(next(iter(_MEMO)))
    _MEMO[key] = tab
    return tab


def get_table(ctx: "Ctx", part_name: str, policy: str, family: str, linker_cfg: dict | None = None,
              window: int = 10, kf_cfg: dict | None = None, aug: bool = False, save: bool | None = None,
              light: bool = False, road: RoadMap | None = None, mask: np.ndarray | None = None,
              cross_cell: float = 15.0) -> pd.DataFrame:
    """Messages of one partition ('train', 'val', 'test' or 'all') with features computed on the full
    channel. `mask` (over the full table) further restricts the rows; `road` recomputes road_dist."""
    full = get_full_table(ctx, policy, family, linker_cfg, window, kf_cfg, aug, save, light, cross_cell)
    sel = np.ones(len(full), bool) if part_name == "all" else (full._split.to_numpy() == part_name)
    if mask is not None:
        sel &= mask
    t = full[sel].reset_index(drop=True)
    if road is not None:
        t["road_dist"] = road.distance(t.posx.to_numpy(), t.posy.to_numpy())
    return t


def channel_links(ctx: "Ctx", policy: str, kind: str = "track", cfg: dict | None = None) -> pd.DataFrame:
    """Linking only (no features) on the full channel, for the privacy analysis."""
    part, pseudo, split = channel(ctx, policy)
    args = (part.sendTime.to_numpy(), pseudo, part.posx.to_numpy(np.float64), part.posy.to_numpy(np.float64),
            part.spdx.to_numpy(np.float64), part.spdy.to_numpy(np.float64))
    L = link_tracks(*args, **(cfg or {})) if kind == "track" else kf_gnn_link(*args, **(cfg or {}))
    return pd.DataFrame({"sender": part.sender.to_numpy(), TARGET: part[TARGET].to_numpy(),
                         "sendTime": part.sendTime.to_numpy(), "messageID": part.messageID.to_numpy(),
                         "_pseudo": pseudo, "_track": L["track"], "_linked": L["linked"], "_prev_row": L["prev_row"],
                         "_ncand": L["ncand"], "_split": split})


# --------------------------------------------------------------------------------------------------
# Privacy metrics (predecessor-based)
# --------------------------------------------------------------------------------------------------
def privacy_metrics(d: pd.DataFrame, eval_mask: np.ndarray | None = None) -> dict:
    """d: full-channel table of a track/kf family (sender, class, sendTime, _pseudo, _track, _linked,
    _prev_row, _ncand; rows are positions 0..n-1). Only honest vehicles selected by eval_mask (e.g. the
    test vehicles) are scored, but every vehicle on the channel competes for the links."""
    n = len(d)
    ev = np.ones(n, bool) if eval_mask is None else np.asarray(eval_mask, bool)
    sender = d.sender.to_numpy()
    cls = d[TARGET].to_numpy()
    t = d.sendTime.to_numpy()
    pseudo = d._pseudo.to_numpy()
    linked = d._linked.to_numpy() == 1
    prev = d._prev_row.to_numpy()
    ncand = d._ncand.to_numpy()
    o = np.lexsort((np.arange(n), t, pseudo))
    ps = pseudo[o]
    newp = np.r_[True, ps[1:] != ps[:-1]]
    endp = np.r_[ps[1:] != ps[:-1], True]
    P = pd.DataFrame({"pseudo": ps[newp], "first": o[newp], "last": o[endp]})
    P["sender"] = sender[P["first"]]
    P["cls"] = cls[P["first"]]
    P["ev"] = ev[P["first"]]
    P["tf"], P["tl"] = t[P["first"]], t[P["last"]]
    G = P[(P.cls == 0) & P.ev].sort_values(["sender", "tf"], kind="stable").reset_index(drop=True)
    G["is_change"] = G.groupby("sender").cumcount() > 0
    G["pred_last"] = G.groupby("sender")["last"].shift().fillna(-1).astype(np.int64)
    ch = G[G.is_change].copy()
    f = ch["first"].to_numpy()
    ch["linked"] = linked[f]
    pr = prev[f]
    ch["strict"] = ch.linked & (pr == ch.pred_last.to_numpy())
    ch["same_vehicle"] = ch.linked & (pr >= 0) & (sender[np.maximum(pr, 0)] == ch.sender.to_numpy())
    ch["wrong"] = ch.linked & ~ch.same_vehicle
    ch["ncand"] = ncand[f]
    res = {"genuine_changes": int(len(ch)), "vehicles_on_channel": int(len(np.unique(sender)))}
    if len(ch):
        res.update({
            "immediate_link_accuracy_pct": 100 * ch.strict.mean(),
            "linked_to_other_vehicle_pct": 100 * ch.wrong.mean(),
            "unlinked_pct": 100 * (~ch.linked).mean(),
        })
        if (ch.ncand >= 0).any():                       # linkers that report their candidate sets
            res.update({"anonymity_set_mean": float(ch.ncand.clip(lower=0).mean()),
                        "anonymity_set_median": float(ch.ncand.clip(lower=0).median()),
                        "unique_candidate_pct": 100 * float((ch.ncand == 1).mean()),
                        "no_candidate_pct": 100 * float((ch.ncand <= 0).mean())})
    L = np.flatnonzero(linked & ev)
    if len(L):
        okv = (prev[L] >= 0) & (sender[np.maximum(prev[L], 0)] == sender[L])
        res["links_made"] = int(len(L))
        res["link_precision_pct"] = 100 * float(okv.mean())
        gl = cls[L] == 0
        res["genuine_link_precision_pct"] = 100 * float(okv[gl].mean()) if gl.any() else np.nan
    tr = d._track.to_numpy()
    o2 = np.lexsort((np.arange(n), t, tr))
    same_tr = tr[o2][1:] == tr[o2][:-1]
    sw = same_tr & (sender[o2][1:] != sender[o2][:-1]) & ev[o2][1:]
    res["identity_switches"] = int(sw.sum())
    res["identity_switches_per_100_links"] = 100 * sw.sum() / max(len(L), 1)
    if len(ch):
        G["ok"] = False
        G.loc[ch.index, "ok"] = ch.strict.to_numpy()
        rows = []
        for s, g in G.groupby("sender", sort=False):
            if len(g) < 2:
                continue
            tf_, tl_, ok = g.tf.to_numpy(), g.tl.to_numpy(), g.ok.to_numpy()
            seg_start, best = 0, 0.0
            for j in range(1, len(g) + 1):
                if j == len(g) or not ok[j]:
                    best = max(best, tl_[j - 1] - tf_[seg_start])
                    seg_start = j
            trip = tl_[-1] - tf_[0]
            rows.append((best, trip, bool(ok[1:].all())))
        if rows:
            R = np.array(rows, dtype=float)
            res["vehicles_with_changes"] = len(rows)
            res["fully_reconstructed_trips_pct"] = 100 * R[:, 2].mean()
            res["longest_tracked_s_mean"] = float(R[:, 0].mean())
            res["tracked_share_of_trip_pct"] = 100 * float(np.mean(R[:, 0] / np.maximum(R[:, 1], 1e-9)))
    return res


# --------------------------------------------------------------------------------------------------
# Training and prediction
# --------------------------------------------------------------------------------------------------
def xgb_params(overrides: dict | None = None, seed: int = 42) -> dict:
    p = dict(PUBLISHED_XGB)
    p.update(overrides or {})
    p["seed"] = seed
    return p


def train_xgb(name, tr, va, cols, cache, params, max_rounds=MAX_ROUNDS, patience=PATIENCE):
    """Resumable XGBoost training (model saved every CHUNK rounds); early stopping on validation
    log-loss with `patience` rounds."""
    import xgboost as xgb
    fm, fh = cache / f"model_{name}.ubj", cache / f"model_{name}_history.json"
    hist = json.loads(fh.read_text()) if fh.exists() else {"val_mlogloss": [], "done": False}
    if hist.get("done") and fm.exists():
        b = xgb.Booster(); b.load_model(fm)
        return b, hist["best_iteration"]
    if tr is None:
        raise RuntimeError(f"Model {name} has not been trained yet; run the script that trains it.")
    log(f"Training {name}: {len(tr):,} messages, {len(cols)} features, params {params.get('eta')}/"
        f"{params.get('max_depth')}" + (f" (resuming at round {len(hist['val_mlogloss'])})" if hist["val_mlogloss"] else ""))
    dtr = xgb.QuantileDMatrix(tr[cols], label=tr[TARGET].to_numpy(), max_bin=256)
    dva = xgb.DMatrix(va[cols], label=va[TARGET].to_numpy())
    booster = None
    if fm.exists() and hist["val_mlogloss"]:
        booster = xgb.Booster(); booster.load_model(fm)
    t0 = time.time()
    while True:
        losses = hist["val_mlogloss"]
        done_rounds = len(losses)
        best = int(np.argmin(losses)) if losses else 0
        if done_rounds >= max_rounds or (losses and done_rounds - 1 - best >= patience):
            break
        er = {}
        nr = min(CHUNK, max_rounds - done_rounds)
        booster = xgb.train(params, dtr, num_boost_round=nr, evals=[(dva, "val")], evals_result=er,
                            xgb_model=booster, verbose_eval=False)
        hist["val_mlogloss"] += [float(v) for v in er["val"]["mlogloss"]]
        tmp = fm.with_suffix(".tmp.ubj")
        booster.save_model(tmp); tmp.replace(fm)
        hist["params"] = {k: v for k, v in params.items()}
        hist["features"] = list(cols)
        fh.write_text(json.dumps(hist))
        log(f"  {name}: round {len(hist['val_mlogloss'])}, val mlogloss {hist['val_mlogloss'][-1]:.5f} "
            f"({(time.time() - t0) / 60:.1f} min)")
    hist["best_iteration"] = int(np.argmin(hist["val_mlogloss"]))
    hist["done"] = True
    hist["train_minutes"] = hist.get("train_minutes", 0) + (time.time() - t0) / 60
    fh.write_text(json.dumps(hist))
    log(f"  {name}: best iteration {hist['best_iteration'] + 1}")
    return booster, hist["best_iteration"]


def selection(out: Path) -> dict:
    f = out / "R02_tuning_selection.json"
    if not f.exists():
        raise SystemExit("Run exp02_policy_experiment.py first (tuning selection not found).")
    return json.loads(f.read_text())


def resolve_model(out: Path, model: str) -> str:
    """Logical model name -> file name (B_M and X_M are the selected tuning runs)."""
    if model in ("B_M", "X_M"):
        return f"{model}_t{selection(out)[model[0]]}"
    return model


def tuned_params(out: Path, letter: str, seed: int = 42, **extra) -> dict:
    p = xgb_params(TUNING_GRID[selection(out)[letter]], seed)
    p.update(extra)
    return p


def acc_windows(out: Path) -> dict:
    f = out / "R03_accumulation_selection.json"
    return json.loads(f.read_text()) if f.exists() else {"pseudo": 1, "track": 1, "kf": 1}


def load_model(out: Path, model: str):
    """Returns (booster, best_iteration, feature columns) of a trained model."""
    name = resolve_model(out, model)
    cache = out / "cache"
    b, it = train_xgb(name, None, None, None, cache, {})
    return b, it, model_features(cache, name)


def model_features(cache: Path, name: str):
    return json.loads((cache / f"model_{name}_history.json").read_text())["features"]


def predict_proba(booster, best_it, X) -> np.ndarray:
    import xgboost as xgb
    return booster.predict(xgb.DMatrix(X), iteration_range=(0, best_it + 1)).astype(np.float32)


def accumulate(proba: np.ndarray, key: np.ndarray, t: np.ndarray, W: int) -> np.ndarray:
    """Causal evidence accumulation: mean log-probability over the last W messages of the same
    identity (including the current one). W = 1 returns the per-message decision."""
    if W <= 1:
        return proba.argmax(1).astype(np.int8)
    n = len(key)
    o = np.lexsort((np.arange(n), t, key))
    gs = _group_starts(key[o])
    lp = np.log(np.clip(proba[o], 1e-6, 1.0)).astype(np.float64)
    cs = np.vstack([np.zeros((1, lp.shape[1])), np.cumsum(lp, axis=0)])
    idx = np.arange(n)
    lo = np.maximum(gs, idx - W + 1)
    m = (cs[idx + 1] - cs[lo])
    pred = np.empty(n, np.int8)
    pred[o] = m.argmax(1)
    return pred


# --------------------------------------------------------------------------------------------------
# Metrics and statistics
# --------------------------------------------------------------------------------------------------
def metrics(y, p, sender=None) -> dict:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                                 precision_score, recall_score)
    labels = list(range(N_CLASSES))
    present = np.isin(labels, np.unique(y))
    per = f1_score(y, p, labels=labels, average=None, zero_division=0)
    gen = y == 0
    out = {
        "accuracy": accuracy_score(y, p), "balanced_acc": balanced_accuracy_score(y, p),
        "macro_f1": f1_score(y, p, labels=np.array(labels)[present], average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y, p), "binary_f1": f1_score(y != 0, p != 0, zero_division=0),
        "binary_precision": precision_score(y != 0, p != 0, zero_division=0),
        "binary_recall": recall_score(y != 0, p != 0, zero_division=0),
        "genuine_false_alarm_pct": 100 * float((p[gen] != 0).mean()) if gen.any() else np.nan,
        "sybil_mean_f1": float(np.mean([per[c] for c in SYBIL if present[c]])) if present[SYBIL].any() else np.nan,
        **{f"f1_c{c}": float(per[c]) if present[c] else np.nan for c in labels},
    }
    if sender is not None:
        veh = pd.DataFrame({"s": sender, "y": y, "p": p}).groupby("s").agg(
            y=("y", "first"), p=("p", lambda v: np.bincount(v, minlength=N_CLASSES).argmax()))
        out["vehicle_macro_f1"] = f1_score(veh.y, veh.p, average="macro", zero_division=0)
    return out


def vehicle_confusions(y, p, veh_idx, n_veh):
    flat = veh_idx.astype(np.int64) * N_CLASSES * N_CLASSES + y.astype(np.int64) * N_CLASSES + p.astype(np.int64)
    return np.bincount(flat, minlength=n_veh * N_CLASSES * N_CLASSES).reshape(n_veh, N_CLASSES * N_CLASSES).astype(np.float64)


def confusion_metrics(C):
    """C: (B, N_CLASSES, N_CLASSES) confusion matrices (rows = true). Returns dict of (B,) or (B, N_CLASSES) arrays."""
    tp = np.einsum("bii->bi", C)
    true_s, pred_s = C.sum(2), C.sum(1)
    total = C.sum((1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(true_s + pred_s > 0, 2 * tp / (true_s + pred_s), 0.0)
        rec = np.where(true_s > 0, tp / true_s, np.nan)
        prec = np.where(pred_s > 0, tp / pred_s, np.nan)
        present = true_s > 0
        macro = (f1 * present).sum(1) / present.sum(1)
        c = tp.sum(1)
        mcc = (c * total - (pred_s * true_s).sum(1)) / np.sqrt(
            (total ** 2 - (pred_s ** 2).sum(1)) * (total ** 2 - (true_s ** 2).sum(1)))
        att_true = true_s[:, 1:].sum(1)
        att_pred = pred_s[:, 1:].sum(1)
        att_tp = C[:, 1:, 1:].sum((1, 2))
        bin_f1 = 2 * att_tp / (att_true + att_pred)
        syb = present[:, SYBIL]
        return {"macro_f1": macro, "sybil_mean_f1": (f1[:, SYBIL] * syb).sum(1) / np.maximum(syb.sum(1), 1),
                "genuine_false_alarm_pct": 100 * (true_s[:, 0] - tp[:, 0]) / true_s[:, 0],
                "accuracy": c / total, "balanced_acc": np.nanmean(rec, 1), "mcc": mcc,
                "binary_f1": bin_f1, "_f1": f1, "_prec": prec, "_rec": rec}


def resample_weights(veh_class, B, seed):
    rng = np.random.default_rng(seed)
    W = np.zeros((B, len(veh_class)), np.float64)
    for c in np.unique(veh_class):
        idx = np.flatnonzero(veh_class == c)
        draws = rng.integers(0, len(idx), size=(B, len(idx)))
        for b in range(B):
            W[b] += np.bincount(idx[draws[b]], minlength=len(veh_class))
    return W


class Setting:
    """Paired vehicle bootstrap for one test condition: same resamples for every model."""

    def __init__(self, y, sender, B, seed):
        self.y = np.asarray(y)
        vehs, self.vidx = np.unique(sender, return_inverse=True)
        vcls = pd.Series(self.y).groupby(self.vidx).first().to_numpy()
        self.n_veh = len(vehs)
        self.W = resample_weights(vcls, B, seed)
        self.M = {}

    def add(self, model, pred):
        self.M[model] = vehicle_confusions(self.y, np.asarray(pred), self.vidx, self.n_veh)

    def point(self, model):
        return {k: v[0] for k, v in confusion_metrics(self.M[model].sum(0).reshape(1, N_CLASSES, N_CLASSES)).items()}

    def boot(self, model):
        return confusion_metrics((self.W @ self.M[model]).reshape(-1, N_CLASSES, N_CLASSES))


def paired_test(st: Setting, m1: str, m2: str, metric: str):
    """Paired vehicle-bootstrap comparison. p_value: two-sided normal approximation using the
    bootstrap standard error (not limited by the number of resamples, so it can be Holm-adjusted
    across many comparisons); p_percentile: the bootstrap sign proportion (resolution 1/B)."""
    from math import erfc, sqrt
    b1, b2 = st.boot(m1)[metric], st.boot(m2)[metric]
    d = b1 - b2
    B = len(d)
    p_pct = min(max(2 * min(np.mean(d <= 0), np.mean(d >= 0)), 1.0 / B), 1.0)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    diff = st.point(m1)[metric] - st.point(m2)[metric]
    sd = float(np.nanstd(d, ddof=1))
    p = erfc(abs(diff) / sd / sqrt(2)) if sd > 0 else (0.0 if diff != 0 else 1.0)
    return {"difference": float(diff), "ci_low": float(lo), "ci_high": float(hi), "p_value": float(p),
            "p_percentile": float(p_pct), "p_percentile_at_resolution_limit": bool(p_pct <= 1.0 / B + 1e-12),
            "boot_sd": sd}


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    m = len(p)
    o = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


# --------------------------------------------------------------------------------------------------
# Environment record
# --------------------------------------------------------------------------------------------------
def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
           "processor": platform.processor(), "cpu_count": os.cpu_count()}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "xgboost", "matplotlib", "torch"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None
    try:
        import psutil
        env["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:
        pass
    return env


def write_json(obj, f: Path):
    f.write_text(json.dumps(obj, indent=2, default=str))
