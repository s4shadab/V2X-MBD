"""
nn_models.py - neural detector families used by the shortcut audit (exp16)
==========================================================================

Two detector families that differ from the gradient-boosted pipeline:

  GRU  sequence model over the last K messages of the same identity (pseudonym or linker track), as in
       detectors that classify consecutive BSMs or embed message sequences. Each step carries the
       kinematic content of a message, its position relative to the current message and its age.
  CHK  plausibility-check detector: the standard misbehavior-detection checks (speed and position
       plausibility, position, speed and heading consistency, beacon frequency, frozen data, sudden
       appearance) computed per message and combined by a multilayer perceptron.

Both are built in two forms:
  as published  identity = pseudonym, inputs = messages or checks only
  with remedy   identity = motion-continuity track, inputs + cross-identity evidence + linking features
The training data (released traces, mixed-policy fleet or receiver views) is chosen by the caller.

Training is resumable: a checkpoint is written after every epoch.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import core as C

K_SEQ = 10
SEQ_RAW = [c for c in C.RAW if not c.startswith("pos")] + ["posx_n", "posy_n"]   # content without absolute position
STATIC = C.CROSS + C.LINK                                                         # remedy inputs
CHECKS = ["c_speed", "c_accel", "c_road", "c_pos_jump", "c_pos_speed", "c_speed_cons", "c_beacon",
          "c_heading", "c_heading_change", "c_frozen", "c_frozen_frac", "c_sudden"]


# ------------------------------------------------------------------------------------------ inputs
def slog(x):
    x = np.asarray(x, np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


def check_table(tab: pd.DataFrame) -> pd.DataFrame:
    """Plausibility checks of one message against the previous message of the same identity."""
    dt = tab["dt"].to_numpy(np.float64)
    return pd.DataFrame({
        "c_speed": tab["spd"].to_numpy(),                                  # speed plausibility
        "c_accel": tab["acl"].to_numpy(),                                  # acceleration plausibility
        "c_road": tab["road_dist"].to_numpy(),                             # position plausibility (off road)
        "c_pos_jump": tab["v_implied"].to_numpy(),                         # position consistency
        "c_pos_speed": np.abs(tab["spd_resid"].to_numpy()),                # position-speed consistency
        "c_speed_cons": np.hypot(tab["acl_err_x"].to_numpy(), tab["acl_err_y"].to_numpy()),  # speed consistency
        "c_beacon": dt,                                                    # beacon frequency
        "c_heading": tab["hed_disp_cos"].to_numpy(),                       # position-heading consistency
        "c_heading_change": tab["dhed"].to_numpy(),
        "c_frozen": tab["same_as_prev"].to_numpy(),                        # frozen content
        "c_frozen_frac": tab["r_same_frac"].to_numpy(),
        "c_sudden": (tab["msg_index"].to_numpy() == 0).astype(np.float32),  # sudden appearance (new identity)
    }).replace([np.inf, -np.inf], np.nan).astype(np.float32)


class Scaler:
    """Signed-log transform, then standardisation; NaN -> 0 with an indicator column."""

    def __init__(self, X: np.ndarray | None = None, state: dict | None = None):
        if state is not None:
            self.mu, self.sd, self.nan_cols = (np.array(state["mu"]), np.array(state["sd"]),
                                               np.array(state["nan_cols"], dtype=np.int64))
            return
        Z = slog(X)
        self.mu = np.nanmean(Z, 0)
        self.sd = np.nanstd(Z, 0)
        self.mu = np.nan_to_num(self.mu)
        self.sd = np.where(np.nan_to_num(self.sd) > 1e-6, np.nan_to_num(self.sd), 1.0)
        self.nan_cols = np.flatnonzero(np.isnan(X).any(0))

    def state(self):
        return {"mu": self.mu.tolist(), "sd": self.sd.tolist(), "nan_cols": self.nan_cols.tolist()}

    def __call__(self, X):
        Z = (slog(X) - self.mu) / self.sd
        nanm = np.isnan(Z)
        Z = np.clip(np.nan_to_num(Z), -8, 8)
        return np.hstack([Z, nanm[:, self.nan_cols]]).astype(np.float32)


def identity_key(tab: pd.DataFrame) -> np.ndarray:
    """Identity used for sequences: the table's _track (pseudonym for pseudonym-keyed tables), made
    unique per receiver when the table holds several receivers."""
    if "_rx" in tab.columns:
        return pd.DataFrame({"r": tab["_rx"].to_numpy(), "k": tab["_track"].to_numpy()}).groupby(
            ["r", "k"], sort=False).ngroup().to_numpy(np.int64)
    return tab["_track"].to_numpy(np.int64)


def prev_index(key: np.ndarray, t: np.ndarray, K: int = K_SEQ) -> np.ndarray:
    """(n, K) row indices of the last K messages of the same identity, oldest first, current last;
    -1 where the identity has fewer messages."""
    n = len(key)
    o = np.lexsort((np.arange(n), t, key))
    gs = C._group_starts(key[o])
    pos = np.arange(n)
    Ps = np.full((n, K), -1, np.int64)
    for k in range(K):
        q = pos - k
        Ps[:, K - 1 - k] = np.where(q >= gs, o[np.maximum(q, 0)], -1)
    P = np.empty_like(Ps)
    P[o] = Ps
    return P


class SeqSource:
    """Builds GRU input batches from a feature table without materialising all sequences."""

    def __init__(self, tab: pd.DataFrame, static: bool):
        self.raw = tab[SEQ_RAW].to_numpy(np.float32)
        self.px, self.py = tab.posx.to_numpy(np.float64), tab.posy.to_numpy(np.float64)
        self.t = tab.sendTime.to_numpy(np.float64)
        self.P = prev_index(identity_key(tab), self.t)
        self.st = tab[STATIC].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32) if static else None
        self.n = len(tab)

    def steps(self, rows):
        P = self.P[rows]                                    # (b, K)
        ok = P >= 0
        Pi = np.where(ok, P, rows[:, None])
        f = self.raw[Pi]                                    # (b, K, d)
        rel = np.stack([self.px[Pi] - self.px[rows, None], self.py[Pi] - self.py[rows, None],
                        self.t[rows, None] - self.t[Pi]], -1)
        X = np.concatenate([slog(f), slog(rel), ok[..., None]], -1).astype(np.float32)
        X[~ok] = 0.0
        return X

    def static(self, rows):
        return None if self.st is None else self.st[rows]


# ------------------------------------------------------------------------------------------ networks
def _torch():
    import torch
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    return torch


def make_net(kind: str, d_in: int, d_static: int):
    torch = _torch()
    nn = torch.nn

    class GRUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(d_in)
            self.gru = nn.GRU(d_in, 128, batch_first=True)
            self.head = nn.Sequential(nn.Linear(128 + d_static, 64), nn.ReLU(), nn.Linear(64, C.N_CLASSES))

        def forward(self, x, s=None):
            _, h = self.gru(self.norm(x))
            h = h[-1]
            if s is not None:
                h = torch.cat([h, s], 1)
            return self.head(h)

    class MLPNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
                                   nn.Linear(64, C.N_CLASSES))

        def forward(self, x, s=None):
            return self.f(x)

    return GRUNet() if kind == "GRU" else MLPNet()


class Detector:
    """A trained (or trainable) GRU or CHK detector with its input scalers."""

    def __init__(self, kind: str, remedy: bool):
        self.kind, self.remedy = kind, remedy
        self.net = None
        self.sc_seq = self.sc_static = self.sc_chk = None

    # ---- inputs
    def _fit_scalers(self, tab, rng):
        rows = rng.choice(len(tab), size=min(len(tab), 200_000), replace=False)
        if self.kind == "GRU":
            src = SeqSource(tab.iloc[np.sort(rows)].reset_index(drop=True), False)
            X = src.steps(np.arange(src.n))
            valid = X[..., -1] > 0
            Z = X[valid][:, :-1].astype(np.float64)
            self.seq_mu, self.seq_sd = Z.mean(0), np.where(Z.std(0) > 1e-6, Z.std(0), 1.0)
            if self.remedy:
                self.sc_static = Scaler(tab[STATIC].iloc[rows].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32))
        else:
            self.sc_chk = Scaler(self.inputs_chk(tab.iloc[rows]))

    def inputs_chk(self, tab):
        X = check_table(tab).to_numpy(np.float32)
        if self.remedy:
            X = np.hstack([X, tab[STATIC].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)])
        return X

    def source(self, tab):
        if self.kind == "GRU":
            return SeqSource(tab, self.remedy)
        return self.sc_chk(self.inputs_chk(tab))

    def batch(self, src, rows):
        torch = _torch()
        if self.kind == "GRU":
            X = src.steps(rows)
            X[..., :-1] = np.where(X[..., -1:] > 0, (X[..., :-1] - self.seq_mu) / self.seq_sd, 0.0)
            S = None
            if self.remedy:
                S = torch.from_numpy(self.sc_static(src.static(rows)))
            return torch.from_numpy(np.clip(X, -8, 8).astype(np.float32)), S
        return torch.from_numpy(src[rows]), None

    def dims(self, src):
        if self.kind == "GRU":
            d_in = len(SEQ_RAW) + 3 + 1
            d_s = (len(STATIC) + len(self.sc_static.nan_cols)) if self.remedy else 0
            return d_in, d_s
        return src.shape[1], 0

    # ---- persistence
    def state(self):
        s = {"kind": self.kind, "remedy": self.remedy}
        if self.kind == "GRU":
            s.update(seq_mu=self.seq_mu.tolist(), seq_sd=self.seq_sd.tolist(),
                     static=self.sc_static.state() if self.sc_static else None)
        else:
            s["chk"] = self.sc_chk.state()
        return s

    def load_state(self, s):
        if self.kind == "GRU":
            self.seq_mu, self.seq_sd = np.array(s["seq_mu"]), np.array(s["seq_sd"])
            self.sc_static = Scaler(state=s["static"]) if s.get("static") else None
        else:
            self.sc_chk = Scaler(state=s["chk"])

    # ---- prediction
    def predict_proba(self, tab, bs=8192):
        torch = _torch()
        src = self.source(tab)
        n = src.n if self.kind == "GRU" else len(src)
        out = np.empty((n, C.N_CLASSES), np.float32)
        self.net.eval()
        with torch.no_grad():
            for i in range(0, n, bs):
                rows = np.arange(i, min(n, i + bs))
                X, S = self.batch(src, rows)
                out[rows] = torch.softmax(self.net(X, S), 1).numpy()
        return out


def train_detector(name: str, kind: str, remedy: bool, tr: pd.DataFrame, va: pd.DataFrame, cache: Path,
                   seed: int = 42, max_epochs: int = 30, patience: int = 4, epoch_size: int = 1_000_000,
                   batch: int = 2048, lr: float = 1e-3) -> Detector:
    """Resumable training with class-balanced (square-root) weights; the epoch with the best validation
    macro-F1 is kept."""
    torch = _torch()
    f_ck, f_done = cache / f"nn_{name}.pt", cache / f"nn_{name}_done.json"
    det = Detector(kind, remedy)
    if f_done.exists():
        ck = torch.load(f_ck, weights_only=False)
        det.load_state(ck["scalers"])
        det.net = make_net(kind, *ck["dims"])
        det.net.load_state_dict(ck["best_state"])
        return det
    if tr is None:
        raise RuntimeError(f"Detector {name} has not been trained yet.")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    ck = torch.load(f_ck, weights_only=False) if f_ck.exists() else None
    if ck:
        det.load_state(ck["scalers"])
    else:
        det._fit_scalers(tr, rng)
    src_tr, src_va = det.source(tr), det.source(va)
    dims = det.dims(src_tr)
    det.net = make_net(kind, *dims)
    opt = torch.optim.Adam(det.net.parameters(), lr=lr)
    y_tr, y_va = tr[C.TARGET].to_numpy(np.int64), va[C.TARGET].to_numpy(np.int64)
    cnt = np.bincount(y_tr, minlength=C.N_CLASSES).astype(np.float64)
    w = np.where(cnt > 0, np.sqrt(cnt.sum() / (C.N_CLASSES * np.maximum(cnt, 1))), 0.0)
    w = w / w[cnt > 0].mean()
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    va_rows = np.sort(np.random.default_rng(seed + 1).choice(len(y_va), size=min(len(y_va), 300_000), replace=False))
    hist = {"val_macro_f1": [], "best_epoch": -1, "best_f1": -1.0}
    best_state = None
    if ck:
        det.net.load_state_dict(ck["state"]); opt.load_state_dict(ck["opt"])
        hist, best_state = ck["hist"], ck["best_state"]
        rng = np.random.default_rng(seed + 1000 * len(hist["val_macro_f1"]))
    C.log(f"Training {name}: {len(y_tr):,} messages, kind {kind}, remedy {remedy}"
          + (f" (resuming at epoch {len(hist['val_macro_f1'])})" if ck else ""))
    while len(hist["val_macro_f1"]) < max_epochs and len(hist["val_macro_f1"]) - 1 - hist["best_epoch"] < patience:
        ep = len(hist["val_macro_f1"])
        t0 = time.time()
        det.net.train()
        rows = rng.permutation(len(y_tr))[:epoch_size]
        for i in range(0, len(rows), batch):
            r = np.sort(rows[i:i + batch])
            X, S = det.batch(src_tr, r)
            opt.zero_grad()
            loss = lossf(det.net(X, S), torch.from_numpy(y_tr[r]))
            loss.backward()
            opt.step()
        det.net.eval()
        pv = np.empty(len(va_rows), np.int64)
        with torch.no_grad():
            for i in range(0, len(va_rows), 8192):
                r = va_rows[i:i + 8192]
                X, S = det.batch(src_va, r)
                pv[i:i + len(r)] = det.net(X, S).argmax(1).numpy()
        mf = C.metrics(y_va[va_rows], pv)["macro_f1"]
        hist["val_macro_f1"].append(float(mf))
        if mf > hist["best_f1"]:
            hist["best_f1"], hist["best_epoch"] = float(mf), ep
            best_state = {k: v.clone() for k, v in det.net.state_dict().items()}
        tmp = f_ck.with_suffix(".tmp")
        torch.save({"state": det.net.state_dict(), "opt": opt.state_dict(), "hist": hist, "best_state": best_state,
                    "scalers": det.state(), "dims": dims}, tmp)
        tmp.replace(f_ck)
        C.log(f"  {name}: epoch {ep + 1}, validation macro-F1 {mf:.4f} ({(time.time() - t0) / 60:.1f} min)")
    det.net.load_state_dict(best_state)
    f_done.write_text(json.dumps({**hist, "epochs": len(hist["val_macro_f1"])}))
    return det
