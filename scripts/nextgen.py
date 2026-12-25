"""
nextgen.py - reader and mixed-attack channel for the VeReMi NextGen data set (used by exp25_nextgen_audit.py)
=============================================================================================================

VeReMi NextGen (Zenodo record 19665762) ships one archive per scenario and attack, e.g. InTAS_urban_2.zip
(unmodified) and InTAS_urban_2_dataReplay.zip. Each archive holds one inner archive per partition (Train,
Validation, Test) with one JSON log per receiving vehicle. A log entry gives the receive and send time (ns),
the permanent sender id, the sender alias (pseudonym), a message id, an attacker flag (absent in the
unmodified archive) and the transmitted position, speed, acceleration and heading (degrees, 0 = north,
clockwise) with their noise fields.

A mixed-attack channel is assembled per partition: every vehicle draws two of the 14 non-Sybil archives and
takes the attacker role of the first one in which it is an attacker (its messages are then taken from that
archive); all other vehicles keep their messages from the unmodified archive; Sybil identities are sampled
from the Sybil archive by a hash of their id (share 1/8, 1/64 or none). Labels: 0 genuine, 1-14 the attack of
the message, 15 Sybil identity.
"""
from __future__ import annotations

import gc
import io
import json
import os
import re
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import core as C

ATT = ["accelerationMultiplication", "constantPositionOffset", "constantSpeedOffset", "dataReplay", "dosAttack",
       "feignedBraking", "positionMirroring", "randomPositionOffset", "randomSpeedOffset", "reversedHeading",
       "suddenConstantSpeed", "suddenStop", "timeDelayAttack", "zeroSpeedReport", "trafficCongestionSybil"]
CLS = {a: i + 1 for i, a in enumerate(ATT)}
NAMES = ["genuine"] + ATT
NC = 16
REPLAY, SYB = CLS["dataReplay"], CLS["trafficCongestionSybil"]
PARTS = ("Train", "Validation", "Test")
SHARES = {"none": 0, "1 in 64": 64, "1 in 8": 8}                      # Sybil identities kept: hash % k == 0
COLS_B = [c for c in C.F2 if c not in ("posx", "posy", "road_dist")]   # training and test areas differ
COLS_P = COLS_B + C.CROSS + C.LINK
PAR = dict(objective="multi:softprob", num_class=NC, eta=0.1, max_depth=8, subsample=0.8, colsample_bytree=0.8,
           min_child_weight=5, tree_method="hist", max_bin=256, eval_metric="mlogloss", seed=42, nthread=8)
_NUM = re.compile(r"[-+0-9.eE]+")


def _vec(v):
    return [float(x) for x in (_NUM.findall(v) if isinstance(v, str) else v)]


def _inner(folder: Path, archive: str, part: str) -> zipfile.ZipFile:
    z = zipfile.ZipFile(folder / f"{archive}.zip")
    nm = [n for n in z.namelist() if n.endswith(".zip") and f"/{part}/" in n][0]
    return zipfile.ZipFile(io.BytesIO(z.read(nm)))


def _cached(f: Path):
    """A cached table, or None if the file is missing or was cut short by an interrupted run."""
    if not f.exists():
        return None
    try:
        return pd.read_pickle(f)
    except Exception:
        f.unlink()
        return None


def _save(df: pd.DataFrame, f: Path) -> None:
    """Writes a cache file under a temporary name first, so an interrupted run leaves no partial file."""
    tmp = f.with_name(f.name + ".part")
    df.to_pickle(tmp)
    os.replace(tmp, f)


def raw(folder: Path, cache: Path, archive: str, part: str) -> pd.DataFrame:
    """All receiver logs of one archive and partition as one table (one row per received message)."""
    f = cache / f"{archive}_{part}.pkl"
    hit = _cached(f)
    if hit is not None:
        return hit
    cols = ["rx", "rcv", "snd", "sid", "alias", "mid", "att", "px", "py", "pxn", "pyn", "spd", "spdn", "acl", "acln", "hed", "hedn"]
    zz, rows, chunks = _inner(folder, archive, part), [], []
    for fn in [n for n in zz.namelist() if n.endswith(".json")]:
        if len(rows) >= 500_000:                      # convert in blocks: a list of all rows needs several GB
            chunks.append(pd.DataFrame(rows, columns=cols))
            rows = []
        rx = os.path.basename(fn)[:-5]
        for m in json.loads(zz.read(fn)):
            s = m["sender"]
            p, pn = _vec(s["pos"]), _vec(s["pos_noise"])
            rows.append((rx, int(m["rcvTime"]), int(m["sendTime"]), m["sender_id"], int(m["sender_alias"]), int(m["messageID"]),
                         int(m.get("attacker", 0)), p[0], p[1], pn[0], pn[1], float(s["spd"]), float(s["spd_noise"]),
                         float(s["acl"]), float(s["acl_noise"]), float(s["hed"]), float(s["hed_noise"])))
    chunks.append(pd.DataFrame(rows, columns=cols))
    del rows
    df = pd.concat(chunks, ignore_index=True)
    del chunks
    df["rcv"] /= 1e9
    df["snd"] /= 1e9
    _save(df, f)
    return df


def alias_and_gap_check(folder: Path, archive: str) -> list:
    """Per partition: honest senders with more than one alias and honest beacon intervals above 1.5 s,
    measured between consecutive messages of a sender within one receiver log (receive times)."""
    z, res = zipfile.ZipFile(folder / f"{archive}.zip"), []
    for nm in [n for n in z.namelist() if n.endswith(".zip")]:
        part = nm.split("/")[-2]
        zz = zipfile.ZipFile(io.BytesIO(z.read(nm)))
        files = [n for n in zz.namelist() if n.endswith(".json")]
        nmsg = ngap = nint = 0
        alias_of, multi = {}, set()
        for f in files:
            ms = json.loads(zz.read(f))
            if not ms:
                continue
            df = pd.DataFrame({"rcv": [int(m["rcvTime"]) for m in ms], "sid": [m["sender_id"] for m in ms],
                               "alias": [int(m["sender_alias"]) for m in ms], "att": [int(m.get("attacker", 0)) for m in ms]})
            hon = df[df.att == 0].sort_values(["sid", "rcv"])
            dt = hon.groupby("sid").rcv.diff() / 1e9
            nint += int(dt.notna().sum()); ngap += int((dt > 1.5).sum()); nmsg += len(df)
            for s, al in zip(hon.sid, hon.alias):
                if alias_of.setdefault(s, al) != al:
                    multi.add(s)
        res.append({"archive": archive, "part": part, "receivers": len(files), "messages": nmsg, "honest_senders": len(alias_of),
                    "honest_senders_with_more_than_one_alias": len(multi), "honest_intervals": nint,
                    "intervals_above_1.5_s_pct": round(100 * ngap / max(nint, 1), 3)})
    return res


def mixed(folder: Path, cache: Path, scenario: str, part: str, seed: int = 7) -> pd.DataFrame:
    """Mixed-attack receiver logs of one partition with one in eight Sybil identities."""
    f = cache / f"mixed_{scenario}_{part}.pkl"
    hit = _cached(f)
    if hit is not None:
        return hit
    U = raw(folder, cache, scenario, part)
    vehs = np.array(sorted(U.sid.unique()))
    rng = np.random.default_rng(seed + zlib.crc32(part.encode()) % 1000)
    cand = np.array([rng.choice(14, 2, replace=False) for _ in vehs])
    # One archive in memory at a time: all sixteen together need more than 20 GB at 7 AM.
    atk = {}
    for a in ATT[:14]:
        d = raw(folder, cache, f"{scenario}_{a}", part)
        atk[a] = set(d[d.att == 1].sid)
        del d
        gc.collect()
    role = {}
    for v, c in zip(vehs, cand):
        for k in c:
            if v in atk[ATT[k]]:
                role[v] = ATT[k]
                break
    del atk
    known = set(U.sid)
    parts = [U[~U.sid.isin(role)].assign(cls=0)]
    del U
    gc.collect()
    for a in ATT[:14]:
        d = raw(folder, cache, f"{scenario}_{a}", part)
        d = d[d.sid.isin([v for v, r in role.items() if r == a])]
        parts.append(d.assign(cls=np.where(d.att == 1, CLS[a], 0)))
        del d
        gc.collect()
    S = raw(folder, cache, f"{scenario}_trafficCongestionSybil", part)
    g = S[~S.sid.isin(known)]
    parts.append(g[g.sid.map(lambda s: zlib.crc32(s.encode()) % 8 == 0)].assign(cls=SYB))
    del S, g
    gc.collect()
    M = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    M["veh_attacker"] = M.sid.isin(role) | (M.cls == SYB)
    _save(M, f)
    return M


def sybil_share(M: pd.DataFrame, k: int) -> pd.DataFrame:
    """Keeps one in k Sybil identities (k = 8: all of the mixed logs, 64: one in 64, 0: none)."""
    if k == 8:
        return M.copy()
    g = M.cls == SYB
    if k == 0:
        return M[~g].copy()
    return M[~g | M.sid.map(lambda s: zlib.crc32(s.encode()) % k == 0)].copy()


def to_core(d: pd.DataFrame, tcol: str) -> pd.DataFrame:
    """Transmitted messages in the column layout of core.py (heading in degrees, 0 = north, clockwise)."""
    hx, hy = np.sin(np.radians(d.hed.to_numpy())), np.cos(np.radians(d.hed.to_numpy()))
    o = pd.DataFrame({"sender": d.sender.to_numpy(), "senderPseudo": d.alias.to_numpy(), "sendTime": d[tcol].to_numpy(),
                      "messageID": d.gid.to_numpy(), C.TARGET: d.cls.to_numpy().astype(np.int8),
                      "posx": d.px.to_numpy(), "posy": d.py.to_numpy(), "posx_n": d.pxn.to_numpy(), "posy_n": d.pyn.to_numpy(),
                      "spdx": d.spd.to_numpy() * hx, "spdy": d.spd.to_numpy() * hy, "spdx_n": d.spdn.to_numpy(),
                      "spdy_n": d.spdn.to_numpy(), "aclx": d.acl.to_numpy() * hx, "acly": d.acl.to_numpy() * hy,
                      "aclx_n": d.acln.to_numpy(), "acly_n": d.acln.to_numpy(), "hedx": hx, "hedy": hy,
                      "hedx_n": d.hedn.to_numpy(), "hedy_n": d.hedn.to_numpy()})
    for c in C.RAW:
        o[c] = o[c].astype(np.float32)
    return o.sort_values(["sender", "sendTime"], kind="stable").reset_index(drop=True)


class Data:
    """Receiver logs ('rx') and transmitted messages ('glob') of the three partitions for one Sybil share."""

    def __init__(self, folder: Path, cache: Path, scenario: str, k: int):
        self.d = {}
        for part in PARTS:
            M = sybil_share(mixed(folder, cache, scenario, part), k)
            M["sender"] = pd.factorize(M.sid)[0]
            M["gid"] = pd.factorize(M.sid + "|" + M.mid.astype(str) + "|" + M.snd.round(6).astype(str))[0]
            self.d[part] = {"rx": M, "glob": to_core(M.drop_duplicates("gid"), "snd")}

    def counts(self, part: str) -> dict:
        m = self.d[part]["rx"]
        u = m.drop_duplicates("gid")
        return {"receivers": int(m.rx.nunique()), "received": int(len(m)), "transmitted": int(len(u)),
                "vehicles": int(m[m.cls != SYB].sid.nunique()),
                "attacker_vehicles": int(m[m.veh_attacker & (m.cls != SYB)].sid.nunique()),
                "sybil_identities": int(m[m.cls == SYB].sid.nunique())}

    def gtable(self, part, pol, fam, augm=False, seed=42):
        """Global observer: features on all transmitted messages under a pseudonym policy."""
        df = self.d[part]["glob"]
        df = aug(df) if augm else df
        keep, ps = C.apply_policy(df, pol, seed)
        return C.build_table(df[keep].reset_index(drop=True), ps[keep], fam, None, light=(fam == "pseudo"))

    def rtable(self, part, pol, fam, augm=False, seed=42, loss=0.0, tcol="snd", max_rx=None):
        """Native receiver logs: features are computed inside each receiver's own log, with send times
        (tcol='snd') or receive times (tcol='rcv'); `loss` removes a further share of receptions."""
        df = self.d[part]["glob"]
        df = aug(df) if augm else df
        keep, ps = C.apply_policy(df, pol, seed)
        pmap = pd.Series(ps[keep], index=df.messageID.to_numpy()[keep])
        M = self.d[part]["rx"]
        M = M[M.gid.isin(pmap.index)]
        if loss > 0:
            M = M[np.random.default_rng(seed + 5).random(len(M)) >= loss]
        cols, out = df.set_index("messageID"), []
        rxs = sorted(M.rx.unique())
        for r in (rxs[:max_rx] if max_rx else rxs):
            m = M[M.rx == r]
            if len(m) < 3:
                continue
            p = cols.loc[m.gid.to_numpy()].reset_index()
            if tcol == "rcv":
                p["sendTime"] = m.rcv.to_numpy()
            p = p.sort_values(["sender", "sendTime"], kind="stable").reset_index(drop=True)
            t = C.build_table(p, pmap.loc[p.messageID.to_numpy()].to_numpy(), fam, None, light=(fam == "pseudo"))
            t["_rx"] = r
            out.append(t)
        return pd.concat(out, ignore_index=True)


def aug(df, seed=11, share=0.5):
    """Replay-noise augmentation of the data-replay class (as core.augment_replay_noise)."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    m = (d[C.TARGET].to_numpy() == REPLAY) & (rng.random(len(d)) < share)
    k = int(m.sum())
    sig = rng.uniform(0, 1, k)
    for c, div in (("posx", 1), ("posy", 1), ("spdx", 2), ("spdy", 2), ("aclx", 5), ("acly", 5)):
        d.loc[m, c] = d.loc[m, c].to_numpy() + (rng.normal(0, 1, k) * sig / div).astype(np.float32)
    return d


def model_file(cache: Path, name: str) -> Path:
    """Cache file of one model; `name` carries the scenario, the Sybil share and the detector."""
    return cache / f"model_{name}.ubj"


def fit(cache: Path, name: str, make, cols, depth=8, max_rounds=2000):
    """Trains (or loads) a model; `make` returns (training table, validation table)."""
    import xgboost as xgb
    f = model_file(cache, name)
    meta = {"name": name, "features": list(cols), "max_depth": depth, "max_rounds": max_rounds}
    if f.exists() and Path(str(f) + ".json").exists():
        old = json.loads(Path(str(f) + ".json").read_text())
        if all(old.get(k) == v for k, v in meta.items()):
            b = xgb.Booster()
            b.load_model(f)
            return b, old["best"], cols
    tr, va = make()
    par = dict(PAR, max_depth=depth)
    b = xgb.train(par, xgb.DMatrix(tr[cols], label=tr[C.TARGET]), max_rounds, evals=[(xgb.DMatrix(va[cols], label=va[C.TARGET]), "val")],
                  early_stopping_rounds=50, verbose_eval=False)
    b.save_model(f)
    Path(str(f) + ".json").write_text(json.dumps({**meta, "best": int(b.best_iteration)}))
    return b, int(b.best_iteration), cols


def performance(model, t):
    """Detection metrics of one model on one table; also returns labels and predictions."""
    import xgboost as xgb
    from sklearn.metrics import matthews_corrcoef, precision_recall_fscore_support as prf
    b, it, cols = model
    y = t[C.TARGET].to_numpy()
    p = b.predict(xgb.DMatrix(t[cols]), iteration_range=(0, it + 1)).argmax(1)
    P, R, F, _ = prf(y, p, labels=np.unique(y), average="macro", zero_division=0)
    bp, br, bf, _ = prf(y != 0, p != 0, average="binary", zero_division=0)
    g, first = y == 0, t.msg_index.to_numpy() == 0
    o = {"messages": len(y), "accuracy": float((y == p).mean()), "macro_precision": P, "macro_recall": R, "macro_f1": F,
         "mcc": matthews_corrcoef(y, p), "attack_precision": bp, "attack_recall": br, "attack_f1": bf,
         "genuine_false_alarm_pct": 100 * float((p[g] != 0).mean()),
         "fa_first_message_of_identity_pct": 100 * float((p[g & first] != 0).mean()) if (g & first).any() else np.nan,
         "fa_later_messages_pct": 100 * float((p[g & ~first] != 0).mean()) if (g & ~first).any() else np.nan}
    if (y == SYB).any():
        sp, sr, sf, _ = prf(y == SYB, p == SYB, average="binary", zero_division=0)
        o.update({"sybil_precision": sp, "sybil_recall": sr, "sybil_f1": sf,
                  "sybil_flagged_as_any_attack_pct": 100 * float((p[y == SYB] != 0).mean())})
    return o, y, p


def per_class(y, p) -> list:
    from sklearn.metrics import precision_recall_fscore_support as prf
    pr, rc, f1, _ = prf(y, p, labels=range(NC), average=None, zero_division=0)
    return [{"class": NAMES[c], "messages": int((y == c).sum()), "precision": pr[c], "recall": rc[c], "f1": f1[c]} for c in np.unique(y)]


def sender_bootstrap(sender, y, preds: dict, reference: str, n: int = 1000, seed: int = 42) -> dict:
    """Paired bootstrap over sending identities: 95% intervals of genuine false alarms (%) and attack recall per
    model, and of the differences to the reference model (two-sided p-value of the false-alarm difference)."""
    u, inv = np.unique(sender, return_inverse=True)
    g = y == 0
    a = ~g
    G, A = np.bincount(inv, weights=g, minlength=len(u)), np.bincount(inv, weights=a, minlength=len(u))
    FA = {m: np.bincount(inv, weights=g & (p != 0), minlength=len(u)) for m, p in preds.items()}
    TP = {m: np.bincount(inv, weights=a & (p != 0), minlength=len(u)) for m, p in preds.items()}
    W = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=n).astype(np.float64)
    fa = {m: 100 * (W @ FA[m]) / (W @ G) for m in preds}
    rc = {m: (W @ TP[m]) / np.maximum(W @ A, 1) for m in preds}
    out = {}
    for m in preds:
        out[m] = {"fa_ci_low": np.percentile(fa[m], 2.5), "fa_ci_high": np.percentile(fa[m], 97.5),
                  "recall_ci_low": np.percentile(rc[m], 2.5), "recall_ci_high": np.percentile(rc[m], 97.5)}
        if m != reference:
            dfa, dr = fa[m] - fa[reference], rc[m] - rc[reference]
            out[m].update({"fa_diff_vs_" + reference: 100 * FA[m].sum() / G.sum() - 100 * FA[reference].sum() / G.sum(),
                           "fa_diff_ci_low": np.percentile(dfa, 2.5), "fa_diff_ci_high": np.percentile(dfa, 97.5),
                           "fa_diff_p": float(min(1.0, 2 * min((dfa >= 0).mean(), (dfa <= 0).mean()) + 1 / n)),
                           "recall_diff_vs_" + reference: TP[m].sum() / max(A.sum(), 1) - TP[reference].sum() / max(A.sum(), 1),
                           "recall_diff_ci_low": np.percentile(dr, 2.5), "recall_diff_ci_high": np.percentile(dr, 97.5)})
    return out


def archive_compatibility(folder: Path, cache: Path, scenario: str, parts=("Train", "Test")) -> list:
    """Do the attack archives describe the same traffic as the unmodified archive? For every attack archive:
    vehicles shared with the unmodified archive, and the share of receptions from vehicles without a flagged
    message that occur in the unmodified archive with identical content and send time."""
    rows = []
    for part in parts:
        U = raw(folder, cache, scenario, part)
        for a in ATT:
            A = raw(folder, cache, f"{scenario}_{a}", part)
            atk = set(A[A.att == 1].sid)
            H = A[~A.sid.isin(atk)]
            m = H.merge(U, on=["rx", "sid", "mid"], suffixes=("", "_u"), how="left")
            found = m.px_u.notna()
            same = found & (np.abs(m.px - m.px_u) < 1e-6) & (np.abs(m.py - m.py_u) < 1e-6) & (np.abs(m.snd - m.snd_u) < 1e-9) \
                & (np.abs(m.spd - m.spd_u) < 1e-6)
            rows.append({"partition": part, "archive": a, "vehicles_in_unmodified": int(U.sid.nunique()),
                         "vehicles_shared": int(len(set(A.sid) & set(U.sid))), "vehicles_with_flagged_messages": len(atk & set(U.sid)),
                         "identities_only_in_attack_archive": int(len(set(A.sid) - set(U.sid))), "other_receptions": int(len(H)),
                         "found_in_unmodified_pct": round(100 * float(found.mean()), 4),
                         "identical_content_and_time_pct": round(100 * float(same.mean()), 4)})
            del A, H, m, found, same
            gc.collect()
        del U
        gc.collect()
    return rows


# --------------------------------------------------------------------------------------------------
# Small synthetic archives in the NextGen layout (for testing the scripts only)
# --------------------------------------------------------------------------------------------------
def make_synthetic(folder: Path, scenario: str = "InTAS_urban_2", vehicles: int = 60, seconds: int = 50, seed: int = 3):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    base = {}
    for part in PARTS:
        vs = []
        for v in range(vehicles):
            horiz, lane = rng.random() < 0.5, rng.integers(0, 4) * 150.0
            s0, sp, t0 = rng.uniform(0, 400), rng.uniform(5, 20) * rng.choice([-1, 1]), rng.uniform(0, 5)
            t = t0 + np.arange(seconds, dtype=float)
            s = s0 + sp * (t - t0)
            x, y = (s, np.full(seconds, lane)) if horiz else (np.full(seconds, lane), s)
            hed = (90.0 if sp > 0 else 270.0) if horiz else (0.0 if sp > 0 else 180.0)
            vs.append(dict(sid=f"{part}_veh{v}", alias=10_000 + v, t=t, x=x, y=y, spd=abs(sp), hed=hed))
        base[part] = vs

    def logs(vs, attackers, attack, ghosts):
        out = {}
        for r in vs:
            msgs = []
            for s in vs + ghosts:
                if s["sid"] == r["sid"]:
                    continue
                for i in range(len(s["t"])):
                    j = min(i, len(r["t"]) - 1)
                    if np.hypot(s["x"][i] - r["x"][j], s["y"][i] - r["y"][j]) > 300:
                        continue
                    x, y, spd, hed, acl, att = s["x"][i], s["y"][i], s["spd"], s["hed"], 0.1, 0
                    if s["sid"] in attackers:
                        att = 1
                        if "Position" in attack: x, y = x + 40.0, y - 25.0
                        elif "Speed" in attack or attack in ("suddenStop", "feignedBraking"): spd = 0.0 if "zero" in attack or attack == "suddenStop" else spd + 9.0
                        elif attack == "reversedHeading": hed = (hed + 180.0) % 360
                        elif attack == "accelerationMultiplication": acl = 6.0
                        elif attack == "dataReplay": x, y = vs[0]["x"][i], vs[0]["y"][i]
                        elif attack == "timeDelayAttack": x, y = s["x"][max(i - 4, 0)], s["y"][max(i - 4, 0)]
                    snd = int(round(s["t"][i] * 1e9))
                    m = {"rcvTime": str(snd + int(rng.integers(100_000, 2_000_000))), "sendTime": str(snd), "sender_id": s["sid"],
                         "sender_alias": str(s["alias"]), "messageID": str(i + 1),
                         "sender": {"pos": f"{x:.3f}, {y:.3f}, 0.0", "pos_noise": "0.5, 0.5, 0.0", "spd": str(spd), "spd_noise": "0.1",
                                    "acl": str(acl), "acl_noise": "0.05", "hed": str(hed), "hed_noise": "1.0"}}
                    if attack is not None:
                        m["attacker"] = att if not s.get("ghost") else 1
                    msgs.append(m)
                    if s["sid"] in attackers and attack == "dosAttack":
                        m2 = json.loads(json.dumps(m)); m2["sendTime"] = str(snd + 300_000_000); m2["rcvTime"] = str(snd + 301_000_000)
                        m2["messageID"] = str(10_000 + i); msgs.append(m2)
            out[r["sid"]] = msgs
        return out

    for attack in [None] + ATT:
        name = scenario if attack is None else f"{scenario}_{attack}"
        with zipfile.ZipFile(folder / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for part in PARTS:
                vs = base[part]
                k = zlib.crc32((attack or "").encode()) % 5
                attackers = {v["sid"] for i, v in enumerate(vs) if attack and i % 5 == k}
                ghosts = []
                if attack == "trafficCongestionSybil":
                    for gi in range(4 * len(vs)):
                        a_ = vs[gi % len(vs)]
                        i = int(rng.integers(0, seconds))
                        ghosts.append(dict(sid=f"{part}_ghost{gi}", alias=50_000 + gi, t=a_["t"][i:i + 1], x=a_["x"][i:i + 1] + 6.0,
                                           y=a_["y"][i:i + 1] + 6.0, spd=a_["spd"], hed=a_["hed"], ghost=True))
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zz:
                    for rx, msgs in logs(vs, attackers, attack, ghosts).items():
                        zz.writestr(f"{rx}.json", json.dumps(msgs))
                z.writestr(f"{name}/{part}/{part}.zip", buf.getvalue())
