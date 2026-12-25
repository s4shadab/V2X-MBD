"""
exp05_adaptive_attacks.py - attackers that know the detector (run after exp02)
================================================================================

All attacks are injected into the full broadcast channel (all vehicles, mixed pseudonym policies);
features are computed on the whole channel and the TEST vehicles (plus injected messages) are scored.
Models from exp02: Baseline-M (B_M), Proposed-M (P_M), and the extended variant with near-copy features
trained without (X_Mclean) and with (X_M) replay-noise augmentation.

A  Track hijacking. When an honest test vehicle changes pseudonym, an attacker transmits 0.6 s after the
   honest vehicle's last message, under a fresh pseudonym, exactly at the dead-reckoned position and
   speed of that vehicle, and so claims its track. It keeps a consistent trajectory for 2 s and then
   drifts sideways at 1.5 m/s with a matching velocity (a physically consistent falsification).
B  Trajectory-mimicry Sybil ghosts. 150 honest test vehicles broadcast three ghost identities parallel to
   their own trajectory (+3.5, -3.5, +7 m lateral), each internally consistent, changing pseudonym
   together with the host.
C  Change-timing manipulation. Every attacker identity changes pseudonym every 8 s and stays silent 4 s
   at each change (longer than the 3 s linking gap), so it is never linked and its history is reset.
D  Replay with modified content. Payloads of the replay-based classes get Gaussian noise (position sigma
   0.25 / 0.5 / 1 / 2 m, speed sigma/2, acceleration sigma/5), which defeats exact-copy matching.
Outputs: R16_adaptive_attacks.csv, R17_hijack_events.csv, F4_noisy_replay.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

TARGET = C.TARGET
MODELS = {"B_M": "pseudo", "P_M": "track", "X_Mclean": "track", "X_M": "track"}
INJ_SENDER, INJ_PSEUDO, INJ_MID = 2_000_000_000, 9_000_000_000_000_000, 5_000_000_000_000


class Runner:
    def __init__(self, ctx, a):
        self.ctx, self.a = ctx, a
        self.models = {}
        for m in MODELS:
            try:
                self.models[m] = C.load_model(a.out, m)
            except Exception:  # noqa: BLE001
                C.log(f"(model {m} not found - skipped)")
        part, pseudo, split = C.channel(ctx, "mix")
        self.base = part
        self.base["_obs"] = pseudo
        self.base["_split"] = split
        self.W = C.acc_windows(a.out)

    def run(self, d: pd.DataFrame):
        d = d.reset_index(drop=True)
        tabs = {"track": C.build_table(d, d._obs.to_numpy(), "track", self.ctx.road),
                "pseudo": C.build_table(d, d._obs.to_numpy(), "pseudo", self.ctx.road, light=True)}
        preds = {}
        for m, (b, it, cols) in self.models.items():
            tab = tabs[MODELS[m]]
            pr = C.predict_proba(b, it, tab[cols])
            preds[(m, "raw")] = pr.argmax(1)
            preds[(m, "acc")] = C.accumulate(pr, tab._track.to_numpy(), tab.sendTime.to_numpy(), self.W[MODELS[m]])
        return d, tabs, preds


def perp(vx, vy, hx, hy):
    n = np.hypot(vx, vy)
    ux = np.where(n > 0.5, vx / np.maximum(n, 1e-9), hx)
    uy = np.where(n > 0.5, vy / np.maximum(n, 1e-9), hy)
    return -uy, ux


def changes_of_test_genuine(d):
    g = d[(d[TARGET] == 0) & (d._split == "test")].assign(_r=lambda x: x.index)
    g = g.sort_values(["_obs", "sendTime", "_r"])
    P = g.groupby("_obs").agg(sender=("sender", "first"), tf=("sendTime", "min"), tl=("sendTime", "max"),
                              first=("_r", "first"), last=("_r", "last"))
    P = P.sort_values(["sender", "tf"]).reset_index()
    P["next_tf"] = P.groupby("sender")["tf"].shift(-1)
    P["next_obs"] = P.groupby("sender")["_obs"].shift(-1)
    return P.dropna(subset=["next_tf"])


def attack_hijack(R: Runner, n_events=300, H=15, drift=1.5, seed=7):
    d0 = R.base
    ch = changes_of_test_genuine(d0)
    ch = ch[(ch.next_tf - ch.tl) > 0.7]
    rng = np.random.default_rng(seed)
    ch = ch.iloc[rng.permutation(len(ch))[:n_events]]
    new, ev = [], []
    k = 0
    for j, e in enumerate(ch.itertuples()):
        last = d0.loc[int(e.last)]
        nx, ny = perp(last.spdx, last.spdy, last.hedx, last.hedy)
        for h in range(H):
            dt = 0.6 + h
            off = max(0, h - 2) * drift
            r = last.copy()
            r["sendTime"] = last.sendTime + dt
            r["posx"] = last.posx + last.spdx * dt + off * nx
            r["posy"] = last.posy + last.spdy * dt + off * ny
            r["spdx"] = last.spdx + (drift * nx if h >= 3 else 0.0)
            r["spdy"] = last.spdy + (drift * ny if h >= 3 else 0.0)
            r[TARGET], r["sender"], r["_obs"], r["senderPseudo"] = 2, INJ_SENDER + j, INJ_PSEUDO + j, INJ_PSEUDO + j
            r["messageID"], r["_split"] = INJ_MID + k, "inj"
            new.append(r)
            k += 1
        ev.append({"event": j, "victim": int(e.sender), "victim_last_row": int(e.last),
                   "victim_next_pseudonym": int(e.next_obs), "gap_s": float(e.next_tf - e.tl)})
    return pd.concat([d0, pd.DataFrame(new)], ignore_index=True), pd.DataFrame(ev)


def attack_ghosts(R: Runner, n_hosts=150, offsets=(3.5, -3.5, 7.0), seed=8):
    d0 = R.base
    rng = np.random.default_rng(seed)
    gen = d0[(d0[TARGET] == 0) & (d0._split == "test")]
    cnt = gen.groupby("sender").size()
    hosts = rng.permutation(cnt[cnt >= 30].index.to_numpy())[:n_hosts]
    H = d0[d0.sender.isin(hosts)].copy()
    out = []
    for gi, off in enumerate(offsets):
        G = H.copy()
        nx, ny = perp(G.spdx.to_numpy(), G.spdy.to_numpy(), G.hedx.to_numpy(), G.hedy.to_numpy())
        G["posx"] = G.posx + off * nx
        G["posy"] = G.posy + off * ny
        G["sendTime"] = G.sendTime + 0.05 * (gi + 1)
        G[TARGET] = 16
        G["sender"] = INJ_SENDER + G.sender * 4 + gi
        G["_obs"] = INJ_PSEUDO + (pd.factorize(G._obs)[0].astype(np.int64) * 4 + gi)
        G["messageID"] = INJ_MID + np.arange(len(G)) + gi * 100_000_000
        G["_split"] = "inj"
        out.append(G)
    return pd.concat([d0] + out, ignore_index=True), set(hosts)


def attack_timing(R: Runner, period=8.0, silent=4.0):
    df = R.ctx.df
    codes, uniq = pd.factorize(df.senderPseudo)
    per = np.full(len(uniq), 60.0)
    sil = np.random.default_rng(R.a.seed + 1).choice(C.SILENT_CHOICES, size=len(uniq))
    att = pd.Series(df[TARGET].to_numpy()).groupby(codes).first().to_numpy() != 0
    per[att], sil[att] = period, silent
    keep, pseudo = C.apply_custom_policy(df, codes, per, sil, R.a.seed)
    d = df[keep].reset_index(drop=True)
    d["_obs"] = pseudo[keep]
    d["_split"] = R.ctx.split[keep]
    return d


def attack_noisy_replay(R: Runner, sigma, seed=9):
    d = R.base.copy()
    rng = np.random.default_rng(seed)
    m = d[TARGET].isin(C.REPLAY_CLASSES).to_numpy()
    n = int(m.sum())
    for c, s in (("posx", sigma), ("posy", sigma), ("spdx", sigma / 2), ("spdy", sigma / 2),
                 ("aclx", sigma / 5), ("acly", sigma / 5)):
        d.loc[m, c] = d.loc[m, c].to_numpy() + rng.normal(0, s, n).astype(np.float32)
    return d


def summary(name, d, preds, mask, extra=None):
    rows = []
    y = d[TARGET].to_numpy()
    for (m, v), p in preds.items():
        met = C.metrics(y[mask], p[mask])
        rows.append({"attack": name, "model": m, "variant": v, "macro_f1": met["macro_f1"],
                     "genuine_false_alarm_pct": met["genuine_false_alarm_pct"],
                     "attack_recall": met["binary_recall"], "sybil_mean_f1": met["sybil_mean_f1"],
                     **{f"f1_{C.CLASS_NAMES[c]}": met[f"f1_c{c}"] for c in C.REPLAY_CLASSES + [12]},
                     **(extra(m, v, p) if extra else {})})
    return rows


def main() -> int:
    ap = C.base_parser(__doc__)
    ap.add_argument("--attacks", default="hijack,ghosts,timing,noisy")
    a = ap.parse_args()
    ctx = C.Ctx(a)
    R = Runner(ctx, a)
    which = a.attacks.split(",")
    rows = []
    f = a.out / "R16_adaptive_attacks.csv"

    def save():
        pd.DataFrame(rows).round(5).to_csv(f, index=False)

    C.log("Clean mixed-policy channel ...")
    d_clean, _, p_clean = R.run(R.base)
    test_clean = d_clean._split.to_numpy() == "test"
    rows += summary("none (clean)", d_clean, p_clean, test_clean); save()
    n0 = len(d_clean)

    if "hijack" in which:
        C.log("Attack A: track hijacking ...")
        d, ev = attack_hijack(R)
        d, tabs, p = R.run(d)
        inj = np.arange(n0, len(d))
        tt = tabs["track"]
        first_inj = d.iloc[inj].groupby("sender").head(1).index.to_numpy()
        ev = ev.sort_values("event").reset_index(drop=True)
        hij = (tt._linked.to_numpy()[first_inj] == 1) & (tt._prev_row.to_numpy()[first_inj] == ev.victim_last_row.to_numpy())
        ev["hijacked"] = hij
        vic = d[d._obs.isin(ev.victim_next_pseudonym.to_numpy())].groupby("_obs").head(20).index.to_numpy()
        drift_rows = d.iloc[inj].groupby("sender").cumcount().to_numpy() >= 3

        def extra(m, v, pp):
            return {"hijack_success_pct": 100 * hij.mean(),
                    "injected_detected_pct": 100 * float((pp[inj] != 0).mean()),
                    "injected_detected_after_drift_pct": 100 * float((pp[inj][drift_rows] != 0).mean()),
                    "victim_next_pseudonym_false_alarm_pct": 100 * float((pp[vic] != 0).mean()),
                    "victim_false_alarm_pct_without_attack": 100 * float((p_clean[(m, v)][vic] != 0).mean()),
                    "evictions": int(tt.evicted.to_numpy()[inj].sum())}
        rows += summary("A track hijacking (test messages)", d, p, d._split.to_numpy() == "test", extra)
        for (m, v), pp in p.items():
            ev[f"detected_{m}_{v}_pct"] = [100 * float((pp[inj][j * 15:(j + 1) * 15] != 0).mean()) for j in range(len(ev))]
        ev.round(3).to_csv(a.out / "R17_hijack_events.csv", index=False); save()

    if "ghosts" in which:
        C.log("Attack B: trajectory-mimicry Sybil ghosts ...")
        d, hosts = attack_ghosts(R)
        d, tabs, p = R.run(d)
        inj = np.arange(n0, len(d))
        host_rows = np.flatnonzero(d.sender.isin(hosts).to_numpy())
        other_gen = np.flatnonzero((d[TARGET].to_numpy() == 0) & (d._split.to_numpy() == "test") & ~d.sender.isin(hosts).to_numpy())

        def extra(m, v, pp):
            return {"ghosts_detected_pct": 100 * float((pp[inj] != 0).mean()),
                    "host_false_alarm_pct": 100 * float((pp[host_rows] != 0).mean()),
                    "host_false_alarm_pct_without_attack": 100 * float((p_clean[(m, v)][host_rows] != 0).mean()),
                    "other_genuine_false_alarm_pct": 100 * float((pp[other_gen] != 0).mean()),
                    "other_genuine_false_alarm_pct_without_attack": 100 * float((p_clean[(m, v)][other_gen] != 0).mean())}
        rows += summary("B mimicry Sybil ghosts (test messages)", d, p, d._split.to_numpy() == "test", extra); save()

    if "timing" in which:
        C.log("Attack C: change-timing manipulation ...")
        d, tabs, p = R.run(attack_timing(R))
        rows += summary("C change-timing manipulation (8 s period, 4 s silence)", d, p, d._split.to_numpy() == "test"); save()

    if "noisy" in which:
        for s in (0.25, 0.5, 1.0, 2.0):
            C.log(f"Attack D: noisy replay, sigma {s} m ...")
            d, tabs, p = R.run(attack_noisy_replay(R, s))
            rows += summary(f"D noisy replay sigma={s} m", d, p, d._split.to_numpy() == "test"); save()
    S = pd.DataFrame(rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        nz = S[S.attack.str.startswith("D") | S.attack.str.startswith("none")].copy()
        nz["sigma"] = nz.attack.str.extract(r"sigma=([\d.]+)")[0].astype(float).fillna(0.0)
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
        for (m, v), g in nz[nz.variant == "raw"].groupby(["model", "variant"]):
            g = g.sort_values("sigma")
            ax[0].plot(g.sigma, g.macro_f1, marker="o", label=m)
            ax[1].plot(g.sigma, g["f1_Data replay Sybil"], marker="o", label=m)
            ax[2].plot(g.sigma, g["f1_Disruptive"], marker="o", label=m)
        for axis, ttl in zip(ax, ("Macro-F1", "Data replay Sybil F1", "Disruptive F1")):
            axis.set_title(ttl); axis.set_xlabel("Replay noise sigma (m)"); axis.grid(alpha=0.3)
        ax[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(a.out / "F4_noisy_replay.png", dpi=300); plt.close(fig)
    except Exception as e:  # noqa: BLE001
        C.log(f"(figure skipped: {e})")
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    print(S.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
