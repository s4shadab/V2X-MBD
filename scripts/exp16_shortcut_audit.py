"""
exp16_shortcut_audit.py - shortcut audit across detector families (run after exp02 and exp07)
===============================================================================================

Question: do detectors of every common design learn the two benchmark shortcuts (honest vehicles never
change pseudonym; honest beacons are always 1.0 s apart), and does the remedy (track-keyed
history, cross-identity evidence, policy- and receiver-diverse training) remove the failure for each?

Detector families
  XGB  gradient-boosted trees on the published per-message and consecutive-message features (exp02/exp07)
  GRU  recurrent sequence model over the last 10 messages of an identity          (nn_models.py)
  CHK  plausibility checks combined by a multilayer perceptron                    (nn_models.py)
  IDT  shortcut probe: gradient-boosted trees on the identity-timing features only (time since the
       previous message of the pseudonym, its message count, mean interval). It knows nothing about motion.

Forms of each family
  S   as published: pseudonym-keyed, trained on the released traces
  M   with the remedy: track-keyed, + cross-identity and linking inputs, trained on the mixed-policy fleet
  Rx  with the remedy, trained on simulated receiver views (as P_Rx in exp07)
  (XGB S/M/Rx are the models B_S_pub / P_M / P_Rx of exp02 and exp07; IDT has the S form only.)

Test conditions
  global view: released traces, 60 s rotation, 60 s + 10 s silent periods, mixed policies (test vehicles)
  single receivers: R = 300 m, 10% loss, the 200 test receivers of exp07 (classes 1-4 excluded)

Outputs (in <out>, default results/)
  R60_audit.csv              every family x form x condition: macro-F1, Sybil F1, genuine false alarms (95% CI)
  R61_audit_paired.csv       remedy minus as-published per family and condition (paired bootstrap, Holm)
  R62_probe_per_class.csv    per-class F1 of the identity-timing probe and of each as-published model
  R63_false_alarm_source.csv genuine false alarms of each model split by message type: first message of a
                             pseudonym, irregular interval (|dt - 1 s| > 0.05 s), steady
Run:  python scripts/exp16_shortcut_audit.py      (resumable)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import nn_models as N  # noqa: E402
import exp07_single_receivers as E7  # noqa: E402

TARGET = C.TARGET
GLOBAL = ["none", "60", "60s10", "mix"]
RX_CFG = (300.0, 0.1)
IDT_COLS = C.IDENTITY
NN_MODELS = {   # name -> (kind, remedy, regime)
    "GRU_S": ("GRU", False, "S"), "GRU_M": ("GRU", True, "M"), "GRU_Rx": ("GRU", True, "Rx"),
    "CHK_S": ("CHK", False, "S"), "CHK_M": ("CHK", True, "M"), "CHK_Rx": ("CHK", True, "Rx"),
}
XGB_MODELS = {"XGB_S": "B_S_pub", "XGB_M": "P_M", "XGB_Rx": "P_Rx", "IDT_S": "IDT_S"}   # audit name -> trained model
FAMILY = {"XGB": "Gradient-boosted trees (published features)", "GRU": "Recurrent sequence model",
          "CHK": "Plausibility checks + MLP", "IDT": "Identity-timing probe"}
FORM = {"S": "as published", "M": "remedy, mixed-policy training", "Rx": "remedy, receiver-view training"}


def fam_of(model):
    """Identity family of the feature table a model reads."""
    return "pseudo" if model.endswith("_S") else "track"


class Audit:
    def __init__(self, a):
        self.a = a
        self.ctx = C.Ctx(a)
        self.cache, self.out = self.ctx.cache, C.results_dir(a)
        self.det = {}
        self.ep = dict(max_epochs=2 if a.quick else a.max_epochs, epoch_size=20_000 if a.quick else a.epoch_size,
                       patience=4)

    # ------------------------------------------------------------------ training
    def train_sets(self, regime):
        if regime == "S":
            return (C.get_table(self.ctx, "train", "none", "pseudo"), C.get_table(self.ctx, "val", "none", "pseudo"))
        if regime == "M":
            return (C.get_table(self.ctx, "train", "mix", "track", aug=True), C.get_table(self.ctx, "val", "mix", "track"))
        return (E7.build_training_set(self.ctx, self.a, "train", self.a.train_receivers)["track"],
                E7.build_training_set(self.ctx, self.a, "val", self.a.val_receivers)["track"])

    def train(self):
        for name, (kind, remedy, regime) in NN_MODELS.items():
            done = (self.cache / f"nn_{name}_done.json").exists()
            tr, va = (None, None) if done else self.train_sets(regime)
            self.det[name] = N.train_detector(name, kind, remedy, tr, va, self.cache, self.a.seed, **self.ep)
            del tr, va
        hf = self.cache / "model_IDT_S_history.json"
        if not (hf.exists() and '"done": true' in hf.read_text()):
            tr, va = self.train_sets("S")
            C.train_xgb("IDT_S", tr, va, IDT_COLS, self.cache, C.xgb_params(None, self.a.seed),
                        min(1500, self.a.max_rounds), 30)
            del tr, va
        self.xgb = {k: C.load_model(self.a.out, v) for k, v in XGB_MODELS.items()}

    def predict(self, model, tabs):
        t = tabs[fam_of(model)]
        if model in self.det:
            return self.det[model].predict_proba(t).argmax(1).astype(np.int8)
        b, it, cols = self.xgb[model]
        return C.predict_proba(b, it, t[cols]).argmax(1).astype(np.int8)

    def models(self):
        return list(XGB_MODELS) + list(NN_MODELS)

    # ------------------------------------------------------------------ global view
    def global_view(self):
        res = {}
        for s in GLOBAL:
            f = self.cache / f"audit_global_{s}.npz"
            if not f.exists():
                tabs = {"pseudo": C.get_table(self.ctx, "test", s, "pseudo"),
                        "track": C.get_table(self.ctx, "test", s, "track")}
                assert (tabs["pseudo"].messageID.to_numpy() == tabs["track"].messageID.to_numpy()).all()
                P = {}
                for m in self.models():
                    src = {k: v for k, v in XGB_MODELS.items() if k in ("XGB_S", "XGB_M")}.get(m)
                    pf = self.cache / f"pred_{src}_{s}.npz" if src else None
                    P[m] = np.load(pf)["raw"] if pf is not None and pf.exists() else self.predict(m, tabs)
                tp = tabs["pseudo"]
                np.savez_compressed(f, y=tp[TARGET].to_numpy(), unit=tp.sender.to_numpy(),
                                    first=(tp.msg_index.to_numpy() == 0), dt=tp.dt.to_numpy(), **P)
                C.log(f"Audit predictions ready: global view, {s}")
                del tabs
            res[s] = dict(np.load(f))
        return res

    # ------------------------------------------------------------------ single receivers
    def receivers(self):
        R, loss = RX_CFG
        f = self.cache / f"audit_rx_R{int(R)}_loss{int(loss * 100)}.npz"
        if f.exists():
            return dict(np.load(f))
        RX = E7.Receivers(self.ctx, aug=False)
        recs = E7.pick_receivers(self.ctx, "test", self.a.receivers, self.a.seed)
        traj = RX.trajectories(recs)
        rr = np.random.default_rng(self.a.seed + int(R) + int(loss * 1000))     # same draws as exp07
        acc = {k: [] for k in ["y", "unit", "first", "dt"] + self.models()}
        for i, r in enumerate(recs):
            idx = RX.receive(traj[r], r, R, loss, rr)
            if len(idx) < 20:
                continue
            sub, tabs = RX.tables(idx)
            lab = sub._split.to_numpy() == "test"
            if lab.sum() == 0:
                continue
            for m in self.models():
                acc[m].append(self.predict(m, tabs)[lab])
            tp = tabs["pseudo"]
            acc["y"].append(sub[TARGET].to_numpy()[lab]); acc["unit"].append(np.full(int(lab.sum()), i))
            acc["first"].append((tp.msg_index.to_numpy() == 0)[lab]); acc["dt"].append(tp.dt.to_numpy()[lab])
            if (i + 1) % 50 == 0:
                C.log(f"  receivers: {i + 1}/{len(recs)}")
        out = {k: np.concatenate(v) for k, v in acc.items()}
        np.savez_compressed(f, **out)
        return out

    # ------------------------------------------------------------------ statistics
    def stats(self, views):
        rows, paired, probe, src = [], [], [], []
        for cond, D in views.items():
            st = C.Setting(D["y"], D["unit"], self.a.boot, self.a.seed)
            for m in self.models():
                st.add(m, D[m])
                pt, bs = st.point(m), st.boot(m)
                fam, form = m.split("_")
                row = {"condition": cond, "model": m, "family": FAMILY[fam], "form": FORM[form]}
                for k in ("macro_f1", "sybil_mean_f1", "genuine_false_alarm_pct"):
                    lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
                    row.update({k: float(pt[k]), f"{k}_ci_low": lo, f"{k}_ci_high": hi})
                rows.append(row)
                if form == "S":
                    for c in range(C.N_CLASSES):
                        if (D["y"] == c).any():
                            probe.append({"condition": cond, "model": m, "class": c, "class_name": C.CLASS_NAMES[c],
                                          "f1": float(pt["_f1"][c])})
                    gen = D["y"] == 0
                    fa = gen & (D[m] != 0)
                    irregular = ~D["first"] & (np.abs(np.nan_to_num(D["dt"], nan=1.0) - 1.0) > 0.05)
                    for lab, msk in (("first message of a pseudonym", D["first"]), ("irregular interval", irregular),
                                     ("steady", ~D["first"] & ~irregular)):
                        g = gen & msk
                        src.append({"condition": cond, "model": m, "message_type": lab,
                                    "genuine_messages": int(g.sum()),
                                    "false_alarm_pct": 100 * float(fa[g].mean()) if g.any() else np.nan,
                                    "share_of_false_alarms_pct": 100 * float(fa[g].sum() / max(fa.sum(), 1))})
            for fam in ("XGB", "GRU", "CHK"):
                for form in ("M", "Rx"):
                    for k in ("macro_f1", "genuine_false_alarm_pct", "sybil_mean_f1"):
                        d = C.paired_test(st, f"{fam}_{form}", f"{fam}_S", k)
                        paired.append({"condition": cond, "family": FAMILY[fam], "comparison": f"{form} - S",
                                       "metric": k, **d})
        P = pd.DataFrame(paired)
        P["p_holm"] = C.holm(P.p_value.to_numpy())
        pd.DataFrame(rows).round(5).to_csv(self.out / "R60_audit.csv", index=False)
        P.round(6).to_csv(self.out / "R61_audit_paired.csv", index=False)
        pd.DataFrame(probe).round(5).to_csv(self.out / "R62_probe_per_class.csv", index=False)
        pd.DataFrame(src).round(5).to_csv(self.out / "R63_false_alarm_source.csv", index=False)
        return pd.DataFrame(rows)


def main() -> int:
    ap = C.base_parser(__doc__)
    ap.add_argument("--receivers", type=int, default=200)
    ap.add_argument("--train-receivers", type=int, default=1200)
    ap.add_argument("--val-receivers", type=int, default=300)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--epoch-size", type=int, default=1_000_000)
    a = ap.parse_args()
    if a.quick:
        a.receivers, a.train_receivers, a.val_receivers = min(a.receivers, 20), min(a.train_receivers, 80), \
            min(a.val_receivers, 30)
    A = Audit(a)
    A.train()
    views = {**{f"global {s}": d for s, d in A.global_view().items()},
             f"receiver R={int(RX_CFG[0])} m, loss {int(RX_CFG[1] * 100)}%": A.receivers()}
    S = A.stats(views)
    pd.set_option("display.width", 250)
    print(S[["condition", "model", "macro_f1", "sybil_mean_f1", "genuine_false_alarm_pct"]].round(4).to_string(index=False))
    C.log(f"Outputs in {A.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
