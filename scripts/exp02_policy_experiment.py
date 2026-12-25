"""
exp02_policy_experiment.py - all models under every pseudonym policy, with statistics
=====================================================================================

Models (feature set _ training regime; S = released traces, R = 60 s rotation, M = mixed policies)
    B_S_pub          baseline with the published hyper-parameters (Baseline-S, the published pipeline)
    B_R, B_M         baseline trained on rotated / mixed-policy fleets (Baseline-R, Baseline-M)
    P_S, P_R, P_M    proposed detector (Proposed-S, Proposed-R, Proposed-M)
    noCross_M        ablation: linking without cross-identity evidence
    X_M, X_Mclean    extended variant with near-copy features, with / without replay-noise augmentation
  Features are computed on the full broadcast channel (all vehicles); the partitions decide only which
  labelled messages are used for fitting, selection and testing. Regime M = mixed policies plus replay-noise
  augmentation of the training and validation vehicles (test vehicles are never altered).
  Hyper-parameters: a small grid (TUNING_GRID) is searched on the mixed-policy validation vehicles for the
  pseudonym-keyed features (B) and the track-keyed features (X); the selected setting is used for every
  model keyed the same way.
  Evidence accumulation: the window W (messages per identity) is chosen on the same validation data,
  separately for pseudonym-keyed and track-keyed models. Every result is reported raw and accumulated.

Test conditions: as released, 300/120/60/30 s rotation, 60 s + 3/5/10 s silence, mixed policies.

Outputs in <out> (default results/)
  R01_partition_counts.csv          vehicles / messages / pseudonyms per class and partition
  R02_tuning.csv                    validation macro-F1 of every hyper-parameter setting
  R03_accumulation_window.csv       validation macro-F1 for each accumulation window
  R04_results_long.csv              every model x condition x (raw, accumulated), all metrics
  R05_macro_f1_matrix.csv           macro-F1 table (models x conditions)
  R06_bootstrap_ci.csv              95% paired vehicle-bootstrap intervals
  R07_paired_differences_holm.csv   paired differences, CI, bootstrap p, Holm-adjusted p, effect sizes
  R08_per_class_prf.csv             per-class precision, recall, F1 (with CI) and support
  R09_confusion_matrices.csv        confusion matrices (long format)
  R10_density_shift.csv             identity-density feature by policy (genuine messages)
  R11_factorial_ablation.csv        feature set x training regime x test condition
  F1_policy_robustness.png
Run:  python scripts/exp02_policy_experiment.py      (resumable; re-run the same command after an interruption)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

TARGET = C.TARGET
FAMILY_OF_SET = {k: v[0] for k, v in C.FEATURE_SETS.items()}
TUNE_GRID = C.TUNING_GRID
ACC_WINDOWS = [1, 2, 3, 5, 8, 10, 15, 20]


def model_list():
    m = {"B_S_pub": ("B", "S"), "B_R": ("B", "R"), "B_M": ("B", "M"),
         "P_S": ("P", "S"), "P_R": ("P", "R"), "P_M": ("P", "M"),
         "noCross_M": ("noCross", "M"), "X_M": ("X", "M")}
    m["X_Mclean"] = ("X", "M")            # regime M without replay-noise augmentation
    return m


def is_aug(model):
    """Regime M = mixed policies + replay-noise augmentation (except the X_Mclean ablation)."""
    return MODELS[model][1] == "M" and model != "X_Mclean"



MODELS = model_list()
HEADLINE = ["B_S_pub", "B_M", "P_S", "P_R", "P_M"]
LABEL = {"B_S_pub": "Baseline-S (published pipeline)", "B_R": "Baseline-R", "B_M": "Baseline-M",
         "P_S": "Proposed-S", "P_R": "Proposed-R", "P_M": "Proposed-M"}


def fam(fs):
    return FAMILY_OF_SET[fs]


class Main:
    def __init__(self, a):
        self.ctx = C.Ctx(a)
        self.a = a
        self.out, self.cache = self.ctx.out, self.ctx.cache
        self.sel_file = self.out / "R02_tuning_selection.json"
        self.acc_file = self.out / "R03_accumulation_selection.json"

    def table(self, part, policy, family, aug=False):
        return C.get_table(self.ctx, part, policy, family, aug=aug)

    # ---------------------------------------------------------------- partition counts
    def partition_counts(self):
        f = self.out / "R01_partition_counts.csv"
        if f.exists():
            return
        df = self.ctx.df.assign(split=self.ctx.split)
        g = df.groupby([TARGET, "split"]).agg(vehicles=("sender", "nunique"), messages=("messageID", "size"),
                                              pseudonyms=("senderPseudo", "nunique")).unstack("split")
        g.columns = [f"{a}_{b}" for a, b in g.columns]
        g.insert(0, "class_name", [C.CLASS_NAMES[i] for i in g.index])
        tot = g.drop(columns="class_name").sum()
        g.loc["total"] = ["Total"] + tot.tolist()
        g.to_csv(f)

    # ---------------------------------------------------------------- tuning
    def tune(self):
        if self.sel_file.exists():
            return json.loads(self.sel_file.read_text())
        rows, sel = [], {}
        for fs in ("B", "X"):
            family, cols = C.FEATURE_SETS[fs]
            tr, va = self.table("train", "mix", family, aug=True), self.table("val", "mix", family, aug=True)
            va_clean = self.table("val", "mix", family)
            best = (-1, None)
            for i, g in enumerate(TUNE_GRID):
                name = f"{fs}_M_t{i}"
                b, it = C.train_xgb(name, tr, va, cols, self.cache, C.xgb_params(g, self.a.seed), self.a.max_rounds)
                p = C.predict_proba(b, it, va_clean[cols]).argmax(1)
                mf = C.metrics(va_clean[TARGET].to_numpy(), p)["macro_f1"]
                rows.append({"feature_set": fs, "config": i, **g, "best_iteration": it + 1, "val_macro_f1": mf})
                C.log(f"  tuning {name}: validation macro-F1 {mf:.4f}")
                if mf > best[0]:
                    best = (mf, i)
            sel[fs] = best[1]
            del tr, va, va_clean
        pd.DataFrame(rows).round(5).to_csv(self.out / "R02_tuning.csv", index=False)
        C.write_json(sel, self.sel_file)
        return sel

    def params_for(self, model, sel):
        fs, _ = MODELS[model]
        if model == "B_S_pub":
            return C.xgb_params(None, self.a.seed)
        base = "B" if fs == "B" else "X"
        return C.xgb_params(TUNE_GRID[sel[base]], self.a.seed)

    def model_file_name(self, model, sel):
        """B_M and X_M are the selected tuning runs (no retraining)."""
        if model in ("B_M", "X_M"):
            return f"{model}_t{sel[model[0]]}"
        return model

    def load(self, model, sel):
        fs, _ = MODELS[model]
        return C.train_xgb(self.model_file_name(model, sel), None, None, C.FEATURE_SETS[fs][1], self.cache, {})

    def train_all(self, sel, wanted):
        for m in wanted:
            fs, reg = MODELS[m]
            name = self.model_file_name(m, sel)
            hf = self.cache / f"model_{name}_history.json"
            if hf.exists() and json.loads(hf.read_text()).get("done"):
                continue
            family, cols = C.FEATURE_SETS[fs]
            aug = is_aug(m)
            tr = self.table("train", C.REGIMES[reg], family, aug=aug)
            va = self.table("val", C.REGIMES[reg], family, aug=aug)
            if m == "B_S_pub":     # published settings: patience 30, at most 1500 rounds
                C.train_xgb(name, tr, va, cols, self.cache, self.params_for(m, sel), min(1500, self.a.max_rounds), 30)
            else:
                C.train_xgb(name, tr, va, cols, self.cache, self.params_for(m, sel), self.a.max_rounds)
            del tr, va

    # ---------------------------------------------------------------- accumulation window
    def choose_window(self, sel):
        if self.acc_file.exists():
            return json.loads(self.acc_file.read_text())
        rows, choice = [], {}
        for fs, family in (("B", "pseudo"), ("X", "track")):
            va = self.table("val", "mix", family)
            b, it = self.load(f"{fs}_M", sel)
            pr = C.predict_proba(b, it, va[C.FEATURE_SETS[fs][1]])
            y = va[TARGET].to_numpy()
            best = (-1, 1)
            for W in ACC_WINDOWS:
                p = C.accumulate(pr, va._track.to_numpy(), va.sendTime.to_numpy(), W)
                m = C.metrics(y, p)
                rows.append({"family": family, "window": W, "val_macro_f1": m["macro_f1"],
                             "val_genuine_false_alarm_pct": m["genuine_false_alarm_pct"]})
                if m["macro_f1"] > best[0]:
                    best = (m["macro_f1"], W)
            choice[family] = best[1]
            del va
        pd.DataFrame(rows).round(5).to_csv(self.out / "R03_accumulation_window.csv", index=False)
        C.write_json(choice, self.acc_file)
        return choice

    # ---------------------------------------------------------------- predictions
    def predictions(self, sel, win, wanted, settings):
        preds = {}
        for s in settings:
            tabs = {}
            for m in wanted:
                f = self.cache / f"pred_{m}_{s}.npz"
                if not f.exists():
                    fs, _ = MODELS[m]
                    family = fam(fs)
                    if family not in tabs:
                        tabs[family] = self.table("test", s, family)
                    tab = tabs[family]
                    b, it = self.load(m, sel)
                    pr = C.predict_proba(b, it, tab[C.FEATURE_SETS[fs][1]])
                    raw = pr.argmax(1).astype(np.int8)
                    acc = C.accumulate(pr, tab._track.to_numpy(), tab.sendTime.to_numpy(), win[family])
                    np.savez_compressed(f, raw=raw, acc=acc)
                d = np.load(f)
                preds[(m, s, "raw")], preds[(m, s, "acc")] = d["raw"], d["acc"]
            ref = self.ref_labels(s)
            for m in wanted:
                assert len(preds[(m, s, "raw")]) == len(ref), f"row mismatch for {m} {s}"
            C.log(f"Predictions ready: {s}")
            del tabs
        return preds

    def ref_labels(self, s):
        f = self.cache / f"labels_test_{s}.npz"
        if not f.exists():
            t = self.table("test", s, "pseudo")
            np.savez_compressed(f, y=t[TARGET].to_numpy(), sender=t.sender.to_numpy(), t=t.sendTime.to_numpy(),
                                n_ids=t.n_ids_nearby.to_numpy(), mid=t.messageID.to_numpy())
            tt = self.table("test", s, "track")
            assert (tt.messageID.to_numpy() == t.messageID.to_numpy()).all(), "pseudo/track tables misaligned"
        return np.load(f)["y"]

    # ---------------------------------------------------------------- statistics
    def statistics(self, preds, wanted, settings, win, sel):
        B = self.a.boot
        long, ci_rows, pr_rows, pc_rows, cm_rows = [], [], [], [], []
        main_metrics = ["macro_f1", "sybil_mean_f1", "genuine_false_alarm_pct", "binary_f1", "accuracy",
                        "balanced_acc", "mcc"]
        for s in settings:
            L = np.load(self.cache / f"labels_test_{s}.npz")
            y, snd = L["y"], L["sender"]
            st = C.Setting(y, snd, B, self.a.seed)
            for m in wanted:
                for v in ("raw", "acc"):
                    p = preds[(m, s, v)]
                    long.append({"model": m, "setting": s, "variant": v, **C.metrics(y, p, snd)})
                    key = f"{m}|{v}"
                    st.add(key, p)
                    pt, bs = st.point(key), st.boot(key)
                    for k in main_metrics:
                        lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
                        ci_rows.append({"setting": s, "model": m, "variant": v, "metric": k,
                                        "estimate": float(pt[k]), "ci_low": lo, "ci_high": hi})
                    if m in HEADLINE and s in ("none", "60", "60s10", "mix"):
                        f1b = bs["_f1"]
                        cm = st.M[key].sum(0).reshape(C.N_CLASSES, C.N_CLASSES)
                        for c in range(C.N_CLASSES):
                            sup = cm[c].sum()
                            if sup == 0:
                                continue
                            lo, hi = np.nanpercentile(f1b[:, c], [2.5, 97.5])
                            pc_rows.append({"setting": s, "model": m, "variant": v, "class": c,
                                            "class_name": C.CLASS_NAMES[c], "support": int(sup),
                                            "precision": float(pt["_prec"][c]), "recall": float(pt["_rec"][c]),
                                            "f1": float(pt["_f1"][c]), "f1_ci_low": lo, "f1_ci_high": hi})
                        nz = np.argwhere(cm > 0)
                        for i, j in nz:
                            cm_rows.append({"setting": s, "model": m, "variant": v, "true": int(i), "pred": int(j),
                                            "count": int(cm[i, j])})
            for (m1, v1, m2, v2, why) in self.comparisons(s, wanted):
                for k in ("macro_f1", "sybil_mean_f1", "genuine_false_alarm_pct", "binary_f1"):
                    r = C.paired_test(st, f"{m1}|{v1}", f"{m2}|{v2}", k)
                    base = st.point(f"{m2}|{v2}")[k]
                    rer = r["difference"] / (1 - base) if k != "genuine_false_alarm_pct" and base < 1 else np.nan
                    pr_rows.append({"setting": s, "model": m1, "variant": v1, "versus": m2, "versus_variant": v2,
                                    "question": why, "metric": k, **r, "relative_error_reduction": rer,
                                    "standardised_difference": r["difference"] / r["boot_sd"] if r["boot_sd"] > 0 else np.nan})
            C.log(f"Statistics done: {s}")
        long, ci, pr = pd.DataFrame(long), pd.DataFrame(ci_rows), pd.DataFrame(pr_rows)
        pr["p_holm"] = np.nan
        for k, g in pr.groupby("metric"):
            pr.loc[g.index, "p_holm"] = C.holm(g.p_value.to_numpy())
        pr["significant_holm_0.05"] = pr.p_holm < 0.05
        long.round(5).to_csv(self.out / "R04_results_long.csv", index=False)
        ci.round(5).to_csv(self.out / "R06_bootstrap_ci.csv", index=False)
        pr.round(6).to_csv(self.out / "R07_paired_differences_holm.csv", index=False)
        pd.DataFrame(pc_rows).round(5).to_csv(self.out / "R08_per_class_prf.csv", index=False)
        pd.DataFrame(cm_rows).to_csv(self.out / "R09_confusion_matrices.csv", index=False)
        mat = long.pivot_table(index=["model", "variant"], columns="setting", values="macro_f1")
        mat = mat.reindex(columns=[s for s in C.TEST_POLICIES if s in mat.columns])
        mat.round(4).to_csv(self.out / "R05_macro_f1_matrix.csv")
        fac = long[long.model.str.contains("_") & ~long.model.eq("B_S_pub")].copy()
        fac["feature_set"] = fac.model.str.rsplit("_", n=1).str[0]
        fac["regime"] = fac.model.str.rsplit("_", n=1).str[1]
        fac.pivot_table(index=["feature_set", "regime", "variant"], columns="setting", values="macro_f1") \
            .reindex(columns=[s for s in C.TEST_POLICIES if s in mat.columns]).round(4) \
            .to_csv(self.out / "R11_factorial_ablation.csv")
        return long, ci, pr

    @staticmethod
    def comparisons(s, wanted):
        c = []
        have = set(wanted)

        def add(m1, v1, m2, v2, why):
            if m1 in have and m2 in have:
                c.append((m1, v1, m2, v2, why))
        if s == "none":
            add("P_S", "raw", "B_S_pub", "raw", "released traces: proposed vs published pipeline")
        add("P_M", "raw", "B_M", "raw", "proposed vs baseline, both mixed-policy trained")
        add("P_M", "acc", "B_M", "acc", "same, both with evidence accumulation")
        add("P_M", "acc", "P_M", "raw", "gain from evidence accumulation")
        add("P_M", "raw", "P_R", "raw", "policy-diverse vs rotation-only training")
        add("P_R", "raw", "B_R", "raw", "proposed vs baseline, both rotation trained")
        add("P_M", "raw", "B_S_pub", "raw", "proposed vs published pipeline as deployed")
        add("P_M", "raw", "noCross_M", "raw", "ablation: cross-identity evidence")
        add("X_M", "raw", "X_Mclean", "raw", "extended variant: replay-noise augmentation")
        return c

    def density_shift(self, settings):
        from scipy.stats import ks_2samp
        rows = []
        ref = None
        for s in settings:
            L = np.load(self.cache / f"labels_test_{s}.npz")
            g = L["n_ids"][L["y"] == 0]
            if s == "none":
                ref = g
            ks = ks_2samp(g, ref).statistic if ref is not None else np.nan
            rows.append({"setting": s, "genuine_messages": len(g), "mean": g.mean(), "median": np.median(g),
                         "p90": np.percentile(g, 90), "p99": np.percentile(g, 99), "ks_vs_released": ks})
        pd.DataFrame(rows).round(4).to_csv(self.out / "R10_density_shift.csv", index=False)

    def figure(self, long):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            sets = [s for s in C.TEST_POLICIES if s in set(long.setting)]
            fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
            for m, v in (("B_S_pub", "raw"), ("B_M", "raw"), ("P_R", "raw"), ("P_M", "raw"), ("B_M", "acc"),
                         ("P_M", "acc")):
                d = long[(long.model == m) & (long.variant == v)].set_index("setting").reindex(sets)
                if d.macro_f1.isna().all():
                    continue
                lab = LABEL.get(m, m) + (" + accumulation" if v == "acc" else "")
                for axis, k in zip(ax, ("macro_f1", "sybil_mean_f1", "genuine_false_alarm_pct")):
                    axis.plot([C.POLICY_LABEL[s] for s in sets], d[k].to_numpy(), marker="o",
                              linestyle="--" if v == "acc" else "-", label=lab)
            for axis, ttl in zip(ax, ("Macro-F1", "Mean Sybil F1", "Genuine messages flagged (%)")):
                axis.set_title(ttl); axis.grid(alpha=0.3); axis.tick_params(axis="x", rotation=40)
            ax[0].legend(fontsize=7)
            fig.tight_layout(); fig.savefig(self.out / "F1_policy_robustness.png", dpi=300); plt.close(fig)
        except Exception as e:  # noqa: BLE001
            C.log(f"(figure skipped: {e})")


def main() -> int:
    ap = C.base_parser(__doc__)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--settings", default=",".join(C.TEST_POLICIES))
    a = ap.parse_args()
    M = Main(a)
    wanted = [m for m in a.models.split(",") if m in MODELS]
    settings = [s for s in a.settings.split(",") if s in C.TEST_POLICIES]
    M.partition_counts()
    sel = M.tune()
    C.log(f"Selected hyper-parameters: pseudonym-keyed -> {TUNE_GRID[sel['B']]}, track-keyed -> {TUNE_GRID[sel['X']]}")
    M.train_all(sel, wanted)
    win = M.choose_window(sel)
    C.log(f"Accumulation windows: {win}")
    preds = M.predictions(sel, win, wanted, settings)
    long, ci, pr = M.statistics(preds, wanted, settings, win, sel)
    M.density_shift(settings)
    M.figure(long)
    C.write_json({"args": vars(a), "tuning": {k: TUNE_GRID[v] for k, v in sel.items()}, "accumulation": win,
                  "environment": C.environment(), "linker": C.LINKER_DEFAULT}, a.out / "R00_config_main.json")
    pd.set_option("display.width", 250)
    print("\n" + "=" * 110)
    print("Macro-F1 (raw / accumulated)\n" + pd.read_csv(a.out / "R05_macro_f1_matrix.csv").to_string(index=False))
    show = pr[pr.metric == "macro_f1"][["setting", "model", "variant", "versus", "versus_variant", "difference",
                                        "ci_low", "ci_high", "p_holm"]]
    print("\nPaired macro-F1 differences (Holm-adjusted)\n" + show.round(4).to_string(index=False))
    print("=" * 110)
    C.log(f"Outputs in {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
