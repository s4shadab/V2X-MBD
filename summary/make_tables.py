"""
make_tables.py - collects the result files into summary tables.

Usage:  python summary/make_tables.py [RESULTS_DIR]        (default: results/)
Output: summary/output/tables.json
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parent.parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results"
U = str(RES) + "/"
M = U
OUTDIR = REPO / "summary" / "output"
OUTDIR.mkdir(parents=True, exist_ok=True)


def main_metrics() -> pd.DataFrame:
    """Main metrics with 95% intervals (R41) and per-class F1 (R42), one row per configuration and policy."""
    m = pd.read_csv(M + "R41_main_metrics.csv")
    m = m[m.variant == "raw"].rename(columns={"configuration": "config"}).copy()
    for c in [c for c in m.columns if c.endswith("_ci")]:
        k = c[:-3]
        lo_hi = m[c].astype(str).str.split("-", n=1, expand=True)
        m[k + "_lo"], m[k + "_hi"] = lo_hi[0].astype(float), lo_hi[1].astype(float)
        m = m.drop(columns=c)
    pc = pd.read_csv(M + "R42_main_per_class.csv")
    pc = pc[pc.variant == "raw"].pivot_table(index=["setting", "configuration"], columns="class", values="f1")
    pc.columns = [f"f1_c{int(c)}" for c in pc.columns]
    pc = pc.reset_index().rename(columns={"configuration": "config"})
    m["setting"], pc["setting"] = m.setting.astype(str), pc.setting.astype(str)
    return m.merge(pc, on=["setting", "config"], how="left")


T = {}
f4 = lambda v: "–" if pd.isna(v) else f"{v:.4f}"
f3 = lambda v: "–" if pd.isna(v) else f"{v:.3f}"
f2 = lambda v: "–" if pd.isna(v) else f"{v:.2f}"
f1 = lambda v: "–" if pd.isna(v) else f"{v:.1f}"
pct = lambda v: "–" if pd.isna(v) else (f"{v:.3f}" if v < 1 else f"{v:.2f}")
CI = lambda v, lo, hi: f"{v:.4f} [{lo:.4f}, {hi:.4f}]"
POL = ["none", "300", "120", "60", "30", "60s3", "60s5", "60s10", "mix"]
PL = {"none": "Released", "300": "300 s", "120": "120 s", "60": "60 s", "30": "30 s", "60s3": "60 s + 3 s",
      "60s5": "60 s + 5 s", "60s10": "60 s + 10 s", "mix": "Mixed"}
CN = {0: "Genuine", 1: "Constant position", 2: "Constant position offset", 3: "Random position", 4: "Random position offset",
      5: "Constant speed", 6: "Constant speed offset", 7: "Random speed", 8: "Random speed offset", 9: "Eventual stop",
      10: "Disruptive", 11: "Data replay", 12: "Delayed messages", 13: "DoS", 14: "DoS random", 15: "DoS disruptive",
      16: "Grid Sybil", 17: "Data replay Sybil", 18: "DoS random Sybil", 19: "DoS disruptive Sybil"}

L = main_metrics()
LG = pd.read_csv(U + "R04_results_long.csv"); LG = LG[LG.variant == "raw"]
def g(cfg, s): return L[(L.config == cfg) & (L.setting == s)].iloc[0]

# ---- partition counts
P = pd.read_csv(U + "R01_partition_counts.csv")
rows = []
for _, r in P.iterrows():
    rows.append([str(r["class"]) if r["class"] != "total" else "", r.class_name,
                 f"{int(r.vehicles_train):,} / {int(r.vehicles_val):,} / {int(r.vehicles_test):,}",
                 f"{int(r.messages_train):,} / {int(r.messages_val):,} / {int(r.messages_test):,}",
                 f"{int(r.pseudonyms_train):,} / {int(r.pseudonyms_val):,} / {int(r.pseudonyms_test):,}"])
T["partition"] = rows

# ---- static comparison with reported results (Proposed-S)
ps, bs = g("Proposed-S", "none"), g("Baseline-S", "none")
T["static_ps"] = {k: float(ps[k]) for k in ps.index if k not in ("setting", "config", "model", "variant")}
T["static_bs"] = {k: float(bs[k]) for k in bs.index if k not in ("setting", "config", "model", "variant")}
rows = []
for lab, k in (("Accuracy", "accuracy"), ("Macro precision", "macro_precision"), ("Macro recall (balanced accuracy)", "balanced_acc"),
               ("Macro F1", "macro_f1"), ("Weighted F1", "weighted_f1"), ("MCC", "mcc"),
               ("Binary F1 (misbehaving vs genuine)", "binary_f1"), ("Vehicle-level macro F1", "vehicle_macro_f1"),
               ("Mean Sybil F1", "sybil_mean_f1"), ("Genuine false alarms (%)", "genuine_false_alarm_pct")):
    def cell(r):
        if f"{k}_lo" in r and not pd.isna(r.get(f"{k}_lo", np.nan)):
            return (f"{r[k]:.3f} [{r[k+'_lo']:.3f}, {r[k+'_hi']:.3f}]" if k == "genuine_false_alarm_pct"
                    else CI(r[k], r[k + "_lo"], r[k + "_hi"]))
        return f"{r[k]:.4f}"
    rows.append([lab, cell(bs), cell(ps)])
T["static"] = rows

# ---- policy tables
cfgs = [("Baseline-S", "B_S_pub"), ("Baseline-R", "B_R"), ("Baseline-M", "B_M"),
        ("Proposed-S", "P_S"), ("Proposed-R", "P_R"), ("Proposed-M", "P_M")]
for key, metric, fmt in (("pol_f1", "macro_f1", f4), ("pol_syb", "sybil_mean_f1", f3), ("pol_fa", "genuine_false_alarm_pct", pct)):
    rows = []
    for lab, m in cfgs:
        d = LG[LG.model == m].set_index("setting")
        rows.append([lab] + [fmt(d.loc[s, metric]) for s in POL])
    T[key] = rows

# ---- per class
pcl = []
for c in range(20):
    pcl.append([str(c), CN[c]] + [f3(g(cfg, s)[f"f1_c{c}"]) for cfg, s in
                (("Baseline-S", "none"), ("Proposed-S", "none"), ("Baseline-M", "mix"), ("Proposed-M", "mix"))])
T["per_class"] = pcl

# ---- shortcut tables
B = pd.read_csv(M + "R21b_beacon_interval_shortcut.csv")
rows = []
for _, r in B.iterrows():
    v = r["view"]
    if v.startswith("global"):
        if not any(x in v for x in ("class 0 ", "class 13 ", "class 16 ", "class 17 ", "class 18 ")):
            continue
        name = "Global view: " + v.split(" ", 3)[3]
    else:
        name = "Single receiver: " + v.replace("single receiver, ", "")
    rows.append([name, f"{int(r.intervals):,}", f"{r.median_s:.2f}", f1(r["share_within_0.95_1.05_s_pct"]), f1(r["share_above_1.5_s_pct"])])
T["beacon"] = rows

# ---- receivers
R = pd.read_csv(M + "R20_receiver_view.csv"); R = R[R.variant == "raw"]
rows = []
for (rng, loss), d in R.groupby(["range_m", "loss_pct"], sort=False):
    def v(m, view):
        x = d[(d.model == m) & (d.view == view)].iloc[0]
        return x
    for m, view, lab in (("B_M", "local", "Baseline-M (global-view training)"), ("P_M", "local", "Proposed-M (global-view training)"),
                         ("B_Rx", "local", "Baseline-Rx"), ("P_Rx", "local", "Proposed-Rx"),
                         ("P_M", "global", "Proposed-M, global observer (same messages)")):
        x = v(m, view)
        rows.append([f"{int(rng)} m, {int(loss)}%" if lab.startswith("Baseline-M") else "", lab,
                     f"{x.macro_f1:.4f} [{x.macro_f1_ci_low:.4f}, {x.macro_f1_ci_high:.4f}]", f3(x.sybil_mean_f1),
                     pct(x.genuine_false_alarm_pct)])
T["receivers"] = rows
T["receivers_pairs"] = {f"{int(a)}_{int(b)}": int(d.pairs.iloc[0]) for (a, b), d in R.groupby(["range_m", "loss_pct"])}

# ---- privacy
PR = pd.read_csv(U + "R13_privacy_summary.csv"); PR["policy"] = PR.policy.astype(str)
rows = []
for pol in ["300", "60", "30", "60s3", "60s10", "mix"]:
    for name, lab in (("detector linker (3 s)", "Detector linker (3 s)"), ("Kalman/GNN eavesdropper (3 s)", "Kalman tracker (3 s)"),
                      ("Kalman/GNN eavesdropper (15 s)", "Kalman tracker (15 s)")):
        x = PR[(PR.policy == pol) & (PR.linker == name)].iloc[0]
        rows.append([PL[pol] if name.startswith("detector") else "", lab, f1(x.immediate_link_accuracy_pct),
                     f1(x.linked_to_other_vehicle_pct), f1(x.tracked_share_of_trip_pct),
                     f2(x.anonymity_set_mean), f1(x.unique_candidate_pct)])
T["privacy"] = rows

# ---- adaptive attacks
A = pd.read_csv(U + "R16_adaptive_attacks.csv"); A = A[A.variant == "raw"]
def ar(att, m): return A[(A.attack.str.startswith(att)) & (A.model == m)].iloc[0]
rows = []
for att, lab in (("none", "No attack"), ("A ", "Track hijacking"), ("B ", "Trajectory-mimicry Sybil ghosts"),
                 ("C ", "Change-timing manipulation"), ("D noisy replay sigma=0.25", "Noisy replay, 0.25 m"),
                 ("D noisy replay sigma=0.5", "Noisy replay, 0.5 m"), ("D noisy replay sigma=1.0", "Noisy replay, 1 m"),
                 ("D noisy replay sigma=2.0", "Noisy replay, 2 m")):
    b, p = ar(att, "B_M"), ar(att, "P_M")
    if att == "A ":
        extra = f"{b.injected_detected_pct:.1f} / {p.injected_detected_pct:.1f}"
    elif att == "B ":
        extra = f"{b.ghosts_detected_pct:.1f} / {p.ghosts_detected_pct:.1f}"
    else:
        extra = "–"
    rows.append([lab, f4(b.macro_f1), f4(p.macro_f1), pct(b.genuine_false_alarm_pct), pct(p.genuine_false_alarm_pct), extra])
T["adaptive"] = rows
T["hijack"] = {m: {k: float(ar("A ", m)[k]) for k in ("hijack_success_pct", "injected_detected_pct", "injected_detected_after_drift_pct",
               "victim_next_pseudonym_false_alarm_pct", "victim_false_alarm_pct_without_attack")} for m in ("B_M", "P_M", "X_M")}
Aacc = pd.read_csv(U + "R16_adaptive_attacks.csv")
T["hijack_acc"] = float(Aacc[(Aacc.attack.str.startswith("A ")) & (Aacc.model == "P_M") & (Aacc.variant == "acc")].injected_detected_pct.iloc[0])

# ---- competitors
K = pd.read_csv(M + "R18_competitors.csv"); K = K[K.variant == "raw"]
KP = pd.read_csv(M + "R19_competitors_paired.csv"); KP = KP[(KP.variant == "raw") & (KP.metric == "macro_f1")]
T["kalman"] = [[PL[s], f4(K[(K.setting == s) & (K.model == "P_M")].macro_f1.iloc[0]),
                f4(K[(K.setting == s) & (K.model == "K_M")].macro_f1.iloc[0]),
                f"{KP[(KP.setting == s) & (KP.versus == 'K_M')].difference.iloc[0]:+.4f} "
                f"[{KP[(KP.setting == s) & (KP.versus == 'K_M')].ci_low.iloc[0]:+.4f}, "
                f"{KP[(KP.setting == s) & (KP.versus == 'K_M')].ci_high.iloc[0]:+.4f}]"]
               for s in ("none", "60", "60s10", "mix")]

# ---- sensitivity
S = pd.read_csv(M + "R14_sensitivity_validation.csv")
nm = {"gate_base": "Position gate base g0 (m)", "gate_rate": "Position gate growth g1 (m/s)", "spd_tol": "Speed gate base s0 (m/s)",
      "spd_rate": "Speed gate growth (m/s²)", "min_silence": "Minimum silence (s)", "max_gap": "Maximum gap Δt_max (s)",
      "cell": "Spatial cell (m)", "history_window": "History window (messages)", "density_cell_m": "Density cell (m)"}
rows = []
for p_, d in S.groupby("parameter", sort=False):
    rows.append([nm.get(p_, p_), ", ".join(f"{v:g}" for v in d.value), f"{d.macro_f1.min():.4f}–{d.macro_f1.max():.4f}",
                 f"{d.genuine_false_alarm_pct.min():.3f}–{d.genuine_false_alarm_pct.max():.3f}"])
T["sensitivity"] = rows

# ---- SHAP validation
FI = pd.read_csv(M + "R26_shap_fidelity.csv")
ST = pd.read_csv(M + "R27_shap_stability.csv")
T["fidelity"] = [[r.intervention, f3(r.mean_prob_drop), f1(r.decisions_changed_pct)] for r in FI.itertuples()
                 if "additivity" not in r.intervention and "needed" not in r.intervention]
T["fidelity_extra"] = {r.intervention: float(r.mean_prob_drop) for r in FI.itertuples()}
st = ST.groupby("comparison")[["group_rank_spearman", "top10_feature_jaccard"]].mean()
T["stability"] = [[k, f3(v.group_rank_spearman), f3(v.top10_feature_jaccard)] for k, v in st.iterrows()]

# ---- runtime
LT = pd.read_csv(M + "R31_latency.csv")
T["latency"] = [[r.stage, f1(r.mean_us), f1(r.median_us), f1(r.p99_us)] for r in LT.itertuples() if "throughput" not in r.stage]
T["throughput"] = float(LT[LT.stage.str.startswith("throughput")].mean_us.iloc[0])

# ---- main-model tables (exp13)
for key, f in (("factorial", "R40_factorial_main.csv"), ("noroad", "R44_main_no_road.csv"), ("period", "R45_main_cross_period.csv"),
               ("linkerr", "R46_main_link_error_effect.csv")):
    T[key + "_ready"] = os.path.exists(M + f)
if T["factorial_ready"]:
    F = pd.read_csv(M + "R40_factorial_main.csv")
    rows = []
    for s in ("none", "60", "60s10", "mix"):
        for var in ("+ motion linking", "+ cross-identity evidence", "+ both (Proposed-M)"):
            x = F[(F.setting == s) & (F.variant == var) & (F.metric == "macro_f1")].iloc[0]
            y = F[(F.setting == s) & (F.variant == var) & (F.metric == "sybil_mean_f1")].iloc[0]
            z = F[(F.setting == s) & (F.variant == var) & (F.metric == "genuine_false_alarm_pct")].iloc[0]
            rows.append([PL[s] if var.startswith("+ motion") else "", var, f4(x.value),
                         f"{x.difference:+.4f} [{x.ci_low:+.4f}, {x.ci_high:+.4f}]", f3(y.value), pct(z.value)])
    T["factorial"] = rows
    T["factorial_raw"] = F.to_dict("records")
if T["noroad_ready"]:
    NR = pd.read_csv(M + "R44_main_no_road.csv"); NR = NR[NR.metric == "macro_f1"]
    T["noroad"] = [[PL[r.setting], f4(r.with_road), f4(r.without_road), f"{r.difference:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]"]
                   for r in NR.itertuples()]
if T["period_ready"]:
    PE = pd.read_csv(M + "R45_main_cross_period.csv")
    lab = {0: "departing before 12:00", 1: "departing after 12:00"}
    T["period"] = [[lab[r.train_period], lab[r.test_period], r.kind, f"{r.macro_f1:.4f} [{r.macro_f1_ci_low:.4f}, {r.macro_f1_ci_high:.4f}]",
                    pct(r.genuine_false_alarm_pct)] for r in PE.itertuples()]
if T["linkerr_ready"]:
    LE = pd.read_csv(M + "R46_main_link_error_effect.csv")
    T["linkerr"] = LE.to_dict("records")
# ---- shortcut audit across detector families (exp16) and VeReMi receiver logs (exp17)
T["audit_ready"] = os.path.exists(M + "R60_audit.csv")
if T["audit_ready"]:
    AU = pd.read_csv(M + "R60_audit.csv")
    RXC = [c for c in AU.condition.unique() if c.startswith("receiver")][0]
    rows = []
    for m in ("XGB_S", "XGB_M", "XGB_Rx", "GRU_S", "GRU_M", "GRU_Rx", "CHK_S", "CHK_M", "CHK_Rx", "IDT_S"):
        r = [m]
        for c in ("global none", "global 60", "global mix", RXC):
            x = AU[(AU.condition == c) & (AU.model == m)].iloc[0]
            glob_rx = m.endswith("_Rx") and c != RXC
            r += ["–", "–"] if glob_rx else [f"{x.macro_f1:.3f}", f"{x.genuine_false_alarm_pct:.2f}"]
        rows.append(r)
    T["audit"] = rows
T["veremi_ready"] = os.path.exists(M + "R65_veremi_receiver_intervals.csv")
if T["veremi_ready"]:
    VR = pd.read_csv(M + "R65_veremi_receiver_intervals.csv")
    T["veremi"] = VR[VR.simulation == "ALL"].iloc[0].to_dict()
# ---- robustness checks (exp18-exp25): seeds and unseen policies, equivalence, vehicle and receiver level,
#      shortcut cause, burst loss, deletion rules, bounded streaming, confusion matrices, VeReMi NextGen
for key, f in (("cache_count", "R70_cache_count_check.csv"), ("seeds", "R72_seed_policy_repeats.csv"), ("unseen", "R73_unseen_policies.csv"),
               ("equivalence", "R74_linking_equivalence.csv"), ("vehicle_level", "R75_vehicle_level_false_alarms.csv"),
               ("nextgen_check", "R76_nextgen_alias_and_gap_check.csv"), ("nextgen_audit", "R78_nextgen_audit.csv"),
               ("nextgen_data", "R78b_nextgen_data.csv"), ("shortcut_cause", "R80_shortcut_cause.csv"),
               ("burst_loss", "R81_receiver_burst_loss.csv"), ("receiver_level", "R82_receiver_level_false_alarms.csv"),
               ("deletion_rules", "R83_deletion_tests.csv"), ("bounded_stream", "R84_runtime_bounded.csv"),
               ("confusion", "R85_confusion_matrices.csv")):
    T[key + "_ready"] = os.path.exists(M + f)
    if T[key + "_ready"]:
        T[key] = pd.read_csv(M + f).to_dict("records")
if T["seeds_ready"]:
    SD = pd.DataFrame(T["seeds"])
    T["seeds_summary"] = [[str(p), m, f"{q.macro_f1.mean():.4f} ({q.macro_f1.min():.4f}–{q.macro_f1.max():.4f})",
                           f"{q.genuine_false_alarm_pct.mean():.3f} ({q.genuine_false_alarm_pct.min():.3f}–{q.genuine_false_alarm_pct.max():.3f})"]
                          for (p, m), q in SD.groupby(["policy", "model"], sort=False)]
json.dump(T, open(OUTDIR / "tables.json", "w"), indent=1, default=float)
print("wrote", OUTDIR / "tables.json")
print({k: (len(v) if isinstance(v, list) else v) for k, v in T.items() if k.endswith("ready") or isinstance(v, list)})
