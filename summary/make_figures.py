"""
make_figures.py - plots the result files.

Usage:  python summary/make_figures.py [RESULTS_DIR]     (default: results/)
Output: summary/output/ - policies, noisy replay and attribution plots
        (vector PDF and 300 dpi PNG)
"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
U = str(Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results") + "/"
OUT = str(REPO / "summary" / "output") + "/"
Path(OUT).mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
BLUE, ORANGE, GREEN, GREY, PURPLE, RED = "#2a78d6", "#e8692f", "#1aaf7a", "#7a7a7a", "#6a51c9", "#c0392b"
POL = ["none", "300", "120", "60", "30", "60s3", "60s5", "60s10", "mix"]
LAB = ["Released", "300 s", "120 s", "60 s", "30 s", "60 s + 3 s", "60 s + 5 s", "60 s + 10 s", "Mixed"]

# mechanism colours
MECH = {"Motion history": "#2a78d6", "Per-message kinematics": "#e8692f", "Identity timing": "#1aaf7a",
        "Cross-identity evidence": "#e9a400", "Track linking": "#e57ba6", "Road-map plausibility": "#6a51c9"}
INK, MUTED = "#222222", "#666666"


plt.rcParams["font.size"] = 10

# ---------------- macro-F1, Sybil F1 and false alarms under pseudonym policies
L = pd.read_csv(U + "R04_results_long.csv"); L = L[L.variant == "raw"]
CFG = [("B_S_pub", "Baseline-S", GREY, "--"), ("B_R", "Baseline-R", PURPLE, "--"), ("B_M", "Baseline-M", ORANGE, "--"),
       ("P_S", "Proposed-S", GREY, "-"), ("P_R", "Proposed-R", PURPLE, "-"), ("P_M", "Proposed-M", BLUE, "-")]
plt.rcParams["font.size"] = 7.5
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0))
for m, lab, c, ls in CFG:
    d = L[L.model == m].set_index("setting").reindex(POL)
    for ax, k in zip(axs, ("macro_f1", "sybil_mean_f1", "genuine_false_alarm_pct")):
        ax.plot(range(len(POL)), d[k], ls=ls, color=c, marker="o", ms=2.5, lw=1.5 if m == "P_M" else 1.0, label=lab)
for ax, t in zip(axs, ("Macro-F1", "Mean Sybil F1", "Genuine messages flagged (%)")):
    ax.set_title("(%s) %s" % ("abc"[list(axs).index(ax)], t), fontsize=8, loc="left"); ax.set_xticks(range(len(POL)))
    ax.set_xticklabels(LAB, fontsize=6.5, rotation=45, ha="right", rotation_mode="anchor")
axs[2].set_yscale("log")
fig.legend(*axs[0].get_legend_handles_labels(), fontsize=7, ncol=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT + "policies.pdf"); fig.savefig(OUT + "policies.png", dpi=300); plt.close(fig)

# ---------------- noisy replay
A = pd.read_csv(U + "R16_adaptive_attacks.csv"); A = A[A.variant == "raw"]
A = A[A.attack.str.startswith("D") | A.attack.str.startswith("none")].copy()
A["sigma"] = A.attack.str.extract(r"sigma=([\d.]+)")[0].astype(float).fillna(0.0)
plt.rcParams["font.size"] = 8
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
for m, lab, c, ls in (("B_M", "Baseline-M", ORANGE, "--"), ("P_M", "Proposed-M", BLUE, "-"),
                      ("X_M", "+ near-copy features, noise-trained", GREY, "-."), ("X_Mclean", "+ near-copy features", RED, ":")):
    d = A[A.model == m].sort_values("sigma")
    axs[0].plot(d.sigma, d.macro_f1, ls=ls, color=c, marker="o", ms=3.5, lw=1.3, label=lab)
    axs[1].plot(d.sigma, d["f1_Data replay"], ls=ls, color=c, marker="o", ms=3.5, lw=1.3, label=lab)
for ax, t in zip(axs, ("Macro-F1", "Data replay F1")):
    ax.set_title("(%s) %s" % ("abc"[list(axs).index(ax)], t), fontsize=8.5, loc="left"); ax.set_xlabel("Noise added to replayed content, σ (m)")
fig.legend(*axs[0].get_legend_handles_labels(), fontsize=7, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(OUT + "noisy_replay.pdf"); fig.savefig(OUT + "noisy_replay.png", dpi=300); plt.close(fig)

# ---------------- attribution share by mechanism (main model)
G = pd.read_csv(U + "R25_shap_groups.csv")
G = G[(G.model == "P_M") & (G.share_type == "net |signed group sum|")]
P = G.pivot_table(index="class", columns="group", values="share_pct")
rows = ["All", "Genuine", "Grid Sybil", "Data replay Sybil", "DoS random Sybil", "DoS disruptive Sybil",
        "Delayed messages", "Eventual stop", "Data replay", "Disruptive"]
cols = ["Motion history", "Identity timing", "Per-message kinematics", "Cross-identity evidence",
        "Road-map plausibility", "Track linking"]
M = P.loc[rows, cols].to_numpy()
plt.rcParams["font.size"] = 8
fig, ax = plt.subplots(figsize=(6.6, 3.9))
ax.imshow(M, cmap="Blues", vmin=0, vmax=95, aspect="auto"); ax.grid(False)
for i in range(M.shape[0]):
    j0 = int(np.argmax(M[i]))
    for j in range(M.shape[1]):
        v = M[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.6,
                color="white" if v > 48 else INK, weight="bold" if j == j0 else "normal")
    ax.add_patch(Rectangle((j0 - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.3))
ax.set_xticks(range(len(cols)))
ax.set_xticklabels([c.replace(" ", "\n", 1) for c in cols], fontsize=7.2)
ax.xaxis.tick_top()
for t, c in zip(ax.get_xticklabels(), cols):
    t.set_color(INK)
for j, c in enumerate(cols):                                   # colour key
    ax.add_patch(Rectangle((j - 0.45, -0.64), 0.9, 0.09, color=MECH[c], clip_on=False))
ax.set_yticks(range(len(rows)))
ax.set_yticklabels(["All classes" if r == "All" else r for r in rows], fontsize=7.6)
ax.axhline(0.5, color="white", lw=3); ax.axhline(1.5, color="white", lw=3); ax.axhline(5.5, color="white", lw=3)
ax.tick_params(length=0); ax.tick_params(axis="x", pad=7)
for s_ in ax.spines.values():
    s_.set_visible(False)
ax.set_xlim(-0.5, len(cols) - 0.5); ax.set_ylim(len(rows) - 0.5, -0.5)
fig.tight_layout()
fig.savefig(OUT + "attribution.pdf", bbox_inches="tight", pad_inches=0.03)
fig.savefig(OUT + "attribution.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
plt.close(fig)
print("figures done")
