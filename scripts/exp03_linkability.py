"""
exp03_linkability.py - linkability of honest pseudonym changes, scored against the true predecessor
===================================================================================================

For every pseudonym policy of the test vehicles, each linker is scored against ground truth:
  immediate_link_accuracy_pct   honest pseudonym changes attached to the vehicle's own previous message
  linked_to_other_vehicle_pct   honest changes attached to ANOTHER vehicle's track (identity switch)
  link_precision_pct            share of all links whose previous message is from the same vehicle
  identity_switches             consecutive messages on one track sent by different vehicles
  fully_reconstructed_trips_pct honest trips whose every pseudonym change was linked correctly
  longest_tracked_s_mean        longest correctly linked stretch per trip (seconds)
  tracked_share_of_trip_pct     that stretch as a share of the trip
  anonymity_set_*               candidate tracks that passed the gates at each honest change

All vehicles transmit on the channel (every vehicle competes for each link); the honest pseudonym
changes of the TEST vehicles are scored.
Linkers compared
  detector linker (3 s)             the detector's linker
  detector linker (S + 3 s)         same, gap matched to the silent period (attacker-favourable view)
  Kalman/GNN eavesdropper (3 s)     offline global-nearest-neighbour tracker, same gap
  Kalman/GNN eavesdropper (15 s)    offline tracker able to bridge every silent period used here
Also (detector linker, 60 s rotation and mixed policies):
  R13b  how link errors propagate: Proposed-M false alarms on honest messages and attack recall for
        messages on correctly linked tracks, on tracks wrongly attached to another vehicle, and on
        unlinked new pseudonyms
  R13c  honest-change linking accuracy by vehicle speed and by local identity density
Outputs: R12_privacy.csv, R13_privacy_summary.csv, R13b_link_error_effect.csv,
         R13c_linking_by_speed_density.csv, F2_privacy.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

POLICIES = ["300", "120", "60", "30", "60s3", "60s5", "60s10", "mix"]


def pseudonym_link_status(d):
    """Per message: status of the link that started its pseudonym."""
    n = len(d)
    sender = d.sender.to_numpy()
    o = np.lexsort((np.arange(n), d.sendTime.to_numpy(), d._pseudo.to_numpy()))
    ps = d._pseudo.to_numpy()[o]
    newp = np.r_[True, ps[1:] != ps[:-1]]
    first_of = np.empty(n, np.int64)
    first_of[o] = o[np.maximum.accumulate(np.where(newp, np.arange(n), 0))]
    f = first_of
    linked = d._linked.to_numpy()[f] == 1
    same = linked & (d._prev_sender.to_numpy()[f] == sender)
    veh_first = d.groupby("sender").sendTime.transform("min").to_numpy() == d.sendTime.to_numpy()[f]
    status = np.where(same, "correctly linked", np.where(linked, "linked to another vehicle",
                      np.where(veh_first, "first pseudonym of the vehicle", "unlinked new pseudonym")))
    return status, f


def effect_and_breakdown(ctx, a):
    eff, brk = [], []
    for pol in ("60", "mix"):
        d = C.get_table(ctx, "test", pol, "track")
        status, f = pseudonym_link_status(d)
        y = d[C.TARGET].to_numpy()
        pf = ctx.cache / f"pred_P_M_{pol}.npz"
        if pf.exists():
            P = np.load(pf)
            for v in ("raw", "acc"):
                p = P[v]
                for st in np.unique(status):
                    m = status == st
                    g, at = m & (y == 0), m & (y != 0)
                    eff.append({"policy": pol, "variant": v, "track_status": st, "messages": int(m.sum()),
                                "genuine_messages": int(g.sum()),
                                "genuine_false_alarm_pct": 100 * float((p[g] != 0).mean()) if g.any() else np.nan,
                                "attack_messages": int(at.sum()),
                                "attack_recall_pct": 100 * float((p[at] != 0).mean()) if at.any() else np.nan})
        # honest changes by speed and density
        gen_change = (y == 0) & (status != "first pseudonym of the vehicle") & (np.arange(len(d)) == f)
        sp = np.hypot(d.spdx.to_numpy(), d.spdy.to_numpy())
        dens = d.n_ids_nearby.to_numpy()
        ok = status == "correctly linked"
        for name, val, bins in (("speed (m/s)", sp, [0, 5, 15, 25, 100]), ("identity density", dens, [-1, 2, 5, 10, 1e9])):
            cut = pd.cut(val, bins)
            for b_ in cut.categories:
                m = gen_change & (cut == b_)
                if m.sum():
                    brk.append({"policy": pol, "by": name, "bin": str(b_), "honest_changes": int(m.sum()),
                                "linked_to_true_vehicle_pct": 100 * float(ok[m].mean()),
                                "linked_to_other_vehicle_pct": 100 * float((status[m] == "linked to another vehicle").mean())})
    pd.DataFrame(eff).round(4).to_csv(a.out / "R13b_link_error_effect.csv", index=False)
    pd.DataFrame(brk).round(3).to_csv(a.out / "R13c_linking_by_speed_density.csv", index=False)


def main() -> int:
    ap = C.base_parser(__doc__)
    a = ap.parse_args()
    ctx = C.Ctx(a)
    f = a.out / "R12_privacy.csv"
    done = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["policy", "linker"])
    have = set(zip(done.policy.astype(str), done.linker))
    rows = done.to_dict("records")

    def add(policy, name, fn):
        if (policy, name) in have:
            return
        r = fn()
        if isinstance(r, list):
            rows.extend(r)
        else:
            rows.append({"policy": policy, "linker": name, **r})
        pd.DataFrame(rows).round(3).to_csv(f, index=False)
        C.log(f"  {policy:<6} {name}")

    for pol in POLICIES:
        _, s = C.policy_params(pol)
        def pm(kind, cfg=None):
            d = C.channel_links(ctx, pol, kind, cfg)
            return C.privacy_metrics(d, d._split.to_numpy() == "test")
        add(pol, "detector linker (3 s)", lambda: pm("track"))
        if isinstance(s, float) and s > 0:
            add(pol, "detector linker (S + 3 s)", lambda: pm("track", {"max_gap": s + 3.0}))
        add(pol, "Kalman/GNN eavesdropper (3 s)", lambda: pm("kf"))
        add(pol, "Kalman/GNN eavesdropper (15 s)", lambda: pm("kf", {"max_gap": 15.0}))
    effect_and_breakdown(ctx, a)
    R = pd.DataFrame(rows)
    keep = ["policy", "linker", "genuine_changes", "immediate_link_accuracy_pct", "linked_to_other_vehicle_pct",
            "link_precision_pct", "fully_reconstructed_trips_pct", "tracked_share_of_trip_pct",
            "longest_tracked_s_mean", "anonymity_set_mean", "unique_candidate_pct", "identity_switches_per_100_links"]
    S = R[[c for c in keep if c in R.columns]]
    S.round(2).to_csv(a.out / "R13_privacy_summary.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
        for name, g in R.groupby("linker"):
            g = g.set_index("policy").reindex(POLICIES)
            ax[0].plot([C.POLICY_LABEL[p] for p in POLICIES], g.immediate_link_accuracy_pct, marker="o", label=name)
            if "tracked_share_of_trip_pct" in g:
                ax[1].plot([C.POLICY_LABEL[p] for p in POLICIES], g.tracked_share_of_trip_pct, marker="o", label=name)
        for axis, ttl in zip(ax, ("Honest changes linked to the true predecessor (%)", "Share of trip tracked as one identity (%)")):
            axis.set_title(ttl); axis.grid(alpha=0.3); axis.tick_params(axis="x", rotation=40)
        ax[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(a.out / "F2_privacy.png", dpi=300); plt.close(fig)
    except Exception as e:  # noqa: BLE001
        C.log(f"(figure skipped: {e})")
    pd.set_option("display.width", 250)
    print(S.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
