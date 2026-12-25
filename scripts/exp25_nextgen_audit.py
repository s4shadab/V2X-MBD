"""
exp25_nextgen_audit.py - benchmark check and shortcut audit on VeReMi NextGen
==============================================================================

Needs the archives of one NextGen scenario in one folder (see data/README.md), e.g.
    python scripts/exp25_nextgen_audit.py --nextgen data/nextgen

1 Benchmark check (R76). In the unmodified archives found in the folder (InTAS_urban_2, InTAS_highway_2):
  honest senders that use more than one alias, and honest beacon intervals above 1.5 s within a receiver log.
2 Shortcut audit (R78) on the mixed-attack channel of nextgen.py, for three shares of Sybil identities
  (none, 1 in 64, 1 in 8). Gradient-boosted detectors with the features of this repository (without absolute
  position and road-map distance, because the training and test areas differ):
    B_S  pseudonym-keyed, released global view (depth 6)      B_M   pseudonym-keyed, mixed-policy global view
    P_M  proposed detector, mixed-policy global view          B_Rx, P_Rx  trained on receiver logs (mixed policies)
  Scored on the test partition: global observer under the released traces, 60 s rotation, 60 s rotation with
  10 s silent periods and mixed policies; native receiver logs under the released traces and mixed policies,
  with 10% further loss, and with features computed from receive times.
  Every row reports accuracy, macro precision, recall and F1, MCC, precision, recall and F1 of attack against
  genuine messages and of the Sybil class, genuine false alarms, and 95% intervals from a paired bootstrap over
  sending identities with the difference to B_S; per-class precision, recall and F1 go to a separate file.
3 Archive compatibility (R88): whether the attack archives describe the same traffic as the unmodified one.
Outputs: R76_nextgen_alias_and_gap_check.csv, R78_nextgen_audit.csv, R78b_nextgen_data.csv,
         R78c_nextgen_per_class.csv, R88_nextgen_archive_compatibility.csv (a scenario other than InTAS_urban_2
         is added to the file names)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import nextgen as N  # noqa: E402

GLOBAL = (("B_S", "pseudo"), ("B_M", "pseudo"), ("P_M", "track"))
LOCAL = GLOBAL[:2] + (("B_Rx", "pseudo"), ("P_M", "track"), ("P_Rx", "track"))
RX_VIEWS = (("none", 0.0, "snd"), ("none", 0.0, "rcv"), ("mix", 0.0, "snd"), ("mix", 0.1, "snd"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nextgen", type=Path, default=C.REPO / "data" / "nextgen")
    ap.add_argument("--out", type=Path, default=C.DEFAULT_OUT)
    ap.add_argument("--scenario", default="InTAS_urban_2")
    ap.add_argument("--quick", action="store_true", help="smoke test: few boosting rounds")
    ap.add_argument("--make-synthetic", action="store_true", help="write small synthetic archives to --nextgen and exit")
    a = ap.parse_args()
    if a.make_synthetic:
        N.make_synthetic(a.nextgen, a.scenario)
        print(f"synthetic archives written to {a.nextgen}")
        return 0
    if not (a.nextgen / f"{a.scenario}.zip").exists():
        raise SystemExit(f"{a.scenario}.zip not found in {a.nextgen} (see data/README.md)")
    cache = a.out / "cache_nextgen"
    cache.mkdir(parents=True, exist_ok=True)
    rounds = 40 if a.quick else 2000

    chk = []
    for arch in sorted({"InTAS_highway_2", "InTAS_urban_2", "InTAS_highway_7", "InTAS_urban_7", a.scenario}):
        if (a.nextgen / f"{arch}.zip").exists():
            chk += N.alias_and_gap_check(a.nextgen, arch)
    pd.DataFrame(chk).to_csv(a.out / "R76_nextgen_alias_and_gap_check.csv", index=False)

    tagf = "" if a.scenario == "InTAS_urban_2" else "_" + a.scenario
    pd.DataFrame(N.archive_compatibility(a.nextgen, cache, a.scenario)).to_csv(a.out / f"R88_nextgen_archive_compatibility{tagf}.csv", index=False)

    rows, counts, pcs = [], [], []

    def record(share, view, pol, loss, tc, models, T):
        P, ref = {}, None
        for name, fam in models:
            t = T[fam]
            o, y, p = N.performance(M[name], t)
            k = np.argsort(t.messageID.to_numpy(), kind="stable") if "_rx" not in t else np.lexsort((t.messageID.to_numpy(), t._rx.to_numpy()))
            if ref is None:
                ref = (t.messageID.to_numpy()[k], y[k], t.sender.to_numpy()[k])
            assert (t.messageID.to_numpy()[k] == ref[0]).all()
            P[name] = p[k]
            rows.append({"sybil_identities": share, "view": view, "policy": pol, "model": name, **o})
            pcs.extend({"sybil_identities": share, "view": view, "policy": pol, "model": name, **r} for r in N.per_class(y, p))
        ci = N.sender_bootstrap(ref[2], ref[1], P, "B_S")
        for r in rows[-len(models):]:
            r.update(ci[r["model"]])

    for share, k in N.SHARES.items():
        D = N.Data(a.nextgen, cache, a.scenario, k)
        tag = f"{a.scenario}_s{k}_"   # scenario in every cached model name
        counts += [{"sybil_identities": share, "partition": p, **D.counts(p)} for p in N.PARTS]
        M = {}
        for name, fam, pol, au, cols, depth in (("B_S", "pseudo", "none", False, N.COLS_B, 6), ("B_M", "pseudo", "mix", True, N.COLS_B, 8),
                                                 ("P_M", "track", "mix", True, N.COLS_P, 8)):
            M[name] = N.fit(cache, tag + name, lambda: (D.gtable("Train", pol, fam, au), D.gtable("Validation", pol, fam, au)),
                            cols, depth, rounds)
        for name, fam, cols in (("B_Rx", "pseudo", N.COLS_B), ("P_Rx", "track", N.COLS_P)):
            M[name] = N.fit(cache, tag + name, lambda: (D.rtable("Train", "mix", fam, True), D.rtable("Validation", "mix", fam, True)),
                            cols, 8, rounds)
        for pol in ("none", "60", "60s10", "mix"):
            record(share, "global observer", pol, 0.0, "snd", GLOBAL, {f: D.gtable("Test", pol, f) for f in ("pseudo", "track")})
        for pol, loss, tc in RX_VIEWS:
            view = f"receiver logs, {'send' if tc == 'snd' else 'receive'} time, extra loss {int(loss * 100)}%"
            record(share, view, pol, loss, tc, LOCAL, {f: D.rtable("Test", pol, f, loss=loss, tcol=tc) for f in ("pseudo", "track")})
            pd.DataFrame(rows).round(4).to_csv(a.out / f"R78_nextgen_audit{tagf}.csv", index=False)
        C.log(f"NextGen {a.scenario}, Sybil identities {share}: scored")
    pd.DataFrame(pcs).round(4).to_csv(a.out / f"R78c_nextgen_per_class{tagf}.csv", index=False)
    pd.DataFrame(counts).to_csv(a.out / f"R78b_nextgen_data{tagf}.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(chk).to_string(index=False))
    print(pd.DataFrame(rows)[["sybil_identities", "view", "policy", "model", "macro_f1", "attack_recall", "genuine_false_alarm_pct",
                              "fa_first_message_of_identity_pct"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
