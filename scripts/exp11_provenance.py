"""
exp11_provenance.py - data provenance, upstream checks, payload recurrence and output manifest (run last)
=====================================================================================================

1 Provenance   SHA-256 of the input CSV and of the vehicle split, row/column counts, software and
               hardware, seeds and every configuration file written by the other scripts.
2 Upstream     duplicate message IDs and rows, vehicles with more than one class, pseudonyms shared by
               vehicles, send-time range and traffic periods, messages per vehicle, beacon interval.
3 Payload      share of test messages whose exact 8-value kinematic payload also occurs in the
               training partition, for the vehicle-disjoint split and for a random message split.
4 Manifest     SHA-256 of every result file in the output folder.
Outputs: R34_provenance.json, R35_upstream_checks.csv, R36_payload_recurrence.csv, R38_manifest.csv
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


def main() -> int:
    ap = C.base_parser(__doc__)
    a = ap.parse_args()
    ctx = C.Ctx(a)
    df, split = ctx.df, ctx.split

    # ---- 1 provenance
    C.log("Hashing the input file ...")
    prov = {"csv": str(a.csv), "csv_sha256": C.sha256_file(a.csv), "csv_bytes": a.csv.stat().st_size,
            "messages": int(len(df)), "vehicles": int(df.sender.nunique()), "pseudonyms": int(df.senderPseudo.nunique()),
            "columns_used": C.ID_COLS + [TARGET] + C.RAW,
            "split_file_sha256": C.sha256_file(ctx.cache / "sender_split.csv"),
            "split_counts_vehicles": pd.Series(split).groupby(df.sender.to_numpy()).first().value_counts().to_dict(),
            "split_counts_messages": pd.Series(split).value_counts().to_dict(),
            "seed": a.seed, "bootstrap_resamples": a.boot, "environment": C.environment(),
            "linker_defaults": C.LINKER_DEFAULT, "tuning_grid": C.TUNING_GRID,
            "published_xgb": C.PUBLISHED_XGB, "max_rounds": a.max_rounds, "early_stopping_patience": C.PATIENCE,
            "configs": {}}
    for f in sorted(a.out.glob("R0*_*.json")):
        prov["configs"][f.name] = json.loads(f.read_text())
    for f in sorted((ctx.cache).glob("model_*_history.json")):
        h = json.loads(f.read_text())
        prov["configs"][f.name] = {"best_iteration": h.get("best_iteration"), "rounds": len(h.get("val_mlogloss", [])),
                                   "params": h.get("params"), "n_features": len(h.get("features", []) or []),
                                   "train_minutes": h.get("train_minutes")}
    C.write_json(prov, a.out / "R34_provenance.json")

    # ---- 2 upstream checks
    rows = []
    add = lambda k, v: rows.append({"check": k, "value": v})  # noqa: E731
    add("duplicate messageID values", int(df.messageID.duplicated().sum()))
    add("fully duplicated rows (all loaded columns)", int(df.duplicated().sum()))
    add("duplicated (sender, sendTime) pairs", int(df.duplicated(["sender", "sendTime"]).sum()))
    add("vehicles with more than one class", int((df.groupby("sender")[TARGET].nunique() > 1).sum()))
    add("pseudonyms used by more than one vehicle", int((df.groupby("senderPseudo").sender.nunique() > 1).sum()))
    add("sendTime min (s)", float(df.sendTime.min())); add("sendTime max (s)", float(df.sendTime.max()))
    t = np.sort(df.sendTime.unique())
    gaps = np.flatnonzero(np.diff(t) > 1800)
    add("traffic periods (gaps > 30 min)", int(len(gaps) + 1))
    for j, g in enumerate(np.split(t, gaps + 1)):
        add(f"period {j} start-end (s)", f"{g.min():.1f}-{g.max():.1f}")
    mpv = df.groupby("sender").size()
    add("messages per vehicle min/median/max", f"{mpv.min()}/{mpv.median():.0f}/{mpv.max()}")
    gen = df[df[TARGET] == 0]
    dtg = gen.groupby("sender").sendTime.diff().dropna()
    add("genuine beacon interval median (s)", float(dtg.median()))
    add("genuine beacon interval p95 (s)", float(dtg.quantile(0.95)))
    add("vehicles in more than one partition", int((pd.Series(split).groupby(df.sender.to_numpy()).nunique() > 1).sum()))
    pd.DataFrame(rows).to_csv(a.out / "R35_upstream_checks.csv", index=False)

    # ---- 3 payload recurrence
    h = C.payload_hash(df)
    u = np.random.default_rng(a.seed).random(len(df))
    msg = np.where(u < 0.70, "train", np.where(u < 0.85, "val", "test"))
    rec = []
    for name, part in (("vehicle-disjoint split", split), ("random message split", msg)):
        tr = set(h[part == "train"].tolist())
        te_h = h[part == "test"]
        te_y = df[TARGET].to_numpy()[part == "test"]
        inside = np.fromiter((x in tr for x in te_h.tolist()), bool, len(te_h))
        rec.append({"split": name, "test_messages": len(te_h), "payload_seen_in_training_pct": 100 * inside.mean(),
                    "genuine_pct": 100 * inside[te_y == 0].mean(),
                    "attack_pct": 100 * inside[te_y != 0].mean(),
                    "replay_classes_pct": 100 * inside[np.isin(te_y, C.REPLAY_CLASSES)].mean()})
    pd.DataFrame(rec).round(3).to_csv(a.out / "R36_payload_recurrence.csv", index=False)
    C.log("Upstream checks and payload recurrence written.")

    # ---- 4 manifest
    man = [{"file": f.name, "bytes": f.stat().st_size, "sha256": C.sha256_file(f)}
           for f in sorted(a.out.iterdir()) if f.is_file() and f.name != "R38_manifest.csv"]
    man += [{"file": f"cache/{f.name}", "bytes": f.stat().st_size, "sha256": C.sha256_file(f)}
            for f in sorted(ctx.cache.glob("model_*.ubj")) + sorted(ctx.cache.glob("pred_*.npz"))]
    pd.DataFrame(man).to_csv(a.out / "R38_manifest.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(rec).round(3).to_string(index=False))
    C.log(f"Provenance, checks and manifest in {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
