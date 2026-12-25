"""
exp17_veremi_receiver_intervals.py - beacon intervals in real receiver logs of the original VeReMi
====================================================================================================

The single-receiver analysis (exp07) simulates reception with a smooth range limit and random loss.
The original VeReMi data set (van der Heijden et al., 2018) stores what each simulated on-board unit
actually received through the Veins/OMNeT++ radio model. This script measures, in those receiver logs,
the interval between consecutive beacons that a receiver gets from the same HONEST sender, and compares
it with the transmitted interval (ground truth). It needs no training and touches no VeReMi Extension data.

Input: VeReMi_Dataset.zip from Zenodo (record 20081895, 3.6 GB), either left zipped or extracted to a
folder of .tgz archives (one per simulation). Archives are read as streams; nothing more is extracted.
Log format: one JSON object per line. Received beacons have "type": 3 with "sendTime", "rcvTime" and
"sender"; ground-truth entries carry "attackerType" with "sender" (0 = honest).

Outputs (in <out>, default results/)
  R65_veremi_receiver_intervals.csv   per simulation and in total: received intervals, median, share within
                                      0.95-1.05 s, share above 1.5 s; the same for the transmitted intervals
Run:  python scripts/exp17_veremi_receiver_intervals.py --data path/to/VeReMi_Dataset.zip      (resumable)
      python scripts/exp17_veremi_receiver_intervals.py --data path/to/VeReMi_Dataset_folder
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tarfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
BINS = np.arange(0.0, 20.0001, 0.01)          # 10 ms histogram up to 20 s
RE_TYPE = re.compile(rb'"type"\s*:\s*(\d+)')
RE_SENDER = re.compile(rb'"sender"\s*:\s*(\d+)')
RE_SEND = re.compile(rb'"sendTime"\s*:\s*([-+0-9.eE]+)')
RE_TIME = re.compile(rb'"time"\s*:\s*([-+0-9.eE]+)')
RE_ATT = re.compile(rb'"attackerType"\s*:\s*(\d+)')


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def is_archive(name):
    return name.endswith((".tgz", ".tar.gz", ".tar"))


def parse_member(name, fobj, rec, truth):
    """Adds the received beacons of one log file to rec[(file, sender)] and ground truth to truth."""
    base = name.rsplit("/", 1)[-1]
    is_truth = "groundtruth" in base.lower()
    for line in fobj:
        m = RE_TYPE.search(line)
        if not m:
            continue
        typ = int(m.group(1))
        s = RE_SENDER.search(line)
        if not s:
            continue
        snd = int(s.group(1))
        if is_truth or RE_ATT.search(line):
            a, t = RE_ATT.search(line), RE_TIME.search(line) or RE_SEND.search(line)
            if a and t:
                truth[snd].append((float(t.group(1)), int(a.group(1))))
            continue
        if typ == 3:
            t = RE_SEND.search(line)
            if t:
                rec[(base, snd)].append(float(t.group(1)))


def summarise(rec, truth):
    att = {s: max(a for _, a in v) for s, v in truth.items()}
    h_rx, h_tx = np.zeros(len(BINS) - 1), np.zeros(len(BINS) - 1)
    n_unknown = 0
    for (_, snd), ts in rec.items():
        if snd not in att:
            n_unknown += 1
            continue
        if att[snd] != 0 or len(ts) < 2:
            continue
        d = np.diff(np.sort(np.asarray(ts)))
        d = d[d > 1e-6]
        h_rx += np.histogram(np.clip(d, 0, BINS[-1] - 1e-9), BINS)[0]
    for snd, v in truth.items():
        if att.get(snd, 1) != 0 or len(v) < 2:
            continue
        d = np.diff(np.sort(np.array([t for t, _ in v])))
        d = d[d > 1e-6]
        h_tx += np.histogram(np.clip(d, 0, BINS[-1] - 1e-9), BINS)[0]
    return {"rx": h_rx.tolist(), "tx": h_tx.tolist(), "pairs_unknown_sender": n_unknown,
            "receiver_sender_pairs": len(rec), "honest_senders": int(sum(1 for a in att.values() if a == 0))}


def stats(h):
    h = np.asarray(h)
    n = h.sum()
    if n == 0:
        return {"intervals": 0, "median_s": np.nan, "within_0.95_1.05_s_pct": np.nan, "above_1.5_s_pct": np.nan}
    c = BINS[:-1] + 0.005
    cum = np.cumsum(h)
    return {"intervals": int(n), "median_s": float(c[np.searchsorted(cum, n / 2)]),
            "within_0.95_1.05_s_pct": 100 * float(h[(c >= 0.95) & (c <= 1.05)].sum() / n),
            "above_1.5_s_pct": 100 * float(h[c > 1.5].sum() / n)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", "--zip", dest="data", type=Path, required=True,
                    help="VeReMi_Dataset.zip, or the folder of .tgz archives extracted from it")
    ap.add_argument("--out", type=Path, default=REPO / "results")
    ap.add_argument("--max-sims", type=int, default=0, help="stop after this many simulations (0 = all)")
    a = ap.parse_args()
    cache = a.out / "cache" / "veremi_original"
    cache.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)                 # simulation -> json members (when the zip holds plain logs)
    if a.data.is_dir():
        z = None
        sims = [("file", str(p)) for p in sorted(a.data.rglob("*")) if p.is_file() and is_archive(p.name)]
    else:
        z = zipfile.ZipFile(a.data)
        members = [m for m in z.infolist() if not m.is_dir()]
        archives = [m for m in members if is_archive(m.filename)]
        for m in members:
            if m.filename.endswith(".json"):
                groups[m.filename.rsplit("/", 1)[0]].append(m)
        sims = [("archive", m.filename) for m in archives] + [("folder", g) for g in sorted(groups)]
    log(f"{len(sims)} simulations found")
    done = 0
    for kind, sim in sims:
        f = cache / (re.sub(r"[^A-Za-z0-9_.-]", "_", Path(sim).name if kind == "file" else sim)[-150:] + ".json")
        if f.exists():
            done += 1
            continue
        rec, truth = defaultdict(list), defaultdict(list)
        t0 = time.time()
        if kind in ("archive", "file"):
            with (z.open(sim) if kind == "archive" else open(sim, "rb")) as raw, \
                    tarfile.open(fileobj=raw, mode="r|*") as tar:
                for ti in tar:
                    if ti.isfile() and ti.name.endswith(".json"):
                        parse_member(ti.name, tar.extractfile(ti), rec, truth)
        else:
            for m in groups[sim]:
                with z.open(m) as fobj:
                    parse_member(m.filename, io.BufferedReader(fobj), rec, truth)
        if done == 0 and (not rec or not truth):
            raise SystemExit(f"No received beacons or no ground truth parsed in {sim}: the log format differs "
                             f"from the one expected. Send the first lines of one log file of this archive.")
        s = summarise(rec, truth)
        s["simulation"] = Path(sim).name
        f.write_text(json.dumps(s))
        done += 1
        log(f"  {done}/{len(sims)} {sim}: {stats(s['rx'])['intervals']:,} received intervals "
            f"({(time.time() - t0) / 60:.1f} min)")
        if a.max_sims and done >= a.max_sims:
            break
    rows, H_rx, H_tx = [], 0, 0
    for f in sorted(cache.glob("*.json")):
        s = json.loads(f.read_text())
        H_rx, H_tx = H_rx + np.asarray(s["rx"]), H_tx + np.asarray(s["tx"])
        rows.append({"simulation": s["simulation"], **{f"received_{k}": v for k, v in stats(s["rx"]).items()},
                     **{f"transmitted_{k}": v for k, v in stats(s["tx"]).items()}})
    rows.append({"simulation": "ALL", **{f"received_{k}": v for k, v in stats(H_rx).items()},
                 **{f"transmitted_{k}": v for k, v in stats(H_tx).items()}})
    a.out.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows).round(4)
    out.to_csv(a.out / "R65_veremi_receiver_intervals.csv", index=False)
    print(out.tail(1).T.to_string(header=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
