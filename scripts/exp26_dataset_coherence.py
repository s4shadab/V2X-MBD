"""
exp26_dataset_coherence.py - is the data file one coherent simulation? (run on the data file; minutes)
=======================================================================================================

The repository of the data file describes it as a combination of the VeReMi Extension data sets. The detector
compares messages across the whole channel, so messages of independent simulation runs must not be mixed.
This script tests the properties that a single simulated day has and a concatenation of runs lacks:
  * one time axis: send times cover the day without restart, and every class is present throughout the day;
  * one population: no vehicle carries two classes, no message identifier repeats, no pseudonym is used by two
    genuine vehicles;
  * one traffic realisation: runs of the same traffic scenario repeat the same trajectories, so genuine
    vehicles of different runs would occupy the same place at the same time and broadcast the same content.
    Counted: kinematic contents broadcast by two or more genuine vehicles, and (second, 1 m cell) bins that
    hold two or more genuine vehicles. Sensor noise differs between runs, so the same test is repeated at a
    scale that noise cannot hide: genuine vehicles that share a 5 m cell with the same other genuine vehicle
    for 20 s or more (in a concatenation of runs, every vehicle of a repeated period has such companions);
  * one run per period: the single-attack data sets of VeReMi Extension cover 07-09 h and 14-16 h, so a
    concatenation would place most messages in those four hours; reported: the share of messages sent in
    them, vehicles that reappear after more than 60 s, and vehicles with two messages at one send time.
Output: R86_dataset_coherence.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402


def coherence(df: pd.DataFrame) -> list:
    r = []

    def add(k, v):
        r.append({"check": k, "value": v})

    add("messages", len(df)); add("vehicles", int(df.sender.nunique()))
    add("first send time (s)", round(float(df.sendTime.min()), 1)); add("last send time (s)", round(float(df.sendTime.max()), 1))
    sp = df.groupby(C.TARGET).sendTime.agg(["min", "max"])
    add("shortest time span of a class (h)", round(float(((sp["max"] - sp["min"]) / 3600).min()), 2))
    add("longest time span of a class (h)", round(float(((sp["max"] - sp["min"]) / 3600).max()), 2))
    hrs = np.floor(df.sendTime / 3600).astype(int)
    add("hours with messages", int(hrs.nunique())); add("classes present in the least covered hour", int(df.groupby(hrs)[C.TARGET].nunique().min()))
    add("vehicles with more than one class", int((df.groupby("sender")[C.TARGET].nunique() > 1).sum()))
    add("duplicate message identifiers", int(df.messageID.duplicated().sum()))
    h = df[df[C.TARGET] == 0]
    add("pseudonyms used by more than one genuine vehicle", int((h.groupby("senderPseudo").sender.nunique() > 1).sum()))
    add("genuine vehicles with more than one pseudonym", int((h.groupby("sender").senderPseudo.nunique() > 1).sum()))
    add("kinematic contents broadcast by two or more genuine vehicles", int((h.groupby(C.KIN).sender.nunique() > 1).sum()))
    b = pd.DataFrame({"s": np.floor(h.sendTime).astype(np.int64), "x": np.floor(h.posx).astype(np.int64),
                      "y": np.floor(h.posy).astype(np.int64), "v": h.sender})
    nb = b.groupby(["s", "x", "y"]).v.nunique()
    add("occupied (second, 1 m cell) bins of genuine vehicles", int(len(nb))); add("bins holding two or more genuine vehicles", int((nb > 1).sum()))
    b5 = pd.DataFrame({"s": b.s.to_numpy(), "x": np.floor(h.posx / 5).astype(np.int64).to_numpy(),
                       "y": np.floor(h.posy / 5).astype(np.int64).to_numpy(), "v": h.sender.to_numpy()}).drop_duplicates()
    k = b5.groupby(["s", "x", "y"]).v.transform("nunique")
    m = b5[k > 1]
    pr = m.merge(m, on=["s", "x", "y"])
    pr = pr[pr.v_x < pr.v_y].groupby(["v_x", "v_y"]).s.nunique()
    long = pr[pr >= 20]
    comp = set(long.index.get_level_values(0)) | set(long.index.get_level_values(1))
    add("genuine vehicles", int(h.sender.nunique()))
    add("genuine vehicles sharing a 5 m cell with the same genuine vehicle for 20 s or more", len(comp))
    add("vehicles with two messages at one send time", int(df.duplicated(["sender", "sendTime"], keep=False).groupby(df.sender).any().sum()))
    d = df.sort_values(["sender", "sendTime"])
    gap = d.sendTime.diff().where(d.sender.eq(d.sender.shift()))
    add("vehicles that reappear after more than 60 s", int(d.sender[gap > 60].nunique()))
    hr = df.sendTime / 3600
    win = ((hr >= 7) & (hr < 9)) | ((hr >= 14) & (hr < 16))
    add("share of messages sent 07-09 h and 14-16 h (%)", round(100 * float(win.mean()), 1))
    life = df.groupby("sender").sendTime.agg(["min", "max"])
    add("median presence of one vehicle (s)", round(float((life["max"] - life["min"]).median()), 1))
    ps = np.floor(df.sendTime).astype(int).value_counts()
    add("median messages per second", float(ps.median())); add("maximum messages per second", int(ps.max()))
    return r


def main() -> int:
    a = C.base_parser(__doc__).parse_args()
    ctx = C.Ctx(a)
    R = pd.DataFrame(coherence(ctx.df))
    R.to_csv(a.out / "R86_dataset_coherence.csv", index=False)
    print(R.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
