"""verify - prove the live pipeline (live.Live, what the app and the server run) gives the same answer as the
offline scripts the results were built with (evaluate / scoreboard / combine). Same idea as WP1's
`failure_scorer.py verify`.

Raw tester rows of one split and time window (every attempt, in time order) are fed to live.Live in chunks, as the
server would get them. The same window goes through the offline path: load.load (first passes) -> features.replay
-> detector scores -> detectors.alarm_events_fast. Then, stream by stream (machine, device, fixture, signal):
  1 readings  the same units reach the feature engine, in the same order
  2 features  all 15 features equal (to 1e-9)
  3 scores    the detector's score equal
  4 alarms    the same warnings / alarms raised and cleared, at the same unit
Any difference is listed (first few per check) and the exit code is 1.

    python verify.py                                    # test split, 3 machines, CUSUM as live uses it
    python verify.py --machines "" --chunk 2000         # all machines
    python verify.py --model out/model_<tag>.joblib     # the saved trees instead of CUSUM
"""
import argparse
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

import detectors as dt
import features as fx
import live
import load


class Recording(fx.FeatureEngine):
    """FeatureEngine that keeps every feature row it hands out, per stream, in order."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.seen = defaultdict(list)          # stream key -> [(t, v, features or None)]

    def update(self, machine, device, fixture, signal, v, isrej, t):
        out = super().update(machine, device, fixture, signal, v, isrej, t)
        self.seen[(int(machine), str(device), int(fixture), signal)].append(
            (int(t), float(v), None if out is None else np.asarray(out[0], float)))
        return out


def raw_window(split, machines, start, end):
    f = []
    if machines is not None:
        f.append(("equipmentid", "in", list(machines)))
    if start is not None:
        f.append(("testtime", ">=", pd.Timestamp(start)))
    if end is not None:
        f.append(("testtime", "<", pd.Timestamp(end)))
    d = load.read(split, live.RAW_COLUMNS, filters=f or None)
    return d.sort_values(["testtime", "equipmentid", "fixture"], kind="stable").reset_index(drop=True)


def run_live(raw, det, persist, chunk):
    lv = live.Live(det, persist)
    lv.fe = Recording()
    for a in range(0, len(raw), chunk):
        lv.feed(raw.iloc[a:a + chunk])
    return lv


def live_tracker_events(lv, det, persist):
    """Alarm transitions as the live AlarmTracker made them: replay the live features through the live detector
    and tracker, stream by stream (the tracker keeps state per stream only, so this is the same sequence)."""
    out = []
    for key, rows in lv.fe.seen.items():
        tr = dt.AlarmTracker(det.thresholds.get("warn"), det.thresholds["alarm"], persist)
        fr = [(t, f) for t, _, f in rows if f is not None]
        if not fr:
            continue
        sc = det.scores(np.vstack([f for _, f in fr]))
        for (t, _), s in zip(fr, sc):
            ch = tr.update(key, s)
            if ch:
                out.append((key, t, ch[1]))
    return out


def run(split="test", machines=(9990675, 9990771, 20190405), start=None, end=None, model=None, chunk=5000, show=5):
    t0 = time.time()
    det, persist, desc = live.detector(model)
    raw = raw_window(split, machines, start, end)
    print(f"verify: {len(raw):,} raw rows ({split}, machines {'all' if machines is None else list(machines)}), "
          f"detector {desc}, chunks of {chunk}", flush=True)

    # live
    lv = run_live(raw, det, persist, chunk)
    print(f"  live: {lv.n['first_pass']:,} first passes, {lv.n['readings']:,} readings, {lv.n['scored']:,} scored, "
          f"{len(lv.alerts):,} alerts ({time.time() - t0:.0f}s)", flush=True)

    # offline
    d = load.load(split, machines, start, end)
    meta, F = fx.replay(d)
    s_off = det.scores(F)
    ev_off = dt.alarm_events_fast(meta, s_off, det.thresholds, persist)
    print(f"  offline: {len(d):,} first passes, {len(meta):,} feature rows, {len(ev_off):,} alarm events "
          f"({time.time() - t0:.0f}s)", flush=True)

    fails = {}
    # 1 + 2 + 3: per stream, readings, features and scores in order
    off = defaultdict(list)
    tt = meta.testtime.to_numpy().astype("datetime64[ns]").astype("int64")
    for i, k in enumerate(zip(meta.equipmentid.astype(int), meta.deviceid.astype(str), meta.fixture.astype(int),
                              meta.signal)):
        off[k].append(i)
    live_rows = {k: [(t, f) for t, _, f in v if f is not None] for k, v in lv.fe.seen.items()}
    bad_r, bad_f, bad_s, n_cmp = [], [], [], 0
    for k in sorted(set(off) | set(live_rows), key=str):
        a, b = off.get(k, []), live_rows.get(k, [])
        if len(a) != len(b) or any(tt[i] != t for i, (t, _) in zip(a, b)):
            bad_r.append(f"{k}: offline {len(a)} feature rows, live {len(b)}")
            continue
        if not a:
            continue
        Fo, Fl = F[a], np.vstack([f for _, f in b])
        n_cmp += len(a)
        dif = np.abs(Fo - Fl)
        if np.nanmax(np.where(np.isnan(Fo) & np.isnan(Fl), 0, dif)) > 1e-9:
            j, c = np.unravel_index(np.nanargmax(dif), dif.shape)
            bad_f.append(f"{k}: feature {fx.FEATS[c]} row {j}: offline {Fo[j, c]:.6g}, live {Fl[j, c]:.6g}")
        so, sl = s_off[a], det.scores(Fl)
        if np.max(np.abs(so - sl)) > 1e-9:
            bad_s.append(f"{k}: max score difference {np.max(np.abs(so - sl)):.3g}")
    fails["1 readings reach the engine in the same order"] = bad_r
    fails["2 features equal"] = bad_f
    fails["3 scores equal"] = bad_s

    # 4: alarm transitions, live tracker vs offline tracker
    live_ev = sorted(live_tracker_events(lv, det, persist), key=str)
    off_ev = sorted(((int(r.equipmentid), str(r.deviceid), int(r.fixture), r.signal),
                     int(pd.Timestamp(r.testtime).value), r.to) for r in ev_off.itertuples())
    off_ev = sorted(((k, t, to) for k, t, to in off_ev), key=str)
    s_l, s_o = set(live_ev), set(off_ev)
    fails["4 the same warnings / alarms raised and cleared"] = (
        [f"only live: {k} {pd.Timestamp(t)} -> {to}" for k, t, to in sorted(s_l - s_o, key=str)] +
        [f"only offline: {k} {pd.Timestamp(t)} -> {to}" for k, t, to in sorted(s_o - s_l, key=str)])
    # and the live app's own alert list agrees with its tracker
    app_raised = sorted((((a["equipmentid"], a["deviceid"], a["fixture"], a["signal"]), a["raised"].value, a["level"])
                         for a in lv.alerts), key=str)
    trk_raised = sorted(((k, t, to) for k, t, to in live_ev if to != "ok"), key=str)
    first = lambda xs: [(k, t) for k, t, _ in xs]
    if first(app_raised) != first(trk_raised):
        fails["4 the same warnings / alarms raised and cleared"].append(
            f"live alert list has {len(app_raised)} raises, its tracker {len(trk_raised)}")

    print(f"\n  compared {n_cmp:,} feature rows on {len(off):,} streams, {len(s_o):,} alarm transitions")
    ok = True
    for name, bad in fails.items():
        print(f"  {'OK  ' if not bad else 'FAIL'} {name}" + ("" if not bad else f": {len(bad)} differences"))
        for b in bad[:show]:
            print(f"         {b}")
        ok &= not bad
    print(f"\n{'PASS: live = offline' if ok else 'FAIL: live and offline differ'} ({time.time() - t0:.0f}s)")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="live pipeline == offline scripts?")
    ap.add_argument("--split", default="test")
    ap.add_argument("--machines", default="9990675,9990771,20190405", help="comma list; '' = all machines")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--model", help="saved trees (alerts.py --train); default CUSUM as live uses it")
    ap.add_argument("--chunk", type=int, default=5000)
    a = ap.parse_args()
    ms = [int(m) for m in a.machines.split(",")] if a.machines else None
    sys.exit(0 if run(a.split, ms, a.start, a.end, a.model, a.chunk) else 1)
