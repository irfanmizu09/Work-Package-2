"""verify - prove the live pipeline (live.Live, what the app and the server run) gives the same answer as the
offline scripts the results were built with (evaluate / scoreboard / combine). Same idea as WP1's
`failure_scorer.py verify`.

Raw tester rows of one split and time window (every attempt, in time order) are fed to live.Live in chunks, as the
server would get them. The same window goes through the offline path: load.load (first passes) -> features.replay
-> detector scores -> detectors.alarm_events_fast. Then, stream by stream (machine, device, fixture, signal):
  1 readings  the same units reach the feature engine, in the same order
  2 features  all 15 features equal (to 1e-9)
  3 scores    the detector's score equal
  4 alarms    the same warnings / alarms raised and cleared, at the same unit (for the pair: each channel)
  5 app list  the app's alert list holds exactly the raises its tracker made (for the pair: either channel)
  6 context   each alert's reasons, fixture reject mix (last 500 first passes) and, for the pair, its risk equal offline
Any difference is listed (first few per check) and the exit code is 1.

    python verify.py                                    # test split, 3 machines, CUSUM as live uses it
    python verify.py --machines "" --chunk 2000         # all machines
    python verify.py --model out/model_<tag>.joblib     # the saved trees instead of CUSUM
    python verify.py --model out/model_pair_all_s0.joblib   # the frozen CUSUM OR trees pair (freeze.py)
"""
import argparse
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

import detectors as dt
import extras as xt
import features as fx
import live
import load
import reasons as rs_
import risk as rk_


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
    lv.record = {}                     # every scored row with its 25 inputs (15 features + extras.py)
    for a in range(0, len(raw), chunk):
        lv.feed(raw.iloc[a:a + chunk])
    return lv


def channel_thresholds(det):
    """[(name, thresholds)] per channel: the pair's two, or the single detector's own."""
    if getattr(det, "kind", "") == "pair":
        return [(n, c.thresholds) for n, c in zip(det.names, det.channels)]
    return [(getattr(det, "kind", "detector"), det.thresholds)]


def live_tracker_events(lv, det, persist, channel=None):
    """Alarm transitions as the live tracker made them: replay the live features through the live detector
    and tracker, stream by stream (the tracker keeps state per stream only, so this is the same sequence).
    For the pair: channel=i gives that channel's own tracker, channel=None the combined PairTracker the app uses."""
    pair = getattr(det, "kind", "") == "pair"
    out = []
    for key, rows in lv.record.items():
        if pair and channel is None:
            tr = dt.PairTracker(det, persist)
        else:
            th = channel_thresholds(det)[channel or 0][1]
            tr = dt.AlarmTracker(th.get("warn"), th["alarm"], persist)
        fr = rows
        if not fr:
            continue
        sc = det.scores(np.vstack([f for _, f in fr]))
        if pair and channel is not None:
            sc = sc[:, channel]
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
    F = np.c_[F, xt.offline(meta, F, xt.press_for(meta, d))]
    s_off = det.scores(F)
    chans = channel_thresholds(det)
    pair = len(chans) > 1
    ev_off = [dt.alarm_events_fast(meta, s_off[:, i] if pair else s_off, th, persist)
              for i, (_, th) in enumerate(chans)]
    print(f"  offline: {len(d):,} first passes, {len(meta):,} feature rows, "
          f"{' + '.join(f'{len(e):,}' for e in ev_off)} alarm events ({time.time() - t0:.0f}s)", flush=True)

    fails = {}
    # 1 + 2 + 3: per stream, readings, features and scores in order
    off = defaultdict(list)
    tt = meta.testtime.to_numpy().astype("datetime64[ns]").astype("int64")
    for i, k in enumerate(zip(meta.equipmentid.astype(int), meta.deviceid.astype(str), meta.fixture.astype(int),
                              meta.signal)):
        off[k].append(i)
    live_rows = lv.record
    seen_rows = {k: [t for t, _, f in v if f is not None] for k, v in lv.fe.seen.items()}
    assert {k: [t for t, _ in v] for k, v in live_rows.items()} == {k: v for k, v in seen_rows.items() if v},         "live scored rows differ from the feature engine's own record"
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
        dif = np.where(np.isnan(Fo) & np.isnan(Fl), 0, np.abs(Fo - Fl))
        dif = np.where(np.isnan(Fo) != np.isnan(Fl), np.inf, dif)      # missing on one side only
        if np.max(dif) > 1e-9:
            j, c = np.unravel_index(np.argmax(dif), dif.shape)
            bad_f.append(f"{k}: feature {xt.FEATS_ALL[c]} row {j}: offline {Fo[j, c]:.6g}, live {Fl[j, c]:.6g}")
        so, sl = s_off[a], det.scores(Fl)
        if np.max(np.abs(so - sl)) > 1e-9:
            bad_s.append(f"{k}: max score difference {np.max(np.abs(so - sl)):.3g}")
    fails["1 readings reach the engine in the same order"] = bad_r
    fails["2 features equal"] = bad_f
    fails["3 scores equal"] = bad_s

    # 4: alarm transitions, live tracker vs offline tracker, each channel
    bad4, n_tr = [], 0
    for i, (name, _) in enumerate(chans):
        s_l = set(live_tracker_events(lv, det, persist, channel=i if pair else None))
        s_o = {((int(r.equipmentid), str(r.deviceid), int(r.fixture), r.signal),
                int(pd.Timestamp(r.testtime).value), r.to) for r in ev_off[i].itertuples()}
        n_tr += len(s_o)
        tag = f"[{name}] " if pair else ""
        bad4 += ([f"{tag}only live: {k} {pd.Timestamp(t)} -> {to}" for k, t, to in sorted(s_l - s_o, key=str)] +
                 [f"{tag}only offline: {k} {pd.Timestamp(t)} -> {to}" for k, t, to in sorted(s_o - s_l, key=str)])
    fails["4 the same warnings / alarms raised and cleared" + (" (each channel)" if pair else "")] = bad4

    # 5: the live app's own alert list agrees with its (combined) tracker
    app_raised = sorted(((a["equipmentid"], a["deviceid"], a["fixture"], a["signal"]), a["raised"].value)
                        for a in lv.alerts)
    trk_raised = sorted((k, t) for k, t, to in live_tracker_events(lv, det, persist) if to != "ok")
    fails["5 the app's alert list matches" + (" (either channel)" if pair else "")] = (
        [] if app_raised == trk_raised else
        [f"live alert list has {len(app_raised)} raises, its tracker {len(trk_raised)}"])
    s_o = range(n_tr)

    # 6: the context on each alert equals the offline numbers: the fixture's reject mix over its last 500 first
    # passes (risk.mix_offline) and, for the pair, the reject-cluster risk (risk.Risk on the offline scores)
    u = rk_.units_of(raw[raw.attempt_no == 1])
    mix = rk_.mix_offline(u)[0][rk_.unit_rows(meta, u)]
    rkm = getattr(det, "risk", None) if pair else None
    r_off = rkm.risk(s_off[:, 1], F) if rkm is not None else None
    row = {(k, tt[i]): i for k, ii in off.items() for i in ii}
    bad6 = []
    for a in lv.alerts:
        k = (a["equipmentid"], a["deviceid"], a["fixture"], a["signal"])
        i = row.get((k, a["raised"].value))
        if i is None:
            bad6.append(f"{k} {a['raised']}: no offline row")
            continue
        if mix[i, :len(rk_.TYPES)].astype(int).tolist() != a["mix"]:
            bad6.append(f"{k} {a['raised']}: reject mix offline {mix[i, :len(rk_.TYPES)].astype(int).tolist()}, "
                        f"live {a['mix']}")
        if r_off is not None and abs(r_off[i] - a["risk"]) > 1e-12:
            bad6.append(f"{k} {a['raised']}: risk offline {r_off[i]:.6f}, live {a['risk']:.6f}")
        why_off = rs_.explain(det, F[i], a["channels"], getattr(det, "reasons_ref", None))
        if why_off != a["reasons"]:
            bad6.append(f"{k} {a['raised']}: reasons offline {[w[0] for w in why_off]}, "
                        f"live {[w[0] for w in a['reasons']]}")
    fails["6 each alert's reasons, reject mix" + (" and risk" if r_off is not None else "") + " equal"] = bad6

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
