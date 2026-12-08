"""WP1's early-warning test, run on WP2's detectors: who alerts first when the floor rule switches on?

WP1 (models/cft_failure_v1, figure 09_lead_time) judges its early warning like this. For each fixture
(machine, fixture position, all products) its test file carries floor_count: P2/P4 rejects in the fixture's
previous 200 units. A spell starts on the unit where floor_count reaches 3 (a restart within 50 units of the
last spell's end is the same spell; a spell needs 200 units of fixture history in the test period). Among the
200 units up to and including that unit (never reaching back into the previous spell), the first flagged unit
is the alert. lead > 0: alerted that many units earlier; 0: same unit; < 0: only within the next 200 units;
none: no alert within 200 units either side. WP1 reported, at its 1% alert level: 436 spells, model first
23.2%, same 3.2%, floor first 15.4%, no alert 58.3%, median 55 units / 3.0 h earlier.

Here the same spells (WP1's own test file: its rows, its floor_count) are scored for
  WP1             unit flagged when risk >= the line WP1's own figure used per level (55.8%, 3.2%, 0.7%)
  WP2 detectors   unit flagged when any WP2 stream of its machine + fixture (any product, P2 or P4) is in the
                  alarm state at the unit's test time. Thresholds and trees come from the seed-0 run (tuned
                  on the tune slice, as combine.py); the scores come from a replay of the REAL data with
                  nothing injected, so no planted drift can raise an alarm here.
Alert volume decides how early anyone can be: WP1 flags single units (13 a machine a day at its 1% level, mostly
the same fixture again and again), a WP2 alarm stays open until 60 quiet units. So both are also counted as ALERTS
RAISED: for WP2 the unit where an alarm is raised, for WP1 the first flag after 60+ unflagged units on the
fixture. Compare rows with similar alerts_per_machine_day.
Serial numbers are read from WP1's file and dropped at once; nothing per unit is written.

    python leadtime.py                     # all machines -> out/leadtime_all.csv
"""
import argparse
import io
import os
import re
import time
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

import combine as cb
import detectors as dt
import evaluate as ev
import features as fx
import load
import realtarget as rt
import scoreboard as sb

FLOOR_K, LOOKBACK, MERGE_GAP = 3, 200, 50
# the risk lines WP1's own lead-time figure used (evidence_summary.txt: "risk 55.8%+", "3.2%+", "0.7%+")
WP1_LEVELS = {0.001: 0.558, 0.01: 0.032, 0.05: 0.007}
WP1_RUN_LINES = (0.1, 0.05, 0.032, 0.015, 0.007)


# ------------------------------------------------------------------ WP1's test, as in plot_failure_evidence.py
def wp1_spine(path=sb.WP1_ZIP):
    """WP1's test rows (time order) without serials, and {alert_rate: risk threshold}."""
    with zipfile.ZipFile(path) as z:
        p = pd.read_parquet(io.BytesIO(z.read(sb.WP1_MEMBER)),
                            columns=["testtime", "equipmentid", "fixture", "risk", "floor_count"])
    p = p.sort_values("testtime", kind="stable").reset_index(drop=True)
    p["equipmentid"] = p.equipmentid.astype(np.int64)
    p["fixture"] = p.fixture.astype(np.int64)
    return p, dict(WP1_LEVELS)


def lead_times(p, alert):
    """WP1's lead_times(), unchanged in logic: one row per floor-rule spell."""
    fc = p.floor_count.astype(float).fillna(-1).to_numpy()
    t = p.testtime.to_numpy()
    out = []
    for (eq, fxn), idx in p.groupby(["equipmentid", "fixture"], sort=False).indices.items():
        idx = np.sort(idx)
        fire = fc[idx] >= FLOOR_K
        if not fire.any():
            continue
        al = alert[idx]
        before = np.r_[False, fire[:-1]]
        starts, ends = np.flatnonzero(fire & ~before), np.flatnonzero(~fire & before)
        prev_end = -10 ** 9
        for s in starts:
            e = ends[ends > s]
            end = int(e[0]) if e.size else len(idx)
            if s - prev_end < MERGE_GAP or s < LOOKBACK:
                prev_end = end
                continue
            lo = max(prev_end, s - LOOKBACK)
            a = np.flatnonzero(al[lo:s + 1])
            if a.size:
                i0 = lo + int(a[0])
                lead = int(s - i0)
            else:
                b = np.flatnonzero(al[s:s + LOOKBACK])
                i0 = s + int(b[0]) if b.size else None
                lead = -int(b[0]) if b.size else None
            hours = None if i0 is None else float((t[idx[s]] - t[idx[i0]]) / np.timedelta64(1, "h"))
            out.append({"machine": eq, "fixture": fxn, "lead": lead, "hours": hours})
            prev_end = end
    return out


def summary(rows, alert):
    n = len(rows)
    first = [r for r in rows if r["lead"] is not None and r["lead"] > 0]
    pct = lambda k: round(100 * k / n, 1) if n else np.nan
    return {"flagged_units_pct": round(100 * float(np.mean(alert)), 2), "spells": n,
            "first_pct": pct(len(first)),
            "same_pct": pct(sum(r["lead"] == 0 for r in rows)),
            "floor_first_pct": pct(sum(r["lead"] is not None and r["lead"] < 0 for r in rows)),
            "no_alert_pct": pct(sum(r["lead"] is None for r in rows)),
            "median_units_earlier": float(np.median([r["lead"] for r in first])) if first else np.nan,
            "median_hours_earlier": round(float(np.median([r["hours"] for r in first])), 1) if first else np.nan}


# ------------------------------------------------------------------ WP2 on the real data
def _replay(d):
    return fx.replay(d)


def real_features(machines=None, workers=8):
    """Real data (nothing injected) through the feature engine, WITH the 15 features; cached."""
    tag = ("all" if machines is None else "m" + "-".join(map(str, machines))) + "_realF"
    fp = os.path.join(load.OUT, f"feat_{tag}.parquet")
    if os.path.exists(fp):
        meta = pd.read_parquet(fp)
        return meta.drop(columns=fx.FEATS), meta[fx.FEATS].to_numpy()
    t0 = time.time()
    d = pd.concat([load.load("train", machines), load.load("test", machines)], ignore_index=True)
    parts = [g for _, g in d.groupby("equipmentid")]
    with Pool(min(workers, len(parts))) as pool:
        res = pool.map(_replay, sorted(parts, key=len, reverse=True))
    meta = pd.concat([r[0] for r in res], ignore_index=True)
    F = np.vstack([r[1] for r in res])
    o = np.argsort(meta.testtime.to_numpy(), kind="stable")
    meta, F = meta.iloc[o].reset_index(drop=True), F[o]
    meta["ep"] = np.int32(-1)
    pd.concat([meta, pd.DataFrame(F, columns=fx.FEATS)], axis=1).to_parquet(fp)
    print(f"  real replay with features: {len(meta):,} rows cached -> {fp} ({time.time() - t0:.0f}s)", flush=True)
    return meta, F


def seed0_detectors(machines=None, seed=0):
    """Real-reject trees and thresholds exactly as combine.run(seed): fitted on fit, tuned on tune."""
    meta, F, eps, rj, _ = ev.build(machines, seed)
    sl, ok = ev.slices(meta)
    fit, tu = (sl == "fit") & ok, (sl == "tune") & ok
    yr, use = rt.real_labels(meta)
    model, _, _ = rt.fit_model(F, yr, use, fit, seed)
    _, sctu = cb.board_for(meta, tu, eps, rj, ev.real_clusters(meta))
    sig = {"cusum": dt.Cusum().scores(F[tu]), "real": model.scores(F[tu])}
    thr = {(k, b): ev.tune(sctu, sig[k], b, 10 * b, 3) for k in sig for b in ev.BUDGETS}
    return model, thr


def combine_pairs(seed=0):
    """The CUSUM + trees budget pair combine.py chose on tune for each total (from its saved test table)."""
    c = pd.read_csv(os.path.join(load.OUT, f"combine_all_s{seed}.csv"))
    out = {}
    for s in c.setting[c.detector == "cusum OR real"]:
        m = re.match(r"total ([\d.]+) \(c ([\d.]+) \+ r ([\d.]+)\)", s)
        out[float(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    return out


def in_alarm(tm, events, p):
    """Per WP1 unit: is any WP2 stream of its machine + fixture in the alarm state at its test time?"""
    al = np.zeros(len(p), bool)
    if not len(events):
        return al
    pt = p.testtime.to_numpy()
    pidx = p.groupby(["equipmentid", "fixture"], sort=False).indices
    t_end = tm.testtime.max()
    for key, g in events.groupby(dt.KEY, sort=False):
        idx = pidx.get((int(key[0]), int(key[2])))
        if idx is None:
            continue
        on = g.testtime[g["to"] == "alarm"].to_numpy()
        off_all = g.testtime[g["from"] == "alarm"].to_numpy()
        tt = pt[idx]
        for a in on:
            k = np.searchsorted(off_all, a, side="right")
            b = off_all[k] if k < len(off_all) else np.datetime64(t_end)
            al[idx[(tt >= a) & (tt < b)]] = True
    return al


def raised(events, p):
    """Per WP1 unit: did a WP2 alarm get RAISED on its machine + fixture since the previous unit there? (the
    moment an operator is told). Returns (flags, number of alarm raises on fixtures WP1 has)."""
    al = np.zeros(len(p), bool)
    if not len(events):
        return al, 0
    pt = p.testtime.to_numpy()
    pidx = p.groupby(["equipmentid", "fixture"], sort=False).indices
    up = events[events["to"] == "alarm"]
    n = 0
    for (eq, fxn), g in up.groupby([up.equipmentid.astype(int), up.fixture.astype(int)], sort=False):
        idx = pidx.get((eq, fxn))
        if idx is None:
            continue
        idx = np.sort(idx)
        k = np.searchsorted(pt[idx], g.testtime.to_numpy(), side="left")
        k = k[k < len(idx)]
        al[idx[k]] = True
        n += len(g)
    return al, n


def flag_runs(p, flag, gap=60):
    """WP1 flags counted the way WP2 counts alarms: a new alert = a flag after `gap`+ unflagged units on the
    fixture (WP2's tracker clears after 60 quiet units). Returns the first unit of each run."""
    st = np.zeros(len(p), bool)
    for idx in p.groupby(["equipmentid", "fixture"], sort=False).indices.values():
        idx = np.sort(idx)
        pos = np.flatnonzero(flag[idx])
        if len(pos):
            st[idx[pos[np.r_[True, np.diff(pos) > gap]]]] = True
    return st


def run(machines=None, seed=0):
    t0 = time.time()
    p, levels = wp1_spine()
    print(f"WP1 test rows: {len(p):,}, {p.testtime.min():%Y-%m-%d} -> {p.testtime.max():%Y-%m-%d}", flush=True)
    rows = []
    md = p.equipmentid.nunique() * (p.testtime.max() - p.testtime.min()) / pd.Timedelta(days=1)

    def add(name, setting, alert, n_alerts=None, mode="flagged unit"):
        r = summary(lead_times(p, alert), alert)
        n_alerts = int(alert.sum()) if n_alerts is None else n_alerts
        rows.append({"detector": name, "setting": setting, "alert": mode,
                     "alerts_per_machine_day": round(n_alerts / md, 2), **r})
        print(f"  {name:>18} {setting:<30} {mode:<12} {n_alerts / md:6.2f} alerts/machine/day, "
              f"flags {r['flagged_units_pct']:5.2f}% of units | spells {r['spells']} | "
              f"first {r['first_pct']}%  same {r['same_pct']}%  floor first {r['floor_first_pct']}%  "
              f"none {r['no_alert_pct']}% | median {r['median_units_earlier']} units / "
              f"{r['median_hours_earlier']} h earlier", flush=True)

    risk = p.risk.to_numpy(dtype=float)
    for a, thr in sorted(levels.items()):
        add("WP1", f"alert level {a * 100:g}% (risk {thr:.1%}+)", risk >= thr)
    for thr in WP1_RUN_LINES:                   # alert volume comparable with WP2's alarms per machine per day
        st = flag_runs(p, risk >= thr)
        add("WP1", f"risk {thr:.1%}+", st, mode="alert raised")

    model, thr = seed0_detectors(machines, seed)
    print(f"  seed-{seed} trees and thresholds ready ({time.time() - t0:.0f}s)", flush=True)
    meta, F = real_features(machines)
    sl, ok = ev.slices(meta)
    te = (sl == "test") & ok
    tm, Ft = meta[te].reset_index(drop=True), F[te]
    groups = dt.key_groups(tm)
    sig = {"cusum": dt.Cusum().scores(Ft), "real": model.scores(Ft)}
    evs = lambda k, b: dt.alarm_events_fast(tm, sig[k], thr[(k, b)], 3, groups=groups)
    print(f"  real test rows: {len(tm):,} ({time.time() - t0:.0f}s)", flush=True)
    for T, (bc, br) in sorted(combine_pairs(seed).items()):
        for name, setting, e in (("WP2 CUSUM", f"budget {T}", evs("cusum", T)),
                                 ("WP2 trees", f"budget {T}", evs("real", T)),
                                 ("WP2 CUSUM OR trees", f"total {T} (c {bc} + r {br})",
                                  cb.union(evs("cusum", bc), evs("real", br)))):
            al, n = raised(e, p)
            add(name, setting, al, n, "alarm raised")
            st = in_alarm(tm, e, p)
            add(name, setting, st, n, "in alarm")
    out = pd.DataFrame(rows)
    tag = "all" if machines is None else "m" + "-".join(map(str, machines))
    out.to_csv(os.path.join(load.OUT, f"leadtime_{tag}.csv"), index=False)
    print(f"\nsaved out/leadtime_{tag}.csv ({time.time() - t0:.0f}s)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="WP1's floor-rule lead-time test on WP2's detectors")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run(None, a.seed)
