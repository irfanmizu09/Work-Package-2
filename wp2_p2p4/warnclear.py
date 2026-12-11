"""Warnings that mean something: the warning line and the clear rule, chosen by what a warning costs and adds.

Why: evaluate.tune prices a warning line by the warnings it RAISES (10 x the alarm budget). A warning that never
clears is raised once, so a line low enough to keep streams in warning for days costs almost nothing. That is how
the trees' warning line fell to ~0.0002-0.001: in the shipped pair (v3 / v4) a trees warning stays open a median
of ~380 readings, and on the simulator it never clears. Nothing scores warnings on the fair board (it scores alarms).

Here the alarm lines stay as v3's pair (model_pair_<tag>.joblib) and only the warning side changes:
  line    the pair's own warning line ("now"), or the lowest line that keeps the share of readings in warning
          (or above) at most SHARE of the slice's readings
  clear   (f, n): an open warning clears after n readings in a row under f x warning line (now 0.8, 60)
Each setting is scored per channel on the slice:
  in warning      share of readings at warning or above; median / p90 readings a warning stays open
  false raises    warnings raised away from injected episodes and real clusters, per machine per day (Scorer)
  real clusters   (all real reject clusters of the slice, as evaluate.real_clusters)
    ahead         a warning RAISED in the 24 h before the first reject (CLUSTER_PRE_H)
    before alarm  ... and before that channel's first alarm on it: what the warning adds; lead = hours from
                  the warning to the alarm (or to the first reject when no alarm came before it)
    stuck open    the stream was already in warning when the 24 h window began (a warning that says nothing)
Alarms do not depend on the warning side (an alarm needs `persist` readings over the alarm line from any level);
false_alarms_mday is printed to show it stays put. Settings are chosen on the tune slice; --test scores the test
slice once for the named settings.

    python warnclear.py
    python warnclear.py --test "share 0.02 / clear 1.0,30"
Writes out/warnclear_<tag>.csv (no serial numbers).

Result (all_s0, v3's pair; test slice scored once, 107 real clusters; shares under 3 % are not reachable: the
alarms alone take more):
                         in warning  stuck open  warned before the alarm (median lead)  false raises / machine / day
  CUSUM now (0.8, 60)        57 %        53            38 (9.6 h)                          7.2
        10 % / (1.0, 30)     11 %        13            43 (12.0 h)                         5.3
         5 % / (1.0, 30)      5 %         1            24 (9.0 h)                          1.1
  trees now (0.8, 60)        88 %        82            21 (5.7 h)                          4.8
        10 % / (1.0, 30)     10 %        24            44 (1.1 h)                          2.9
         5 % / (1.0, 30)      5 %        13            41 (0.5 h)                          1.3
Adopted from wp2_drift_v5: warning lines at 10 % of readings in warning, clear rule (1.0, 30) (detectors.CLEAR,
final.py). The 10 % test row was scored after the 5 % one had been seen on test.
"""
import argparse
import os
import time

import joblib
import numpy as np
import pandas as pd

import combine as cb
import detectors as dt
import evaluate as ev
import extras as xt
import load

SHARES = (0.005, 0.01, 0.02, 0.03, 0.05, 0.1)
CLEARS = ((0.8, 60), (1.0, 60), (1.0, 30), (1.0, 20))


def level_spans(sc, evs):
    """Per key: [(start pos, end pos, level)] of non-ok stretches, in positions of that key's rows."""
    gidx = dict(sc.groups)
    out = {}
    for key, g in evs.groupby(dt.KEY, sort=False):
        idx = gidx[key]
        pos = np.searchsorted(idx, g.row.to_numpy()) if np.all(np.diff(idx) > 0) else \
            np.array([np.flatnonzero(idx == r)[0] for r in g.row])
        sp, a, lv = [], None, "ok"
        for p, to in zip(pos, g["to"]):
            if lv == "ok" and to != "ok":
                a = p
            elif lv != "ok" and to == "ok":
                sp.append((a, p))
            lv = to
        if lv != "ok":
            sp.append((a, len(idx)))
        out[key] = sp
    return out


def settings_numbers(sc, s, thr, n_rows):
    evs = sc.events(s, thr, 3)
    spans = level_spans(sc, evs)
    lens = np.array([b - a for v in spans.values() for a, b in v] or [0])
    q = sc.score(evs)
    return evs, {"in_warning_pct": round(100 * lens.sum() / n_rows, 2),
                 "open_med": float(np.median(lens)), "open_p90": float(np.quantile(lens, .9)),
                 "false_raises_mday": q["false_warnings_mday"], "false_alarms_mday": q["false_alarms_mday"]}


def cluster_numbers(sc, evs):
    """What the warnings did on the slice's real clusters (see the docstring)."""
    H = np.timedelta64(int(ev.CLUSTER_PRE_H * 3600), "s")
    by = {k: g for k, g in evs.groupby(dt.KEY, sort=False)}
    ahead = before = stuck = 0
    lead = []
    for c in sc.clusters.itertuples():
        g = by.get((c.equipmentid, c.deviceid, c.fixture, c.signal))
        if g is None:
            continue
        t, to = g.testtime.to_numpy(), g["to"].to_numpy()
        f0, c0 = np.datetime64(c.first_t), np.datetime64(c.first_t) - H
        prior = to[t < c0]
        if len(prior) and prior[-1] != "ok":
            stuck += 1
            continue
        w = (t >= c0) & (t < f0)
        tw = t[w & (to == "warning")]
        if not len(tw):
            continue
        ahead += 1
        al = t[(t >= c0) & (to == "alarm")]
        if not len(al) or al[0] > tw[0]:
            before += 1
            end = min(al[0], f0) if len(al) and al[0] < f0 else f0
            lead.append((end - tw[0]) / np.timedelta64(1, "h"))
    n = len(sc.clusters)
    return {"clusters": n, "ahead": ahead, "before_alarm": before, "stuck_open": stuck,
            "lead_med_h": round(float(np.median(lead)), 1) if lead else None}


def line_for_share(sc, s, alarm, share, n_rows):
    """Lowest warning line (geometric quantile grid, as evaluate.tune) keeping readings in warning (or above) <=
    share of the n_rows readings, under the clear rule in force (detectors.CLEAR). None if no line below the alarm
    line gets there (alarms alone take more than the share)."""
    pos = s[s > 0]
    grid = np.unique(np.quantile(pos, 1 - np.geomspace(0.7, 5e-5, 96)))
    grid = grid[grid < alarm]
    lo, hi = 0, len(grid) - 1
    ok = lambda th: settings_numbers(sc, s, {"warn": th, "alarm": alarm}, n_rows)[1]["in_warning_pct"] <= 100 * share
    if not len(grid) or not ok(grid[hi]):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(grid[mid]):
            hi = mid
        else:
            lo = mid + 1
    return float(grid[lo])


def run(test_settings=(), seed=0):
    t0 = time.time()
    meta, F, eps, rj, tag = ev.build(None, seed)
    F = xt.full(meta, F, tag)
    art = joblib.load(os.path.join(load.OUT, f"model_pair_{tag}.joblib"))
    sl, ok = ev.slices(meta)
    clusters = ev.real_clusters(meta)
    trees = dt.Trained(art["model"])
    boards = {}
    for name, rows in (("tune", (sl == "tune") & ok), ("test", (sl == "test") & ok)):
        if name == "test" and not test_settings:
            continue
        _, sc = cb.board_for(meta, rows, eps, rj, clusters)
        boards[name] = (sc, {"cusum": dt.Cusum().scores(F[rows]), "trees": trees.scores(F[rows])}, int(rows.sum()))
    print(f"slices ready ({time.time() - t0:.0f}s)", flush=True)

    keep, rows_out, chosen = dt.CLEAR, [], {}
    try:
        for f, n in CLEARS:
            dt.CLEAR = (f, n)
            for k in ("cusum", "trees"):
                sc, sig, n_rows = boards["tune"]
                alarm = art[k]["alarm"]
                lines = {"now": art[k]["warn"]}
                for sh in SHARES:
                    lines[f"share {sh}"] = line_for_share(sc, sig[k], alarm, sh, n_rows)
                for lname, w in lines.items():
                    if w is None:
                        continue
                    setting = f"{lname} / clear {f},{n}"
                    chosen[(k, setting)] = w
                    for slice_ in [s_ for s_ in boards if s_ == "tune" or setting in test_settings]:
                        sc_, sig_, n_ = boards[slice_]
                        evs, r = settings_numbers(sc_, sig_[k], {"warn": w, "alarm": alarm}, n_)
                        rows_out.append({"channel": k, "setting": setting, "slice": slice_, "warn_line": round(w, 6),
                                         **r, **cluster_numbers(sc_, evs)})
                        print(f"  {k:5} {setting:24} {slice_}: {rows_out[-1]} ({time.time() - t0:.0f}s)", flush=True)
    finally:
        dt.CLEAR = keep
    out = pd.DataFrame(rows_out)
    path = os.path.join(load.OUT, f"warnclear_{tag}.csv")
    out.to_csv(path, index=False)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))
    print(f"\nsaved {path} ({time.time() - t0:.0f}s)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="warning line and clear rule, scored by what a warning costs and adds")
    ap.add_argument("--test", nargs="*", default=[], help='settings to score on the test slice, e.g. "share 0.02 / clear 1.0,30"')
    a = ap.parse_args()
    run(a.test)
