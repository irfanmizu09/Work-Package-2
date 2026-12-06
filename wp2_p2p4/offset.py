"""R2 - off-centre fixtures: flag a fixture whose steady centre sits close enough to a limit to cause rejects.

R1 (real_check.py) found that half of the real reject clusters come from fixtures that have sat off-centre for
weeks: their learnt centre never moved, so a drift detector rightly stays quiet, yet their rejects are the tail
of that offset. The floor's answer is a recentring job, not an alarm. This check finds those fixtures.

How
  headroom z     (100 - |centre|) / spread per feature row: how many of its own spreads the fixture's learnt
                 centre (features `base`, % tol) sits from its nearer limit (Curve.spread, training slices).
  reject curve   expected reject rate at that centre: the chance one unit strays past its headroom, from the
                 tail of unit-to-centre residuals pooled over every fixture of the fit + tune slices (Curve).
                 Checked against the tester's own rejects on the test slice (calibration table).
  flag           expected rate >= LEVEL for PERSIST rows in a row (the centre is steady, so this is quiet);
                 cleared after CLEAR rows under 80 % of LEVEL (dt.alarm_events_fast, the same tracker as the
                 alarms). A flag says: "recentre this fixture, it rejects about x % of units at this centre".

Truth is real outcomes only, on the test slice of a replay WITHOUT injected drift (features cached as
out/feat_<tag>_real.parquet), so no synthetic row touches this check.
Per LEVEL: flags raised per machine per week; share of units tested on a flagged fixture; real rejects that
came while the fixture was already flagged (state before that unit), and the reject rate there vs elsewhere;
rejects expected had the flagged fixtures been on centre (same sigma, z = 100 / sigma), so "avoidable";
real clusters (typed as in real_check.py) flagged before their first reject.
Plus the curve's calibration on the test slice. Writes out/r2_<tag>.csv and out/r2_calib_<tag>.csv.

    python offset.py                    # the machine pair
    python offset.py --machines ""      # all machines
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import detectors as dt
import evaluate as ev
import load
import real_check as rc

LEVELS = (0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05)   # expected reject rate that raises a flag
PERSIST, CLEAR = 50, 200                  # rows over the level to raise / under 80 % of it to clear
CALIB = [-np.inf, 2, 3, 4, 5, 6, 8, np.inf]


def build_real(machines=None, workers=8, refresh=False):
    """features.replay of the real data (no injection, no recal events), cached; meta only."""
    tag = ("all" if machines is None else "m" + "-".join(map(str, machines))) + "_real"
    fp = os.path.join(load.OUT, f"feat_{tag}.parquet")
    if not refresh and os.path.exists(fp):
        return pd.read_parquet(fp), tag
    t0 = time.time()
    d = pd.concat([load.load("train", machines), load.load("test", machines)], ignore_index=True)
    parts = [(g, None) for _, g in d.groupby("equipmentid")]
    with Pool(min(workers, len(parts))) as pool:
        res = pool.map(ev._replay_one, sorted(parts, key=lambda x: len(x[0]), reverse=True))
    meta = pd.concat([r[0] for r in res], ignore_index=True)
    meta = meta.iloc[np.argsort(meta.testtime.to_numpy(), kind="stable")].reset_index(drop=True)
    meta["ep"] = np.int32(-1)                       # real_check / evaluate helpers expect it: nothing injected
    meta.to_parquet(fp)
    print(f"  replayed and cached {len(meta):,} real feature rows -> {fp} ({time.time() - t0:.0f}s)", flush=True)
    return meta, tag


KEY = ["equipmentid", "deviceid", "fixture", "signal"]
MIN_SPREAD_N = 200     # units a fixture needs in training for its own spread; fewer -> its machine x device's
SPREAD_N, SPREAD_MIN = 300, 100   # recent spread: over the fixture's last SPREAD_N units (at least SPREAD_MIN)


def _mad(x):
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def recent(m):
    """Per row, from the fixture's previous SPREAD_N units (this unit excluded; NaN until SPREAD_MIN units):
      rloc     where its units sit now: their median (% tol)
      rspread  how widely they scatter around it: IQR / 1.349
    A spread measured once on training goes stale: 37DPS035-01 P2 spread 32 % tol in training but its test units
    stay within +-66 %, so it looked within 2 spreads of its limit and drew flags while rejecting 0.05 %. And a
    spread around the learnt centre (`base`, which lags) counts any offset from it as scatter. m in time order."""
    v = pd.Series(m.v.to_numpy(float), index=m.index)
    g = v.groupby([m[k] for k in KEY], sort=False)
    roll = lambda f: g.transform(lambda s: f(s.shift(1).rolling(SPREAD_N, min_periods=SPREAD_MIN))).to_numpy()
    loc = roll(lambda r: r.median())
    iqr = roll(lambda r: r.quantile(0.75)) - roll(lambda r: r.quantile(0.25))
    return loc, iqr / 1.349


class Curve:
    """Expected reject rate of a fixture from its centre and its own spread, learnt from how far units stray.

    spread   the fixture's recent spread (column rspread from recent_spread) when the table has it and it is
             known; otherwise its spread on the training slices (1.4826 x MAD of v - centre), then the median of
             its machine x device x signal, then the features' shared `sigma`. (The shared sigma alone misleads:
             on the machine pair one device's sigma is 45 % tol, far wider than its units spread.)
    tail     every training row gives t = side * (v - centre) / spread, side = the side the centre leans to.
             A unit is rejected when it strays past its headroom: towards the near limit (t > z_near) or past the
             far one (-t > z_far), so rate = P(t > z_near) + P(-t > z_far), P the empirical tail pooled over
             all fixtures: learnt from every row, not only the rare fixtures that sat near a limit."""

    def __init__(self, m):
        r = m.v.to_numpy(float) - m.base.to_numpy(float)
        g = m[KEY].assign(r=r).groupby(KEY, sort=False).r
        sp = g.agg(n="size", s=_mad)
        self.stream = sp.s[(sp.n >= MIN_SPREAD_N) & (sp.s > 0)]
        self.group = self.stream.groupby(level=["equipmentid", "deviceid", "signal"]).median()
        c = self.centre(m)
        t = np.where(c >= 0, 1.0, -1.0) * (m.v.to_numpy(float) - c) / self.spread(m)
        self.t = np.sort(t[np.isfinite(t)])
        self.nt = np.sort(-self.t)

    @staticmethod
    def centre(m):
        """Where the fixture's units sit: the recent median (rloc) when known, else the learnt centre."""
        b = m.base.to_numpy(float)
        if "rloc" not in m:
            return b
        r = m.rloc.to_numpy(float)
        return np.where(np.isfinite(r), r, b)

    def spread(self, m):
        idx = pd.MultiIndex.from_frame(m[KEY])
        s = self.stream.reindex(idx).to_numpy()
        g = self.group.reindex(pd.MultiIndex.from_frame(m[["equipmentid", "deviceid", "signal"]])).to_numpy()
        static = np.where(np.isfinite(s), s, np.where(np.isfinite(g), g, m.sigma.to_numpy(float)))
        if "rspread" not in m:
            return static
        r = m.rspread.to_numpy(float)
        return np.where(np.isfinite(r) & (r > 0), r, static)

    def _tail(self, s, z):
        return 1.0 - np.searchsorted(s, z, side="right") / len(s)

    def headroom(self, m):
        return (100.0 - np.abs(self.centre(m))) / self.spread(m)

    def rate(self, m, centred=False):
        a = 0.0 if centred else np.abs(self.centre(m))
        s = self.spread(m)
        return self._tail(self.t, (100.0 - a) / s) + self._tail(self.nt, (100.0 + a) / s)


def learn_curve(m):
    return Curve(m)


def flagged_rows(tm, groups, scores, level):
    """Per row: was this fixture flagged BEFORE this unit was tested? And the flag events."""
    evs = dt.alarm_events_fast(tm, scores, {"warn": None, "alarm": level}, PERSIST, CLEAR, groups=groups)
    on = np.zeros(len(tm), bool)
    pos = np.empty(len(tm), np.int64)
    for _, idx in groups:
        pos[idx] = np.arange(len(idx))
    byrow = {k: g for k, g in evs.groupby(dt.KEY, sort=False)}
    for key, idx in groups:
        e = byrow.get(key)
        if e is None:
            continue
        start = None
        for r, to in zip(e.row.to_numpy(), e["to"].to_numpy()):
            if to == "alarm":
                start = pos[r] + 1
            elif to == "ok" and start is not None:
                on[idx[start:pos[r] + 1]] = True
                start = None
        if start is not None:
            on[idx[start:]] = True
    return on, evs


def score_levels(tm, st, pred, pred0, first_row=None, kinds=None):
    """One row per LEVEL: workload and real-reject numbers of the flags on one slice."""
    rej = tm.rej.to_numpy()
    machines_n = tm.equipmentid.nunique()
    days = (tm.testtime.max() - tm.testtime.min()).total_seconds() / 86400
    rows, events = [], {}
    for lv in LEVELS:
        on, evs = flagged_rows(tm, st.groups, pred, lv)
        events[lv] = (on, evs)
        raised = int((evs["to"] == "alarm").sum())
        row = {"level_pct": 100 * lv, "flags_raised": raised,
               "flags_per_machine_week": round(raised / (machines_n * days / 7), 2),
               "streams_flagged": evs.loc[evs["to"] == "alarm", dt.KEY].drop_duplicates().shape[0],
               "units_on_flagged_pct": round(100 * on.mean(), 2),
               "rejects_caught_pct": round(100 * rej[on].sum() / max(1, rej.sum()), 1),
               "rej_rate_flagged_pct": round(100 * rej[on].mean(), 3) if on.any() else None,
               "rej_rate_other_pct": round(100 * rej[~on].mean(), 3),
               "rejects_flagged": int(rej[on].sum()),
               "expected_if_centred": round(float(pred0[on].sum()), 1)}
        row["avoidable"] = round(row["rejects_flagged"] - row["expected_if_centred"], 1)
        row["avoidable_per_flag"] = round(row["avoidable"] / raised, 1) if raised else None
        if first_row is not None and len(first_row):
            hit = on[first_row]
            for k in sorted(set(kinds)):
                mk = np.asarray(kinds) == k
                row[f"{k}_flagged_pct"] = round(100 * hit[mk].mean(), 1)
        rows.append(row)
    return pd.DataFrame(rows), events


def choose_level(res, budget):
    """The lowest level whose flags per machine per week stay within the budget (on the tune slice), as
    evaluate.tune picks the lowest alarm threshold within a false-alarm budget. Lower level = more fixtures
    recentred = more rejects avoided, so the budget (recentring jobs the floor can take) is the dial."""
    ok = res[res.flags_per_machine_week <= budget]
    return float((ok if len(ok) else res.tail(1)).level_pct.iloc[0]) / 100


def flag_list(tm, evs, pred, pred0, curve, lim):
    """The flags as the floor would get them: one row per flag raised, with what to correct. No serials."""
    if not (evs["to"] == "alarm").any():
        return pd.DataFrame()
    centre, spread, rej = curve.centre(tm), curve.spread(tm), tm.rej.to_numpy()
    tols = lim.set_index(["deviceid", "signal"]).tol.to_dict()
    groups = dict(dt.key_groups(tm))
    pos = np.empty(len(tm), np.int64)
    for idx in groups.values():
        pos[idx] = np.arange(len(idx))
    out = []
    for key, e in evs.groupby(dt.KEY, sort=False):
        idx = groups[key]
        rows_, tos = e.row.to_numpy(), e["to"].to_numpy()
        for j, (r, to) in enumerate(zip(rows_, tos)):
            if to != "alarm":
                continue
            end = next((rows_[i] for i in range(j + 1, len(rows_)) if tos[i] == "ok"), None)
            a, b = pos[r] + 1, (pos[end] + 1) if end is not None else len(idx)
            span = idx[a:b]
            c = float(centre[r])
            tol = tols.get((key[1], key[3]), np.nan)
            out.append({"equipmentid": key[0], "deviceid": key[1], "fixture": key[2], "signal": key[3],
                        "raised": tm.testtime.iat[r], "cleared": tm.testtime.iat[end] if end is not None else None,
                        "centre_pct_tol": round(c, 1), "spread_pct_tol": round(float(spread[r]), 1),
                        "headroom_spreads": round((100 - abs(c)) / float(spread[r]), 2),
                        "expected_reject_pct": round(100 * float(pred[r]), 2),
                        "expected_if_centred_pct": round(100 * float(pred0[r]), 3),
                        "correction_pct_tol": round(-c, 1),
                        "correction_error_units": round(-c * tol / 100, 4) if np.isfinite(tol) else None,
                        "units_while_flagged": len(span), "real_rejects_while_flagged": int(rej[span].sum())})
    return pd.DataFrame(out).sort_values("raised").reset_index(drop=True)


def run(machines=None, workers=8, refresh=False, spread="recent", budget=1.5):
    t0 = time.time()
    meta, tag = build_real(machines, workers, refresh)
    if spread == "recent":
        meta["rloc"], meta["rspread"] = recent(meta)
        print(f"  recent centre and spread per fixture ({time.time() - t0:.0f}s)", flush=True)
    else:
        tag += "_trainspread"
    sl, ok = ev.slices(meta)

    # choose the level on the tune slice, with a curve learnt on the fit slice only (the test is not looked at)
    cfit = learn_curve(meta[(sl == "fit") & ok])
    tu = meta[(sl == "tune") & ok].reset_index(drop=True)
    res_tu, _ = score_levels(tu, rc.Streams(tu), cfit.rate(tu), cfit.rate(tu, centred=True))
    level = choose_level(res_tu, budget)

    train = ((sl == "fit") | (sl == "tune")) & ok
    curve = learn_curve(meta[train])
    tm = meta[(sl == "test") & ok].reset_index(drop=True)
    z = curve.headroom(tm)
    pred = curve.rate(tm)
    pred0 = curve.rate(tm, centred=True)                           # the same fixture on centre
    rej = tm.rej.to_numpy()
    st = rc.Streams(tm)
    machines_n = tm.equipmentid.nunique()
    days = (tm.testtime.max() - tm.testtime.min()).total_seconds() / 86400
    print(f"[{tag}] curve learnt on {int(train.sum()):,} rows (reject rate {meta.rej[train].mean():.3%}); "
          f"test slice {len(tm):,} rows, {len(st.groups):,} streams, {machines_n} machines, {days:.1f} days, "
          f"{int(rej.sum()):,} real rejects ({rej.mean():.3%}) ({time.time() - t0:.0f}s)")

    cb = pd.cut(z, CALIB, right=False)
    cal = (pd.DataFrame({"headroom (spreads)": cb, "r": rej, "p": pred}).groupby("headroom (spreads)", observed=True)
           .agg(rows=("r", "size"), rejects=("r", "sum"), observed_pct=("r", "mean"), predicted_pct=("p", "mean")))
    cal[["observed_pct", "predicted_pct"]] = (100 * cal[["observed_pct", "predicted_pct"]]).round(3)
    cal["share_of_rejects_pct"] = (100 * cal.rejects / max(1, rej.sum())).round(1)

    clusters = ev.real_clusters(meta)
    t0c, t1c = tm.testtime.min(), tm.testtime.max()
    clusters = clusters[(clusters.first_t >= t0c) & (clusters.first_t <= t1c)].reset_index(drop=True)
    cl = rc.type_clusters(tm, st, clusters, rc.statuses(machines))
    gkey = {k: g for g, (k, _) in enumerate(st.groups)}
    first_row = []
    tt = tm.testtime.to_numpy()
    for c in cl.itertuples():
        idx = st.idx[gkey[(c.equipmentid, c.deviceid, c.fixture, c.signal)]]
        first_row.append(idx[np.searchsorted(tt[idx], np.datetime64(c.first_t))])
    first_row = np.array(first_row, dtype=np.int64)

    res, events = score_levels(tm, st, pred, pred0, first_row, cl.kind.to_numpy())
    res.insert(1, "chosen", np.isclose(res.level_pct, 100 * level))
    res.to_csv(os.path.join(load.OUT, f"r2_{tag}.csv"), index=False)
    res_tu.to_csv(os.path.join(load.OUT, f"r2_tune_{tag}.csv"), index=False)
    cal.to_csv(os.path.join(load.OUT, f"r2_calib_{tag}.csv"))
    flags = flag_list(tm, events[level][1], pred, pred0, curve, load.limits())
    flags.to_csv(os.path.join(load.OUT, f"r2_flags_{tag}.csv"), index=False)

    print("\nREJECT CURVE on the test slice (learnt on fit + tune): headroom = the fixture's own spreads from "
          "its centre to the nearer limit")
    print(cal.to_string())
    print(f"\nREAL CLUSTERS in test: {cl.kind.value_counts().to_dict()}")
    cols = {"level_pct": "level %", "flags_per_machine_week": "flags/m/wk", "streams_flagged": "fixtures",
            "units_on_flagged_pct": "units on flagged %", "rejects_caught_pct": "rejects there %",
            "rej_rate_flagged_pct": "rej rate flagged %", "rej_rate_other_pct": "elsewhere %",
            "rejects_flagged": "rejects", "expected_if_centred": "if centred", "avoidable": "avoidable",
            "avoidable_per_flag": "per flag"}
    print(f"\nLEVEL CHOSEN ON THE TUNE SLICE (curve learnt on fit only): budget {budget} flags per machine per "
          f"week -> {100 * level:g} %")
    print(res_tu.rename(columns=cols)[list(cols.values())].to_string(index=False))
    print(f"\nOFF-CENTRE FLAGS on the test slice, scored once (raise after {PERSIST} rows at or over the level, "
          f"clear after {CLEAR} under 80 %); * = chosen on tune")
    show = res.rename(columns=cols)
    show.insert(0, " ", np.where(res.chosen, "*", ""))
    print(show[[" ", *cols.values()]].to_string(index=False))
    kc = [f"{k}_flagged_pct" for k in sorted(cl.kind.unique())]
    print("\nclusters already flagged at their first reject (%):")
    print(res[["level_pct", *kc]].rename(columns=lambda c: c.replace("_flagged_pct", "")).to_string(index=False))
    if len(flags):
        print(f"\nFLAG LIST at {100 * level:g} % ({len(flags)} flags, out/r2_flags_{tag}.csv); first 8:")
        fc = ["equipmentid", "deviceid", "fixture", "signal", "raised", "centre_pct_tol", "spread_pct_tol",
              "expected_reject_pct", "correction_error_units", "units_while_flagged", "real_rejects_while_flagged"]
        print(flags[fc].head(8).to_string(index=False))
    print(f"\nsaved out/r2_{tag}.csv, r2_tune_{tag}.csv, r2_calib_{tag}.csv, r2_flags_{tag}.csv "
          f"({time.time() - t0:.0f}s)")
    return res, cal


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="R2: off-centre fixtures, checked against real rejects")
    ap.add_argument("--machines", default="9990675,9990771,20190405", help="'' = all machines")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--refresh", action="store_true", help="replay the real data again")
    ap.add_argument("--spread", choices=["recent", "train"], default="recent",
                    help="fixture spread: its last SPREAD_N units (default) or once on training (the first version)")
    ap.add_argument("--budget", type=float, default=1.5,
                    help="recentring jobs per machine per week the floor can take; the level is chosen on tune")
    a = ap.parse_args()
    run([int(m) for m in a.machines.split(",")] if a.machines else None, a.workers, a.refresh, a.spread,
        a.budget)
