"""R2 - off-centre offsets, split by cause: one fixture off from its siblings, or the whole lot off.

R1 (real_check.py) found that half of the real reject clusters come from off-centre streams, not drift. Looking
closer, most are not a fixture fault: all fixtures of one tester x device x signal move together from day to day
(9990111 / 81MPP36-01 / P2: six fixtures between -37 and -75 % tol, within +-2 of each other), because the lot of
parts under test is off-centre. Recentring each fixture would be the wrong action. So there are two checks:

  fixture offset   the fixture sits away from its SIBLINGS (the other fixtures of its tester x device x signal).
                   Score: the extra reject rate its own offset adds, rate(fixture centre) - rate(siblings' centre).
                   Action: recentre THIS fixture, by -(fixture centre - siblings' centre).
  lot offset       the siblings' centre itself sits near a limit: the whole tester x device x signal is off, i.e.
                   the lot (or something upstream of the tester). Score: rate(siblings' centre). One notice per
                   tester x device x signal, not one per fixture. Action: a lot / process notice. The WP1 extract
                   has no LotID; the plant's cft_history has, so with plant data the notice can name the lot.

How
  centres        rloc = median of the fixture's previous SPREAD_N units; gloc = median of its tester x device x
                 signal's previous GROUP_N units, all fixtures pooled (robust: one bad fixture barely moves it).
  spread         the fixture's recent IQR / 1.349 (falls back to its training spread).
  reject rate    rate(centre) = chance a unit strays past its headroom (100 - |centre|) / spread, from the tail of
                 unit-to-centre residuals pooled over every fixture of the training slices (Curve). Calibration on
                 the test slice is printed.
  flags          score >= LEVEL for PERSIST rows in a row, cleared after CLEAR rows under 80 % of it (the alarm
                 tracker, dt.alarm_events_fast). Lot flags track the tester x device x signal as one stream.
  level          chosen on the tune slice with a curve learnt on the fit slice: the lowest level whose flags stay
                 within a budget per machine per week (--fixture-budget, --lot-budget) and avoid at least MIN_WORTH
                 rejects per flag. Test is scored once.

Truth is real outcomes only, on the test slice of a replay WITHOUT injected drift (out/feat_<tag>_real.parquet).
Per level and kind: flags per machine per week; units tested while flagged; real rejects there and their rate vs
elsewhere; avoidable = rejects while flagged - rejects expected after the action (fixture moved to its siblings'
centre; lot on centre); real clusters (typed as in real_check.py) flagged before their first reject.
Writes out/r2_<tag>.csv (levels), r2_tune_<tag>.csv, r2_calib_<tag>.csv, r2_flags_<tag>.csv. No serials.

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

LEVELS = (0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05)   # expected (extra) reject rate that raises a flag
PERSIST, CLEAR = 50, 200                  # rows over the level to raise / under 80 % of it to clear
CALIB = [-np.inf, 2, 3, 4, 5, 6, 8, np.inf]
KEY = ["equipmentid", "deviceid", "fixture", "signal"]
GKEY = ["equipmentid", "deviceid", "signal"]
MIN_SPREAD_N = 200     # units a fixture needs in training for its own spread; fewer -> its machine x device's
SPREAD_N, SPREAD_MIN = 300, 100   # fixture's recent centre and spread: its last SPREAD_N units (>= SPREAD_MIN)
GROUP_N, GROUP_MIN = 600, 200     # siblings' centre: the tester x device x signal's last GROUP_N units
LOT = -1                          # fixture value of a lot stream (the whole tester x device x signal)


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


def _mad(x):
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def recent(m):
    """Per row, from previous units only (this unit excluded; NaN until enough units); m in time order.
      rloc     where the fixture's units sit now: median of its last SPREAD_N
      rspread  how widely they scatter around it: IQR / 1.349 of the same units
      gloc     where its siblings sit: median of the tester x device x signal's last GROUP_N, all fixtures
    A spread measured once on training goes stale (37DPS035-01 P2: 32 % tol in training, test units within
    +-66 %), and a spread around the learnt centre (`base`, which lags) counts any offset from it as scatter."""
    v = pd.Series(m.v.to_numpy(float), index=m.index)
    g = v.groupby([m[k] for k in KEY], sort=False)
    roll = lambda f: g.transform(lambda s: f(s.shift(1).rolling(SPREAD_N, min_periods=SPREAD_MIN))).to_numpy()
    loc = roll(lambda r: r.median())
    iqr = roll(lambda r: r.quantile(0.75)) - roll(lambda r: r.quantile(0.25))
    gg = v.groupby([m[k] for k in GKEY], sort=False)
    gloc = gg.transform(lambda s: s.shift(1).rolling(GROUP_N, min_periods=GROUP_MIN).median()).to_numpy()
    return loc, iqr / 1.349, gloc


class Curve:
    """Expected reject rate of a fixture from a centre and its own spread, learnt from how far units stray.

    spread   the fixture's recent spread (rspread) when known; otherwise its spread on the training slices
             (1.4826 x MAD of v - centre), then the median of its machine x device x signal, then the features'
             shared `sigma` (which alone misleads: on the machine pair one device's sigma is 45 % tol).
    tail     every training row gives t = side * (v - centre) / spread, side = the side the centre leans to.
             A unit is rejected when it strays past its headroom: towards the near limit (t > z_near) or past the
             far one (-t > z_far), so rate = P(t > z_near) + P(-t > z_far), P the empirical tail pooled over
             all fixtures: learnt from every row, not only the rare fixtures that sat near a limit."""

    def __init__(self, m):
        r = m.v.to_numpy(float) - m.base.to_numpy(float)
        g = m[KEY].assign(r=r).groupby(KEY, sort=False).r
        sp = g.agg(n="size", s=_mad)
        self.stream = sp.s[(sp.n >= MIN_SPREAD_N) & (sp.s > 0)]
        self.group = self.stream.groupby(level=GKEY).median()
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

    @staticmethod
    def group_centre(m):
        """Where its siblings sit (gloc) when known, else the fixture's own centre (then it has no lot part)."""
        c = Curve.centre(m)
        if "gloc" not in m:
            return c
        g = m.gloc.to_numpy(float)
        return np.where(np.isfinite(g), g, c)

    def spread(self, m):
        s = self.stream.reindex(pd.MultiIndex.from_frame(m[KEY])).to_numpy()
        g = self.group.reindex(pd.MultiIndex.from_frame(m[GKEY])).to_numpy()
        static = np.where(np.isfinite(s), s, np.where(np.isfinite(g), g, m.sigma.to_numpy(float)))
        if "rspread" not in m:
            return static
        r = m.rspread.to_numpy(float)
        return np.where(np.isfinite(r) & (r > 0), r, static)

    def _tail(self, s, z):
        return 1.0 - np.searchsorted(s, z, side="right") / len(s)

    def headroom(self, m):
        return (100.0 - np.abs(self.centre(m))) / self.spread(m)

    def rate_at(self, m, centre):
        a, s = np.abs(centre), self.spread(m)
        return self._tail(self.t, (100.0 - a) / s) + self._tail(self.nt, (100.0 + a) / s)

    def rate(self, m, centred=False):
        return self.rate_at(m, np.zeros(len(m)) if centred else self.centre(m))


def learn_curve(m):
    return Curve(m)


def scores(curve, m):
    """Per row: (fixture score, rate after recentring the fixture to its siblings, lot score, rate if centred).
    fixture score = rate at its own centre - rate at its siblings' centre (>= 0): what its own offset adds."""
    own = curve.rate(m)
    lot = curve.rate_at(m, curve.group_centre(m))
    return np.clip(own - lot, 0, None), lot, lot, curve.rate(m, centred=True)


def lot_frame(m):
    """The same rows with every fixture of a tester x device x signal folded into one stream (fixture = LOT)."""
    return m.assign(fixture=LOT)


def flagged_rows(tm, groups, s, level):
    """Per row: was its stream flagged BEFORE this unit was tested? And the flag events."""
    evs = dt.alarm_events_fast(tm, s, {"warn": None, "alarm": level}, PERSIST, CLEAR, groups=groups)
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


def score_levels(frame, groups, s, after, first_row=None, kinds=None):
    """One row per LEVEL: workload and real-reject numbers of one kind of flag on one slice.
    after = expected reject rate per row once the flag's action is done (avoidable = rejects - its sum)."""
    rej = frame.rej.to_numpy()
    machines_n = frame.equipmentid.nunique()
    days = (frame.testtime.max() - frame.testtime.min()).total_seconds() / 86400
    rows, events = [], {}
    for lv in LEVELS:
        on, evs = flagged_rows(frame, groups, s, lv)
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
               "expected_after_action": round(float(after[on].sum()), 1)}
        row["avoidable"] = round(row["rejects_flagged"] - row["expected_after_action"], 1)
        row["avoidable_per_flag"] = round(row["avoidable"] / raised, 1) if raised else None
        if first_row is not None and len(first_row):
            hit = on[first_row]
            for k in sorted(set(kinds)):
                mk = np.asarray(kinds) == k
                row[f"{k}_flagged_pct"] = round(100 * hit[mk].mean(), 1)
        rows.append(row)
    return pd.DataFrame(rows), events


MIN_WORTH = 5.0       # a flag must avoid at least this many rejects (on tune) to be worth the floor's time


def choose_level(res, budget, min_worth=MIN_WORTH):
    """On the tune slice: the lowest level whose flags stay within the budget per machine per week AND avoid at
    least min_worth rejects per flag. Budget alone picks the lowest level = the most flags, and many of them
    are not worth it (fixtures only 5-10 % tol off siblings that are off together: moving them gains little)."""
    ok = res[(res.flags_per_machine_week <= budget) & (res.avoidable_per_flag.fillna(0) >= min_worth)]
    return float((ok if len(ok) else res.tail(1)).level_pct.iloc[0]) / 100


def flag_list(kind, frame, evs, s, after, curve, lim):
    """The flags as the floor would get them: one row per flag raised. No serials.
    fixture: correction = -(fixture centre - siblings' centre). lot: the siblings' centre and how many fixtures
    ran while flagged; no fixture correction (a lot / process notice)."""
    if not (evs["to"] == "alarm").any():
        return pd.DataFrame()
    own, grp, spread, rej = curve.centre(frame), curve.group_centre(frame), curve.spread(frame), frame.rej.to_numpy()
    fx_real = frame["fx_real"].to_numpy() if "fx_real" in frame else frame.fixture.to_numpy()
    tols = lim.set_index(["deviceid", "signal"]).tol.to_dict()
    groups = dict(dt.key_groups(frame))
    pos = np.empty(len(frame), np.int64)
    for idx in groups.values():
        pos[idx] = np.arange(len(idx))
    out = []
    for key, e in evs.groupby(dt.KEY, sort=False):
        idx = groups[key]
        rows_, tos = e.row.to_numpy(), e["to"].to_numpy()
        tol = tols.get((key[1], key[3]), np.nan)
        for j, (r, to) in enumerate(zip(rows_, tos)):
            if to != "alarm":
                continue
            end = next((rows_[i] for i in range(j + 1, len(rows_)) if tos[i] == "ok"), None)
            span = idx[pos[r] + 1:(pos[end] + 1) if end is not None else len(idx)]
            o = {"kind": kind, "equipmentid": key[0], "deviceid": key[1],
                 "fixture": "all" if kind == "lot" else key[2], "signal": key[3],
                 "raised": frame.testtime.iat[r], "cleared": frame.testtime.iat[end] if end is not None else None,
                 "siblings_centre_pct_tol": round(float(grp[r]), 1),
                 "spread_pct_tol": round(float(spread[r]), 1),
                 "score_pct": round(100 * float(s[r]), 2)}
            if kind == "fixture":
                d = float(own[r] - grp[r])
                o.update({"fixture_centre_pct_tol": round(float(own[r]), 1), "offset_vs_siblings_pct_tol": round(d, 1),
                          "correction_pct_tol": round(-d, 1),
                          "correction_error_units": round(-d * tol / 100, 4) if np.isfinite(tol) else None})
            else:
                o["fixtures_while_flagged"] = int(len(np.unique(fx_real[span]))) if len(span) else 0
            o.update({"units_while_flagged": len(span), "real_rejects_while_flagged": int(rej[span].sum()),
                      "expected_after_action": round(float(after[span].sum()), 1)})
            out.append(o)
    return pd.DataFrame(out).sort_values("raised").reset_index(drop=True)


def evaluate_kind(kind, tm, curve, first_row=None, kinds=None):
    """(levels table, events, frame, groups, score, after) of one kind on one slice."""
    s_fx, after_fx, s_lot, after_lot = scores(curve, tm)
    if kind == "fixture":
        frame, s, after = tm, s_fx, after_fx
    else:
        frame, s, after = lot_frame(tm).assign(fx_real=tm.fixture.to_numpy()), s_lot, after_lot
    groups = dt.key_groups(frame)
    res, events = score_levels(frame, groups, s, after, first_row, kinds)
    return res, events, frame, s, after


COLS = {"level_pct": "level %", "flags_per_machine_week": "flags/m/wk", "streams_flagged": "streams",
        "units_on_flagged_pct": "units flagged %", "rejects_caught_pct": "rejects there %",
        "rej_rate_flagged_pct": "rej rate flagged %", "rej_rate_other_pct": "elsewhere %",
        "rejects_flagged": "rejects", "expected_after_action": "after action", "avoidable": "avoidable",
        "avoidable_per_flag": "per flag"}


def run(machines=None, workers=8, refresh=False, fixture_budget=1.0, lot_budget=0.5):
    t0 = time.time()
    meta, tag = build_real(machines, workers, refresh)
    meta["rloc"], meta["rspread"], meta["gloc"] = recent(meta)
    print(f"  recent centres and spreads ({time.time() - t0:.0f}s)", flush=True)
    sl, ok = ev.slices(meta)

    # levels chosen on the tune slice, with a curve learnt on the fit slice only (the test is not looked at)
    cfit = learn_curve(meta[(sl == "fit") & ok])
    tu = meta[(sl == "tune") & ok].reset_index(drop=True)
    budgets = {"fixture": fixture_budget, "lot": lot_budget}
    tune, level = {}, {}
    for kind in ("fixture", "lot"):
        tune[kind] = evaluate_kind(kind, tu, cfit)[0]
        level[kind] = choose_level(tune[kind], budgets[kind])

    train = ((sl == "fit") | (sl == "tune")) & ok
    curve = learn_curve(meta[train])
    tm = meta[(sl == "test") & ok].reset_index(drop=True)
    rej = tm.rej.to_numpy()
    st = rc.Streams(tm)
    days = (tm.testtime.max() - tm.testtime.min()).total_seconds() / 86400
    print(f"[{tag}] curve learnt on {int(train.sum()):,} rows (reject rate {meta.rej[train].mean():.3%}); "
          f"test slice {len(tm):,} rows, {len(st.groups):,} streams, {tm.equipmentid.nunique()} machines, "
          f"{days:.1f} days, {int(rej.sum()):,} real rejects ({rej.mean():.3%}) ({time.time() - t0:.0f}s)")

    z, pred = curve.headroom(tm), curve.rate(tm)
    cal = (pd.DataFrame({"headroom (spreads)": pd.cut(z, CALIB, right=False), "r": rej, "p": pred})
           .groupby("headroom (spreads)", observed=True)
           .agg(rows=("r", "size"), rejects=("r", "sum"), observed_pct=("r", "mean"), predicted_pct=("p", "mean")))
    cal[["observed_pct", "predicted_pct"]] = (100 * cal[["observed_pct", "predicted_pct"]]).round(3)
    cal["share_of_rejects_pct"] = (100 * cal.rejects / max(1, rej.sum())).round(1)

    off = np.abs(curve.centre(tm) - curve.group_centre(tm))
    print(f"  how far fixtures sit from their siblings (|fixture - siblings|, % tol): median {np.median(off):.1f}, "
          f"90th {np.quantile(off, .9):.1f}, 99th {np.quantile(off, .99):.1f}; siblings' own |centre|: median "
          f"{np.median(np.abs(curve.group_centre(tm))):.1f}")

    clusters = ev.real_clusters(meta)
    clusters = clusters[(clusters.first_t >= tm.testtime.min()) & (clusters.first_t <= tm.testtime.max())]
    cl = rc.type_clusters(tm, st, clusters.reset_index(drop=True), rc.statuses(machines))
    gkey = {k: g for g, (k, _) in enumerate(st.groups)}
    tt = tm.testtime.to_numpy()
    first_row = np.array([st.idx[gkey[(c.equipmentid, c.deviceid, c.fixture, c.signal)]][
        np.searchsorted(tt[st.idx[gkey[(c.equipmentid, c.deviceid, c.fixture, c.signal)]]], np.datetime64(c.first_t))]
        for c in cl.itertuples()], dtype=np.int64)

    print("\nREJECT CURVE on the test slice (learnt on fit + tune): headroom = the fixture's own spreads from "
          "its centre to the nearer limit")
    print(cal.to_string())
    print(f"\nREAL CLUSTERS in test: {cl.kind.value_counts().to_dict()}")

    tables, flags = [], []
    lim = load.limits()
    for kind in ("fixture", "lot"):
        res, events, frame, s, after = evaluate_kind(kind, tm, curve, first_row, cl.kind.to_numpy())
        res.insert(0, "kind", kind)
        res.insert(1, "chosen", np.isclose(res.level_pct, 100 * level[kind]))
        tables.append(res)
        flags.append(flag_list(kind, frame, events[level[kind]][1], s, after, curve, lim))
        what = ("FIXTURE OFFSETS (fixture vs its siblings; action: recentre the fixture)" if kind == "fixture" else
                "LOT OFFSETS (the tester x device x signal as a whole; action: one lot / process notice)")
        print(f"\n{what}")
        print(f"  level chosen on tune (curve learnt on fit only): budget {budgets[kind]} per machine per week and "
              f">= {MIN_WORTH:g} rejects avoided per flag -> {100 * level[kind]:g} %")
        print(tune[kind].rename(columns=COLS)[list(COLS.values())].to_string(index=False))
        print("  test slice, scored once (* = chosen on tune):")
        show = res.rename(columns=COLS)
        show.insert(0, " ", np.where(res.chosen, "*", ""))
        print(show[[" ", *COLS.values()]].to_string(index=False))
        kc = [f"{k}_flagged_pct" for k in sorted(cl.kind.unique())]
        print("  real clusters already flagged at their first reject (%):")
        print(res[["level_pct", *kc]].rename(columns=lambda c: c.replace("_flagged_pct", "")).to_string(index=False))

    res = pd.concat(tables, ignore_index=True)
    fl = pd.concat([f for f in flags if len(f)], ignore_index=True) if any(len(f) for f in flags) else pd.DataFrame()
    res.to_csv(os.path.join(load.OUT, f"r2_{tag}.csv"), index=False)
    pd.concat([t.assign(kind=k) for k, t in tune.items()]).to_csv(os.path.join(load.OUT, f"r2_tune_{tag}.csv"),
                                                               index=False)
    cal.to_csv(os.path.join(load.OUT, f"r2_calib_{tag}.csv"))
    fl.to_csv(os.path.join(load.OUT, f"r2_flags_{tag}.csv"), index=False)
    for kind in ("fixture", "lot"):
        f = fl[fl.kind == kind] if len(fl) else fl
        if not len(f):
            continue
        cols = (["equipmentid", "deviceid", "fixture", "signal", "raised", "fixture_centre_pct_tol",
                 "siblings_centre_pct_tol", "correction_error_units", "units_while_flagged",
                 "real_rejects_while_flagged"] if kind == "fixture" else
                ["equipmentid", "deviceid", "signal", "raised", "siblings_centre_pct_tol", "spread_pct_tol",
                 "fixtures_while_flagged", "units_while_flagged", "real_rejects_while_flagged",
                 "expected_after_action"])
        print(f"\n{kind.upper()} FLAGS at {100 * level[kind]:g} %: {len(f)} (all in out/r2_flags_{tag}.csv); "
              "largest by real rejects:")
        print(f.sort_values("real_rejects_while_flagged", ascending=False)[cols].head(8).to_string(index=False))
    print(f"\nsaved out/r2_{tag}.csv, r2_tune_{tag}.csv, r2_calib_{tag}.csv, r2_flags_{tag}.csv "
          f"({time.time() - t0:.0f}s)")
    return res, cal


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="R2: fixture and lot offsets, checked against real rejects")
    ap.add_argument("--machines", default="9990675,9990771,20190405", help="'' = all machines")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--refresh", action="store_true", help="replay the real data again")
    ap.add_argument("--fixture-budget", type=float, default=1.0,
                    help="fixture recentring jobs per machine per week the floor can take (level chosen on tune)")
    ap.add_argument("--lot-budget", type=float, default=0.5,
                    help="lot notices per machine per week (level chosen on tune)")
    a = ap.parse_args()
    run([int(m) for m in a.machines.split(",")] if a.machines else None, a.workers, a.refresh,
        a.fixture_budget, a.lot_budget)
