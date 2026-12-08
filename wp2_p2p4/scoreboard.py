"""Fair real-fault scoreboard: WP2's detectors and WP1's failure model on the same test units, scored so that
flagging a fixture that is always bad earns nothing by itself.

Why: R1 and the WP1-vs-WP2 head-to-head counted a real reject cluster as "caught" when ANY alarm on its stream
fell from 24 h before its first reject to its last. A score that keeps flagging a chronically bad fixture gets
credit for every cluster that fixture has, without pointing at anything new. WP1's risk did exactly that: it
caught 57 % of the 107 real clusters at WP2's 0.5 false-alarm budget, yet rejects were no more frequent after
its alarms than that fixture's normal (lift about 1.0). This scoreboard adds the numbers such a score cannot win:

  lift            real rejects in the units each alarm covers (its stream's next HORIZON units; overlapping
                  windows counted once) / what that stream's normal reject rate predicts there
  excess          real rejects there ABOVE that normal rate: rejects the alarm pointed at that would not have
                  happened anyway. A constant flag on a bad fixture has lift ~1 and excess ~0
  new clusters    clusters on a stream with no real reject in the NEW_PRIOR units before the first one. Caught /
                  before the 1st reject are reported for these separately from chronic ones
  avoidable       rejects of the new clusters that came after the detector's first alarm on them
  ranges          5-95 % over machine-level bootstrap resamples (N_BOOT): clusters and alarms on one machine are
                  not independent, so machines are resampled, not clusters

Detectors (thresholds never set on the test slice):
  count-rule      the floor's 3 rejects in 200 units
  cusum, trained  WP2, at the thresholds evaluate.py tuned per false-alarm budget (out/eval_<tag>.json)
  chronic         a deliberately dumb baseline: the stream's real reject rate over its previous CHRONIC_N
                  units, tuned on the tune slice like WP2. It knows nothing but "this fixture rejects a lot"
  r2 fixture      R2's fixture offset flag (offset.py): the fixture sits off its siblings enough to add rejects;
                  action: recentre it. Level chosen on the tune slice as offset.py does, curve from fit + tune
  r2 lot          R2's lot offset flag: the whole tester x device x signal sits off-centre; action: ONE notice.
                  A notice counts once in actions, and covers every fixture of the group from its time on
  wp2 system      CUSUM (budget 0.5) + R2 fixture + R2 lot together: what WP2 would put on the floor
  wp1             WP1's cft_failure_v1 per-unit risk (raw score) at its own shipped alert levels (spec.json
                  "thresholds", set on WP1's own validation data), through the same alarm tracker as WP2,
                  persist 3. Read straight from the zip, so its serial numbers never touch this repo
The unit's own P2/P4 reading is in WP2's features (the alarm is about the units that follow); WP1 scores a unit
before its test. Both are scored on the units after the alarm, so this does not favour either.

Writes out/fair_<tag>.csv (no serial numbers).

    python scoreboard.py                         # all machines, WP1 from Downloads\\models.zip
    python scoreboard.py --wp1 ""                # without WP1
    python scoreboard.py --no-r2                 # without R2 (it needs the real replay, out/feat_<tag>_real)
"""
import argparse
import io
import json
import os
import time
import zipfile

import numpy as np
import pandas as pd

import detectors as dt
import evaluate as ev
import load
import offset as r2
import real_check as rc

HORIZON = rc.HORIZON          # units after an alarm it is credited with
NEW_PRIOR = 500               # a cluster is "new" with no real reject in this many units of its stream before it
CHRONIC_N = 1000              # the chronic baseline's look-back
N_BOOT = 1000
WP1_ZIP = os.path.join(os.path.expanduser("~"), "Downloads", "models.zip")
WP1_MEMBER = "models/cft_failure_v1/evaluation/test_predictions.parquet"
WP1_SPEC = "models/cft_failure_v1/spec.json"
WP1_RATES = (0.001, 0.005, 0.01, 0.05)
R2_BUDGET = {"fixture": 1.0, "lot": 0.5}      # flags per machine per week, as offset.run's defaults
SYSTEM_CUSUM = 0.5                           # the CUSUM budget in the "wp2 system" row


# ------------------------------------------------------------------ detectors from outside WP2
def chronic_scores(meta, n=CHRONIC_N):
    """Real reject rate of the stream over its previous n units (past only; injected rejects left out)."""
    real = (meta.rej.to_numpy() & (meta.ep.to_numpy() < 0)).astype(float)
    out = np.zeros(len(meta))
    for _, idx in dt.key_groups(meta):
        c = np.r_[0.0, np.cumsum(real[idx])]
        k = np.arange(len(idx))
        out[idx] = (c[k] - c[np.maximum(0, k - n)]) / np.maximum(1, np.minimum(k, n))
    return out


def wp1(tm, path):
    """WP1 raw risk per test row (joined on the salted unit key) and its shipped alert levels."""
    with zipfile.ZipFile(path) as z:
        p = pd.read_parquet(io.BytesIO(z.read(WP1_MEMBER)), columns=["serialno", "raw"])
        spec = json.loads(z.read(WP1_SPEC))
    p["unit_key"] = load.unit_keys(p.serialno)
    raw = tm[["unit_key"]].merge(p[["unit_key", "raw"]].drop_duplicates("unit_key"), on="unit_key",
                                 how="left").raw.to_numpy(dtype=float)
    levels = {t["alert_rate"]: t["raw"] for t in spec["thresholds"] if t["alert_rate"] in WP1_RATES}
    return raw, levels


def r2_scores(machines):
    """R2 on the real (un-injected) replay, exactly as offset.run: levels chosen on the tune slice with a curve
    learnt on fit, test scores from a curve learnt on fit + tune. -> (table unit_key, signal, fixture_s, lot_s
    for the test slice, {kind: level}). Cached in out/r2_scores_<tag>.parquet / .json (salted keys, no serials)."""
    meta, tag = r2.build_real(machines)
    fp = os.path.join(load.OUT, f"r2_scores_{tag}")
    if os.path.exists(fp + ".parquet") and os.path.exists(fp + ".json"):
        with open(fp + ".json") as f:
            return pd.read_parquet(fp + ".parquet"), json.load(f)
    meta["rloc"], meta["rspread"], meta["gloc"] = r2.recent(meta)
    sl, ok = ev.slices(meta)
    cfit = r2.learn_curve(meta[(sl == "fit") & ok])
    tu = meta[(sl == "tune") & ok].reset_index(drop=True)
    level = {k: r2.choose_level(r2.evaluate_kind(k, tu, cfit)[0], b) for k, b in R2_BUDGET.items()}
    curve = r2.learn_curve(meta[((sl == "fit") | (sl == "tune")) & ok])
    tmr = meta[(sl == "test") & ok].reset_index(drop=True)
    fx, _, lot, _ = r2.scores(curve, tmr)
    out = pd.DataFrame({"unit_key": tmr.unit_key.to_numpy(), "signal": tmr.signal.to_numpy(),
                        "fixture_s": fx, "lot_s": lot})
    out.to_parquet(fp + ".parquet")
    with open(fp + ".json", "w") as f:
        json.dump(level, f)
    return out, level


def expand_lot(lev, tm, st):
    """Lot raises (one per tester x device x signal) -> one alarm on every fixture stream of that group, at the
    stream's first unit from the notice on: the notice is about all of them."""
    a = lev[lev["to"] == "alarm"]
    t = tm.testtime.to_numpy()
    by = {}
    for g, (key, _) in enumerate(st.groups):
        by.setdefault((key[0], key[1], key[3]), []).append(g)
    rows = []
    for e in a.itertuples():
        for g in by.get((e.equipmentid, e.deviceid, e.signal), ()):
            idx = st.idx[g]
            p = int(np.searchsorted(t[idx], np.datetime64(e.testtime)))
            if p < len(idx):
                k = st.groups[g][0]
                rows.append({"testtime": t[idx[p]], "equipmentid": k[0], "deviceid": k[1], "fixture": k[2],
                             "signal": k[3], "from": "ok", "to": "alarm", "row": int(idx[p])})
    cols = ["testtime", *dt.KEY, "from", "to", "row"]
    return pd.DataFrame(rows, columns=cols).sort_values("testtime", kind="stable").reset_index(drop=True)


# ------------------------------------------------------------------ scoring
class Board:
    """Per-machine counts for one detector setting; numbers and bootstrap ranges come from these."""

    def __init__(self, tm, st, sc, cl, inj):
        self.tm, self.st, self.sc, self.cl, self.inj = tm, st, sc, cl, inj
        self.mach = tm.equipmentid.to_numpy()
        self.machines = np.sort(tm.equipmentid.unique())
        self.base_row = np.array(st.base)[st.gid]                      # normal reject rate of each row's stream
        self.cl_mach = cl.equipmentid.to_numpy()
        # per cluster: new or chronic, and its real reject times
        gkey = {k: g for g, (k, _) in enumerate(st.groups)}
        t = tm.testtime.to_numpy()
        new, rtimes = [], []
        for c in cl.itertuples():
            idx = st.idx[gkey[(c.equipmentid, c.deviceid, c.fixture, c.signal)]]
            tt = t[idx]
            first = idx[np.searchsorted(tt, np.datetime64(c.first_t))]
            prior, _ = st.window(first, -NEW_PRIOR, -1)
            new.append(prior == 0)
            ins = idx[(tt >= np.datetime64(c.first_t)) & (tt <= np.datetime64(c.last_t))]
            rtimes.append(t[ins[st.real[ins] == 1]])
        self.new, self.rtimes = np.array(new, bool), rtimes

    def counts(self, events):
        """events -> DataFrame, one row per machine, of the sums every number below is built from."""
        st, tm = self.st, self.tm
        a = events[events["to"] == "alarm"]
        keep = np.array([not any(s0 <= e.testtime <= s1 for s0, s1 in
                                 self.inj.get((e.equipmentid, e.deviceid, e.fixture, e.signal), ()))
                         for e in a.itertuples()], bool) if len(a) else np.zeros(0, bool)
        a = a[keep]
        # units covered by an alarm: its stream's next HORIZON units, overlaps once
        cov = np.zeros(len(tm), bool)
        for row in a.row.to_numpy():
            g, p = st.gid[row], st.pos[row]
            cov[st.idx[g][p + 1:p + 1 + HORIZON]] = True
        cov &= st.clean.astype(bool) & np.isfinite(self.base_row)
        # clusters
        d, pre = rc.caught(self.cl, events)
        first_alarm = self._first_alarm(a)
        avoid = np.array([int((rt > fa).sum()) if fa is not None else 0
                          for rt, fa in zip(self.rtimes, first_alarm)])
        nrej = np.array([len(rt) for rt in self.rtimes])
        s = self.sc.score(events)
        rows = []
        for m in self.machines:
            r, c = self.mach == m, self.cl_mach == m
            cn = c & self.new
            rows.append({"machine": m, "alarms": int((a.equipmentid == m).sum()),
                         "covered": int(cov[r].sum()), "units": int(st.clean[r].sum()),
                         "real_cov": float(st.real[r & cov].sum()), "exp_cov": float(self.base_row[r & cov].sum()),
                         "cl": int(c.sum()), "cl_det": int(d[c].sum()), "cl_pre": int(pre[c].sum()),
                         "new": int(cn.sum()), "new_det": int(d[cn].sum()), "new_pre": int(pre[cn].sum()),
                         "chr": int((c & ~self.new).sum()), "chr_det": int(d[c & ~self.new].sum()),
                         "new_rej": int(nrej[cn].sum()), "new_avoid": int(avoid[cn].sum())})
        return pd.DataFrame(rows), s

    def _first_alarm(self, a):
        rk = {k: g.testtime.to_numpy() for k, g in a.groupby(dt.KEY, sort=False)}
        out = []
        for c in self.cl.itertuples():
            ts = rk.get((c.equipmentid, c.deviceid, c.fixture, c.signal), np.array([], "datetime64[ns]"))
            c0 = np.datetime64(c.first_t) - np.timedelta64(int(ev.CLUSTER_PRE_H * 3600), "s")
            w = ts[(ts >= c0) & (ts <= np.datetime64(c.last_t))]
            out.append(w.min() if len(w) else None)
        return out


def numbers(x):
    """Per-machine sums (or a resample of them) -> the scoreboard numbers."""
    t = x.sum(numeric_only=True)
    pct = lambda a, b: 100 * a / b if b else np.nan
    return {"lift": t.real_cov / t.exp_cov if t.exp_cov else np.nan,
            "excess": t.real_cov - t.exp_cov,
            "covered_pct": pct(t.covered, t.units),
            "cl_det": pct(t.cl_det, t.cl), "cl_pre": pct(t.cl_pre, t.cl),
            "new_det": pct(t.new_det, t.new), "new_pre": pct(t.new_pre, t.new),
            "chr_det": pct(t.chr_det, t.chr), "new_avoid": pct(t.new_avoid, t.new_rej)}


def with_ranges(x, rng, keys=("lift", "excess", "new_det", "new_pre", "new_avoid")):
    point = numbers(x)
    boot = pd.DataFrame([numbers(x.iloc[rng.integers(0, len(x), len(x))]) for _ in range(N_BOOT)])
    for k in keys:
        b = boot[k].dropna()
        lo, hi = np.percentile(b, [5, 95]) if len(b) else (np.nan, np.nan)
        point[f"{k}_lo"], point[f"{k}_hi"] = lo, hi
    return point


# ------------------------------------------------------------------ run
def run(machines=None, seed=0, wp1_zip=WP1_ZIP, with_r2=True):
    t0 = time.time()
    meta, F, eps, rj, tag = ev.build(machines, seed)
    sl, ok = ev.slices(meta)
    tree, _ = ev.fit_trees(meta, F, sl, ok, seed)
    dets, res = rc.detectors(tag, tree)
    clusters = ev.real_clusters(meta)
    chron_all = chronic_scores(meta)
    tu, te = (sl == "tune") & ok, (sl == "test") & ok
    tm, Ft, chron = meta[te].reset_index(drop=True), F[te], chron_all[te]
    sc = ev.Scorer(tm, eps, rj, clusters)
    st = rc.Streams(tm)
    inj = rc.injected_windows(sc.eps)
    cl = rc.type_clusters(tm, st, sc.clusters, rc.statuses(machines))
    board = Board(tm, st, sc, cl, inj)
    md = sc.machines * sc.days
    print(f"[{tag}] test: {len(tm):,} rows, {sc.machines} machines, {sc.days:.1f} days, {len(cl)} real clusters "
          f"({int(board.new.sum())} new, {int((~board.new).sum())} on streams with a reject in the previous "
          f"{NEW_PRIOR} units); kinds {cl.kind.value_counts().to_dict()} ({time.time() - t0:.0f}s)", flush=True)
    print(f"  new clusters by kind: {cl[board.new].kind.value_counts().to_dict()}", flush=True)

    settings = []                                                    # (detector, setting, events, actions)
    raises = lambda e: int((e["to"] == "alarm").sum())
    add = lambda name, setting, e, n=None: settings.append((name, setting, e, raises(e) if n is None else n))
    for name, det, curve in dets:
        s = det.scores(Ft)
        for b, th in curve:
            add(name, "-" if b is None else f"budget {b}", sc.events(s, th, 1 if name == "count-rule" else 3))
    sc_tu = ev.Scorer(meta[tu].reset_index(drop=True), eps, rj, clusters)
    for b in ev.BUDGETS:
        th = ev.tune(sc_tu, chron_all[tu], b, 10 * b, 3)
        add("chronic", f"budget {b}", sc.events(chron, th, 3))
    if with_r2:
        r2s, lvl = r2_scores(machines)
        x = tm[["unit_key", "signal"]].merge(r2s.drop_duplicates(["unit_key", "signal"]), how="left",
                                             on=["unit_key", "signal"])
        print(f"  R2 scores found for {x.fixture_s.notna().mean():.1%} of test rows; levels chosen on tune {lvl}",
              flush=True)
        fx_s, lot_s = x.fixture_s.fillna(0).to_numpy(), x.lot_s.fillna(0).to_numpy()
        fev = dt.alarm_events_fast(tm, fx_s, {"warn": None, "alarm": lvl["fixture"]}, r2.PERSIST, r2.CLEAR,
                                   groups=sc.groups)
        lf = r2.lot_frame(tm)
        lev = dt.alarm_events_fast(lf, lot_s, {"warn": None, "alarm": lvl["lot"]}, r2.PERSIST, r2.CLEAR,
                                   groups=dt.key_groups(lf))
        lexp = expand_lot(lev, tm, st)
        add("r2 fixture", f"level {100 * lvl['fixture']:g}%", fev)
        add("r2 lot", f"level {100 * lvl['lot']:g}%", lexp, raises(lev))
        cs = next(det for n_, det, _ in dets if n_ == "cusum").scores(Ft)
        cth = next(th for n_, _, c in dets if n_ == "cusum" for b, th in c if b == SYSTEM_CUSUM)
        cev = sc.events(cs, cth, 3)
        both = pd.concat([cev, fev, lexp], ignore_index=True).sort_values("testtime", kind="stable")
        add("wp2 system", f"cusum {SYSTEM_CUSUM} + r2", both.reset_index(drop=True),
            raises(cev) + raises(fev) + raises(lev))
    if wp1_zip:
        raw, levels = wp1(tm, wp1_zip)
        print(f"  WP1 risk found for {np.isfinite(raw).mean():.1%} of test rows; shipped levels {levels}", flush=True)
        raw = np.nan_to_num(raw, nan=-1.0)
        for rate, th in sorted(levels.items()):
            add("wp1", f"level {100 * rate:g}%", sc.events(raw, {"warn": None, "alarm": th}, 3))

    rng = np.random.default_rng(seed)
    rows = []
    for name, setting, evs, n_act in settings:
        x, sco = board.counts(evs)
        n = with_ranges(x, rng)
        rows.append({"detector": name, "setting": setting, "actions_mweek": round(7 * n_act / md, 2),
                     "alarms_mday": round(x.alarms.sum() / md, 3), "false_alarms_mday": sco["false_alarms_mday"],
                     "injected_detected_pct": sco.get("all_detected_pct"), **n})
        print(f"  {name:<10} {setting:<12} actions/m/wk {rows[-1]['actions_mweek']:<5} alarms/m/day {rows[-1]['alarms_mday']:<6} lift {n['lift']:.2f} "
              f"excess {n['excess']:+.0f}  new clusters caught {n['new_det']:.0f}% (before 1st {n['new_pre']:.0f}%)"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(load.OUT, f"fair_{tag}.csv"), index=False)
    show(out, cl, board)
    print(f"\nsaved out/fair_{tag}.csv ({time.time() - t0:.0f}s)")
    return out


def show(out, cl, board):
    r = lambda k, f="{:.0f}": out.apply(lambda q: f"{f.format(q[k])} [{f.format(q[k + '_lo'])}-{f.format(q[k + '_hi'])}]"
                                        if q[k] == q[k] else "-", axis=1)
    t = pd.DataFrame({"detector": out.detector, "setting": out.setting, "actions/m/wk": out.actions_mweek,
                      "alarms/m/day": out.alarms_mday,
                      "units covered %": out.covered_pct.round(2),
                      "lift": r("lift", "{:.2f}"), "excess rejects": r("excess", "{:+.0f}"),
                      f"new caught % (n={int(board.new.sum())})": r("new_det"),
                      "new before 1st %": r("new_pre"), "new avoidable %": r("new_avoid"),
                      f"chronic caught % (n={int((~board.new).sum())})": out.chr_det.round(0),
                      "all caught %": out.cl_det.round(1), "injected det %": out.injected_detected_pct})
    pd.set_option("display.width", 260)
    print("\nFAIR SCOREBOARD (test slice; [5-95 % over machine resamples])")
    print(t.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fair real-fault scoreboard: WP2 vs WP1 vs a chronic baseline")
    ap.add_argument("--machines", default="", help="comma list; '' = all machines")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wp1", default=WP1_ZIP, help="WP1 models.zip; '' = leave WP1 out")
    ap.add_argument("--no-r2", action="store_true", help="leave R2's offset flags out")
    a = ap.parse_args()
    run([int(m) for m in a.machines.split(",")] if a.machines else None, a.seed, a.wp1, not a.no_r2)
