"""R1 - do the alarms point at real trouble? Checked against the tester's own rejects, not injected drift.

evaluate.py scores the detectors on drift WE injected. This script asks the question the floor will ask,
using only real outcomes on the test slice (rows touched by an injected episode are left out):

1. After an alarm, do real rejects follow?
   For every alarm raise that no injected episode explains, count the real output rejects on that stream
   (machine, device, fixture, signal) in its next HORIZON units, and compare with that stream's own normal
   reject rate on the test slice:
     lift      = rejects seen after alarms / rejects expected at the streams' normal rates
     hit %     = alarms followed by at least one real reject  (chance %: the same at normal rates)
   "early" = alarms with no real reject in the stream's previous 200 units, i.e. raised before any reject
   was visible. The count rule can never raise an early alarm; that is where a drift detector earns its
   place.

2. Which real reject clusters are caught, by kind?
   Real clusters (evaluate.real_clusters: >= 3 real rejects within 200 units of one stream) are typed:
     electrical      most rejects are High Rail / Error Invalid (WP1's "electrical / invalid reading")
     moved           one-sided; the 50 units before the first reject leaned >= LEAN % tol towards that side
                     AND had moved >= MOVE % tol from the fixture's own learnt centre (features shift_pct):
                     a drift, the detector's real target
     offset          one-sided and leaning, but not moved from its centre: the fixture has sat off-centre
                     long enough to be its normal; rejects are its tail. A recentring job, not an alarm
     sudden         one-sided, no lean before (a step or a fault that came at once)
     two-sided       rejects on both sides: scatter, not a shift
   Detected = an alarm from CLUSTER_PRE_H before the first reject to the last; before 1st as evaluate.py.
   Only moved (and maybe sudden) clusters are fair targets for a drift detector.

Thresholds are the ones evaluate.py tuned (out/eval_<tag>.json, run it first); the trees are refitted with
the same seed (evaluate.fit_trees, deterministic) and their PR-AUC is checked against the json.
Writes out/r1_<tag>.csv (part 1) and out/r1_clusters_<tag>.csv (part 2). No serial numbers.

    python real_check.py                       # the machine pair (cached features)
    python real_check.py --machines ""         # all machines
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import detectors as dt
import evaluate as ev
import load

HORIZON = 200          # units after an alarm in which real rejects are counted
PRIOR = 200            # an alarm is "early" with no real reject in this many units before it
LEAN, LEAN_N, LEAN_MIN = 20.0, 50, 20     # lean before a cluster: median v of the last LEAN_N clean units
MOVE = 10.0            # ... and how far it had moved from the fixture's own learnt centre (shift_pct)
ELECTRICAL_RE = r"rail|invalid"


def detectors(tag, tree):
    """(name, detector, [(budget, thresholds)]) from evaluate.py's saved results."""
    p = os.path.join(load.OUT, f"eval_{tag}.json")
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found: run evaluate.py with the same machines and seed first")
    with open(p) as f:
        res = json.load(f)
    out = [("count-rule", dt.CountRule(), [(None, res["count-rule"]["thresholds"])])]
    for name, det in (("cusum", dt.Cusum()), ("trained", tree)):
        out.append((name, det, [(c["budget"], c["thresholds"]) for c in res[name]["curve"]]))
    return out, res


class Streams:
    """Per-stream running sums on the test slice, for counting real rejects in a window of units."""

    def __init__(self, tm):
        self.groups = dt.key_groups(tm)
        n = len(tm)
        self.real = (tm.rej.to_numpy() & (tm.ep.to_numpy() < 0)).astype(np.int64)
        self.clean = (tm.ep.to_numpy() < 0).astype(np.int64)
        self.gid, self.pos = np.empty(n, np.int64), np.empty(n, np.int64)
        self.crej, self.ccln, self.base, self.idx = [], [], [], []
        for g, (key, idx) in enumerate(self.groups):
            self.gid[idx], self.pos[idx] = g, np.arange(len(idx))
            r, c = self.real[idx], self.clean[idx]
            self.crej.append(np.r_[0, np.cumsum(r)])
            self.ccln.append(np.r_[0, np.cumsum(c)])
            self.base.append(r.sum() / c.sum() if c.sum() else np.nan)
            self.idx.append(idx)

    def window(self, row, a, b):
        """Real rejects and clean units at positions pos+a .. pos+b (inclusive) of this row's stream."""
        g, p = self.gid[row], self.pos[row]
        cr, cc = self.crej[g], self.ccln[g]
        lo, hi = max(0, p + a), min(len(cr) - 1, p + b + 1)
        if hi <= lo:
            return 0, 0
        return int(cr[hi] - cr[lo]), int(cc[hi] - cc[lo])


def injected_windows(eps):
    H = lambda h: pd.Timedelta(hours=h)
    w = {}
    for e in eps.itertuples():
        w.setdefault((e.equipmentid, e.deviceid, e.fixture, e.signal), []).append(
            (pd.Timestamp(e.start) - H(ev.PRE_H), pd.Timestamp(e.end) + H(ev.GRACE_H)))
    return w


def after_alarm(tm, st, events, inj, machine_days):
    a = events[events["to"] == "alarm"]
    rows = []
    for e in a.itertuples():
        key = (e.equipmentid, e.deviceid, e.fixture, e.signal)
        if any(s0 <= e.testtime <= s1 for s0, s1 in inj.get(key, ())):
            continue                                   # explained by injected drift: not a real-data alarm
        base = st.base[st.gid[e.row]]
        if base != base:
            continue
        r, n = st.window(e.row, 1, HORIZON)
        prior, _ = st.window(e.row, -PRIOR + 1, 0)
        rows.append((r, n, base, prior == 0))
    if not rows:
        return {"alarms": 0}
    x = pd.DataFrame(rows, columns=["r", "n", "base", "early"])
    out = {"alarms": len(x), "alarms_mday": round(len(x) / machine_days, 3)}
    for name, q in (("all", x), ("early", x[x.early])):
        if not len(q):
            out[f"{name}_alarms"] = 0
            continue
        exp = float((q.base * q.n).sum())
        out.update({f"{name}_alarms": len(q),
                    f"{name}_rej_after_pct": round(100 * q.r.sum() / max(1, q.n.sum()), 3),
                    f"{name}_rej_normal_pct": round(100 * exp / max(1, q.n.sum()), 3),
                    f"{name}_lift": round(q.r.sum() / exp, 2) if exp > 0 else None,
                    f"{name}_hit_pct": round(100 * (q.r > 0).mean(), 1),
                    f"{name}_hit_chance_pct": round(100 * (1 - (1 - q.base) ** q.n).mean(), 1)})
    return out


def statuses(machines):
    """unit_key -> status text for first passes of the test split (serials never leave this function)."""
    f = [("attempt_no", "=", 1)] + ([("equipmentid", "in", list(machines))] if machines else [])
    d = load.read("test", ["serialno", "status"], filters=f)
    return dict(zip(load.unit_keys(d.serialno), d.status.astype("string").str.lower().fillna("")))


def type_clusters(tm, st, clusters, status):
    kinds = []
    v, t, shift = tm.v.to_numpy(), tm.testtime.to_numpy(), tm.shift_pct.to_numpy(dtype=float)
    uk = tm.unit_key.to_numpy()
    gkey = {k: g for g, (k, _) in enumerate(st.groups)}
    for c in clusters.itertuples():
        g = gkey.get((c.equipmentid, c.deviceid, c.fixture, c.signal))
        if g is None:
            kinds.append("unknown")
            continue
        idx = st.idx[g]
        tt = t[idx]
        inside = idx[(tt >= np.datetime64(c.first_t)) & (tt <= np.datetime64(c.last_t))]
        rr = inside[st.real[inside] == 1]
        elec = pd.Series([status.get(k, "") for k in uk[rr]]).str.contains(ELECTRICAL_RE).mean()
        sides = np.sign(v[rr])
        if elec > 0.5:
            kinds.append("electrical")
            continue
        if (sides > 0).all() or (sides < 0).all():
            side = sides[0]
            p0 = int(np.searchsorted(tt, np.datetime64(c.first_t)))
            before = idx[max(0, p0 - 3 * LEAN_N):p0]
            before = before[st.clean[before] == 1][-LEAN_N:]
            if len(before) < LEAN_MIN:
                kinds.append("unknown")
            else:
                if side * np.median(v[before]) < LEAN:
                    kinds.append("sudden")
                elif side * np.median(shift[before]) >= MOVE:
                    kinds.append("moved")
                else:
                    kinds.append("offset")
        else:
            kinds.append("two-sided")
    return clusters.assign(kind=kinds)


def caught(cl, events):
    raises = events[events["to"] == "alarm"]
    rk = {k: g.testtime.to_numpy() for k, g in raises.groupby(dt.KEY, sort=False)}
    det, pre = [], []
    for c in cl.itertuples():
        ts = rk.get((c.equipmentid, c.deviceid, c.fixture, c.signal), np.array([], "datetime64[ns]"))
        c0 = np.datetime64(c.first_t) - np.timedelta64(int(ev.CLUSTER_PRE_H * 3600), "s")
        w = ts[(ts >= c0) & (ts <= np.datetime64(c.last_t))]
        det.append(len(w) > 0)
        pre.append(len(w) > 0 and w.min() < np.datetime64(c.first_t))
    return np.array(det), np.array(pre)


def run(machines=None, seed=0, budgets=(0.1, 0.5, 2.0)):
    t0 = time.time()
    meta, F, eps, rj, tag = ev.build(machines, seed)
    sl, ok = ev.slices(meta)
    tree, _ = ev.fit_trees(meta, F, sl, ok, seed)
    dets, res = detectors(tag, tree)
    te = (sl == "test") & ok
    tm, Ft = meta[te].reset_index(drop=True), F[te]
    sc = ev.Scorer(tm, eps, rj, ev.real_clusters(meta))
    st = Streams(tm)
    inj = injected_windows(sc.eps)
    md = sc.machines * sc.days
    print(f"[{tag}] test slice: {len(tm):,} rows, {len(st.groups):,} streams, {sc.machines} machines, "
          f"{sc.days:.1f} days; real rejects {int(st.real.sum()):,} = {st.real.sum() / st.clean.sum():.3%} "
          f"of clean rows ({time.time() - t0:.0f}s)")

    status = statuses(machines)
    cl = type_clusters(tm, st, sc.clusters, status)
    print(f"real reject clusters in test: {len(cl)} -> {cl.kind.value_counts().to_dict()}")

    part1, part2 = [], []
    for name, det, curve in dets:
        s = det.scores(Ft)
        if name != "count-rule":
            ap = round(average_precision_score(tm.y.to_numpy(), s), 4)
            if ap != res[name]["pr_auc"]:
                raise SystemExit(f"{name}: PR-AUC {ap} != {res[name]['pr_auc']} in eval_{tag}.json - "
                                 "the features or trees changed; re-run evaluate.py")
        for b, th in curve:
            if name != "count-rule" and b not in budgets:
                continue
            events = sc.events(s, th, 3 if name != "count-rule" else 1)
            part1.append({"detector": name, "budget": b, **after_alarm(tm, st, events, inj, md)})
            d, p = caught(cl, events)
            for k in sorted(cl.kind.unique()):
                m = (cl.kind == k).to_numpy()
                part2.append({"detector": name, "budget": b, "kind": k, "clusters": int(m.sum()),
                              "detected_pct": round(100 * d[m].mean(), 1),
                              "before_1st_pct": round(100 * p[m].mean(), 1)})
    p1, p2 = pd.DataFrame(part1), pd.DataFrame(part2)
    p1.to_csv(os.path.join(load.OUT, f"r1_{tag}.csv"), index=False)
    p2.to_csv(os.path.join(load.OUT, f"r1_clusters_{tag}.csv"), index=False)

    cols = {"detector": "detector", "budget": "budget", "alarms": "alarms", "alarms_mday": "/m/day",
            "all_rej_after_pct": "rej after %", "all_rej_normal_pct": "normal %", "all_lift": "lift",
            "all_hit_pct": "hit %", "all_hit_chance_pct": "chance %", "early_alarms": "early",
            "early_rej_after_pct": "early rej after %", "early_lift": "early lift",
            "early_hit_pct": "early hit %", "early_hit_chance_pct": "early chance %"}
    print(f"\n1. AFTER AN ALARM (real-data alarms only; next {HORIZON} units of the same stream)")
    print(p1[[c for c in cols if c in p1]].rename(columns=cols).to_string(index=False))
    print("\n2. REAL CLUSTERS CAUGHT, by kind (detected % / before 1st reject %)")
    show = p2.assign(budget=p2.budget.map(lambda b: "-" if b != b or b is None else b),
                     cell=p2.detected_pct.map("{:.0f}".format) + " / " + p2.before_1st_pct.map("{:.0f}".format))
    piv = show.pivot_table(index=["detector", "budget"], columns="kind", values="cell", aggfunc="first",
                           sort=False)
    n = cl.kind.value_counts()
    piv.columns = [f"{k} (n={n[k]})" for k in piv.columns]
    print(piv.reset_index().to_string(index=False))
    print(f"\nsaved out/r1_{tag}.csv and out/r1_clusters_{tag}.csv ({time.time() - t0:.0f}s)")
    return p1, p2


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="R1: check the alarms against real rejects")
    ap.add_argument("--machines", default="9990675,9990771,20190405", help="'' = all machines")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run([int(m) for m in a.machines.split(",")] if a.machines else None, a.seed)
