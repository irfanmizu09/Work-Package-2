"""How an alarm lets go: the alarm step-down rule (detectors.STEP_DOWN), chosen as combine.py chooses the pair.

Up to wp2_drift_v1 an alarm was latched: it stayed up until the stream had been quiet for 60 readings under
0.8 x the warning line. CUSUM's warning line is low, so alarms stayed up a median of ~140 readings after the
score last touched the alarm line (trees ~210). With a step-down (f, n) an alarm drops to a warning after n
readings in a row under f x alarm line; the warning then clears as before.

A step-down makes a returning drift raise a new alarm, which spends false-alarm budget, so each rule is
compared with its OWN thresholds: for every rule both channels are re-tuned on the TUNE slice (evaluate.tune)
and the budget pair is chosen exactly as combine.py (most new clusters warned before the first reject within
TOTAL alarms / machine / day; ties: excess). The rule is picked on tune; --test scores the test slice once.
The frozen trees are used as they are (the rule does not touch them).

    python stepdown.py                       # tune slice, every rule
    python stepdown.py --test none 0.5,30    # + test slice for these rules
Writes out/stepdown_<tag>.csv. 'tail' = readings an alarm stayed up after its score last reached the alarm line.
"""
import argparse
import itertools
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

TOTAL = 2.0
RULES = {"none": None, "0.5,60": (0.5, 60), "0.5,30": (0.5, 30), "0.25,30": (0.25, 30)}


def tails(sc, s, thr, evs):
    """Per alarm spell (-> alarm until it leaves alarm): readings after the score last reached the alarm line."""
    gidx = dict(sc.groups)
    spells = []
    for key, g in evs.groupby(dt.KEY, sort=False):
        idx = gidx[key]
        posm = {r: p for p, r in enumerate(idx)}
        a0 = None
        for e in g.itertuples():
            if e.to == "alarm":
                a0 = posm[e.row]
            elif a0 is not None:
                spells.append((key, a0, posm[e.row]))
                a0 = None
        if a0 is not None:
            spells.append((key, a0, len(idx) - 1))
    t, span = [], 0
    for key, a, b in spells:
        over = np.flatnonzero(s[gidx[key][a:b + 1]] >= thr["alarm"])
        t.append((b - a) - (over[-1] if len(over) else 0))
        span += b - a
    t = np.array(t) if t else np.zeros(1)
    return {"tail_med": float(np.median(t)), "tail_p90": float(np.quantile(t, .9)), "in_alarm_units": int(span)}


def run(test_rules=(), seed=0):
    t0 = time.time()
    meta, F, eps, rj, tag = ev.build(None, seed)
    F = xt.full(meta, F, tag) if len(joblib.load(os.path.join(load.OUT, f"model_pair_{tag}.joblib"))["feats"]) > 15 else F
    art = joblib.load(os.path.join(load.OUT, f"model_pair_{tag}.joblib"))
    sl, ok = ev.slices(meta)
    tu, te = (sl == "tune") & ok, (sl == "test") & ok
    clusters = ev.real_clusters(meta)
    btu, sctu = cb.board_for(meta, tu, eps, rj, clusters)
    trees = dt.Trained(art["model"])
    sig = {"cusum": dt.Cusum().scores(F[tu]), "real": trees.scores(F[tu])}
    md_tu = sctu.machines * sctu.days
    if test_rules:
        bte, scte = cb.board_for(meta, te, eps, rj, clusters)
        sig_te = {"cusum": dt.Cusum().scores(F[te]), "real": trees.scores(F[te])}
        md_te = scte.machines * scte.days
    keep, rows = dt.STEP_DOWN, []
    try:
        for name, rule in RULES.items():
            dt.STEP_DOWN = rule
            thr = {(k, b): ev.tune(sctu, sig[k], b, 10 * b, 3) for k in sig for b in ev.BUDGETS}
            evt = {(k, b): sctu.events(sig[k], thr[(k, b)], 3) for k in sig for b in ev.BUDGETS}
            grid = []
            for bc, br in itertools.product(ev.BUDGETS, ev.BUDGETS):
                x, _ = btu.counts(cb.union(evt[("cusum", bc)], evt[("real", br)]))
                grid.append({"bc": bc, "br": br, "alarms_mday": x.alarms.sum() / md_tu, **cb.sb.numbers(x)})
            grid = pd.DataFrame(grid)
            pick = grid[grid.alarms_mday <= TOTAL].sort_values(["new_pre", "excess"], ascending=False).iloc[0]
            bc, br = float(pick.bc), float(pick.br)
            base = {"rule": name, "budgets": f"c {bc} + r {br}",
                    "cusum_thr": f"{thr[('cusum', bc)]['warn']:.3g}/{thr[('cusum', bc)]['alarm']:.3g}",
                    "trees_thr": f"{thr[('real', br)]['warn']:.3g}/{thr[('real', br)]['alarm']:.3g}"}
            r = {**base, "slice": "tune", "alarms_mday": round(pick.alarms_mday, 2),
                 **{k: round(pick[k], 2) for k in ("new_pre", "new_det", "excess", "new_avoid", "lift")}}
            for k, b in (("cusum", bc), ("real", br)):
                r.update({f"{k}_{m}": v for m, v in tails(sctu, sig[k], thr[(k, b)], evt[(k, b)]).items()})
            rows.append(r)
            print(f"  {name}: tune {r} ({time.time() - t0:.0f}s)", flush=True)
            if name in test_rules:
                ec = scte.events(sig_te["cusum"], thr[("cusum", bc)], 3)
                er = scte.events(sig_te["real"], thr[("real", br)], 3)
                x, sco = bte.counts(cb.union(ec, er))
                n_ = cb.sb.with_ranges(x, np.random.default_rng(seed))
                q = {**base, "slice": "test", "alarms_mday": round(x.alarms.sum() / md_te, 2),
                     "false_alarms_mday": sco["false_alarms_mday"],
                     **{k: round(v, 2) for k, v in n_.items() if k.split("_")[0] in ("new", "excess", "lift")}}
                for k, ee, b in (("cusum", ec, bc), ("real", er, br)):
                    q.update({f"{k}_{m}": v for m, v in tails(scte, sig_te[k], thr[(k, b)], ee).items()})
                rows.append(q)
    finally:
        dt.STEP_DOWN = keep
    out = pd.DataFrame(rows)
    path = os.path.join(load.OUT, f"stepdown_{tag}.csv")
    out.to_csv(path, index=False)
    pd.set_option("display.width", 250)
    print(out.set_index(["rule", "slice"]).T.to_string())
    print(f"\nsaved {path} ({time.time() - t0:.0f}s)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="alarm step-down rules, each with its own re-tuned thresholds")
    ap.add_argument("--test", nargs="*", default=[], help="rules to score on the test slice (after choosing on tune)")
    a = ap.parse_args()
    run(a.test)
