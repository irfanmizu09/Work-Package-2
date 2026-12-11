"""The shipped model (from v4): the frozen setup refit on all the data there is, as WP1 does with its model B.

Same recipe as freeze.py + combine.py + risk.py + reasons.py, moved forward in time:
  fit    2026-05-01 -> start of the test split (2026-07-23): the real-reject trees on 25 inputs (extras.py)
  tune   start of the test split -> end of the data (2026-08-12), held back from the trees: both channels'
         thresholds, the CUSUM + trees budget pair (as combine.py: most new clusters warned before the 1st
         reject within TOTAL alerts / machine / day; ties: excess), the risk curves (as risk.py)
  normal values for the reasons: median of the fit slice's healthy rows (as reasons.py)
From v5 the warning lines are not the ones evaluate.tune prices by warnings raised: each channel's warning line is
the lowest that keeps its stream in warning (or above) at most WARN_SHARE of the tuning weeks' readings, under the
clear rule detectors.CLEAR (1.0 x warning line, 30 readings) (warnclear.py). The alarm lines and the budget pair are
chosen as before (the pair is chosen on alarms only, so the warning lines do not change it).
The other alarm rules (persist 3, step-down) are unchanged. There is no test slice left: how good the setup
is comes from v3's test (docs/MODEL_CARD.md); the numbers printed here are on the tuning weeks, not a test.
Writes out/model_pair_final_s<seed>.joblib, out/risk_final_s<seed>.joblib, out/reasons_ref_final_s<seed>.json;
then `python export.py --pair out/model_pair_final_s0.joblib --version wp2_drift_vN`.

    python final.py
    python final.py --budgets 0.5,1.0 --tag v5b     # v5b: v5's warning rule with v4's CUSUM / trees split
"""
import argparse
import itertools
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

import combine as cb
import detectors as dt
import evaluate as ev
import extras as xt
import features as fx
import load
import realtarget as rt
import reasons as rs
import risk as rk
import warnclear as wc

TOTAL, PERSIST = 2.0, 3
WARN_SHARE = 0.10           # warnclear.py


def run(seed=0, budgets=None, tag=""):
    sfx = f"_{tag}" if tag else ""
    t0 = time.time()
    meta, F, eps, rj, tag = ev.build(None, seed)
    F = xt.full(meta, F, tag)
    ok = meta.band_ok.to_numpy()
    t_split = load.read("test", ["testtime"]).testtime.min()
    t = meta.testtime.to_numpy()
    fit, tu = (t < np.datetime64(t_split)) & ok, (t >= np.datetime64(t_split)) & ok
    yr, use = rt.real_labels(meta)
    model, npos, n = rt.fit_model(F, yr, use, fit, seed)
    print(f"trees fitted on {meta.testtime[fit].min():%Y-%m-%d} .. {t_split:%Y-%m-%d}: {npos:,} positives / {n:,} rows "
          f"({time.time() - t0:.0f}s)", flush=True)

    # thresholds and the budget pair on the held-back last weeks
    btu, sctu = cb.board_for(meta, tu, eps, rj, ev.real_clusters(meta))
    sig = {"cusum": dt.Cusum().scores(F[tu]), "trees": model.scores(F[tu])}
    thr = {(k, b): ev.tune(sctu, sig[k], b, 10 * b, PERSIST) for k in sig for b in ev.BUDGETS}
    evt = {(k, b): sctu.events(sig[k], thr[(k, b)], PERSIST) for k in sig for b in ev.BUDGETS}
    md = sctu.machines * sctu.days
    grid = []
    for bc, br in itertools.product(ev.BUDGETS, ev.BUDGETS):
        x, _ = btu.counts(cb.union(evt[("cusum", bc)], evt[("trees", br)]))
        grid.append({"bc": bc, "br": br, "alarms_mday": x.alarms.sum() / md, **cb.sb.numbers(x)})
    grid = pd.DataFrame(grid)
    if budgets:                                          # a fixed pair (v5b), not the search
        pick = grid[(grid.bc == budgets[0]) & (grid.br == budgets[1])].iloc[0]
    else:
        pick = grid[grid.alarms_mday <= TOTAL].sort_values(["new_pre", "excess"], ascending=False).iloc[0]
    bc, br = float(pick.bc), float(pick.br)
    th_c, th_r = dict(thr[("cusum", bc)]), dict(thr[("trees", br)])
    for k, th in (("cusum", th_c), ("trees", th_r)):     # warning lines by time in warning (v5)
        w = wc.line_for_share(sctu, sig[k], th["alarm"], WARN_SHARE, int(tu.sum()))
        if w is None:
            raise SystemExit(f"{k}: no warning line keeps the share in warning under {WARN_SHARE:.0%}")
        _, num = wc.settings_numbers(sctu, sig[k], {"warn": w, "alarm": th["alarm"]}, int(tu.sum()))
        print(f"  {k} warning line {th['warn']:.4g} -> {w:.4g}: {num['in_warning_pct']} % of readings in warning, "
              f"open median {num['open_med']:.0f} readings, {num['false_raises_mday']} false raises / machine / day",
              flush=True)
        th["warn"] = w
    print(f"pair chosen on {t_split:%Y-%m-%d} .. end: CUSUM {bc} + trees {br}; CUSUM {th_c}, trees {th_r}\n"
          f"  on those weeks (tuning, not a test): {pick.alarms_mday:.2f} alerts / machine / day, new clusters warned "
          f"before the 1st reject {pick.new_pre:.0f} %, caught {pick.new_det:.0f} %, extra rejects {pick.excess:+.0f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    path = os.path.join(load.OUT, f"model_pair_final_s{seed}{sfx}.joblib")
    joblib.dump({"kind": "pair", "feats": xt.FEATS_ALL, "model": model.model, "cusum": th_c, "trees": th_r,
                 "persist": PERSIST, "step_down": dt.STEP_DOWN, "clear": dt.CLEAR, "warn_share": WARN_SHARE, "budget": TOTAL, "budgets": {"cusum": bc, "trees": br},
                 "trained_on": f"final_s{seed}{sfx}", "fit_rows": n, "fit_positives": npos, "fit_to": str(t_split),
                 "tuned_on": f"{t_split:%Y-%m-%d} .. {meta.testtime.max():%Y-%m-%d}"}, path)

    # risk curves on the same held-back weeks (as risk.py)
    y = rk.coming(meta)
    real = meta.ep.to_numpy() < 0
    s_tr = model.scores(F)
    q = F[:, rk.RW] == 0
    iso = {}
    for name, g in (("quiet", q), ("busy", ~q)):
        m = tu & real & g
        iso[name] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(s_tr[m], y[m])
        print(f"  risk curve '{name}': {m.sum():,} rows, {y[m].mean():.2%} with a reject cluster coming", flush=True)
    rpath = os.path.join(load.OUT, f"risk_final_s{seed}{sfx}.joblib")
    joblib.dump({"risk": rk.Risk(iso["quiet"], iso["busy"], None, None), "band": rk.BAND, "types": rk.TYPES,
                 "horizon": rk.HORIZON, "cluster": rk.CLUSTER, "pair": path, "fit_to": str(t_split)}, rpath)

    # normal values for the reasons: healthy rows of the fit slice (as reasons.reference)
    FI = {f: i for i, f in enumerate(xt.FEATS_ALL)}
    m = fit & use & (yr == 0) & (F[:, FI["rej_w200"]] == 0) & (F[:, FI["warm"]] >= 0.34)
    ref = np.nanmedian(F[m], axis=0)
    fpath = os.path.join(load.OUT, f"reasons_ref_final_s{seed}{sfx}.json")
    with open(fpath, "w") as fh:
        json.dump({"normal": ref.tolist(), "feats": xt.FEATS_ALL, "rows": int(m.sum()),
                   "from": f"fit slice to {t_split:%Y-%m-%d}, healthy rows (final.py)"}, fh, indent=1)
    print(f"saved {path}, {rpath}, {fpath} ({time.time() - t0:.0f}s)")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="the shipped model: refit on all data, tuned on the last weeks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budgets", help="fixed CUSUM,trees budget pair instead of the search, e.g. 0.5,1.0")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. v5b")
    a = ap.parse_args()
    run(a.seed, tuple(float(x) for x in a.budgets.split(",")) if a.budgets else None, a.tag)
