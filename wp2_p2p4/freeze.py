"""Save the frozen WP2 setup (docs/MODEL_CARD.md) for the live pipeline: CUSUM OR the real-reject trees.

Exactly what combine.py scored for seed 0: the real-reject trees fitted on the fit slice (realtarget.fit_model),
each channel's thresholds tuned on the tune slice (evaluate.tune), and the budget pair combine.py chose on the
tune slice for the total TOTAL. Writes out/model_pair_<tag>.joblib, which live.detector() / app.py load.

    python freeze.py                   # total 2.0 alerts / machine / day (the model card's setup)
"""
import argparse
import os
import time

import joblib
import numpy as np

import combine as cb
import detectors as dt
import extras as xt
import evaluate as ev
import features as fx
import leadtime as lt
import load
import realtarget as rt

TOTAL, PERSIST = 2.0, 3


def freeze(total=TOTAL, seed=0):
    t0 = time.time()
    bc, br = lt.combine_pairs(seed)[total]
    meta, F, eps, rj, tag = ev.build(None, seed)
    F = xt.full(meta, F, tag)                  # + pressure and the other signal (extras.py, from v3)
    sl, ok = ev.slices(meta)
    fit, tu = (sl == "fit") & ok, (sl == "tune") & ok
    yr, use = rt.real_labels(meta)
    model, npos, n = rt.fit_model(F, yr, use, fit, seed)
    _, sctu = cb.board_for(meta, tu, eps, rj, ev.real_clusters(meta))
    th_c = ev.tune(sctu, dt.Cusum().scores(F[tu]), bc, 10 * bc, PERSIST)
    th_r = ev.tune(sctu, model.scores(F[tu]), br, 10 * br, PERSIST)
    path = os.path.join(load.OUT, f"model_pair_{tag}.joblib")
    joblib.dump({"kind": "pair", "feats": xt.FEATS_ALL, "model": model.model, "cusum": th_c, "trees": th_r,
                 "persist": PERSIST, "step_down": dt.STEP_DOWN, "budget": total, "budgets": {"cusum": bc, "trees": br}, "trained_on": tag,
                 "fit_rows": n, "fit_positives": npos, "fit_to": str(ev.T_TUNE)}, path)
    print(f"real-reject trees: {npos:,} positives / {n:,} rows; CUSUM {th_c} at {bc}, trees {th_r} at {br} "
          f"({time.time() - t0:.0f}s)")
    print(f"saved {path}")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="save the frozen CUSUM OR real-reject trees setup for live use")
    ap.add_argument("--total", type=float, default=TOTAL)
    a = ap.parse_args()
    freeze(a.total)
