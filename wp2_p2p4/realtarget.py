"""Step 3: teach the trees from REAL rejects too, not only from drift we injected, and score them on the fair board.

The trees learnt injected drift (87 % detected) but on the fair scoreboard their alarms are not followed by extra
real rejects (lift ~1.1). Here they also get real examples. The real target is chosen so that it CANNOT be learnt
by memorising bad fixtures (what WP1's risk and the chronic baseline do):

  real label = 1 on a unit when its stream (machine, device, fixture, signal) had NO real reject in its previous
               QUIET units AND at least CLUSTER real rejects follow in its next HORIZON units: the quiet run-up to
               a new reject cluster, the moment an early warning is worth something.
  left out   = units with >= CLUSTER real rejects coming but rejects just before (a chronic fixture: no warning
               to give, and labelling them 1 would teach "bad fixture"), and units inside injected episodes.

Models (all HistGradientBoosting as detectors.Trained, fitted on the fit slice only; thresholds tuned on the tune
slice per false-alarm budget, as evaluate.py; test scored once on the fair board, scoreboard.Board):
  trained        WP2's existing trees: injected drift only (for reference)
  real           real label only, WP2's 15 features
  real+gap       the same plus the hours since this fixture's previous unit (WP1's 2nd most important input:
                 a fixture that sat idle). Kept only if it helps on the board
  mixed          injected drift label + real label at weight REAL_W (R4): one model for both jobs

    python realtarget.py                       # all machines (cached features from evaluate.py)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import detectors as dt
import evaluate as ev
import features as fx
import load
import real_check as rc
import scoreboard as sb

QUIET, HORIZON, CLUSTER = sb.NEW_PRIOR, 200, 3
REAL_W = 0.3              # weight of a real positive against an injected one in the mixed model
MAX_NEG = ev.MAX_NEG


def real_labels(meta):
    """(label, usable) per row: label as the module doc; usable = False where the row is left out."""
    real = (meta.rej.to_numpy() & (meta.ep.to_numpy() < 0)).astype(np.int64)
    y = np.zeros(len(meta), np.int8)
    use = meta.ep.to_numpy() < 0
    for _, idx in dt.key_groups(meta):
        c = np.r_[0, np.cumsum(real[idx])]
        j = np.arange(len(idx))
        after = c[np.minimum(len(idx), j + 1 + HORIZON)] - c[j + 1]         # units j+1 .. j+HORIZON
        before = c[j + 1] - c[np.maximum(0, j + 1 - QUIET)]                 # units j-QUIET+1 .. j
        coming = after >= CLUSTER
        y[idx] = coming & (before == 0)
        use[idx] &= ~(coming & (before > 0))
    return y, use


def gap_feature(meta):
    """log1p hours since the previous unit on the same stream (0 for a stream's first unit)."""
    t = meta.testtime.to_numpy().astype("datetime64[s]").astype(np.int64)
    g = np.zeros(len(meta))
    for _, idx in dt.key_groups(meta):
        d = np.diff(t[idx], prepend=t[idx[0]]) / 3600.0
        g[idx] = np.log1p(np.maximum(d, 0))
    return g


class Weighted(dt.Trained):
    """detectors.Trained with explicit sample weights (positives already balanced by the caller)."""

    def fit(self, F, y, w, seed=0):
        self.model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                                                    l2_regularization=1.0, random_state=seed)
        self.model.fit(F, y, sample_weight=w)
        return self

    def scores(self, F):
        if len(F) == 0:
            return np.zeros(0)
        return self.model.predict_proba(F[:, :self.model.n_features_in_])[:, 1] * (F[:, fx.FEATS.index("warm")] >= 0.34)


def cols(F, extra, rows):
    """Feature rows, with the extra column (or None) appended only for these rows (no full copy of F)."""
    return F[rows] if extra is None else np.c_[F[rows], extra[rows]]


def fit_model(F, y, use, fit, seed, pos_w=None, extra=None):
    """Positives in the fit slice + up to MAX_NEG negatives; positives weighted to balance (cap 20) x pos_w."""
    rng = np.random.default_rng(seed)
    m = fit & use
    neg = np.flatnonzero(m & (y == 0))
    keep = np.sort(np.r_[np.flatnonzero(m & (y == 1)), rng.choice(neg, min(MAX_NEG, len(neg)), replace=False)])
    yk = y[keep]
    pos = max(1, int(yk.sum()))
    w = np.where(yk == 1, min(20.0, (len(yk) - pos) / pos), 1.0)
    if pos_w is not None:
        w = w * np.where(yk == 1, pos_w[keep], 1.0)
    return Weighted().fit(cols(F, extra, keep), yk, w, seed=seed), int(yk.sum()), len(keep)


def run(machines=None, seed=0, budgets=ev.BUDGETS):
    t0 = time.time()
    meta, F, eps, rj, tag = ev.build(machines, seed)
    sl, ok = ev.slices(meta)
    fit, tu, te = (sl == "fit") & ok, (sl == "tune") & ok, (sl == "test") & ok
    yr, use = real_labels(meta)
    yd = meta.y.to_numpy().astype(np.int8)
    gap = gap_feature(meta)
    print(f"[{tag}] real label: {int(yr[fit].sum()):,} positive rows in fit ({yr[fit & use].mean():.3%} of usable), "
          f"{int(yr[tu].sum()):,} in tune; {int((~use & fit).sum()):,} fit rows left out ({time.time() - t0:.0f}s)",
          flush=True)

    tree, _ = ev.fit_trees(meta, F, sl, ok, seed)
    models = {"trained": (tree, None)}
    m, npos, n = fit_model(F, yr, use, fit, seed)
    models["real"] = (m, None)
    print(f"  real: {npos:,} positives / {n:,} rows ({time.time() - t0:.0f}s)", flush=True)
    m, npos, n = fit_model(F, yr, use, fit, seed, extra=gap)
    models["real+gap"] = (m, gap)
    print(f"  real+gap: {npos:,} positives / {n:,} rows ({time.time() - t0:.0f}s)", flush=True)
    # mixed: injected drift (all rows of injected episodes usable) + real label on real rows, real at REAL_W
    ym = np.maximum(yd, yr).astype(np.int8)
    um = use | (meta.ep.to_numpy() >= 0)
    um &= (meta.real_cluster.to_numpy() == 0) | (yr == 1)               # as fit_trees: no chronic cluster rows
    pw = np.where((yd == 0) & (yr == 1), REAL_W, 1.0)
    m, npos, n = fit_model(F, ym, um, fit, seed, pos_w=pw)
    models["mixed"] = (m, None)
    print(f"  mixed: {npos:,} positives / {n:,} rows ({time.time() - t0:.0f}s)", flush=True)

    # board on the test slice, thresholds from the tune slice
    clusters = ev.real_clusters(meta)
    tmu = meta[tu].reset_index(drop=True)
    sc_tu = ev.Scorer(tmu, eps, rj, clusters)
    tm = meta[te].reset_index(drop=True)
    sc = ev.Scorer(tm, eps, rj, clusters)
    st = rc.Streams(tm)
    cl = rc.type_clusters(tm, st, sc.clusters, rc.statuses(machines))
    board = sb.Board(tm, st, sc, cl, rc.injected_windows(sc.eps))
    md = sc.machines * sc.days
    rng = np.random.default_rng(seed)
    rows = []
    cus = dt.Cusum().scores(F[te])
    for b in budgets:
        rows.append(score_row(board, sc, md, rng, "cusum", b, sc.events(cus, ev.tune(sc_tu, dt.Cusum().scores(F[tu]),
                                                                                     b, 10 * b, 3), 3)))
    for name, (mdl, extra) in models.items():
        s_tu, s_te = mdl.scores(cols(F, extra, tu)), mdl.scores(cols(F, extra, te))
        ap = average_precision(yr[te] & use[te], s_te)
        for b in budgets:
            th = ev.tune(sc_tu, s_tu, b, 10 * b, 3)
            rows.append(score_row(board, sc, md, rng, name, b, sc.events(s_te, th, 3), real_pr_auc=ap))
        print(f"  scored {name} (real-label PR-AUC on test {ap:.4f}, base rate {yr[te & use].mean():.3%}) "
              f"({time.time() - t0:.0f}s)", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(load.OUT, f"real_target_{tag}.csv"), index=False)
    sb.show(out.assign(actions_mweek=np.nan), cl, board)
    print(f"\nsaved out/real_target_{tag}.csv ({time.time() - t0:.0f}s)")
    return out


def average_precision(y, s):
    from sklearn.metrics import average_precision_score
    return round(float(average_precision_score(y, s)), 4) if y.any() else None


def score_row(board, sc, md, rng, name, budget, evs, real_pr_auc=None):
    x, sco = board.counts(evs)
    return {"detector": name, "setting": f"budget {budget}", "alarms_mday": round(x.alarms.sum() / md, 3),
            "false_alarms_mday": sco["false_alarms_mday"], "injected_detected_pct": sco.get("all_detected_pct"),
            "real_pr_auc": real_pr_auc, **sb.with_ranges(x, rng)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Step 3: trees taught from real rejects, scored on the fair board")
    ap.add_argument("--machines", default="", help="comma list; '' = all machines")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run([int(m) for m in a.machines.split(",")] if a.machines else None, a.seed)
