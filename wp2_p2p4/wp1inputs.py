"""Step 2 of "take WP1 into WP2": WP1's strongest inputs, rebuilt in WP2, added to the real-reject trees.

WP1 (cft_failure_v1, permutation importance) leans on what has been happening around a fixture, not only on how
its readings move. Those inputs are rebuilt here from WP2's own rows (no WP1 code or model is used), each from
EARLIER units only, so they can be kept live one unit at a time just like features.py:

  fx_p2_rej200   P2 output rejects on this fixture (machine + position, any product) in its previous 200 units
  fx_p4_rej200   the same for P4
  fx_fail50      share of this fixture's previous 50 units rejected (P2 or P4 output)
  mc_fail200     share of the machine's previous 200 units rejected (all fixtures)
  product        deviceid, as a category (codes from the fit slice; unseen products = missing)
  machine        equipmentid, as a category
WP1's idle-gap input is left out: realtarget.py tried it (real+gap) and it did not help.

Models (same real label, same fit slice, same tuning as realtarget.py "real"):
  real            WP2's 15 features (the current real-reject trees)
  real+counts     + the four reject-count inputs
  real+wp1        + the four counts + product + machine
Scored twice: on WP2's fair board (test slice, seed's build), and on WP1's floor-rule lead-time test
(leadtime.py: the 436 spells, real data with nothing injected, alerts counted as alarms raised).

    python wp1inputs.py                    # seed 0 -> out/wp1inputs_all_s0.csv
    python wp1inputs.py --seed 1
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import combine as cb
import detectors as dt
import evaluate as ev
import features as fx
import leadtime as lt
import load
import realtarget as rt
import scoreboard as sb

COUNTS = ["fx_p2_rej200", "fx_p4_rej200", "fx_fail50", "mc_fail200"]
CATS = ["product", "machine"]
BUDGETS = (0.5, 1.0, 2.0)


def _prev_sum(x, n):
    """Sum of x over the previous n positions, the current one excluded."""
    c = np.r_[0, np.cumsum(x)]
    j = np.arange(len(x))
    return c[j] - c[np.maximum(0, j - n)]


def _prev_rate(x, n):
    j = np.arange(len(x))
    return _prev_sum(x, n) / np.maximum(1, np.minimum(j, n))


def wp1_inputs(meta, codes=None):
    """WP1-style inputs per meta row (from earlier units only). codes: {"product": [...], "machine": [...]} from
    the fit slice; None = build them from all rows. Returns (array rows x 6, codes)."""
    u = meta[["unit_key", "testtime", "equipmentid", "deviceid", "fixture", "signal", "rej"]]
    units = (u.assign(p2=(u.signal == "p2") & u.rej, p4=(u.signal == "p4") & u.rej)
              .groupby("unit_key", sort=False)
              .agg(testtime=("testtime", "first"), equipmentid=("equipmentid", "first"),
                   deviceid=("deviceid", "first"), fixture=("fixture", "first"), p2=("p2", "max"), p4=("p4", "max"))
              .sort_values("testtime", kind="stable"))
    p2, p4 = units.p2.to_numpy(np.int64), units.p4.to_numpy(np.int64)
    fail = np.maximum(p2, p4)
    out = np.zeros((len(units), 4))
    for _, idx in units.groupby(["equipmentid", "fixture"], sort=False).indices.items():
        idx = np.sort(idx)
        out[idx, 0] = _prev_sum(p2[idx], 200)
        out[idx, 1] = _prev_sum(p4[idx], 200)
        out[idx, 2] = _prev_rate(fail[idx], 50)
    for _, idx in units.groupby("equipmentid", sort=False).indices.items():
        idx = np.sort(idx)
        out[idx, 3] = _prev_rate(fail[idx], 200)
    pos = pd.Series(np.arange(len(units)), index=units.index)
    r = pos.reindex(meta.unit_key.to_numpy()).to_numpy()
    if codes is None:
        codes = {"product": sorted(meta.deviceid.unique()), "machine": sorted(meta.equipmentid.unique())}
    cat = lambda col, vals: pd.Categorical(meta[col], categories=vals).codes.astype(float)
    pc, mc = cat("deviceid", codes["product"]), cat("equipmentid", codes["machine"])
    pc[pc < 0], mc[mc < 0] = np.nan, np.nan
    return np.c_[out[r], pc, mc], codes


class WeightedCat(rt.Weighted):
    """rt.Weighted with the last n_cat columns treated as categories."""

    def __init__(self, n_cat=0):
        super().__init__()
        self.n_cat = n_cat

    def fit(self, F, y, w, seed=0):
        cat = np.zeros(F.shape[1], bool)
        if self.n_cat:
            cat[-self.n_cat:] = True
        self.model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                                                    l2_regularization=1.0, random_state=seed,
                                                    categorical_features=cat if self.n_cat else None)
        self.model.fit(F, y, sample_weight=w)
        return self


def fit(F, extra, y, use, fitm, seed, n_cat):
    """As realtarget.fit_model (same rows, same weights), with WeightedCat."""
    rng = np.random.default_rng(seed)
    m = fitm & use
    neg = np.flatnonzero(m & (y == 0))
    keep = np.sort(np.r_[np.flatnonzero(m & (y == 1)), rng.choice(neg, min(rt.MAX_NEG, len(neg)), replace=False)])
    yk = y[keep]
    pos = max(1, int(yk.sum()))
    w = np.where(yk == 1, min(20.0, (len(yk) - pos) / pos), 1.0)
    return WeightedCat(n_cat).fit(rt.cols(F, extra, keep), yk, w, seed=seed)


def run(seed=0):
    t0 = time.time()
    meta, F, eps, rj, tag = ev.build(None, seed)
    sl, ok = ev.slices(meta)
    fitm, tu, te = (sl == "fit") & ok, (sl == "tune") & ok, (sl == "test") & ok
    yr, use = rt.real_labels(meta)
    codes = {"product": sorted(meta.deviceid[fitm].unique()), "machine": sorted(meta.equipmentid[fitm].unique())}
    X, _ = wp1_inputs(meta, codes)
    print(f"[{tag}] WP1-style inputs built ({time.time() - t0:.0f}s)", flush=True)
    variants = {"real": (None, 0), "real+counts": (X[:, :4], 0), "real+wp1": (X, 2)}
    models = {}
    for name, (extra, n_cat) in variants.items():
        models[name] = (fit(F, extra, yr, use, fitm, seed, n_cat), extra)
        print(f"  fitted {name} ({time.time() - t0:.0f}s)", flush=True)

    clusters = ev.real_clusters(meta)
    _, sctu = cb.board_for(meta, tu, eps, rj, clusters)
    bte, scte = cb.board_for(meta, te, eps, rj, clusters)
    md = scte.machines * scte.days
    rng = np.random.default_rng(seed)
    thr, rows = {}, []
    for name, (mdl, extra) in models.items():
        s_tu, s_te = mdl.scores(rt.cols(F, extra, tu)), mdl.scores(rt.cols(F, extra, te))
        ap = rt.average_precision(yr[te] & use[te], s_te)
        for b in BUDGETS:
            thr[(name, b)] = th = ev.tune(sctu, s_tu, b, 10 * b, 3)
            rows.append({"board": "fair (test)", **rt.score_row(bte, scte, md, rng, name, b,
                                                                  scte.events(s_te, th, 3), real_pr_auc=ap)})
        print(f"  fair board: {name} scored, real-label PR-AUC {ap} ({time.time() - t0:.0f}s)", flush=True)
    del meta, F, X

    # WP1's lead-time test on the real data
    p, _ = lt.wp1_spine()
    days = (p.testtime.max() - p.testtime.min()) / pd.Timedelta(days=1)
    mdp = p.equipmentid.nunique() * days
    rmeta, RF = lt.real_features(None)
    rsl, rok = ev.slices(rmeta)
    rte = (rsl == "test") & rok
    rX, _ = wp1_inputs(rmeta, codes)
    tm, Ft, Xt = rmeta[rte].reset_index(drop=True), RF[rte], rX[rte]
    del rmeta, RF, rX
    groups = dt.key_groups(tm)
    lead = []
    for name, (mdl, extra) in models.items():
        e = None if extra is None else Xt[:, :extra.shape[1]]
        s = mdl.scores(Ft if e is None else np.c_[Ft, e])
        for b in BUDGETS:
            al, n = lt.raised(dt.alarm_events_fast(tm, s, thr[(name, b)], 3, groups=groups), p)
            lead.append({"detector": name, "setting": f"budget {b}", "alerts_per_machine_day": round(n / mdp, 2),
                         **lt.summary(lt.lead_times(p, al), al)})
    print(f"  lead-time test done ({time.time() - t0:.0f}s)", flush=True)

    fair = pd.DataFrame(rows)
    lead = pd.DataFrame(lead)
    out = fair.merge(lead, on=["detector", "setting"], how="left", suffixes=("", "_lead"))
    out.to_csv(os.path.join(load.OUT, f"wp1inputs_{tag}.csv"), index=False)
    pd.set_option("display.width", 250)
    show = pd.DataFrame({
        "model": out.detector, "budget": out.setting.str.replace("budget ", ""),
        "alarms/m/day": out.alarms_mday, "new before 1st %": out.new_pre.round(0),
        "excess": out.excess.round(0), "lift": out.lift.round(2), "real PR-AUC": out.real_pr_auc,
        "WP1 test: alerts/m/day": out.alerts_per_machine_day, "first %": out.first_pct,
        "floor first %": out.floor_first_pct, "median h earlier": out.median_hours_earlier})
    print("\n" + show.to_string(index=False))
    print(f"\nsaved out/wp1inputs_{tag}.csv ({time.time() - t0:.0f}s)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="WP1's strongest inputs added to WP2's real-reject trees")
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args().seed)
