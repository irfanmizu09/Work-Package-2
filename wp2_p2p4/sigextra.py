"""Other signals for the real-reject trees: applied test pressure, and the fixture's other output signal.

The trees see 15 features of ONE stream's output error (v, % of tolerance). Each tester row also carries the
applied pressure of that step, and the same unit was measured on the other signal (P4 for a P2 stream and the
reverse). Both are physical readings of the same fixture the trees cannot see today. ("output" itself adds
nothing: v is built from the output error.) New inputs, each from this and EARLIER units only:

  press (this stream's own step pressure, per stream; centre = median of its first WARM_P measured units, then
  learnt slowly while normal, as features.py; sigma = the warm-up MAD, fixed):
    pr_s, pr_m    30 / 100-unit average departure of the pressure from its centre, in sigma
    pr_peer       pr_m minus the mean pr_m of the other warm fixtures of the same machine + device + signal
                  (a supply-pressure change moves them all; a seal on one fixture moves one)
    pr_inst       100-unit average of |pressure - its 100-unit average| in sigma (unsteady pressure)
  other signal (the other signal's feature row for the SAME unit; missing when it was not measured / warm):
    o_d_m, o_abs_d_m, o_cusum (CUSUM towards its limit, as detectors.Cusum), o_trend, o_headroom, o_near_g

Models: same real label, fit rows, weights and tuning as realtarget.py "real":
  real             the 15 features (as frozen)
  real+press       + the 4 press inputs
  real+other       + the 6 other-signal inputs
  real+both        + all 10
Each is paired with CUSUM exactly as combine.py (budget pair chosen on TUNE for a total of 2.0 alerts / machine /
day, current alarm step-down). The variant is picked on tune (most new clusters warned before the 1st reject;
ties: excess); --test scores the test slice once for the named variants.

    python sigextra.py                          # tune only -> out/sigextra_tune_all_s0.csv
    python sigextra.py --test real real+press   # + test slice
    python sigextra.py --leadtime               # WP1's early-warning test (real data), today's trees vs + both
"""
import argparse
import itertools
import os
import time

import numpy as np
import pandas as pd

import combine as cb
import detectors as dt
import evaluate as ev
import features as fx
import load
import realtarget as rt

PRESS = ["pr_s", "pr_m", "pr_peer", "pr_inst"]
OTHER = ["o_d_m", "o_abs_d_m", "o_cusum", "o_trend", "o_headroom", "o_near_g"]
WARM_P = 120
TOTAL = 2.0


def press_values(meta):
    """Applied pressure of each meta row's own step (NaN where <= 0)."""
    d = pd.concat([load.load("train"), load.load("test")], ignore_index=True)
    out = np.full(len(meta), np.nan)
    pos = pd.Series(np.arange(len(d)), index=d.unit_key.to_numpy())
    r = pos.reindex(meta.unit_key.to_numpy()).to_numpy()
    have = ~np.isnan(r)
    ri = r[have].astype(np.int64)
    sig = meta.signal.to_numpy()[have]
    p2, p4 = d.press_p2.to_numpy(float), d.press_p4.to_numpy(float)
    out[have] = np.where(sig == "p2", p2[ri], p4[ri])
    out[~(out > 0)] = np.nan
    return out


def press_features(meta, p):
    """The 4 press inputs per meta row, one pass in time order (meta is sorted by testtime)."""
    A = lambda span: 2.0 / (span + 1)
    a30, a100, ab = A(30), A(100), A(1500)
    eq, dv, fxr, sg = (meta[c].to_numpy() for c in ("equipmentid", "deviceid", "fixture", "signal"))
    out = np.full((len(meta), 4), np.nan)
    st, latest = {}, {}                       # stream -> state; (eq, dev, sig) -> {fixture: pr_m}
    for i in range(len(meta)):
        v = p[i]
        if v != v:
            continue
        k = (eq[i], dv[i], fxr[i], sg[i])
        s = st.get(k)
        if s is None:
            s = st[k] = {"buf": [], "base": None}
        if s["base"] is None:
            s["buf"].append(v)
            if len(s["buf"]) >= WARM_P:
                b = np.array(s["buf"])
                s["base"] = float(np.median(b))
                s["sig"] = max(0.5, float(np.median(np.abs(b - s["base"]))) * 1.4826)
                s["s"] = s["m"] = 0.0
                s["inst"] = 0.8
                s["buf"] = None
            continue
        sig = s["sig"]
        r = max(-6.0, min(6.0, (v - s["base"]) / sig))
        s["inst"] += a100 * (abs(r - s["m"]) - s["inst"])
        s["s"] += a30 * (r - s["s"])
        s["m"] += a100 * (r - s["m"])
        if abs(s["m"]) < 0.35:
            s["base"] += ab * (v - s["base"])
        peers = latest.setdefault((eq[i], dv[i], sg[i]), {})
        others = [x for f, x in peers.items() if f != fxr[i]]
        peer = s["m"] - (sum(others) / len(others)) if others else np.nan
        peers[fxr[i]] = s["m"]
        out[i] = (s["s"], s["m"], peer, s["inst"])
    return out


def other_features(meta, F):
    """The other signal's inputs for the same unit (NaN when that row does not exist)."""
    FI = {f: j for j, f in enumerate(fx.FEATS)}
    key = pd.Series(np.arange(len(meta)), index=pd.MultiIndex.from_arrays(
        [meta.unit_key.to_numpy(), meta.signal.to_numpy()]))
    key = key[~key.index.duplicated()]
    other = np.where(meta.signal.to_numpy() == "p2", "p4", "p2")
    j = key.reindex(pd.MultiIndex.from_arrays([meta.unit_key.to_numpy(), other])).to_numpy()
    have = ~np.isnan(j)
    ji = j[have].astype(np.int64)
    out = np.full((len(meta), len(OTHER)), np.nan)
    G = F[ji]
    out[have] = np.c_[G[:, FI["d_m"]], G[:, FI["abs_d_m"]], G[:, FI["cusum"]] * (G[:, FI["toward"]] > 0),
                      G[:, FI["trend"]], G[:, FI["headroom"]], G[:, FI["near_g"]]]
    return out


def extras(meta, F, tag):
    path = os.path.join(load.OUT, f"sigextra_{tag}.parquet")
    if os.path.exists(path):
        X = pd.read_parquet(path)
        return X[PRESS].to_numpy(), X[OTHER].to_numpy()
    t0 = time.time()
    P = press_features(meta, press_values(meta))
    print(f"  press inputs ({time.time() - t0:.0f}s)", flush=True)
    O = other_features(meta, F)
    pd.DataFrame(np.c_[P, O], columns=PRESS + OTHER).to_parquet(path)
    return P, O


def run(test=(), seed=0):
    t0 = time.time()
    meta, F, eps, rj, tag = ev.build(None, seed)
    P, O = extras(meta, F, tag)
    sl, ok = ev.slices(meta)
    fit, tu, te = (sl == "fit") & ok, (sl == "tune") & ok, (sl == "test") & ok
    print(f"[{tag}] press present on {np.isfinite(P[:, 1]).mean():.0%} of rows, other signal on "
          f"{np.isfinite(O[:, 0]).mean():.0%} ({time.time() - t0:.0f}s)", flush=True)
    yr, use = rt.real_labels(meta)
    variants = {"real": None, "real+press": P, "real+other": O, "real+both": np.c_[P, O]}
    clusters = ev.real_clusters(meta)
    btu, sctu = cb.board_for(meta, tu, eps, rj, clusters)
    if test:
        bte, scte = cb.board_for(meta, te, eps, rj, clusters)
    md_tu = sctu.machines * sctu.days
    c_tu = dt.Cusum().scores(F[tu])
    th_c = {b: ev.tune(sctu, c_tu, b, 10 * b, 3) for b in ev.BUDGETS}
    ev_c = {b: sctu.events(c_tu, th_c[b], 3) for b in ev.BUDGETS}
    rows = []
    for name, X in variants.items():
        mdl, npos, n = rt.fit_model(F, yr, use, fit, seed, extra=X)
        s_tu = mdl.scores(rt.cols(F, X, tu))
        ap = rt.average_precision(yr[tu] & use[tu], s_tu)
        th_r = {b: ev.tune(sctu, s_tu, b, 10 * b, 3) for b in ev.BUDGETS}
        ev_r = {b: sctu.events(s_tu, th_r[b], 3) for b in ev.BUDGETS}
        grid = []
        for bc, br in itertools.product(ev.BUDGETS, ev.BUDGETS):
            x, _ = btu.counts(cb.union(ev_c[bc], ev_r[br]))
            grid.append({"bc": bc, "br": br, "alarms_mday": x.alarms.sum() / md_tu, **cb.sb.numbers(x)})
        grid = pd.DataFrame(grid)
        pick = grid[grid.alarms_mday <= TOTAL].sort_values(["new_pre", "excess"], ascending=False).iloc[0]
        bc, br = float(pick.bc), float(pick.br)
        # the trees alone at 1.0 / machine / day, for a view without the pairing
        xa, _ = btu.counts(ev_r[1.0])
        na = cb.sb.numbers(xa)
        r = {"variant": name, "slice": "tune", "budgets": f"c {bc} + r {br}", "real_ap": ap,
             "alarms_mday": round(pick.alarms_mday, 2),
             **{k: round(pick[k], 2) for k in ("new_pre", "new_det", "excess", "new_avoid", "lift")},
             "trees_alone_new_pre": round(na["new_pre"], 1), "trees_alone_excess": round(na["excess"], 1)}
        if X is not None:
          try:
            imp = mdl.model  # HistGradientBoosting has no built-in importance; report split counts
            cnt = np.zeros(F.shape[1] + X.shape[1])
            for it in imp._predictors:
                for tree in it:
                    nd = tree.nodes
                    np.add.at(cnt, nd["feature_idx"][~nd["is_leaf"].astype(bool)], 1)
            names = fx.FEATS + (PRESS if X is P else OTHER if X is O else PRESS + OTHER)
            r["new_input_split_share"] = round(cnt[len(fx.FEATS):].sum() / cnt.sum(), 3)
            r["top_new"] = ", ".join(f"{names[j]} {cnt[j] / cnt.sum():.1%}" for j in
                                     np.argsort(-cnt[len(fx.FEATS):])[:3] + len(fx.FEATS))
          except Exception as e:                       # sklearn internals differ between versions
            r["top_new"] = f"n/a ({type(e).__name__})"
        rows.append(r)
        print(f"  {name}: {r} ({time.time() - t0:.0f}s)", flush=True)
        if name in test:
            c_te = dt.Cusum().scores(F[te])
            s_te = mdl.scores(rt.cols(F, X, te))
            x, sco = bte.counts(cb.union(scte.events(c_te, th_c[bc], 3), scte.events(s_te, th_r[br], 3)))
            nb = cb.sb.with_ranges(x, np.random.default_rng(seed))
            rows.append({"variant": name, "slice": "test", "budgets": r["budgets"],
                         "real_ap": rt.average_precision(yr[te] & use[te], s_te),
                         "alarms_mday": round(x.alarms.sum() / (scte.machines * scte.days), 2),
                         "false_alarms_mday": sco["false_alarms_mday"],
                         **{k: round(v, 2) for k, v in nb.items() if k.split("_")[0] in ("new", "excess", "lift")}})
    out = pd.DataFrame(rows)
    path = os.path.join(load.OUT, f"sigextra_{'test' if test else 'tune'}_{tag}.csv")
    out.to_csv(path, index=False)
    pd.set_option("display.width", 250)
    print(out.set_index(["variant", "slice"]).T.to_string())
    print(f"\nsaved {path} ({time.time() - t0:.0f}s)")
    return out


def leadtime_check(seed=0):
    """WP1's early-warning test (leadtime.py: the floor rule's switch-ons, REAL data, nothing injected) for the
    frozen-style pair with today's trees vs the trees + press + other signal. Thresholds from the tune slice
    at the pair's budgets (CUSUM 1.0 + trees 1.0), as chosen above."""
    import leadtime as lt
    t0 = time.time()
    meta, F, eps, rj, tag = ev.build(None, seed)
    P, O = extras(meta, F, tag)
    sl, ok = ev.slices(meta)
    fit, tu = (sl == "fit") & ok, (sl == "tune") & ok
    yr, use = rt.real_labels(meta)
    _, sctu = cb.board_for(meta, tu, eps, rj, ev.real_clusters(meta))
    th_c = ev.tune(sctu, dt.Cusum().scores(F[tu]), 1.0, 10.0, 3)
    variants = {"real": None, "real+both": np.c_[P, O]}
    fitted = {}
    for name, X in variants.items():
        mdl, _, _ = rt.fit_model(F, yr, use, fit, seed, extra=X)
        fitted[name] = (mdl, ev.tune(sctu, mdl.scores(rt.cols(F, X, tu)), 1.0, 10.0, 3))
        print(f"  {name} fitted and tuned ({time.time() - t0:.0f}s)", flush=True)
    del meta, F, P, O
    p, _ = lt.wp1_spine()
    mdp = p.equipmentid.nunique() * (p.testtime.max() - p.testtime.min()) / pd.Timedelta(days=1)
    rmeta, RF = lt.real_features(None)
    rsl, rok = ev.slices(rmeta)
    rte = (rsl == "test") & rok
    tm, Ft = rmeta[rte].reset_index(drop=True), RF[rte]
    Xt = np.c_[press_features(tm, press_values(tm)), other_features(tm, Ft)]
    groups = dt.key_groups(tm)
    ec = dt.alarm_events_fast(tm, dt.Cusum().scores(Ft), th_c, 3, groups=groups)
    rows = []
    for name, (mdl, th_r) in fitted.items():
        s = mdl.scores(Ft if variants[name] is None else np.c_[Ft, Xt])
        er = dt.alarm_events_fast(tm, s, th_r, 3, groups=groups)
        for what, evs in (("trees alone", er), ("CUSUM OR trees", cb.union(ec, er))):
            al, n = lt.raised(evs, p)
            rows.append({"variant": name, "alerts": what, "alerts_per_machine_day": round(n / mdp, 2),
                         **lt.summary(lt.lead_times(p, al), al)})
    out = pd.DataFrame(rows)
    path = os.path.join(load.OUT, f"sigextra_leadtime_{tag}.csv")
    out.to_csv(path, index=False)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))
    print(f"\nsaved {path} ({time.time() - t0:.0f}s)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="press and the other signal as extra inputs for the real-reject trees")
    ap.add_argument("--test", nargs="*", default=[], help="variants to score on the test slice (after choosing on tune)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--leadtime", action="store_true", help="WP1's early-warning test, today's trees vs + both")
    a = ap.parse_args()
    leadtime_check(a.seed) if a.leadtime else run(a.test, a.seed)
