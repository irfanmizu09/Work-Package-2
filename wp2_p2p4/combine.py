"""CUSUM OR the real-reject trees (realtarget.py "real"), as one alarm channel, scored on the fair board.

CUSUM's alarms are followed by about twice the normal real rejects but come late; the real-reject trees warn
before the first reject on more new clusters but point less sharply. Here either one raises an alarm.

How the pair is chosen (the test slice is not looked at): for each TOTAL false-alarm budget T, every pair of
budgets (CUSUM b_c, trees b_r) from evaluate.BUDGETS is run on the TUNE slice; among the pairs whose combined
alarms stay within T per machine per day, the one that warns before the first reject on the most new real clusters
wins (ties: more excess rejects). Then the test slice is scored once for the chosen pair, next to CUSUM alone and
the trees alone tuned to the same T.

    python combine.py                          # all machines
"""
import argparse
import itertools
import os
import time

import numpy as np
import pandas as pd

import detectors as dt
import evaluate as ev
import load
import real_check as rc
import realtarget as rt
import scoreboard as sb

TOTALS = (0.5, 1.0, 2.0)


def union(*evs):
    return pd.concat(evs, ignore_index=True).sort_values("testtime", kind="stable").reset_index(drop=True)


def board_for(meta, rows, eps, rj, clusters, typed=None):
    tm = meta[rows].reset_index(drop=True)
    sc = ev.Scorer(tm, eps, rj, clusters)
    st = rc.Streams(tm)
    cl = typed(tm, st, sc) if typed else sc.clusters.assign(kind="-")
    have = {k for k, _ in st.groups}                     # streams band_ok removed have no rows to score
    cl = cl[[k in have for k in zip(cl.equipmentid, cl.deviceid, cl.fixture, cl.signal)]].reset_index(drop=True)
    return sb.Board(tm, st, sc, cl, rc.injected_windows(sc.eps)), sc


def run(machines=None, seed=0):
    t0 = time.time()
    meta, F, eps, rj, tag = ev.build(machines, seed)
    sl, ok = ev.slices(meta)
    fit, tu, te = (sl == "fit") & ok, (sl == "tune") & ok, (sl == "test") & ok
    yr, use = rt.real_labels(meta)
    model, npos, n = rt.fit_model(F, yr, use, fit, seed)
    print(f"[{tag}] real-reject trees: {npos:,} positives / {n:,} rows ({time.time() - t0:.0f}s)", flush=True)
    clusters = ev.real_clusters(meta)
    btu, sctu = board_for(meta, tu, eps, rj, clusters)
    bte, scte = board_for(meta, te, eps, rj, clusters,
                          typed=lambda tm, st, sc: rc.type_clusters(tm, st, sc.clusters, rc.statuses(machines)))
    sig = {"cusum": (dt.Cusum().scores(F[tu]), dt.Cusum().scores(F[te])),
           "real": (model.scores(F[tu]), model.scores(F[te]))}
    thr = {(k, b): ev.tune(sctu, sig[k][0], b, 10 * b, 3) for k in sig for b in ev.BUDGETS}
    print(f"  thresholds tuned on tune ({time.time() - t0:.0f}s)", flush=True)

    # tune: every pair, its combined alarm rate and how early it warns on new clusters
    md_tu = sctu.machines * sctu.days
    ev_tu = {(k, b): sctu.events(sig[k][0], thr[(k, b)], 3) for k in sig for b in ev.BUDGETS}
    grid = []
    for bc, br in itertools.product(ev.BUDGETS, ev.BUDGETS):
        x, _ = btu.counts(union(ev_tu[("cusum", bc)], ev_tu[("real", br)]))
        n_ = sb.numbers(x)
        grid.append({"cusum_budget": bc, "real_budget": br, "alarms_mday": x.alarms.sum() / md_tu,
                     "new_pre": n_["new_pre"], "excess": n_["excess"], "new": int(x.new.sum())})
    grid = pd.DataFrame(grid)
    grid.to_csv(os.path.join(load.OUT, f"combine_tune_{tag}.csv"), index=False)
    print(f"  tune slice: {int(grid.new.iloc[0])} new clusters ({time.time() - t0:.0f}s)", flush=True)

    md = scte.machines * scte.days
    rng = np.random.default_rng(seed)
    rows = []

    def score(name, setting, evs):
        x, sco = bte.counts(evs)
        rows.append({"detector": name, "setting": setting, "alarms_mday": round(x.alarms.sum() / md, 3),
                     "false_alarms_mday": sco["false_alarms_mday"],
                     "injected_detected_pct": sco.get("all_detected_pct"), **sb.with_ranges(x, rng)})

    for T in TOTALS:
        ok_ = grid[grid.alarms_mday <= T]
        pick = ok_.sort_values(["new_pre", "excess"], ascending=False).iloc[0] if len(ok_) else \
            grid.sort_values("alarms_mday").iloc[0]
        bc, br = float(pick.cusum_budget), float(pick.real_budget)
        print(f"  total {T}: chose CUSUM {bc} + real trees {br} on tune (tune: {pick.alarms_mday:.2f} alarms/m/day, "
              f"new before 1st {pick.new_pre:.0f}%)", flush=True)
        ev_c = scte.events(sig["cusum"][1], thr[("cusum", bc)], 3)
        ev_r = scte.events(sig["real"][1], thr[("real", br)], 3)
        score("cusum OR real", f"total {T} (c {bc} + r {br})", union(ev_c, ev_r))
        score("cusum", f"budget {T}", scte.events(sig["cusum"][1], thr[("cusum", T)], 3))
        score("real", f"budget {T}", scte.events(sig["real"][1], thr[("real", T)], 3))

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(load.OUT, f"combine_{tag}.csv"), index=False)
    sb.show(out.assign(actions_mweek=np.nan), bte.cl, bte)
    print(f"\nsaved out/combine_{tag}.csv and out/combine_tune_{tag}.csv ({time.time() - t0:.0f}s)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="CUSUM OR the real-reject trees, scored on the fair board")
    ap.add_argument("--machines", default="", help="comma list; '' = all machines")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run([int(m) for m in a.machines.split(",")] if a.machines else None, a.seed)
