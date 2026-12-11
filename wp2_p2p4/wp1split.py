"""WP2 on WP1's own split, so the two models are tested on the same weeks in the same way.

WP1 (models/cft_failure_v1): trained 2026-05-01 -> 07-15, calibrated 07-15 -> 07-23, scored 07-23 -> 08-12.
Here the v5b recipe (final.py --budgets 0.5,1.0 --tag v5b) on that split:
  fit    2026-05-01 -> 2026-07-15   the trees (25 inputs, extras.py)
  tune   2026-07-15 -> 2026-07-23   alarm lines at CUSUM 0.5 + trees 1.0 false alarms / machine / day (fixed pair,
                                    as v5b), warning lines at 10 % of readings in warning, clear (1.0, 30)
  test   2026-07-23 -> 2026-08-12   WP1's test split, scored once
for two labels of the trees:
  output   WP2's real-reject label (realtarget.real_labels): P2 / P4 OUTPUT rejects
  wp1      WP1's label: the unit's first test failed with any status WP1 maps to P2 (P2 stream) or P4 (P4 stream)
           (WP1 data/failure/status_mapping.csv, is_p2 / is_p4): output, pressure / fill, unstable, electrical
Each label is tuned on its own board (its own clusters). The test is scored on:
  board    the fair board twice: clusters of output rejects, and clusters of any P2 / P4 failure
  floor    WP1's early-warning test (leadtime.py): the floor rule's switch-ons on WP1's own test file, REAL data,
           nothing injected; WP1's own rows beside them
A unit with no P2 / P4 reading has no row in a WP2 stream, so its failure cannot be seen by either label; the
script prints how many WP1-label failures that leaves out.

    python wp1split.py                 # -> out/wp1split_board.csv, out/wp1split_floor.csv, out/wp1split_<label>.joblib
"""
import argparse
import io
import os
import time
import zipfile

import joblib
import numpy as np
import pandas as pd

import combine as cb
import detectors as dt
import evaluate as ev
import extras as xt
import leadtime as lt
import load
import realtarget as rt
import scoreboard as sb
import warnclear as wc

T_FIT = np.datetime64("2026-07-15")
BUDGETS = {"cusum": 0.5, "trees": 1.0}       # v5b
WARN_SHARE, PERSIST = 0.10, 3
WP1_RAW_ZIP, WP1_MAP = r"D:\wp1.zip", "wp1/data/failure/status_mapping.csv"


def wp1_fail(meta):
    """Per meta row: did this unit's first test fail with a status WP1 counts for this row's signal?"""
    with zipfile.ZipFile(WP1_RAW_ZIP) as z:
        m = pd.read_csv(io.BytesIO(z.read(WP1_MAP)))
    p2 = dict(zip(m.status.astype(str), m.is_p2.astype(bool)))
    p4 = dict(zip(m.status.astype(str), m.is_p4.astype(bool)))
    st = pd.concat([load.read(s, ["serialno", "status"], filters=[("attempt_no", "=", 1)]) for s in ("train", "test")],
                   ignore_index=True)
    st = pd.Series(st.status.astype("string").fillna("").to_numpy(), index=load.unit_keys(st.serialno))
    st = st[~st.index.duplicated()]
    s = st.reindex(meta.unit_key.to_numpy()).fillna("").astype(str).to_numpy()
    unknown = sorted({x for x in s if x not in p2})
    if unknown:
        print(f"  {len(unknown)} statuses not in WP1's mapping (counted as not failed), e.g. {unknown[:3]}", flush=True)
    sig = meta.signal.to_numpy()
    f2 = np.array([p2.get(x, False) for x in s])
    f4 = np.array([p4.get(x, False) for x in s])
    return np.where(sig == "p2", f2, f4)


def labels_from(meta, real):
    """realtarget.real_labels with another definition of a real failure (same QUIET / HORIZON / CLUSTER)."""
    real = (real & (meta.ep.to_numpy() < 0)).astype(np.int64)
    y = np.zeros(len(meta), np.int8)
    use = meta.ep.to_numpy() < 0
    for _, idx in dt.key_groups(meta):
        c = np.r_[0, np.cumsum(real[idx])]
        j = np.arange(len(idx))
        after = c[np.minimum(len(idx), j + 1 + rt.HORIZON)] - c[j + 1]
        before = c[j + 1] - c[np.maximum(0, j + 1 - rt.QUIET)]
        coming = after >= rt.CLUSTER
        y[idx] = coming & (before == 0)
        use[idx] &= ~(coming & (before > 0))
    return y, use


def run(seed=0):
    t0 = time.time()
    assert dt.CLEAR == (1.0, 30), dt.CLEAR
    meta, F, eps, rj, tag = ev.build(None, seed)
    F = xt.full(meta, F, tag)
    ok = meta.band_ok.to_numpy()
    t_test = np.datetime64(load.read("test", ["testtime"]).testtime.min())
    t = meta.testtime.to_numpy()
    fit, tu, te = (t < T_FIT) & ok, (t >= T_FIT) & (t < t_test) & ok, (t >= t_test) & ok
    print(f"[{tag}] fit to {T_FIT}, tune {T_FIT} .. {t_test}, test from {t_test}: "
          f"{fit.sum():,} / {tu.sum():,} / {te.sum():,} rows ({time.time() - t0:.0f}s)", flush=True)

    anyf = wp1_fail(meta)
    real_out = meta.rej.to_numpy() & (meta.ep.to_numpy() < 0)
    real_any = anyf & (meta.ep.to_numpy() < 0)
    print(f"  real failures in WP2's streams: output {real_out.sum():,}, WP1's label {real_any.sum():,} "
          f"(output rejects not counted by WP1: {(real_out & ~real_any).sum():,})", flush=True)
    st = pd.concat([load.read(s, ["status"], filters=[("attempt_no", "=", 1)]) for s in ("train", "test")])
    with zipfile.ZipFile(WP1_RAW_ZIP) as z:
        m = pd.read_csv(io.BytesIO(z.read(WP1_MAP)))
    fail_units = st.status.astype(str).isin(set(m.status[m.is_p2 | m.is_p4].astype(str))).sum()
    seen = len(set(meta.unit_key.to_numpy()[anyf]))
    print(f"  first passes WP1 counts as P2/P4 failures: {fail_units:,}; with a reading in a WP2 stream: {seen:,} "
          f"({100 * seen / max(fail_units, 1):.0f} %)", flush=True)

    metas = {"output": meta, "wp1": meta.assign(rej=anyf)}
    clusters = {k: ev.real_clusters(m) for k, m in metas.items()}
    boards = {k: {"tune": cb.board_for(metas[k], tu, eps, rj, clusters[k]),
                  "test": cb.board_for(metas[k], te, eps, rj, clusters[k])} for k in metas}
    print(f"  boards ready ({time.time() - t0:.0f}s)", flush=True)

    cus_tu, cus_te = dt.Cusum().scores(F[tu]), dt.Cusum().scores(F[te])
    fitted, board_rows = {}, []
    rng = np.random.default_rng(seed)
    for lab in ("output", "wp1"):
        y, use = rt.real_labels(meta) if lab == "output" else labels_from(meta, anyf)
        model, npos, n = rt.fit_model(F, y, use, fit, seed)
        print(f"  [{lab}] trees: {npos:,} positives / {n:,} rows ({time.time() - t0:.0f}s)", flush=True)
        _, sctu = boards[lab]["tune"]
        sig_tu = {"cusum": cus_tu, "trees": model.scores(F[tu])}
        th = {}
        for k, b in BUDGETS.items():
            th[k] = dict(ev.tune(sctu, sig_tu[k], b, 10 * b, PERSIST))
            w = wc.line_for_share(sctu, sig_tu[k], th[k]["alarm"], WARN_SHARE, int(tu.sum()))
            th[k]["warn"] = w if w is not None else th[k]["warn"]
        print(f"  [{lab}] lines on tune: CUSUM {th['cusum']}, trees {th['trees']} ({time.time() - t0:.0f}s)", flush=True)
        fitted[lab] = (model, th)
        joblib.dump({"kind": "pair", "feats": xt.FEATS_ALL, "model": model.model, "cusum": th["cusum"],
                     "trees": th["trees"], "persist": PERSIST, "step_down": dt.STEP_DOWN, "clear": dt.CLEAR,
                     "warn_share": WARN_SHARE, "budgets": BUDGETS, "label": lab, "fit_to": str(T_FIT),
                     "tuned_on": f"{T_FIT} .. {t_test}", "fit_rows": n, "fit_positives": npos},
                    os.path.join(load.OUT, f"wp1split_{lab}.joblib"))

        sig_te = {"cusum": cus_te, "trees": model.scores(F[te])}
        for bk in ("output", "wp1"):
            bte, scte = boards[bk]["test"]
            md = scte.machines * scte.days
            evs = {k: scte.events(sig_te[k], th[k], PERSIST) for k in sig_te}
            for name, e in (("CUSUM OR trees", cb.union(evs["cusum"], evs["trees"])), ("trees alone", evs["trees"]),
                            ("CUSUM alone", evs["cusum"])):
                x, sco = bte.counts(e)
                board_rows.append({"label": lab, "scored_on": bk, "detector": name,
                                   "alarms_mday": round(x.alarms.sum() / md, 3),
                                   "false_alarms_mday": sco["false_alarms_mday"], "new_clusters": int(x.new.sum()),
                                   **{k: (round(v, 1) if isinstance(v, float) else v)
                                      for k, v in sb.with_ranges(x, rng).items()}})
        print(f"  [{lab}] test scored on both boards ({time.time() - t0:.0f}s)", flush=True)
    bd = pd.DataFrame(board_rows)
    bd.to_csv(os.path.join(load.OUT, "wp1split_board.csv"), index=False)
    del metas, boards

    # WP1's own early-warning test on the real data (nothing injected)
    p, levels = lt.wp1_spine()
    mdp = p.equipmentid.nunique() * (p.testtime.max() - p.testtime.min()) / pd.Timedelta(days=1)
    rmeta, RF = lt.real_features(None)
    rt_ = rmeta.testtime.to_numpy()
    warm = (rt_ >= T_FIT) & rmeta.band_ok.to_numpy()           # extras warm up over the tune week
    wm, WF = rmeta[warm].reset_index(drop=True), RF[warm]
    d = pd.concat([load.load("train"), load.load("test")], ignore_index=True)
    X = xt.offline(wm, WF, xt.press_for(wm, d))
    del d
    keep = wm.testtime.to_numpy() >= t_test
    tm, Ft = wm[keep].reset_index(drop=True), np.c_[WF, X][keep]
    groups = dt.key_groups(tm)
    print(f"  real test rows: {len(tm):,} ({time.time() - t0:.0f}s)", flush=True)
    rows = []

    def add(name, setting, alert, n_alerts, mode):
        rows.append({"detector": name, "setting": setting, "alert": mode,
                     "alerts_per_machine_day": round(n_alerts / mdp, 2), **lt.summary(lt.lead_times(p, alert), alert)})

    risk = p.risk.to_numpy(dtype=float)
    for a, thr in sorted(levels.items()):
        al = risk >= thr
        add("WP1", f"alert level {a * 100:g}% (risk {thr:.1%}+)", al, int(al.sum()), "flagged unit")
    for thr in lt.WP1_RUN_LINES:
        al = lt.flag_runs(p, risk >= thr)
        add("WP1", f"risk {thr:.1%}+", al, int(al.sum()), "alert raised")
    cus = dt.Cusum().scores(Ft)
    for lab, (model, th) in fitted.items():
        ec = dt.alarm_events_fast(tm, cus, th["cusum"], PERSIST, groups=groups)
        er = dt.alarm_events_fast(tm, model.scores(Ft), th["trees"], PERSIST, groups=groups)
        for name, e in ((f"WP2 [{lab}] CUSUM OR trees", cb.union(ec, er)), (f"WP2 [{lab}] trees alone", er)):
            al, n = lt.raised(e, p)
            add(name, "v5b recipe, WP1 split", al, n, "alarm raised")
    fl = pd.DataFrame(rows)
    fl.to_csv(os.path.join(load.OUT, "wp1split_floor.csv"), index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["label", "scored_on", "detector", "alarms_mday", "false_alarms_mday", "new_clusters", "new_pre",
            "new_pre_lo", "new_pre_hi", "new_det", "excess", "lift", "new_avoid"]
    print("\nfair board, test slice (scored once):\n" + bd[cols].to_string(index=False))
    print("\nWP1's floor-rule test (real data):\n" + fl.to_string(index=False))
    print(f"\nsaved out/wp1split_board.csv, out/wp1split_floor.csv, out/wp1split_<label>.joblib ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="WP2 (v5b recipe) on WP1's split, WP2's label and WP1's label")
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args().seed)
