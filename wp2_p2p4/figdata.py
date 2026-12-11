"""Numbers behind the WP2 figures (figures.py draws them): v5 and v4 replayed on the REAL data of
2026-07-23 -> 2026-08-12, the weeks WP1's evaluation figures use. Nothing injected.

v5 / v4's trees were fitted up to 2026-07-23 and never saw these weeks, but both models' lines and budget pair
were set on them (final.py), so this is the tuning period, NOT a held-out test. Said on every figure.

Writes out/figdata/ (no serial numbers, no per-unit rows):
  lead_<model>.csv        one row per floor-rule spell (WP1's test, leadtime.py): units / hours the alarm came first
  leadsum.csv             WP1's and WP2's summary rows of that test, with alerts per machine per day
  fixtures.parquet        per reading on the 3 fixtures with the most real P2/P4 rejects: time, stream, both scores
                          over their alarm line, reject flag
  events.parquet          v5's warning / alarm changes on those fixtures
  machines.csv            per machine: readings, real rejects, v5 alarms raised, spells and how many v5 alarmed first

    python figdata.py
"""
import os
import time

import joblib
import numpy as np
import pandas as pd

import combine as cb
import detectors as dt
import evaluate as ev
import extras as xt
import leadtime as lt
import load

OUT = os.path.join(load.OUT, "figdata")
MODELS = {"v5": ("model_pair_final_s0.joblib", (1.0, 30)), "v4": ("model_pair_final_s0_v4.joblib", (0.8, 60)),
          "v5b": ("model_pair_final_s0_v5b.joblib", (1.0, 30))}


def run():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    meta, F = lt.real_features(None)
    sl, ok = ev.slices(meta)
    te = (sl == "test") & ok
    tm, Ft = meta[te].reset_index(drop=True), F[te]
    xp = os.path.join(OUT, "extras_real_test.parquet")
    if os.path.exists(xp):
        X = pd.read_parquet(xp).to_numpy()
    else:
        d = load.load("test")
        X = xt.offline(tm, Ft, xt.press_for(tm, d))
        pd.DataFrame(X, columns=xt.EXTRA).to_parquet(xp)
        del d
    del meta, F
    print(f"real rows {tm.testtime.min():%Y-%m-%d} .. {tm.testtime.max():%Y-%m-%d}: {len(tm):,}, extras ready "
          f"({time.time() - t0:.0f}s)", flush=True)
    groups = dt.key_groups(tm)
    p, _ = lt.wp1_spine()
    mdp = p.equipmentid.nunique() * (p.testtime.max() - p.testtime.min()) / pd.Timedelta(days=1)

    keep, sums, ev5, sc5 = dt.CLEAR, [], None, None
    try:
        for name, (fn, clear) in MODELS.items():
            art = joblib.load(os.path.join(load.OUT, fn))
            dt.CLEAR = tuple(art.get("clear", clear))
            sc = {"cusum": dt.Cusum().scores(Ft), "trees": dt.Trained(art["model"]).scores(np.c_[Ft, X])}
            evs = {k: dt.alarm_events_fast(tm, sc[k], art[k], art["persist"], groups=groups) for k in sc}
            for k in evs:
                evs[k]["channel"] = k
            e = cb.union(evs["cusum"], evs["trees"])
            al, n = lt.raised(e, p)
            rows = lt.lead_times(p, al)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, f"lead_{name}.csv"), index=False)
            sums.append({"detector": f"WP2 {name}", "setting": f"CUSUM {art['budgets']['cusum']} + trees "
                         f"{art['budgets']['trees']}", "alert": "alarm raised",
                         "alerts_per_machine_day": round(n / mdp, 2), **lt.summary(rows, al)})
            print(f"  {name}: {sums[-1]} ({time.time() - t0:.0f}s)", flush=True)
            if name == "v5":
                ev5, sc5, art5, al5 = e, sc, art, al
    finally:
        dt.CLEAR = keep
    old = pd.read_csv(os.path.join(load.OUT, "leadtime_all.csv"))
    pd.concat([old[old.detector == "WP1"], pd.DataFrame(sums)]).to_csv(os.path.join(OUT, "leadsum.csv"), index=False)

    # the 3 fixtures with the most real rejects (machine + fixture position, all products and both signals)
    rej = tm.rej.to_numpy().astype(bool)
    top = (tm[rej].groupby(["equipmentid", "fixture"]).size().sort_values(ascending=False).head(3))
    parts = []
    for (eq, fxn), nrej in top.items():
        m = (tm.equipmentid == eq).to_numpy() & (tm.fixture == fxn).to_numpy()
        parts.append(pd.DataFrame({
            "equipmentid": eq, "fixture": fxn, "testtime": tm.testtime[m].to_numpy(),
            "signal": tm.signal[m].to_numpy(), "deviceid": tm.deviceid[m].to_numpy(),
            "cusum": sc5["cusum"][m] / art5["cusum"]["alarm"], "trees": sc5["trees"][m] / art5["trees"]["alarm"],
            "rej": rej[m]}))
    pd.concat(parts).to_parquet(os.path.join(OUT, "fixtures.parquet"))
    keyset = set(map(tuple, top.index))
    e = ev5[[ (int(a), int(b)) in keyset for a, b in zip(ev5.equipmentid, ev5.fixture)]]
    e.drop(columns=[c for c in e.columns if c in ("unit_key", "serial")]).to_parquet(os.path.join(OUT, "events.parquet"))
    lines = {k: {"warn_over_alarm": art5[k]["warn"] / art5[k]["alarm"]} for k in ("cusum", "trees")}
    pd.DataFrame(lines).to_csv(os.path.join(OUT, "lines_v5.csv"))

    # per machine
    days = (tm.testtime.max() - tm.testtime.min()) / pd.Timedelta(days=1)
    up = ev5[ev5["to"] == "alarm"]
    l5 = pd.DataFrame(lt.lead_times(p, al5))
    mrows = []
    for eq, g in tm.groupby("equipmentid"):
        s = l5[l5.machine == eq] if len(l5) else l5
        mrows.append({"machine": int(eq), "readings": len(g), "rejects": int(g.rej.sum()),
                      "alarms_per_day": round((up.equipmentid.astype(int) == int(eq)).sum() / days, 2),
                      "spells": len(s), "alarm_first": int((s.lead.fillna(-1) > 0).sum()) if len(s) else 0})
    pd.DataFrame(mrows).sort_values("rejects", ascending=False).to_csv(os.path.join(OUT, "machines.csv"), index=False)
    print(f"saved {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    run()
