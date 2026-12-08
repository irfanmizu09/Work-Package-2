"""LotID check: how much of what WP2 calls fixture drift is really a new lot of parts?

WP2's data (WP1's data/explain) has no LotID; WP1's raw export (AI_Data_Collection.rpt, inside wp1.zip) has it.
Step 1 pulls (unit, test time, machine, fixture, lot) out of the raw export, serial numbers hashed with WP2's salt
on the way (load.unit_keys), cached in out/lots.parquet (git-ignored; no serials).

Step 2 joins the lot onto WP2's real replay (features.replay of the real data, nothing injected; leadtime.py's
cache) and asks, per stream (machine, product, fixture, signal):
  A  how often does the lot change, and do the fixtures of a machine change lot together?
  B  does the reading jump at a lot change? Mean reading of the 50 units after a change minus the 50 before,
     |step| in % tol, against the same at random points of the same streams (chance). Also for the residual WP2
     actually watches (reading - fixture centre - machine-wide move): if the reading jumps but the residual does
     not, WP2 already absorbs lot changes.
  C  do WP2's alarms bunch up after lot changes? Share of alarms raised within 20 units after a lot change on
     their stream, against the share of all stream units that lie in such a window (what chance would give).
     Enrichment = the two divided. For CUSUM, the real-reject trees and the frozen pair (thresholds as
     combine.py, seed 0), test slice.

    python lotcheck.py                  # -> out/lotcheck_all.csv
"""
import argparse
import io
import os
import time
import zipfile

import numpy as np
import pandas as pd

import combine as cb
import detectors as dt
import evaluate as ev
import leadtime as lt
import load

RAW_ZIP, RAW_MEMBER = r"D:\wp1.zip", "wp1/data/raw/AI_Data_Collection.rpt"
WIN, AFTER = 50, 20
RNG = np.random.default_rng(0)


# ------------------------------------------------------------------ step 1: lots out of the raw export
def lots(path=RAW_ZIP, refresh=False):
    fp = os.path.join(load.OUT, "lots.parquet")
    if os.path.exists(fp) and not refresh:
        return pd.read_parquet(fp)
    t0 = time.time()
    with zipfile.ZipFile(path) as z:
        f = io.TextIOWrapper(z.open(RAW_MEMBER), encoding="utf-8-sig", errors="replace")
        head, dash = f.readline(), f.readline()
        spans, i = {}, 0
        for part in dash.rstrip("\n").split(" "):
            if part:
                spans[head[i:i + len(part)].strip()] = (i, i + len(part))
            i += len(part) + 1
        cut = {k: slice(*spans[k]) for k in ("SerialNo", "LotID", "EquipmentID", "TestTime", "Fixture")}
        t_at = spans["TestTime"][0]
        cols = {k: [] for k in cut}
        for ln in f:
            if ln[t_at:t_at + 2] != "20":          # continuation of a wrapped row, or the footer
                continue
            for k, s in cut.items():
                cols[k].append(ln[s].strip())
    d = pd.DataFrame(cols)
    print(f"  read {len(d):,} raw rows ({time.time() - t0:.0f}s)", flush=True)
    out = pd.DataFrame({"unit_key": load.unit_keys(d.SerialNo),
                        "testtime": pd.to_datetime(d.TestTime, errors="coerce"),
                        "equipmentid": pd.to_numeric(d.EquipmentID, errors="coerce"),
                        "fixture": pd.to_numeric(d.Fixture, errors="coerce"),
                        "lotid": d.LotID.replace("", pd.NA)})
    out.to_parquet(fp)
    print(f"  cached {fp} ({time.time() - t0:.0f}s)", flush=True)
    return out


# ------------------------------------------------------------------ step 2
def attach(meta, lt_):
    """Lot per meta row: the raw row of the same unit at the same test time (first pass)."""
    k = lt_.dropna(subset=["testtime"]).drop_duplicates(["unit_key", "testtime"])
    m = meta[["unit_key", "testtime"]].merge(k[["unit_key", "testtime", "lotid"]], on=["unit_key", "testtime"],
                                             how="left")
    return m.lotid.to_numpy()


def changes(lot):
    """Positions where the lot differs from the previous unit's lot (both known)."""
    prev = np.r_[[None], lot[:-1]]
    ok = pd.notna(lot) & pd.notna(prev)
    return np.flatnonzero(ok & (lot != prev))


def steps(x, pos):
    """mean(x[p:p+WIN]) - mean(x[p-WIN:p]) at each position with WIN units both sides."""
    c = np.r_[0, np.cumsum(x)]
    pos = pos[(pos >= WIN) & (pos + WIN <= len(x))]
    return (c[pos + WIN] - c[pos]) / WIN - (c[pos] - c[pos - WIN]) / WIN


def run():
    t0 = time.time()
    L = lots()
    print(f"lots: {L.lotid.notna().mean():.1%} of raw rows have a LotID, {L.lotid.nunique():,} lots", flush=True)
    meta, F = lt.real_features(None)
    sl, ok = ev.slices(meta)
    meta["lot"] = attach(meta, L)
    print(f"  WP2 rows with a lot: {pd.notna(meta.lot).mean():.1%} ({time.time() - t0:.0f}s)", flush=True)
    rows = []

    # A: how often, and machine-wide?
    groups = dt.key_groups(meta)
    n_ch, run_len, interleave = 0, [], 0
    lot_arr = meta.lot.to_numpy(object)
    for _, idx in groups:
        lo = lot_arr[idx]
        ch = changes(lo)
        n_ch += len(ch)
        if len(ch):
            run_len += list(np.diff(np.r_[0, ch, len(lo)]))
            seen = set()
            for p in ch:                                   # a lot coming back after another one = interleaved
                interleave += lo[p] in seen
                seen.add(lo[p - 1])
    days = (meta.testtime.max() - meta.testtime.min()) / pd.Timedelta(days=1)
    print(f"\nA  {n_ch:,} lot changes on {len(groups):,} streams over {days:.0f} days "
          f"({n_ch / len(groups) / days:.2f} per stream per day); median run {np.median(run_len):.0f} units; "
          f"{interleave / max(1, n_ch):.0%} of changes go back to a lot seen before on that stream", flush=True)
    # machine-wide: for each machine + device, the lot sequence of its fixtures — do they switch within an hour?
    mt = meta.drop_duplicates(["unit_key", "testtime"])
    sync = []
    for (m, dv), g in mt.groupby(["equipmentid", "deviceid"], sort=False):
        g = g.sort_values("testtime")
        lo = g.lot.to_numpy(object)
        first = g.groupby("lot", sort=False).testtime.min()          # when each lot first appears on the machine
        for fx_, gf in g.groupby("fixture", sort=False):
            ff = gf.groupby("lot", sort=False).testtime.min()
            both = first.index.intersection(ff.index)
            sync += list(((ff[both] - first[both]) / pd.Timedelta(hours=1)).to_numpy())
    sync = np.array(sync)
    print(f"   a new lot reaches each fixture of the machine within 1 h of the first fixture: "
          f"{np.mean(sync <= 1):.0%} (median {np.median(sync):.2f} h)", flush=True)
    rows.append({"check": "A", "lot_changes": n_ch, "streams": len(groups), "per_stream_day": n_ch / len(groups) / days,
                 "median_run_units": float(np.median(run_len)), "interleaved_pct": 100 * interleave / max(1, n_ch),
                 "fixtures_within_1h_pct": 100 * float(np.mean(sync <= 1))})

    # B: steps at lot changes vs random points
    v = meta.v.to_numpy(float)
    res = v - meta.base.to_numpy(float) - np.nan_to_num(meta.machine_move.to_numpy(float))
    sb_v, sb_r, rn_v, rn_r = [], [], [], []
    for _, idx in groups:
        if len(idx) < 3 * WIN:
            continue
        ch = changes(lot_arr[idx])
        ch = ch[(ch >= WIN) & (ch + WIN <= len(idx))]
        if not len(ch):
            continue
        rnd = RNG.integers(WIN, len(idx) - WIN, size=len(ch))
        xv, xr = v[idx], np.nan_to_num(res[idx])
        sb_v += list(steps(xv, ch)); sb_r += list(steps(xr, ch))
        rn_v += list(steps(xv, rnd)); rn_r += list(steps(xr, rnd))
    q = lambda a: np.percentile(np.abs(a), [50, 90]).round(1)
    print(f"\nB  |step| over {WIN} units, % tol (median, 90th pct), {len(sb_v):,} lot changes vs as many random points:")
    print(f"   reading   at lot change {q(sb_v)}   random {q(rn_v)}")
    print(f"   residual  at lot change {q(sb_r)}   random {q(rn_r)}   (what WP2 watches)", flush=True)
    for nm, a, b in (("reading", sb_v, rn_v), ("residual", sb_r, rn_r)):
        rows.append({"check": f"B {nm}", "n": len(a), "lot_median": q(a)[0], "lot_p90": q(a)[1],
                     "random_median": q(b)[0], "random_p90": q(b)[1],
                     "big_steps_lot_pct": 100 * float(np.mean(np.abs(a) > 10)),
                     "big_steps_random_pct": 100 * float(np.mean(np.abs(b) > 10))})
    print(f"   steps over 10 % tol: reading {rows[-2]['big_steps_lot_pct']:.1f}% vs {rows[-2]['big_steps_random_pct']:.1f}% "
          f"random; residual {rows[-1]['big_steps_lot_pct']:.1f}% vs {rows[-1]['big_steps_random_pct']:.1f}%", flush=True)

    # C: alarms after lot changes, test slice
    te = (sl == "test") & ok
    tm, Ft = meta[te].reset_index(drop=True), F[te]
    tg = dt.key_groups(tm)
    after = np.zeros(len(tm), bool)                 # unit lies within AFTER units after a lot change on its stream
    tlot = tm.lot.to_numpy(object)
    for _, idx in tg:
        for p in changes(tlot[idx]):
            after[idx[p:p + AFTER]] = True
    model, thr = lt.seed0_detectors(None, 0)
    sig = {"cusum": dt.Cusum().scores(Ft), "real": model.scores(Ft)}
    evs = lambda k, b: dt.alarm_events_fast(tm, sig[k], thr[(k, b)], 3, groups=tg)
    chance = float(after.mean())
    print(f"\nC  test slice: {chance:.1%} of stream units lie within {AFTER} units after a lot change (chance share)")
    pairs = lt.combine_pairs(0)
    for name, e in (("CUSUM budget 1.0", evs("cusum", 1.0)), ("trees budget 1.0", evs("real", 1.0)),
                    ("frozen pair (total 2.0)", cb.union(evs("cusum", pairs[2.0][0]), evs("real", pairs[2.0][1])))):
        up = e[e["to"].isin(["warning", "alarm"]) & (e["from"] == "ok")]
        share = float(after[up.row.to_numpy()].mean()) if len(up) else np.nan
        print(f"   {name:<24} {len(up):5,} alerts raised, {share:5.1%} within {AFTER} units after a lot change "
              f"-> {share / chance:.2f}x chance", flush=True)
        rows.append({"check": f"C {name}", "alerts": len(up), "after_lot_pct": 100 * share,
                     "chance_pct": 100 * chance, "enrichment": share / chance})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(load.OUT, "lotcheck_all.csv"), index=False)
    print(f"\nsaved out/lotcheck_all.csv ({time.time() - t0:.0f}s)")
    return out


if __name__ == "__main__":
    argparse.ArgumentParser(description="how much of WP2's fixture drift is a lot change?").parse_args()
    run()
