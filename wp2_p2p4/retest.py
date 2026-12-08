"""Retest label: which P2/P4 output rejects were the fixture's fault, not the part's?

A unit rejected on its first test is often tested again (attempt_no 2, 3, ...). If the retest PASSES, the part
was fine and the reject came from the fixture or the test: exactly what WP2 should warn about. If the retest
fails the same signal again, the part is probably bad. WP2's data (WP1's data/explain) already holds the retests;
the drift pipeline uses first passes only, so they were never looked at.

  python retest.py                  # describe: how many rejects are retested, where, and what the retest says
  python retest.py --train          # step 2: real-reject trees on retest-confirmed fixture rejects, both exams
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import detectors as dt
import load

COLS = load.COLUMNS + ["attempt_no"]


def table(refresh=False):
    """One row per first-pass P2/P4 output reject, with what its next test said. Cached in out/retests.parquet
    (salted unit keys, no serials)."""
    fp = os.path.join(load.OUT, "retests.parquet")
    if os.path.exists(fp) and not refresh:
        return pd.read_parquet(fp)
    t0 = time.time()
    d = pd.concat([load.read(s, COLS) for s in ("train", "test")], ignore_index=True)
    p = load.prepare(d)
    p["attempt_no"] = d.attempt_no.to_numpy()
    p = p.sort_values(["unit_key", "testtime", "attempt_no"], kind="stable").reset_index(drop=True)
    first = p[p.attempt_no == 1]
    rej = first[(first.fail_p2 == 1) | (first.fail_p4 == 1)]
    nxt = p[p.attempt_no > 1].drop_duplicates("unit_key")            # the first retest of each unit
    m = rej.merge(nxt[["unit_key", "testtime", "equipmentid", "fixture", "failed", "fail_p2", "fail_p4",
                       "status_cat"]], on="unit_key", how="left", suffixes=("", "_re"))
    out = pd.DataFrame({
        "unit_key": m.unit_key, "testtime": m.testtime, "equipmentid": m.equipmentid, "deviceid": m.deviceid,
        "fixture": m.fixture, "signal": np.where(m.fail_p2 == 1, "p2", "p4"),
        "retested": m.testtime_re.notna(),
        "hours_to_retest": (m.testtime_re - m.testtime) / pd.Timedelta(hours=1),
        "same_machine": m.equipmentid_re == m.equipmentid,
        "same_fixture": (m.equipmentid_re == m.equipmentid) & (m.fixture_re == m.fixture),
        "retest_passed": m.failed_re == 0,
        "retest_same_fail": np.where(m.fail_p2 == 1, m.fail_p2_re == 1, m.fail_p4_re == 1),
        "retest_status": m.status_cat_re})
    out.to_parquet(fp)
    print(f"  {len(p):,} tests read, {len(out):,} first-pass P2/P4 output rejects ({time.time() - t0:.0f}s)", flush=True)
    return out


def verdict(r):
    """fixture = retest passed; part = retest failed the same signal again; other = retest failed otherwise;
    unknown = not retested."""
    return np.select([~r.retested, r.retest_passed, r.retest_same_fail], ["unknown", "fixture", "part"], "other")


def describe():
    r = table()
    r["verdict"] = verdict(r)
    n = len(r)
    print(f"\n{n:,} first-pass P2/P4 output rejects (May 1 - Aug 12)")
    print(f"  retested: {r.retested.mean():.1%}; median {r.hours_to_retest.median():.1f} h later")
    rr = r[r.retested]
    print(f"  of the retested: same fixture {rr.same_fixture.mean():.1%}, same machine other fixture "
          f"{(rr.same_machine & ~rr.same_fixture).mean():.1%}, other machine {(~rr.same_machine).mean():.1%}")
    print("\n  what the retest said (share of retested):")
    for v, k in (("fixture", "passed  -> the part was fine: a fixture / test reject"),
                 ("part", "failed the same signal again -> likely a bad part"),
                 ("other", "failed something else")):
        print(f"    {(rr.pipe(verdict) == v).mean():6.1%}  {k}")
    print("\n  retest passed, by where it was retested:")
    for nm, m in (("same fixture", rr.same_fixture), ("same machine, other fixture", rr.same_machine & ~rr.same_fixture),
                  ("other machine", ~rr.same_machine)):
        if m.any():
            print(f"    {nm:<28} {rr.retest_passed[m].mean():6.1%} of {int(m.sum()):,}")
    print("\n  by signal:")
    for s in ("p2", "p4"):
        x = r[r.signal == s]
        print(f"    {s.upper()}: {len(x):,} rejects, {x.retested.mean():.0%} retested, "
              f"{(verdict(x) == 'fixture').sum() / max(1, x.retested.sum()):.0%} of those passed")
    # inside clusters vs isolated: is a reject in a bunch more often the fixture's fault?
    r = r.sort_values("testtime")
    r["bunch"] = 0
    for _, g in r.groupby(["equipmentid", "deviceid", "fixture", "signal"], sort=False):
        t = g.testtime.to_numpy()
        near = np.array([((np.abs(t - x) / np.timedelta64(1, "h")) <= 6).sum() - 1 for x in t])
        r.loc[g.index, "bunch"] = near
    rr = r[r.retested]
    print("\n  retest passed, by how many other rejects the same stream had within 6 h:")
    for lo, hi, nm in ((0, 0, "none (isolated)"), (1, 2, "1-2"), (3, 10 ** 9, "3+ (a cluster)")):
        m = rr.bunch.between(lo, hi)
        if m.any():
            print(f"    {nm:<16} {rr.retest_passed[m].mean():6.1%} of {int(m.sum()):,}")
    r.drop(columns="bunch").assign(verdict=verdict(r)).groupby(["signal", "verdict"]).size().rename("n") \
        .reset_index().to_csv(os.path.join(load.OUT, "retest_summary.csv"), index=False)
    print("\nsaved out/retest_summary.csv")


# ------------------------------------------------------------------ step 2: train on it
def meta_verdict(meta):
    """Verdict per meta row: the retest verdict of that unit's reject on that signal; "" for rows that are not a
    real first-pass reject (injected rejects included: they have no retest)."""
    r = table()
    r = r.assign(verdict=verdict(r))[["unit_key", "signal", "verdict"]].drop_duplicates(["unit_key", "signal"])
    v = meta[["unit_key", "signal"]].merge(r, on=["unit_key", "signal"], how="left").verdict.fillna("").to_numpy()
    real = meta.rej.to_numpy() & (meta.ep.to_numpy() < 0)
    return np.where(real, v, "")


def labels(meta, counted):
    """As realtarget.real_labels, but only the `counted` rejects make a cluster: label 1 = no real reject of any
    kind in the previous QUIET units AND at least CLUSTER counted rejects in the next HORIZON units. Rows with
    a cluster of ANY rejects coming but rejects just before are left out (chronic), as before."""
    import realtarget as rt
    anyrej = (meta.rej.to_numpy() & (meta.ep.to_numpy() < 0)).astype(np.int64)
    cnt = counted.astype(np.int64)
    y = np.zeros(len(meta), np.int8)
    use = meta.ep.to_numpy() < 0
    for _, idx in dt.key_groups(meta):
        ca, cc = np.r_[0, np.cumsum(anyrej[idx])], np.r_[0, np.cumsum(cnt[idx])]
        j = np.arange(len(idx))
        hi = np.minimum(len(idx), j + 1 + rt.HORIZON)
        before = ca[j + 1] - ca[np.maximum(0, j + 1 - rt.QUIET)]
        y[idx] = ((cc[hi] - cc[j + 1]) >= rt.CLUSTER) & (before == 0)
        use[idx] &= ~(((ca[hi] - ca[j + 1]) >= rt.CLUSTER) & (before > 0))
    return y, use


def train(seed=0):
    import combine as cb
    import evaluate as ev
    import leadtime as lt
    import realtarget as rt
    import wp1inputs as wi
    t0 = time.time()
    meta, F, eps, rj, tag = ev.build(None, seed)
    sl, ok = ev.slices(meta)
    fitm, tu, te = (sl == "fit") & ok, (sl == "tune") & ok, (sl == "test") & ok
    vd = meta_verdict(meta)
    variants = {"real": rt.real_labels(meta),
                "real, bad parts out": labels(meta, (vd != "") & (vd != "part")),
                "real, retest passed": labels(meta, vd == "fixture")}
    models = {}
    for name, (y, use) in variants.items():
        models[name] = (wi.fit(F, None, y, use, fitm, seed, 0), y, use)
        print(f"  {name}: {int(y[fitm & use].sum()):,} positive rows in fit ({time.time() - t0:.0f}s)", flush=True)

    clusters = ev.real_clusters(meta)
    _, sctu = cb.board_for(meta, tu, eps, rj, clusters)
    bte, scte = cb.board_for(meta, te, eps, rj, clusters)
    md = scte.machines * scte.days
    rng = np.random.default_rng(seed)
    yref, uref = variants["real, retest passed"]
    thr, rows = {}, []
    for name, (mdl, y, use) in models.items():
        s_tu, s_te = mdl.scores(F[tu]), mdl.scores(F[te])
        ap_own = rt.average_precision(y[te] & use[te], s_te)
        ap_fx = rt.average_precision(yref[te] & uref[te], s_te)       # all judged on the retest-passed label too
        for b in wi.BUDGETS:
            thr[(name, b)] = th = ev.tune(sctu, s_tu, b, 10 * b, 3)
            rows.append({**rt.score_row(bte, scte, md, rng, name, b, scte.events(s_te, th, 3), real_pr_auc=ap_own),
                         "pr_auc_retest_label": ap_fx})
        print(f"  board: {name} (PR-AUC own label {ap_own}, retest-passed label {ap_fx}) ({time.time() - t0:.0f}s)",
              flush=True)
    del meta, F

    p, _ = lt.wp1_spine()
    mdp = p.equipmentid.nunique() * (p.testtime.max() - p.testtime.min()) / pd.Timedelta(days=1)
    rmeta, RF = lt.real_features(None)
    rsl, rok = ev.slices(rmeta)
    rte = (rsl == "test") & rok
    tm, Ft = rmeta[rte].reset_index(drop=True), RF[rte]
    del rmeta, RF
    groups = dt.key_groups(tm)
    lead = []
    for name, (mdl, _, _) in models.items():
        s = mdl.scores(Ft)
        for b in wi.BUDGETS:
            al, n = lt.raised(dt.alarm_events_fast(tm, s, thr[(name, b)], 3, groups=groups), p)
            lead.append({"detector": name, "setting": f"budget {b}", "alerts_per_machine_day": round(n / mdp, 2),
                         **lt.summary(lt.lead_times(p, al), al)})
    out = pd.DataFrame(rows).merge(pd.DataFrame(lead), on=["detector", "setting"], how="left")
    out.to_csv(os.path.join(load.OUT, f"retest_{tag}.csv"), index=False)
    show = pd.DataFrame({"model": out.detector, "budget": out.setting.str.replace("budget ", ""),
                         "alarms/m/day": out.alarms_mday, "new before 1st %": out.new_pre.round(0),
                         "excess": out.excess.round(0), "lift": out.lift.round(2),
                         "PR-AUC (retest label)": out.pr_auc_retest_label,
                         "WP1 test first %": out.first_pct, "median h earlier": out.median_hours_earlier})
    pd.set_option("display.width", 250)
    print("\n" + show.to_string(index=False))
    print(f"\nsaved out/retest_{tag}.csv ({time.time() - t0:.0f}s)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="retest-confirmed fixture rejects")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.train:
        train(a.seed)
    else:
        describe()
