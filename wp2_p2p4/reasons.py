"""reasons - why an alert was raised, in plain words (WP1 gives reasons per unit; WP2's alerts now do too).

The 15 features are grouped into what an operator would recognise:
  shift      shifted from its own normal               d_s, d_m, d_l, abs_d_s, abs_d_m
  trend      how it is moving (towards / away)         trend, toward
  cusum      small shift that keeps going (CUSUM)      cusum
  limit      room to the limit                         headroom, eta_log, near_g
  peers      different from the machine's other        near_diff, rej_diff (often: the OTHER fixtures of the
             fixtures                                  machine are near the limit / rejecting, this one not yet)
  rejects    rejects on this fixture lately            rej_w200
  press      test pressure unlike its normal           pr_s, pr_m, pr_peer, pr_inst   (extras.py, from v3)
  other      the fixture's other signal (P2 / P4)      o_d_m, o_abs_d_m, o_cusum, o_trend, o_headroom, o_near_g
(warm, the warm-up gate, is never changed. A model on the 15 features only (up to v2) uses the first six groups.)

Trees channel: each group in turn is set back to a NORMAL fixture's value (the median of the fit slice's quiet,
healthy rows) and the drop in the trees' score is that group's share of the alert. The groups that carry most of
the score are the reasons, if their values really differ from normal (MEANINGFUL). Groups overlap (the trees use them together), so the falls do not add up to 100 %. No SHAP: one prediction per group, so it is cheap enough for every live alert and
exactly repeatable offline (verify.py check 6).
CUSUM channel: its score IS the CUSUM statistic (counted only when moving towards the limit), so its reason is
that number and the shift behind it.

    python reasons.py          # normal values -> out/reasons_ref.json, and a check on the test slice's alerts
"""
import json
import os
import time

import numpy as np
import pandas as pd

import detectors as dt
import extras as xt
import features as fx
import load

FI = {f: i for i, f in enumerate(xt.FEATS_ALL)}
GROUPS = {
    "shift": (["d_s", "d_m", "d_l", "abs_d_s", "abs_d_m"], "shifted from its own normal"),
    "trend": (["trend", "toward"], "how it is moving"),
    "cusum": (["cusum"], "small shift that keeps going (CUSUM)"),
    "limit": (["headroom", "eta_log", "near_g"], "room to the limit"),
    "peers": (["near_diff", "rej_diff"], "different from the machine's other fixtures"),
    "rejects": (["rej_w200"], "rejects on this fixture lately"),
    "press": (list(xt.PRESS), "test pressure unlike its normal"),
    "other": (list(xt.OTHER), "the fixture's other signal (P2 / P4)"),
}
# A group can only be a reason when the alert's values really differ from normal: by at least this much on
# one of its features, in the feature's own units. Without it the trees' fine splits made "+0.0 %" a top reason.
MEANINGFUL = {"d_s": 0.5, "d_m": 0.5, "d_l": 0.5, "abs_d_s": 0.5, "abs_d_m": 0.5,      # sigma
              "trend": 0.1, "toward": 1.0,                                              # sigma / 100 units; side
              "cusum": 0.5, "headroom": 0.05, "eta_log": 0.3, "near_g": 0.01,           # 5 % of tol; x2 units
              "near_diff": 0.01, "rej_diff": 0.002, "rej_w200": 1.0,                    # share; reject rate; units
              "pr_s": 0.5, "pr_m": 0.5, "pr_peer": 0.5, "pr_inst": 0.3,                 # sigma of the pressure
              "o_d_m": 0.5, "o_abs_d_m": 0.5, "o_cusum": 0.5, "o_trend": 0.1,           # as the signal's own
              "o_headroom": 0.05, "o_near_g": 0.01}
REF = os.path.join(load.OUT, "reasons_ref.json")
MIN_SHARE = 0.15          # a group is a reason when it carries at least this share of the trees' score
TOP = 3


def value_text(g, f):
    """The numbers behind a group, from the feature row f."""
    F = dict(zip(xt.FEATS_ALL, map(float, f)))
    if g == "shift":
        return f"{F['d_m']:+.1f} σ over the last ~100 units ({F['d_s']:+.1f} σ over the last ~30)"
    if g == "trend":
        # trend is already signed towards the nearer limit (features.py): > 0 = heading out
        return f"{abs(F['trend']):.2f} σ per 100 units {'towards' if F['trend'] > 0 else 'away from'} the nearer limit"
    if g == "cusum":
        return f"CUSUM {F['cusum']:.1f}"
    if g == "limit":
        eta = 10 ** F["eta_log"] - 1
        return (f"{F['headroom'] * 100:.0f} % of tolerance left (a healthy fixture: 83 %)" +
                (f", ~{eta:,.0f} units to the limit at its trend (a healthy fixture is not heading out)"
                 if eta < 9e4 else ", not heading out") +
                (f", {F['near_g']:.0%} of recent units at 80-100 %" if F["near_g"] >= 0.005 else ""))
    if g == "peers":
        nd, rd = F["near_diff"], F["rej_diff"]
        part = lambda x, what: (f"this fixture {x:.1%} {what}" if x >= 0 else
                                f"the other fixtures {-x:.1%} {what}")
        return f"{part(nd, 'more units near the limit')}, {part(rd, 'more rejects')} (same machine and device)"
    if g == "rejects":
        return f"{F['rej_w200']:.0f} rejects in the last 200 units"
    if g == "press":
        txt = f"{F['pr_m']:+.1f} σ from its normal pressure over the last ~100 units ({F['pr_s']:+.1f} σ over ~30)"
        if F["pr_peer"] == F["pr_peer"]:
            txt += f", {F['pr_peer']:+.1f} σ against the machine's other fixtures"
        return txt + f", wobble {F['pr_inst']:.1f} σ"
    if g == "other":
        if F["o_d_m"] != F["o_d_m"]:
            return "not measured on this unit"
        return (f"{F['o_d_m']:+.1f} σ over the last ~100 units, {F['o_headroom'] * 100:.0f} % of tolerance left"
                + (f", CUSUM {F['o_cusum']:.1f}" if F["o_cusum"] >= 0.5 else "")
                + (f", {F['o_near_g']:.0%} of recent units at 80-100 %" if F["o_near_g"] >= 0.005 else ""))
    return ""


def groups_for(n):
    """The groups a feature row of n columns has (15: the first six; 25: all)."""
    return {g: v for g, v in GROUPS.items() if all(FI[c] < n for c in v[0])}


def ref_path(trained_on):
    """The normal values that go with a frozen pair: final.py writes its own; otherwise reasons_ref.json."""
    p = os.path.join(load.OUT, f"reasons_ref_{trained_on}.json")
    return p if os.path.exists(p) else REF


def reference(refresh=False, path=REF):
    """Normal values (15 + 10 extras) = median of fit-slice rows that are healthy: real (not injected), limits trusted, no
    reject in the last 200 units and no reject cluster coming (realtarget's label 0). Cached as json."""
    if os.path.exists(path) and (not refresh or path != REF):
        with open(path) as fh:
            return np.array(json.load(fh)["normal"], float)
    import evaluate as ev
    import realtarget as rt
    meta, F, _, _, tag = ev.build(None, 0)
    F = xt.full(meta, F, tag)
    sl, ok = ev.slices(meta)
    y, use = rt.real_labels(meta)
    m = (sl == "fit") & ok & use & (y == 0) & (F[:, FI["rej_w200"]] == 0) & (F[:, FI["warm"]] >= 0.34)
    ref = np.nanmedian(F[m], axis=0)
    with open(REF, "w") as fh:
        json.dump({"normal": ref.tolist(), "feats": xt.FEATS_ALL, "rows": int(m.sum()),
                   "from": "fit slice, healthy rows (reasons.py)"}, fh, indent=1)
    return ref


def differs(g, f, ref):
    """True when the group's values are really away from normal (MEANINGFUL)."""
    return any(abs(f[FI[c]] - ref[FI[c]]) >= MEANINGFUL[c] for c in GROUPS[g][0])   # NaN: never


def trees_shares(trees, f, ref):
    """{group: share of the trees' score that goes away when the group is set to normal}; 0 for a group whose
    values are not really away from normal."""
    f = np.asarray(f, float)
    G = groups_for(min(len(f), len(ref)))
    X = np.repeat(f[None, :], len(G) + 1, axis=0)
    for j, (cols, _) in enumerate(G.values(), start=1):
        for c in cols:
            X[j, FI[c]] = ref[FI[c]]
    s = trees.scores(X)
    if s[0] <= 0:
        return {g: 0.0 for g in G}
    return {g: float(max(0.0, (s[0] - s[j]) / s[0])) if differs(g, f, ref) else 0.0
            for j, g in enumerate(G, start=1)}


def explain(det, f, channels, ref):
    """Plain-language reasons for one alert: [(short, long)], strongest first."""
    out = []
    names = channels or []
    if "trees" in names and getattr(det, "kind", "") == "pair" and ref is not None:
        sh = trees_shares(det.channels[1], f, ref)
        if "cusum" in names:              # the CUSUM line below already says it
            sh["cusum"] = 0.0
        top = [g for g in sorted(sh, key=lambda g: -sh[g]) if sh[g] >= MIN_SHARE][:TOP]
        for g in top:
            out.append((f"{g} {sh[g]:.0%}", f"{GROUPS[g][1]}: {value_text(g, f)} "
                                             f"(back at normal, the trees' score falls {sh[g]:.0%})"))
        if not top:
            out.append(("mixed", "no single cause: several small departures together (trees)"))
    if "cusum" in names:
        th = det.channels[0].thresholds if getattr(det, "kind", "") == "pair" else det.thresholds
        out.append(("cusum", f"{GROUPS['cusum'][1]}: {value_text('cusum', f)} (warning line {th['warn']:.2g}, "
                             f"alarm line {th['alarm']:.2g}); {value_text('shift', f)}"))
    return out


def run():
    import evaluate as ev
    import live
    t0 = time.time()
    ref = reference(refresh=True)
    meta, F, _, _, tag = ev.build(None, 0)
    F = xt.full(meta, F, tag)
    sl, ok = ev.slices(meta)
    det, persist, _ = live.detector(os.path.join(load.OUT, "model_pair_all_s0.joblib"))
    rows = np.flatnonzero((sl == "test") & ok & (meta.ep.to_numpy() < 0))
    sub, S = meta.iloc[rows], det.scores(F[rows])
    raised = []
    for key, idx in dt.key_groups(sub):
        tr = dt.PairTracker(det, persist)
        for i in idx:
            ch = tr.update(key, S[i])
            if ch and ch[0] == "ok":
                raised.append((rows[i], tr.channels(key)))
    trees_al = [i for i, c in raised if "trees" in c]
    print(f"{len(raised):,} alert raises on the test slice (real rows), {len(trees_al):,} with the trees channel "
          f"({time.time() - t0:.0f}s)")
    trees = det.channels[1]
    warn = trees.thresholds["warn"]
    top, alone, other = [], 0, []
    for i in trees_al:
        sh = trees_shares(trees, F[i], ref)
        g = max(sh, key=sh.get)
        top.append(g if sh[g] >= MIN_SHARE else "mixed")
        X = F[i].copy()
        for c in GROUPS[g][0]:
            X[FI[c]] = ref[FI[c]]
        alone += trees.scores(X[None, :])[0] < warn
        other.append(np.median([v for k, v in sh.items() if k != g]))
    n = max(1, len(trees_al))
    print(f"\nTrees alerts: setting the top reason back to normal drops the score below the warning line in "
          f"{alone / n:.0%} of them; the top reason carries {np.median([max(trees_shares(trees, F[i], ref).values()) for i in trees_al]):.0%} "
          f"of the score (median), the other groups {np.median(other):.0%} each")
    print("\nTop reason of the trees alerts:")
    print(pd.Series(top).map(lambda g: GROUPS[g][1] if g in GROUPS else "several small departures").value_counts()
          .to_string())
    for i, c in raised[:3]:
        print("\n", meta.iloc[i][["testtime", "signal"]].to_dict(), c)
        for _, txt in explain(det, F[i], c, ref):
            print("   -", txt)
    print(f"\nsaved {REF} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    run()
