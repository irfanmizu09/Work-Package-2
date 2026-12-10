"""risk - two things WP1 gives per unit that WP2's alerts did not have yet:

  risk   chance that THIS stream (machine, device, fixture, signal) gets >= CLUSTER real output rejects in its next
         HORIZON units: the frozen real-reject trees' score made into a probability (isotonic, as WP1's
         cft_failure_v1), fitted on the tune slice. Two curves: streams quiet in their last 200 units
         (feature rej_w200 = 0) and streams already rejecting, because the trees learnt only the quiet run-up.
  type   if this fixture rejects in its next HORIZON units, what will the reject be: P2 output, P4 output, leak,
         pressure (stab / fill timeout / mensor / pressure tol), ATMOS, serial code / grading, other. Tells the
         technician "recentre" (output) from "check seals / pneumatics" (leak, pressure). HistGradientBoosting on the
         stream's 15 features + which signal + the fixture's own reject mix in its last 500 and last 50 units,
         fitted on the fit slice. Compared with the simple rule "the fixture's own recent mix".

Both use real statuses only (no injected drift rows). Fitted once (seed 0 features, the frozen trees from
freeze.py), scored once on the test slice, and saved to out/risk_all_s0.joblib for live.py.

    python risk.py                 # fit, score on test, save
"""
import argparse
import os
import time
from collections import deque

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

import detectors as dt
import evaluate as ev
import features as fx
import load
import realtarget as rt

HORIZON, CLUSTER = rt.HORIZON, rt.CLUSTER
W_LONG, W_SHORT = 500, 50
TYPES = ["p2_output", "p4_output", "leak", "pressure", "atmos", "serial", "other"]
TYPE_NAMES = {"p2_output": "P2 output", "p4_output": "P4 output", "leak": "leak", "pressure": "pressure",
              "atmos": "ATMOS", "serial": "serial code / grading", "other": "other"}
PAIR = os.path.join(load.OUT, "model_pair_all_s0.joblib")
SAVE = os.path.join(load.OUT, "risk_all_s0.joblib")
BAND = 0.05             # risk >= BAND: "raised" (on test: 7.9 % of such alerts got a reject cluster, 0.8 % below)
PRIOR_N = 5.0            # baseline: the fixture's own mix, pulled towards the overall mix by this many units
RW = fx.FEATS.index("rej_w200")


def fail_type(status):
    """Type index per unit (TYPES), -1 = good."""
    s = status.astype("string").str.lower().fillna("")
    cat = load.status_cat(status)
    t = np.select([cat.eq("good").to_numpy(), cat.eq("p2_output").to_numpy(), cat.eq("p4_output").to_numpy(),
                   s.str.contains("atmos").to_numpy(), s.str.contains("leak").to_numpy(),
                   (cat.eq("p2p4_pressure") | s.str.contains(r"stab|timeout|mensor|pressure", regex=True)).to_numpy(),
                   s.str.contains(r"serial|grading", regex=True).to_numpy()],
                  [-1, 0, 1, 4, 2, 3, 5], 6)
    return t.astype(np.int8)


class MixTracker:
    """Per fixture (machine, device, fixture): how many of its last W_LONG and W_SHORT first passes failed with
    each type, the current unit included. Live keeps one; mix_offline() is the same numbers for a whole table."""

    def __init__(self):
        self.st = {}

    def update(self, key, typ):
        st = self.st.get(key)
        if st is None:
            st = self.st[key] = (deque(), np.zeros(len(TYPES)), deque(), np.zeros(len(TYPES)))
        for q, c, w in ((st[0], st[1], W_LONG), (st[2], st[3], W_SHORT)):
            q.append(typ)
            if typ >= 0:
                c[typ] += 1
            if len(q) > w:
                o = q.popleft()
                if o >= 0:
                    c[o] -= 1
        return np.r_[st[1], st[3]]

    def get(self, key):
        st = self.st.get(key)
        return np.zeros(2 * len(TYPES)) if st is None else np.r_[st[1], st[3]]


def units_of(d):
    """First passes (serialno, testtime, equipmentid, deviceid, fixture, status) -> unit_key, testtime, fixture key,
    type; in load's order."""
    d = d.sort_values(["testtime", "equipmentid", "fixture"], kind="stable").reset_index(drop=True)
    return pd.DataFrame({"unit_key": load.unit_keys(d.serialno), "testtime": d.testtime,
                         "equipmentid": d.equipmentid.astype(int), "deviceid": d.deviceid.astype(str),
                         "fixture": d.fixture.astype(int), "type": fail_type(d.status)})


def units(refresh=False):
    """units_of() for train + test. Cached."""
    p = os.path.join(load.OUT, "units_types.parquet")
    if os.path.exists(p) and not refresh:
        return pd.read_parquet(p)
    cols = ["serialno", "testtime", "equipmentid", "deviceid", "fixture", "status"]
    u = units_of(pd.concat([load.read(s, cols, [("attempt_no", "=", 1)]) for s in ("train", "test")],
                           ignore_index=True))
    u.to_parquet(p)
    return u


def unit_rows(meta, u):
    """Row of u for every meta row (matched on unit_key + testtime)."""
    pos = pd.Series(np.arange(len(u)), index=pd.MultiIndex.from_arrays([u.unit_key, u.testtime]))
    ui = pos.reindex(pd.MultiIndex.from_arrays([meta.unit_key, meta.testtime])).to_numpy()
    assert not np.isnan(ui).any(), "meta row without its unit"
    return ui.astype(int)


def mix_offline(u):
    """MixTracker's numbers for every unit (2 x len(TYPES) columns) and the type of the fixture's next failure
    within HORIZON units (-1 = none)."""
    T = len(TYPES)
    mix = np.zeros((len(u), 2 * T), np.float64)
    nxt = np.full(len(u), -1, np.int8)
    typ = u.type.to_numpy()
    for _, idx in u.groupby(["equipmentid", "deviceid", "fixture"], sort=False).indices.items():
        t = typ[idx]
        oh = np.zeros((len(idx) + 1, T))
        oh[1:][t >= 0, t[t >= 0]] = 1
        c = np.cumsum(oh, axis=0)
        j = np.arange(1, len(idx) + 1)
        mix[idx, :T] = c[j] - c[np.maximum(0, j - W_LONG)]
        mix[idx, T:] = c[j] - c[np.maximum(0, j - W_SHORT)]
        fp = np.flatnonzero(t >= 0)
        k = np.searchsorted(fp, np.arange(len(idx)), side="right")
        has = k < len(fp)
        pos = np.where(has, fp[np.minimum(k, len(fp) - 1)] if len(fp) else 0, 0)
        ok = has & (pos - np.arange(len(idx)) <= HORIZON)
        nxt[idx[ok]] = t[pos[ok]]
    return mix, nxt


def coming(meta):
    """1 where the stream gets >= CLUSTER real (not injected) rejects in its next HORIZON units."""
    real = (meta.rej.to_numpy() & (meta.ep.to_numpy() < 0)).astype(np.int64)
    y = np.zeros(len(meta), np.int8)
    for _, idx in dt.key_groups(meta):
        c = np.r_[0, np.cumsum(real[idx])]
        j = np.arange(len(idx))
        y[idx] = (c[np.minimum(len(idx), j + 1 + HORIZON)] - c[j + 1]) >= CLUSTER
    return y


def type_inputs(F, signal, mix):
    F = np.asarray(F)[:, :len(fx.FEATS)]
    return np.c_[F, (np.asarray(signal) == "p4").astype(float), mix]


def baseline_type(mix, prior):
    c = mix[:, :len(TYPES)]
    return (c + PRIOR_N * prior) / (c.sum(1, keepdims=True) + PRIOR_N)


class Risk:
    """What live.py loads: risk(score, F) and type_probs(F, signal, mix)."""

    def __init__(self, iso_quiet, iso_busy, type_model, prior):
        self.iso_quiet, self.iso_busy, self.type_model, self.prior = iso_quiet, iso_busy, type_model, prior

    def risk(self, s, F):
        s, F = np.atleast_1d(s), np.atleast_2d(F)
        q = F[:, RW] == 0
        return np.where(q, self.iso_quiet.predict(s), self.iso_busy.predict(s))

    def type_probs(self, F, signal, mix):
        return self.type_model.predict_proba(type_inputs(np.atleast_2d(F), np.atleast_1d(signal),
                                                         np.atleast_2d(mix)))


def band(r):
    return "raised" if r >= BAND else "low"


def mix_text(counts):
    """'12 of the last 500 units failed: leak 7, P2 output 3, pressure 2' from the W_LONG counts."""
    c = np.asarray(counts)[:len(TYPES)].astype(int)
    if c.sum() == 0:
        return f"No failures in this fixture's last {W_LONG} units."
    parts = [f"{TYPE_NAMES[TYPES[k]]} {c[k]}" for k in np.argsort(-c, kind="stable") if c[k] > 0]
    return f"{c.sum()} of this fixture's last {W_LONG} units failed: " + ", ".join(parts) + "."


def log_loss(P, y):
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1))))


def pair_raises(meta, det, rows):
    """Row indices (within rows) where the frozen pair's combined tracker goes from ok to warning / alarm."""
    out = []
    S = det.scores(F_global[rows])
    sub = meta.iloc[rows]
    for key, idx in dt.key_groups(sub):
        tr = dt.PairTracker(det)
        for i in idx:
            ch = tr.update(key, S[i])
            if ch and ch[0] == "ok":
                out.append(i)
    return np.sort(np.array(out, int))


F_global = None


def run(save=True):
    global F_global
    import live                    # here, not at the top: live imports this module
    t0 = time.time()
    import extras as xt
    meta, F, _, _, tag = ev.build(None, 0)
    F = xt.full(meta, F, tag)
    F_global = F
    sl, ok = ev.slices(meta)
    real = meta.ep.to_numpy() < 0
    det, _, _ = live.detector(PAIR)
    s_tr = det.channels[1].scores(F)
    y = coming(meta)
    tu, te = (sl == "tune") & ok & real, (sl == "test") & ok & real
    print(f"rows: tune {tu.sum():,}, test {te.sum():,} ({time.time() - t0:.0f}s)", flush=True)

    # ---- risk
    q = F[:, RW] == 0
    iso = {}
    for name, g in (("quiet", q), ("busy", ~q)):
        m = tu & g
        iso[name] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(s_tr[m], y[m])
        print(f"  risk curve '{name}' (rej_w200 {'= 0' if name == 'quiet' else '> 0'}): {m.sum():,} tune rows, "
              f"{y[m].mean():.2%} have a reject cluster coming")
    # ---- type
    u = units()
    mix_u, nxt_u = mix_offline(u)
    ui = unit_rows(meta, u)
    mix, nxt = mix_u[ui], nxt_u[ui]
    fit = (sl == "fit") & ok & real & (nxt >= 0)
    rng = np.random.default_rng(0)
    rows = np.flatnonzero(fit)
    rows = np.sort(rng.choice(rows, min(600_000, len(rows)), replace=False))
    X = type_inputs(F[rows], meta.signal.to_numpy()[rows], mix[rows])
    tm = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0,
                                        random_state=0).fit(X, nxt[rows])
    assert list(tm.classes_) == list(range(len(TYPES))), tm.classes_
    prior = np.bincount(nxt[fit], minlength=len(TYPES)) / fit.sum()
    rk = Risk(iso["quiet"], iso["busy"], tm, prior)
    print(f"  type model: {len(rows):,} fit rows; overall mix " +
          ", ".join(f"{TYPE_NAMES[t]} {p:.0%}" for t, p in zip(TYPES, prior)) + f" ({time.time() - t0:.0f}s)",
          flush=True)

    # ---- score on test
    r = rk.risk(s_tr, F)
    base = np.where(q, y[tu & q].mean(), y[tu & ~q].mean())
    print("\nRISK on the test slice (every unit, real rows only)")
    print(f"  Brier score: model {np.mean((r[te] - y[te]) ** 2):.5f}, "
          f"base rate per group {np.mean((base[te] - y[te]) ** 2):.5f}  (lower = better)")
    bins = [0, 0.01, 0.05, 0.2, 0.5, 1.01]
    b = np.digitize(r[te], bins) - 1
    tab = pd.DataFrame({"risk": pd.Categorical.from_codes(b, [f"{bins[i]:.0%}-{min(bins[i + 1], 1):.0%}"
                                                              for i in range(len(bins) - 1)]),
                        "pred": r[te], "seen": y[te]})
    print(tab.groupby("risk", observed=False).agg(units=("pred", "size"), said=("pred", "mean"),
                                                   happened=("seen", "mean")).to_string(
        formatters={"said": "{:.1%}".format, "happened": "{:.1%}".format, "units": "{:,}".format}))

    raises = pair_raises(meta, det, np.flatnonzero(sl == "test"))
    rs = np.flatnonzero(sl == "test")[raises]
    rs = rs[te[rs]]
    print(f"\n  at the pair's {len(rs):,} alert raises on the test slice: risk said {r[rs].mean():.1%} on average, "
          f"{y[rs].mean():.1%} got a reject cluster")
    for lo, hi in ((0, 0.05), (0.05, 0.2), (0.2, 1.01)):
        m = (r[rs] >= lo) & (r[rs] < hi)
        if m.any():
            print(f"    raises with risk {lo:.0%}-{min(hi, 1):.0%}: {m.sum():,}, said {r[rs][m].mean():.1%}, "
                  f"happened {y[rs][m].mean():.1%}")

    tt = te & (nxt >= 0)
    for name, m in (("every unit with a failure coming", tt), ("at the pair's alert raises", np.isin(
            np.arange(len(meta)), rs) & (nxt >= 0))):
        idx = np.flatnonzero(m)
        P = rk.type_probs(F[idx], meta.signal.to_numpy()[idx], mix[idx])
        B = baseline_type(mix[idx], prior)
        G = np.tile(prior, (len(idx), 1))
        yt = nxt[idx]
        print(f"\nTYPE on the test slice, {name} ({len(idx):,} rows): log loss (lower = better) "
              f"model {log_loss(P, yt):.3f}, fixture's own recent mix {log_loss(B, yt):.3f}, overall mix "
              f"{log_loss(G, yt):.3f}")
        rec = pd.DataFrame({"type": [TYPE_NAMES[t] for t in TYPES],
                            "rows": np.bincount(yt, minlength=len(TYPES)),
                            "model puts it first": [(P[yt == k].argmax(1) == k).mean() if (yt == k).any() else np.nan
                                                    for k in range(len(TYPES))],
                            "own mix puts it first": [(B[yt == k].argmax(1) == k).mean() if (yt == k).any()
                                                      else np.nan for k in range(len(TYPES))]})
        print(rec.to_string(index=False, formatters={"model puts it first": "{:.0%}".format,
                                                      "own mix puts it first": "{:.0%}".format}))
    if save:
        # live shows the fixture's own recent mix, not the type model (no better on test), so it is not saved
        joblib.dump({"risk": Risk(rk.iso_quiet, rk.iso_busy, None, prior), "band": BAND, "types": TYPES, "horizon": HORIZON, "cluster": CLUSTER, "pair": PAIR,
                     "fit_to": str(ev.T_TUNE)}, SAVE)
        print(f"\nsaved {SAVE} ({time.time() - t0:.0f}s)")
    return rk


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="calibrated reject risk + error type for WP2 alerts")
    ap.add_argument("--no-save", action="store_true")
    import risk                    # so the saved Risk pickles as risk.Risk (live.py loads it), not __main__.Risk
    risk.run(not ap.parse_args().no_save)
