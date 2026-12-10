"""The trees' 10 extra inputs (from v3): applied test pressure and the fixture's other output signal.

Chosen with sigextra.py (docs/MODEL_CARD.md). One implementation, used by training (freeze.py, risk.py,
reasons.py), the live engine (live.Live) and the check (verify.py), so live and offline cannot drift apart.
Each input comes from this unit and EARLIER units only.

  press (the stream's own step pressure; per stream, after the stream's own feature warm-up)
    pr_s, pr_m    30 / 100-unit average departure of the pressure from its centre, in sigma. Centre = median of
                  the first WARM_P pressures, then learnt slowly while |pr_m| < 0.35; sigma = their MAD (fixed).
    pr_peer       pr_m minus the mean latest pr_m of the other fixtures of the same machine + device + signal
    pr_inst       100-unit average of |departure - pr_m| (unsteady pressure)
  other (the other signal's feature row for the SAME unit: P4 for a P2 row, P2 for a P4 row; NaN when it has none)
    o_d_m, o_abs_d_m, o_cusum (CUSUM towards its limit), o_trend, o_headroom, o_near_g
Feed order: per unit, its signals' feature rows together (unit(items)), units in test order.
"""
import os

import numpy as np
import pandas as pd

import features as fx
import load

PRESS = ["pr_s", "pr_m", "pr_peer", "pr_inst"]
OTHER = ["o_d_m", "o_abs_d_m", "o_cusum", "o_trend", "o_headroom", "o_near_g"]
EXTRA = PRESS + OTHER
FEATS_ALL = fx.FEATS + EXTRA
WARM_P = 120
_A = lambda span: 2.0 / (span + 1)
A30, A100, AB = _A(30), _A(100), _A(1500)
ENGINE = {"WARM_P": WARM_P, "spans": [30, 100, 1500], "clip_sigma": 6.0, "sigma_floor": 0.5, "inst_start": 0.8,
          "learn_below": 0.35}
_FI = {f: j for j, f in enumerate(fx.FEATS)}


class ExtraState:
    def __init__(self):
        self.st = {}             # stream key -> pressure state
        self.latest = {}         # (machine, device, signal) -> {fixture: pr_m}

    def _press(self, key, v):
        if v != v or not v > 0:
            return [np.nan] * 4
        s = self.st.get(key)
        if s is None:
            s = self.st[key] = {"buf": [], "base": None}
        if s["base"] is None:
            s["buf"].append(v)
            if len(s["buf"]) >= WARM_P:
                b = np.array(s["buf"])
                s["base"] = float(np.median(b))
                s["sig"] = max(0.5, float(np.median(np.abs(b - s["base"]))) * 1.4826)
                s["s"] = s["m"] = 0.0
                s["inst"] = 0.8
                s["buf"] = None
            return [np.nan] * 4
        r = max(-6.0, min(6.0, (v - s["base"]) / s["sig"]))
        s["inst"] += A100 * (abs(r - s["m"]) - s["inst"])
        s["s"] += A30 * (r - s["s"])
        s["m"] += A100 * (r - s["m"])
        if abs(s["m"]) < 0.35:
            s["base"] += AB * (v - s["base"])
        peers = self.latest.setdefault((key[0], key[1], key[3]), {})
        others = [x for f, x in peers.items() if f != key[2]]
        peer = s["m"] - (sum(others) / len(others)) if others else np.nan
        peers[key[2]] = s["m"]
        return [s["s"], s["m"], peer, s["inst"]]

    @staticmethod
    def _other(g):
        if g is None:
            return [np.nan] * len(OTHER)
        return [g[_FI["d_m"]], g[_FI["abs_d_m"]], g[_FI["cusum"]] * (g[_FI["toward"]] > 0), g[_FI["trend"]],
                g[_FI["headroom"]], g[_FI["near_g"]]]

    def unit(self, items):
        """items: [(stream key (machine, device, fixture, signal), 15 features, pressure)] of ONE unit, the
        signals that produced a feature row, in signal order. Returns one 10-vector per item."""
        by_sig = {k[3]: f for k, f, _ in items}
        out = []
        for k, f, p in items:
            other = "p4" if k[3] == "p2" else "p2"
            out.append(self._press(k, float(p)) + self._other(by_sig.get(other)))
        return out


def offline(meta, F, press):
    """The 10 inputs for a replayed table (features.replay / evaluate.build order). press: per meta row."""
    xs = ExtraState()
    eq, dv, fxr, sg = (meta[c].to_numpy() for c in ("equipmentid", "deviceid", "fixture", "signal"))
    uk = meta.unit_key.to_numpy()
    out = np.full((len(meta), len(EXTRA)), np.nan)
    i, n = 0, len(meta)
    while i < n:
        j = i + 1
        while j < n and uk[j] == uk[i]:
            j += 1
        items = [((eq[r], dv[r], fxr[r], sg[r]), F[r], press[r]) for r in range(i, j)]
        out[i:j] = xs.unit(items)
        i = j
    return out


def press_for(meta, d):
    """Each meta row's own step pressure from the loaded table d (load.load / load.prepare: press_p2 / press_p4)."""
    pos = pd.Series(np.arange(len(d)), index=d.unit_key.to_numpy())
    pos = pos[~pos.index.duplicated()]
    r = pos.reindex(meta.unit_key.to_numpy()).to_numpy()
    out = np.full(len(meta), np.nan)
    have = ~np.isnan(r)
    ri = r[have].astype(np.int64)
    sig = meta.signal.to_numpy()[have]
    out[have] = np.where(sig == "p2", d.press_p2.to_numpy(float)[ri], d.press_p4.to_numpy(float)[ri])
    return out


def full(meta, F, tag):
    """15 features + the 10 extras for evaluate.build's table (cached as out/extras_<tag>.parquet)."""
    path = os.path.join(load.OUT, f"extras_{tag}.parquet")
    if os.path.exists(path):
        X = pd.read_parquet(path).to_numpy()
    else:
        d = pd.concat([load.load("train"), load.load("test")], ignore_index=True)
        X = offline(meta, F, press_for(meta, d))
        pd.DataFrame(X, columns=EXTRA).to_parquet(path)
    return np.c_[F, X]
