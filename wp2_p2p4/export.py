"""export - pack the frozen WP2 model into ONE versioned folder that another system (sensata2026's Docker setup)
can load, the way WP1 ships cft_failure_v1.

    out/wp2_drift_v1/
      model.joblib    everything the live engine needs, as plain Python / numpy / scikit-learn objects only
                      (no WP2 classes inside, so loading it does not need this repo's modules):
                        CUSUM lines, the real-reject trees and their lines, persist / clear rules,
                        risk curves + band, reasons' normal values + rules, failure-mix settings,
                        the P2/P4 limits snapshot (target, tol per device) the readings are scaled with
      spec.json       the same settings readable by people: inputs, thresholds, training window, file hashes
                      of the code it was built with, sha256 of model.joblib
      model_card.md   docs/MODEL_CARD.md at export time

Rebuild after any retrain (freeze.py -> risk.py -> reasons.py -> export.py). The engine that runs it is live.Live
(features.py, load.prepare, detectors.PairTracker, risk, reasons); scorer.py runs it on a file and checks it.

    python export.py                     # -> out/wp2_drift_v1/
    python export.py --version wp2_drift_v2
"""
import argparse
import hashlib
import inspect
import json
import os
import platform
import shutil
from datetime import datetime

import joblib
import numpy as np
import sklearn

import detectors as dt
import extras as xt
import evaluate as ev
import features as fx
import load
import reasons as rs
import risk as rk

VERSION = "wp2_drift_v1"
HERE = os.path.dirname(os.path.abspath(__file__))
PAIR, RISK = (os.path.join(load.OUT, f) for f in ("model_pair_all_s0.joblib", "risk_all_s0.joblib"))
CODE = ["features.py", "load.py", "detectors.py", "live.py", "risk.py", "reasons.py"]
PLAIN = {"d_s": "shift from its own normal, last ~30 units (σ)", "d_m": "shift, last ~100 units (σ)",
         "d_l": "shift, last ~300 units (σ)", "abs_d_s": "|shift|, last ~30 (σ)", "abs_d_m": "|shift|, last ~100 (σ)",
         "trend": "trend towards the nearer limit (σ per 100 units)", "toward": "moving towards the limit (+1 / -1)",
         "cusum": "CUSUM of the shift", "headroom": "room to the limit (share of tolerance)",
         "eta_log": "log10(units to the limit + 1)", "near_g": "share of recent units at 80-100 % of tolerance",
         "near_diff": "near-limit share minus the machine's other fixtures",
         "rej_diff": "reject rate minus the machine's other fixtures", "rej_w200": "rejects in the last 200 units",
         "warm": "warm-up done (0..1)"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build(version=VERSION, pair_path=PAIR):
    pair = joblib.load(pair_path)
    rsk = joblib.load(os.path.join(os.path.dirname(pair_path), f"risk_{pair['trained_on']}.joblib"))
    ref = rs.reference(path=rs.ref_path(pair["trained_on"]))
    lim = load.limits()
    feat_engine = {k: getattr(fx, k) for k in ("WARM", "K_CUSUM", "CUSUM_CAP", "FREEZE_MAX", "GAP_H", "RELEARN")}
    clear_n = inspect.signature(dt.PairTracker).parameters["clear_n"].default
    pkg = {
        "version": version, "created": datetime.now().isoformat(timespec="seconds"),
        "what": "P2/P4 output drift early warning per (machine, device, fixture, signal): CUSUM OR real-reject trees",
        "feats": list(pair["feats"]), "feature_engine": feat_engine,
        "extra_engine": dict(xt.ENGINE) if len(pair["feats"]) > len(fx.FEATS) else None,
        "cusum": dict(pair["cusum"]), "trees_model": pair["model"], "trees": dict(pair["trees"]),
        "trees_warm_gate": 0.34, "persist": pair["persist"], "clear_n": clear_n,
        "step_down": list(dt.STEP_DOWN) if dt.STEP_DOWN else None,
        "budget": pair["budget"], "budgets": pair["budgets"],
        "risk": {"iso_quiet": rsk["risk"].iso_quiet, "iso_busy": rsk["risk"].iso_busy, "band": rsk["band"],
                 "horizon": rsk["horizon"], "cluster": rsk["cluster"], "split_feature": "rej_w200"},
        "reasons": {"normal": [float(x) for x in ref], "groups": {g: list(c) for g, (c, _) in rs.GROUPS.items()},
                    "labels": {g: t for g, (_, t) in rs.GROUPS.items()}, "meaningful": dict(rs.MEANINGFUL),
                    "min_share": rs.MIN_SHARE, "top": rs.TOP},
        "mix": {"types": list(rk.TYPES), "names": dict(rk.TYPE_NAMES), "w_long": rk.W_LONG, "w_short": rk.W_SHORT},
        "limits": {c: lim[c].tolist() for c in lim.columns},
        "trained": {"on": pair["trained_on"], "fit_rows": pair["fit_rows"], "fit_positives": pair["fit_positives"],
                    "fit_to": pair["fit_to"],
                    "thresholds_tuned_on": pair.get("tuned_on", f"{ev.T_TUNE:%Y-%m-%d} .. start of test split"),
                    "risk_fitted_on": "the same weeks as the thresholds", "normal_values_from": "fit slice, healthy rows"},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "joblib": joblib.__version__},
    }
    out = os.path.join(load.OUT, version)
    os.makedirs(out, exist_ok=True)
    mp = os.path.join(out, "model.joblib")
    joblib.dump(pkg, mp)
    spec = {k: v for k, v in pkg.items() if k not in ("trees_model", "limits")}
    spec["risk"] = {k: v for k, v in pkg["risk"].items() if not k.startswith("iso_")}
    spec["plain_names"] = PLAIN
    spec["trees_model"] = {"type": type(pair["model"]).__name__, "trees": int(pair["model"].n_iter_),
                           "max_leaf_nodes": pair["model"].max_leaf_nodes, "inputs": int(pair["model"].n_features_in_)}
    spec["limits"] = {"devices": int(lim.deviceid.nunique()), "rows": len(lim),
                      "source": os.path.basename(load.LIMITS_RPT) if os.path.exists(load.LIMITS_RPT) else "recovered"}
    spec["code_sha256"] = {f: sha(os.path.join(HERE, f)) for f in CODE}
    spec["model_sha256"] = sha(mp)
    spec["input_columns"] = None
    import live
    spec["input_columns"] = live.RAW_COLUMNS
    with open(os.path.join(out, "spec.json"), "w", encoding="utf8") as fh:
        json.dump(spec, fh, indent=2, ensure_ascii=False, default=str)
    shutil.copy(os.path.join(HERE, "docs", "MODEL_CARD.md"), os.path.join(out, "model_card.md"))
    print(f"{version}: {os.path.getsize(mp) / 1e6:.2f} MB model.joblib, spec.json, model_card.md -> {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="pack the frozen WP2 model into one versioned folder")
    ap.add_argument("--version", default=VERSION)
    ap.add_argument("--pair", default=PAIR, help="frozen pair: freeze.py's (default) or final.py's")
    a = ap.parse_args()
    build(a.version, a.pair)
