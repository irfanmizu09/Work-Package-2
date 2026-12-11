"""scorer - run and check the exported WP2 model (export.py), the way WP1's failure_scorer.py does for its model.

    python scorer.py info                                   # what is in the package
    python scorer.py score rows.parquet alerts.csv          # raw tester rows (csv / parquet) -> alert table
    python scorer.py verify                                 # package file intact + live == offline (3 machines)
    python scorer.py verify --machines ""                   # all machines

--model picks the package (default: newest out/wp2_drift_v*/model.joblib). Raw rows need live.RAW_COLUMNS
(spec.json "input_columns"), in time order or not (they are sorted). The alert table has no serial numbers.
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import pandas as pd

import live
import load


def default_model():
    ps = sorted(glob.glob(os.path.join(load.OUT, "wp2_drift_v*", "model.joblib")), key=os.path.getmtime)
    if not ps:
        sys.exit("no package: run python export.py first")
    return ps[-1]


def spec_of(model):
    with open(os.path.join(os.path.dirname(model), "spec.json"), encoding="utf8") as fh:
        return json.load(fh)


def intact(model):
    h = hashlib.sha256()
    with open(model, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest() == spec_of(model)["model_sha256"]


def info(model):
    s = spec_of(model)
    print(f"{s['version']} ({s['created']}): {s['what']}")
    print(f"  CUSUM   warning {s['cusum']['warn']:.3g}, alarm {s['cusum']['alarm']:.3g}")
    print(f"  trees   {s['trees_model']['trees']} trees x <= {s['trees_model']['max_leaf_nodes']} leaves on "
          f"{s['trees_model']['inputs']} features; warning {s['trees']['warn']:.3g}, alarm {s['trees']['alarm']:.3g}")
    sd = s.get("step_down")
    print(f"  alarm after {s['persist']} readings in a row, clears after {s['clear_n']} readings under {s.get('clear_f', 0.8):g} x the warning line; "
          f"about {s['budget']} alerts / machine / day")
    print(f"  alarm steps down to a warning after {sd[1]} readings under {sd[0]:g} x the alarm line" if sd else
          "  alarm stays until the stream is quiet (no step-down)")
    print(f"  risk band raised at >= {s['risk']['band']:.0%} chance of >= {s['risk']['cluster']} rejects in "
          f"{s['risk']['horizon']} units; limits for {s['limits']['devices']} devices ({s['limits']['source']})")
    print(f"  trained: {s['trained']}")
    print(f"  file intact: {intact(model)}")


def score(model, src, dst, chunk=5000):
    det, persist, desc = live.detector(model)
    raw = pd.read_parquet(src) if src.endswith(".parquet") else pd.read_csv(src)
    miss = live.missing_columns(raw)
    if miss:
        sys.exit(f"missing columns: {', '.join(miss)}")
    raw = raw.sort_values(["testtime", "equipmentid", "fixture"], kind="stable").reset_index(drop=True)
    lv = live.Live(det, persist)
    for a in range(0, len(raw), chunk):
        lv.feed(raw.iloc[a:a + chunk])
    t = lv.alert_table()
    t.to_csv(dst, index=False)
    print(f"{desc}\n{len(raw):,} rows -> {len(t):,} alerts ({(t.level == 'alarm').sum():,} alarms), "
          f"{len(lv.open):,} open at the end -> {dst}")
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="run / check the exported WP2 model")
    ap.add_argument("cmd", choices=["info", "score", "verify"])
    ap.add_argument("paths", nargs="*", help="score: input file, output csv")
    ap.add_argument("--model")
    ap.add_argument("--machines", default="9990675,9990771,20190405", help="verify: comma list; '' = all")
    ap.add_argument("--chunk", type=int, default=5000)
    a = ap.parse_args()
    m = a.model or default_model()
    if a.cmd == "info":
        info(m)
    elif a.cmd == "score":
        if len(a.paths) != 2:
            sys.exit("score needs: input file, output csv")
        score(m, *a.paths, chunk=a.chunk)
    else:
        if not intact(m):
            sys.exit(f"FAIL: {m} does not match the sha256 in its spec.json")
        print(f"package file intact ({os.path.basename(os.path.dirname(m))})")
        import verify
        ms = [int(x) for x in a.machines.split(",")] if a.machines else None
        sys.exit(0 if verify.run("test", ms, None, None, m, a.chunk) else 1)
