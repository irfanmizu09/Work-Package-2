"""Is it luck? combine.py (CUSUM, the real-reject trees, and both) over several injection seeds.

A seed changes which drift episodes are injected (so which rows the trees and the real label leave out) and the
trees' random state; the real rejects and clusters are the same in every seed. Machine resampling (the [ranges]
in each combine run) covers which machines happened to have trouble; this covers the randomness of the method.
A seed's features are replayed once by evaluate.build and cached (out/feat_all_s<seed>.parquet, ~1 GB each).

    python seeds.py                     # seeds 0-4 (runs only the missing ones), then the summary
    python seeds.py --summary           # summary of what has run
"""
import argparse
import os

import pandas as pd

import combine
import load

KEYS = ["alarms_mday", "new_pre", "new_det", "excess", "lift", "cl_det", "injected_detected_pct"]


def summary(seeds, tag="all"):
    parts = []
    for s in seeds:
        p = os.path.join(load.OUT, f"combine_{tag}_s{s}.csv")
        if os.path.exists(p):
            parts.append(pd.read_csv(p).assign(seed=s))
    if not parts:
        raise SystemExit("no combine results yet")
    d = pd.concat(parts, ignore_index=True)
    d["total"] = d.setting.str.extract(r"(?:total|budget) ([\d.]+)").astype(float)
    g = d.groupby(["total", "detector"], sort=False)
    out = g[KEYS].mean().round(2)
    for k in ("new_pre", "excess", "alarms_mday"):
        out[f"{k}_min"], out[f"{k}_max"] = g[k].min().round(2), g[k].max().round(2)
    out.insert(0, "seeds", g.size())
    out = out.reset_index()
    out.to_csv(os.path.join(load.OUT, f"seeds_{tag}.csv"), index=False)
    pd.set_option("display.width", 250)
    print(f"\nOVER SEEDS {sorted(d.seed.unique())} (mean; min-max across seeds)")
    show = pd.DataFrame({
        "total": out.total, "detector": out.detector, "seeds": out.seeds,
        "alarms/m/day": out.alarms_mday.map("{:.2f}".format) + " (" + out.alarms_mday_min.map("{:.2f}".format)
        + "-" + out.alarms_mday_max.map("{:.2f}".format) + ")",
        "new before 1st %": out.new_pre.map("{:.0f}".format) + " (" + out.new_pre_min.map("{:.0f}".format) + "-"
        + out.new_pre_max.map("{:.0f}".format) + ")",
        "excess rejects": out.excess.map("{:+.0f}".format) + " (" + out.excess_min.map("{:+.0f}".format) + " to "
        + out.excess_max.map("{:+.0f}".format) + ")",
        "lift": out.lift, "new caught %": out.new_det.round(0), "all caught %": out.cl_det.round(0),
        "injected det %": out.injected_detected_pct})
    print(show.to_string(index=False))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="combine.py over injection seeds, then a summary")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--summary", action="store_true", help="only summarise what has run")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    if not a.summary:
        for s in seeds:
            if os.path.exists(os.path.join(load.OUT, f"combine_all_s{s}.csv")):
                print(f"seed {s}: already run", flush=True)
                continue
            print(f"\n===== seed {s} =====", flush=True)
            combine.run(None, s)
    summary(seeds)
