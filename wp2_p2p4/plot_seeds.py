"""Figure of the seed runs: drift detections for CUSUM, the real-reject trees and both, per alarm budget.

Three panels, one measure each (no shared axis between measures):
  1. injected drifts detected (%)            - the fake drifts we planted
  2. new real clusters warned before 1st reject (%) - the early warning on real trouble
  3. excess real rejects after alarms        - real rejects pointed at, above the stream's normal rate
Dot = mean over seeds, bar = lowest to highest seed. Plain SVG, no plotting library needed.

    python plot_seeds.py                 # reads out/combine_all_s*.csv, writes out/seeds_all.svg
"""
import glob
import os
import re

import pandas as pd

import load

SERIES = [("cusum", "CUSUM", "#257de0"),
          ("real", "Real-reject trees", "#f47230"),
          ("cusum OR real", "CUSUM OR trees", "#00b894")]
PANELS = [("injected_detected_pct", "Injected drifts detected", "%", (0, 100)),
          ("new_pre", "New real clusters warned before 1st reject", "%", (0, 60)),
          ("excess", "Excess real rejects after alarms", "", None)]
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"


def load_runs(tag="all"):
    parts = []
    for p in sorted(glob.glob(os.path.join(load.OUT, f"combine_{tag}_s*.csv"))):
        s = int(re.search(r"_s(\d+)\.csv$", p).group(1))
        parts.append(pd.read_csv(p).assign(seed=s))
    d = pd.concat(parts, ignore_index=True)
    d["total"] = d.setting.str.extract(r"(?:total|budget) ([\d.]+)").astype(float)
    return d


def esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def panel(d, key, title, unit, yr, x0, y0, w, h):
    totals = sorted(d.total.unique())
    g = d.groupby(["total", "detector"])[key].agg(["mean", "min", "max"])
    lo, hi = yr if yr else (min(0, g["min"].min()), g["max"].max())
    step = 25 if yr else (50 if hi - lo > 150 else 25)
    if not yr:
        lo, hi = step * (lo // step), step * (-(-hi // step))
    ticks = [lo + k * step for k in range(int(round((hi - lo) / step)) + 1)]
    if len(ticks) > 6:
        ticks = ticks[::2]
    Y = lambda v: y0 + h - (v - lo) / (hi - lo) * h
    out = [f'<text x="{x0}" y="{y0 - 14}" font-size="13" font-weight="600" fill="{INK}">{esc(title)}</text>']
    for v in ticks:
        out.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{x0 - 6}" y="{Y(v) + 4:.1f}" font-size="11" fill="{INK2}" text-anchor="end">'
                   f'{v:+.0f}{unit}</text>' if key == "excess" else
                   f'<text x="{x0 - 6}" y="{Y(v) + 4:.1f}" font-size="11" fill="{INK2}" text-anchor="end">{v:.0f}{unit}</text>')
    if lo < 0:
        out.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="{INK2}" stroke-width="1"/>')
    gw = w / len(totals)
    for i, t in enumerate(totals):
        cx = x0 + gw * (i + 0.5)
        out.append(f'<text x="{cx:.1f}" y="{y0 + h + 18}" font-size="11" fill="{INK2}" text-anchor="middle">'
                   f'{t:g} alarms/machine/day</text>')
        for j, (det, name, col) in enumerate(SERIES):
            if (t, det) not in g.index:
                continue
            m, a, b = g.loc[(t, det)]
            x = cx + (j - 1) * 46
            n = int(((d.total == t) & (d.detector == det)).sum())
            tip = esc(f"{name}, {t:g}/machine/day: mean {m:.1f}{unit}, seeds {a:.1f} to {b:.1f}{unit} ({n} seeds)")
            lab = f"{m:+.0f}" if key == "excess" else f"{m:.0f}"
            out.append(f'<g><title>{tip}</title>'
                       f'<rect x="{x - 9}" y="{Y(b) - 6:.1f}" width="18" height="{Y(a) - Y(b) + 12:.1f}" fill="transparent"/>'
                       f'<line x1="{x}" x2="{x}" y1="{Y(a):.1f}" y2="{Y(b):.1f}" stroke="{col}" stroke-width="2" stroke-linecap="round"/>'
                       f'<circle cx="{x}" cy="{Y(m):.1f}" r="5" fill="{col}" stroke="{SURF}" stroke-width="2"/>'
                       f'<text x="{x + 9}" y="{Y(m) + 4:.1f}" font-size="10" fill="{INK}">{lab}</text></g>')
    return out


def figure(d, path):
    W, ph, pw, left = 900, 190, 760, 100
    seeds = sorted(d.seed.unique())
    H = 110 + len(PANELS) * (ph + 80)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="Segoe UI, Helvetica, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
         f'<text x="24" y="32" font-size="17" font-weight="600" fill="{INK}">Drift detections on the test weeks, '
         f'over injection seeds {", ".join(map(str, seeds))}</text>',
         f'<text x="24" y="52" font-size="12" fill="{INK2}">Dot = mean over seeds, bar = lowest to highest seed. '
         f'Same real test data in every seed; only the planted drifts and the trees\' random state change.</text>']
    lx = 24
    for _, name, col in SERIES:
        s.append(f'<circle cx="{lx + 6}" cy="76" r="5" fill="{col}"/>'
                 f'<text x="{lx + 16}" y="80" font-size="12" fill="{INK}">{esc(name)}</text>')
        lx += 40 + 7 * len(name)
    for i, (key, title, unit, yr) in enumerate(PANELS):
        s += panel(d, key, title, unit, yr, left, 130 + i * (ph + 80), pw, ph)
    s.append("</svg>")
    with open(path, "w", encoding="utf8") as f:
        f.write("\n".join(s))
    return path


if __name__ == "__main__":
    print("wrote", figure(load_runs(), os.path.join(load.OUT, "seeds_all.svg")))
