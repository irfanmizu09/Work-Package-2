"""WP2's figures, drawn the way WP1's evaluation figures are (models/cft_failure_v1/evaluation/figures).
Reads out/figdata/ (figdata.py) and, if given, the Docker demo comparison (compare3.json); writes
out/figures/*.png. Needs matplotlib, which the project venv does not carry:

    uv run --no-project --with matplotlib --with pandas --with pyarrow python figures.py [compare3.json]

No serial numbers; machines by their equipment number as WP1's figures show them.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D, OUT = os.path.join(HERE, "out", "figdata"), os.path.join(HERE, "out", "figures")
INK, INK2, GRID = "#1b2430", "#4a5568", "#e3e7ee"
BLUE, LBLUE, GREY, LGREY, AMBER, RED, TEAL = "#2a7ad5", "#8fb6ea", "#a9b0b9", "#d6dae0", "#d08a00", "#d64545", "#1f8a70"
MODEL_C = {"v1": GREY, "v4": AMBER, "v5": BLUE, "v5b": TEAL}
NOTE = "v5's trees never saw these weeks; its lines were set on them (tuning period, not a held-out test)."
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": "#c5ccd6",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 15, "axes.titlecolor": INK,
                     "axes.titlelocation": "left", "figure.dpi": 150})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  ", name)


def cats(df):
    n = len(df)
    lead = df.lead
    return np.array([(lead > 0).sum(), (lead == 0).sum(), (lead < 0).sum(), lead.isna().sum()]) / n * 100


def who_first(ax, ls):
    """Grouped bars: share of floor-rule switch-ons where each detector alarmed first."""
    labels = ["Alerted first", "Same unit", "Floor rule first;\nalert within 200 units", "No alert within\n200 units"]
    rows = [("WP1 (alerts raised at risk 3.2%+,\n0.98 / machine / day)", "WP1", "risk 3.2%+", GREY),
            ("WP2 v4", "WP2 v4", None, AMBER), ("WP2 v5", "WP2 v5", None, BLUE)]
    y = np.arange(len(labels))
    h = 0.26
    for i, (lab, det, setting, col) in enumerate(rows):
        r = ls[(ls.detector == det) & ((ls.setting == setting) if setting else True)]
        if det == "WP1":
            r = r[r.alert == "alert raised"]
        r = r.iloc[0]
        v = [r.first_pct, r.same_pct, r.floor_first_pct, r.no_alert_pct]
        lab = lab if det == "WP1" else f"{lab} ({r.alerts_per_machine_day:.2f} alarms / machine / day)"
        b = ax.barh(y + (i - 1) * h, v, h, color=col, label=lab)
        for yy, vv in zip(y + (i - 1) * h, v):
            ax.text(vv + 1, yy, f"{vv:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"Share of {int(ls.spells.iloc[0])} times the floor rule switched on for a fixture")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2, fontsize=9, frameon=False)
    ax.grid(axis="y", visible=False)


def fig_lead(ls, l5):
    fig, (a, b) = plt.subplots(1, 2, figsize=(17, 6), gridspec_kw={"width_ratios": [1.15, 1]})
    a.set_title("Who warned first: the model or the floor rule?")
    who_first(a, ls)
    first = l5.lead.dropna()
    b.hist(first.clip(-200, 200), bins=np.arange(-200, 210, 10), color=BLUE, alpha=.85, edgecolor="white")
    med = l5.lead[l5.lead > 0].median()
    medh = l5.hours[l5.lead > 0].median()
    b.axvline(0, color=INK, lw=1.5)
    b.axvline(med, color=BLUE, ls=":", lw=2)
    b.text(med + 4, b.get_ylim()[1] * .85, f"median when first:\n{med:.0f} units, about {medh:.1f} h", color=BLUE)
    b.set_title("WP2 v5: how much earlier")
    b.set_xlabel("Units on the fixture between v5's first alarm and the floor rule switching on")
    b.set_ylabel("Times")
    b.text(-195, b.get_ylim()[1] * .95, "← v5 later", color=INK2)
    b.text(60, b.get_ylim()[1] * .95, "v5 earlier →", color=BLUE)
    fig.text(0.01, -0.16, "Floor rule: 3+ P2/P4 rejects in the fixture's previous 200 units (WP1's test, its own "
             "spells, real data 2026-07-23 → 08-12). WP2 alert: an alarm raised on any stream of the fixture.\n" + NOTE,
             fontsize=9, color=INK2)
    save(fig, "09_lead_time.png")


def spans(e, key, level):
    """(start, end) times a stream + channel spent at `level` or above (alarm only, or warning-or-alarm)."""
    out = []
    for (ch, *k), g in e.groupby(["channel", "equipmentid", "deviceid", "fixture", "signal"], sort=False):
        on = None
        for t, fr, to in zip(g.testtime, g["from"], g["to"]):
            up = to in level
            if up and on is None:
                on = t
            elif not up and on is not None:
                out.append((on, t))
                on = None
        if on is not None:
            out.append((on, g.testtime.max()))
    return out


def fig_fixtures(fx, ev, lines):
    keys = list(dict.fromkeys(zip(fx.equipmentid, fx.fixture)))
    fig, axs = plt.subplots(len(keys), 1, figsize=(17, 4.6 * len(keys)), sharex=True)
    fig.suptitle("Real fixtures, 2026-07-23 → 08-12: the three with the most P2/P4 rejects, and WP2 v5's alerts",
                 x=0.01, ha="left", fontsize=16, fontweight="bold", color=INK)
    for ax, (eq, f) in zip(np.atleast_1d(axs), keys):
        g = fx[(fx.equipmentid == eq) & (fx.fixture == f)].sort_values("testtime")
        e = ev[(ev.equipmentid.astype(int) == eq) & (ev.fixture.astype(int) == f)].sort_values("testtime")
        for a0, a1 in spans(e, None, ("warning", "alarm")):
            ax.axvspan(a0, a1, color="#f6d58b", alpha=.35, lw=0)
        for a0, a1 in spans(e, None, ("alarm",)):
            ax.axvspan(a0, a1, color="#f2a0a0", alpha=.45, lw=0)
        sc = np.clip(np.maximum(g.cusum.to_numpy(), g.trees.to_numpy()), 1e-3, None)
        tt = g.testtime.to_numpy()
        gap = np.r_[False, np.diff(tt) > np.timedelta64(6, "h")]     # no line across idle gaps
        sc = np.where(gap, np.nan, sc)
        ax.plot(tt, sc, color=BLUE, lw=.6, label="Model score before each test (higher channel, ÷ its alarm line)")
        r = g[g.rej]
        ax.scatter(r.testtime, np.clip(np.maximum(r.cusum, r.trees), 1e-3, None), s=22, color=RED, edgecolor="white",
                   zorder=5, label="Unit rejected at P2/P4")
        ax.axhline(1, color=RED, lw=1.6, label="Alarm line")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 30)
        n_al = int(((e["to"] == "alarm")).sum())
        ax.set_title(f"Machine {eq} · fixture {f}: {len(g.drop_duplicates('testtime')):,} readings, {int(g.rej.sum())} "
                     f"rejects; v5 raised {n_al} alarms here")
        ax.set_ylabel("Score ÷ alarm line")
    ax0 = np.atleast_1d(axs)[0]
    h, l = ax0.get_legend_handles_labels()
    h += [plt.Rectangle((0, 0), 1, 1, color="#f6d58b", alpha=.6), plt.Rectangle((0, 0), 1, 1, color="#f2a0a0", alpha=.7)]
    l += ["v5 in warning (any stream of the fixture)", "v5 in alarm"]
    ax0.legend(h, l, loc="upper left", ncol=3, fontsize=9, frameon=True, framealpha=.9)
    np.atleast_1d(axs)[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.text(0.01, 0.0, NOTE + " A fixture carries several products and both P2 and P4; the score drawn is the "
             "higher of CUSUM and the trees, each over its own alarm line.\nShading counts every stream of the fixture: a warning on a product that then stops running stays open until that product runs again (long amber spans over idle days).", fontsize=9, color=INK2)
    save(fig, "07_fixture_examples.png")


def fig_warnings(ax=None):
    """The warnclear.py test-slice numbers (model card): v4's warning rule vs v5's."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(10, 5.5))
    rows = [("CUSUM", 57, 11), ("Trees", 88, 9.5)]
    x = np.arange(len(rows))
    ax.bar(x - .2, [r[1] for r in rows], .38, color=AMBER, label="v4 rule: line by warnings raised, clear 60 under 0.8×")
    ax.bar(x + .2, [r[2] for r in rows], .38, color=BLUE, label="v5 rule: ≤ 10 % of readings, clear 30 under 1.0×")
    for i, r in enumerate(rows):
        ax.text(i - .2, r[1] + 1.5, f"{r[1]}%", ha="center", color=INK, fontweight="bold")
        ax.text(i + .2, r[2] + 1.5, f"{r[2]:g}%", ha="center", color=INK, fontweight="bold")
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of readings a stream sits in warning")
    ax.set_title("Warnings that mean something: time in warning")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    if own:
        fig.text(0.01, -0.03, "warnclear.py, real test slice 2026-07-23 → 08-12, 107 real reject clusters, each "
                 "channel scored on its own.", fontsize=9, color=INK2)
        save(fig, "03_time_in_warning.png")


def fig_machines(m):
    m = m[m.readings > 0].copy()
    fig, (a, b) = plt.subplots(1, 2, figsize=(17, 6.5))
    lab = m.machine.astype(str)
    a.barh(lab, m.rejects, color=GREY)
    a.invert_yaxis()
    a.set_title("Real P2/P4 rejects per machine")
    a.set_xlabel("Rejects, 2026-07-23 → 08-12")
    a.grid(axis="y", visible=False)
    b.barh(lab, m.alarms_per_day, color=BLUE)
    b.invert_yaxis()
    for i, (v, s, f) in enumerate(zip(m.alarms_per_day, m.spells, m.alarm_first)):
        b.text(v + .02, i, f"{v:.2f} / day · first on {f} of {s} floor-rule switch-ons", va="center", fontsize=9, color=INK)
    b.set_title("WP2 v5 alarms per machine per day")
    b.set_xlabel("Alarms raised per day")
    b.set_xlim(0, max(1, m.alarms_per_day.max() * 2.2))
    b.grid(axis="y", visible=False)
    fig.text(0.01, -0.03, NOTE, fontsize=9, color=INK2)
    save(fig, "06_by_machine.png")


def fig_tradeoff(ax, lt_all, ls):
    w1 = lt_all[(lt_all.detector == "WP1") & (lt_all.alert == "alert raised")].sort_values("alerts_per_machine_day")
    ax.plot(w1.alerts_per_machine_day, w1.first_pct, "-o", color=GREY, label="WP1 (alerts raised at different risk lines)")
    w2 = lt_all[(lt_all.detector == "WP2 CUSUM OR trees") & (lt_all.alert == "alarm raised")].sort_values("alerts_per_machine_day")
    ax.plot(w2.alerts_per_machine_day, w2.first_pct, "-o", color=LBLUE, label="WP2 v1 (frozen pair, budgets 0.5 / 1 / 2)")
    for det, col in (("WP2 v4", AMBER), ("WP2 v5", BLUE), ("WP2 v5b", TEAL)):
        if not (ls.detector == det).any():
            continue
        r = ls[ls.detector == det].iloc[0]
        ax.scatter([r.alerts_per_machine_day], [r.first_pct], s=110, color=col, zorder=5, label=det, edgecolor="white")
    ax.set_xlabel("Alerts raised per machine per day")
    ax.set_ylabel("Floor-rule switch-ons where it alerted first (%)")
    ax.set_title("Alerting first costs alerts")
    ax.legend(fontsize=9, frameon=False)
    ax.set_ylim(0, None)


def fig_demo(cj, ax_t=None, ax_a=None):
    own = ax_t is None
    if own:
        fig, (ax_t, ax_a) = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw={"width_ratios": [1.4, 1]})
    dr = [d for d in cj["drifts"] if d["first_reject_h"] is not None]
    for i, k in enumerate(("v1", "v4", "v5")):
        x = [(d["first_reject_h"] - d[f"{k}_alarm"]) for d in dr if d[f"{k}_alarm"] is not None]
        miss = sum(1 for d in dr if d[f"{k}_alarm"] is None)
        yy = np.full(len(x), i) + np.random.default_rng(i).uniform(-.18, .18, len(x))
        ax_t.scatter(x, yy, color=MODEL_C[k], s=40, edgecolor="white", zorder=4)
        if x:
            ax_t.plot([np.median(x)] * 2, [i - .3, i + .3], color=INK, lw=2)
        ax_t.text(0, i + .36, f"{sum(v >= 0 for v in x)} of {len(dr)} before the "
                  f"1st reject{'; ' + str(miss) + ' no alarm' if miss else ''}", fontsize=9, color=INK2, ha="center")
    ax_t.axvline(0, color=RED, lw=1.5)
    ax_t.set_yticks([0, 1, 2], ["v1", "v4", "v5"])
    ax_t.set_xlabel("Hours the alarm came BEFORE the first reject (negative = after)")
    ax_t.set_title(f"Demo, {cj['days']:.0f} simulated days, {len(dr)} drifts with a reject")
    ax_t.grid(axis="y", visible=False)
    ks = ["v1", "v4", "v5"]
    x = np.arange(3)
    vals = [[cj["away"][k]["alarms_tester_day"] for k in ks], [cj["away"][k]["warnings_tester_day"] for k in ks],
            [cj["away"][k]["alert_hours_tester_day"] for k in ks]]
    ax_a.bar(x - .27, vals[0], .26, color=RED, label="Alarms away from drifts")
    ax_a.bar(x, vals[1], .26, color=AMBER, label="Warnings away from drifts")
    ax_a.bar(x + .27, vals[2], .26, color=LGREY, label="Stream-hours in alert (all)")
    for j, off in enumerate((-.27, 0, .27)):
        for i in range(3):
            ax_a.text(i + off, vals[j][i] * 1.08, f"{vals[j][i]:.1f}" if vals[j][i] < 100 else f"{vals[j][i]:.0f}",
                      ha="center", fontsize=8, color=INK)
    ax_a.set_yscale("log")
    ax_a.set_xticks(x, ks)
    ax_a.set_title("Noise per tester per day")
    ax_a.legend(fontsize=9, frameon=False, loc="upper left")
    ax_a.grid(axis="x", visible=False)
    if own:
        fig.text(0.01, -0.03, "Docker demo, simulated tester-fixture drifts; v4 live, v1 and v5 in shadow on the same "
                 "readings. The simulator's pressure / other-signal inputs are noise, which the trees (v4, v5) use.",
                 fontsize=9, color=INK2)
        save(fig, "10_demo_v1_v4_v5.png")


def fig_summary(ls, l5, lt_all, cj):
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(2, 2, hspace=.32, wspace=.28)
    fig.suptitle("WP2 v5 P2/P4 drift early warning on the real weeks 2026-07-23 → 08-12 and in the demo",
                 x=0.01, ha="left", fontsize=18, fontweight="bold", color=INK)
    a = fig.add_subplot(gs[0, 0])
    a.set_title("Who warned first: the model or the floor rule?")
    who_first(a, ls)
    fig_tradeoff(fig.add_subplot(gs[0, 1]), lt_all, ls)
    fig_warnings(fig.add_subplot(gs[1, 0]))
    if cj:
        ax = fig.add_subplot(gs[1, 1])
        ks = ["v1", "v4", "v5"]
        dr = [d for d in cj["drifts"] if d["first_reject_h"] is not None]
        before = [sum(1 for d in dr if d[f"{k}_alarm"] is not None and d[f"{k}_alarm"] <= d["first_reject_h"]) for k in ks]
        after = [sum(1 for d in dr if d[f"{k}_alarm"] is not None and d[f"{k}_alarm"] > d["first_reject_h"]) for k in ks]
        none_ = [len(dr) - b - c for b, c in zip(before, after)]
        ax.bar(ks, before, color=[MODEL_C[k] for k in ks], label="Alarm before the 1st reject")
        ax.bar(ks, after, bottom=before, color=LGREY, label="Alarm after it")
        ax.bar(ks, none_, bottom=np.add(before, after), color="white", edgecolor=GREY, hatch="//", label="No alarm")
        for i, k in enumerate(ks):
            ax.text(i, before[i] / 2, str(before[i]), ha="center", color="white", fontweight="bold")
            ax.text(i, len(dr) + .4, f"{cj['away'][k]['alarms_tester_day']:.1f} alarms / tester / day away from drifts",
                    ha="center", fontsize=9, color=INK2)
        ax.set_ylim(0, len(dr) + 2.5)
        ax.set_ylabel(f"Simulated drifts with a reject ({len(dr)})")
        ax.set_title(f"Docker demo: {cj['days']:.0f} simulated days, same readings")
        ax.legend(fontsize=9, frameon=False, loc="lower right")
        ax.grid(axis="x", visible=False)
    fig.text(0.01, 0.06, NOTE, fontsize=10, color=INK2)
    save(fig, "00_summary.png")


def fig_v5b(ls, cj):
    """v5b (v5's warning rule, v4's CUSUM / trees split) beside v4 and v5: real weeks and the demo."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(17, 6.2), gridspec_kw={"width_ratios": [1, 1.25]})
    ks = ["v4", "v5", "v5b"]
    r = {k: ls[ls.detector == f"WP2 {k}"].iloc[0] for k in ks}
    x = np.arange(len(ks))
    v = [r[k].first_pct for k in ks]
    a.bar(x, v, .55, color=[MODEL_C[k] for k in ks])
    for i, k in enumerate(ks):
        a.text(i, v[i] + .6, f"{v[i]:.1f}%", ha="center", fontweight="bold", color=INK)
        a.text(i, v[i] / 2, f"{r[k].alerts_per_machine_day:.2f}\nalarms /\nmachine\n/ day", ha="center", va="center",
               color="white", fontsize=11)
    a.set_xticks(x, ks)
    a.set_ylim(0, max(v) * 1.2)
    a.set_ylabel(f"Floor-rule switch-ons where it alarmed first (%, of {int(r['v5'].spells)})")
    a.set_title("Real weeks 2026-07-23 → 08-12")
    a.grid(axis="x", visible=False)
    ks = [k for k in ("v1", "v4", "v5", "v5b") if k in cj["away"]]
    dr = [d for d in cj["drifts"] if d["first_reject_h"] is not None]
    w = .8 / len(ks)
    for j, k in enumerate(ks):
        xs = np.arange(len(dr)) + (j - (len(ks) - 1) / 2) * w
        hv = [d[f"{k}_alarm"] if d[f"{k}_alarm"] is not None else np.nan for d in dr]
        b.bar(xs, hv, w * .92, color=MODEL_C[k],
              label=f"{k} ({cj['away'][k]['alarms_tester_day']:.1f} alarms away from drifts / tester / day)")
    for i, d in enumerate(dr):
        b.plot([i - .45, i + .45], [d["first_reject_h"]] * 2, color=RED, lw=2.5, zorder=5)
    b.plot([], [], color=RED, lw=2.5, label="first reject")
    b.set_xticks(np.arange(len(dr)), [f"{d['tester']} fixture {d['fixture']}\n{d['signal']} {d['mode']}, {d['rate']:.0f} %/h"
                                     for d in dr])
    b.set_ylabel("Hours from the drift's start to the alarm")
    b.set_title(f"Docker demo: {cj['days']:.0f} simulated days, {len(dr)} drifts, same readings")
    b.set_ylim(0, max(max(d[f"{k}_alarm"] or 0 for k in ks) for d in dr) * 1.55)
    b.legend(fontsize=10, frameon=False, loc="upper left")
    b.grid(axis="x", visible=False)
    fig.text(0.01, -0.06, "Real weeks: the trees never saw them; the lines were set on them (tuning period, not a held-out "
             "test). Demo: v5 live, the others in shadow on the same readings.", fontsize=10, color=INK2)
    save(fig, "11_v5b.png")


def main():
    os.makedirs(OUT, exist_ok=True)
    ls = pd.read_csv(os.path.join(D, "leadsum.csv"))
    l5 = pd.read_csv(os.path.join(D, "lead_v5.csv"))
    lt_all = pd.read_csv(os.path.join(HERE, "out", "leadtime_all.csv"))
    cj = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else None
    if len(sys.argv) > 2:
        fig_v5b(ls, json.load(open(sys.argv[2])))
    fig_lead(ls, l5)
    fig_fixtures(pd.read_parquet(os.path.join(D, "fixtures.parquet")), pd.read_parquet(os.path.join(D, "events.parquet")),
                 pd.read_csv(os.path.join(D, "lines_v5.csv"), index_col=0))
    fig_warnings()
    fig_machines(pd.read_csv(os.path.join(D, "machines.csv")))
    if cj:
        fig_demo(cj)
    fig_summary(ls, l5, lt_all, cj)


if __name__ == "__main__":
    main()
