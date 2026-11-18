"""Builds docs/WP2_Model_Overview.pdf: purpose, data, inputs/outputs, training and drift results.

Run from Work-Package-2/:
  uv run --no-project --with pandas --with pyarrow --with matplotlib --with reportlab \
      python wp2_p2p4/docs/make_overview_pdf.py

Reads only out/eval_all_s0*.csv (results) and a few WP1 columns (counts per day / quality checks).
No serial numbers are read or printed.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
WP2 = os.path.dirname(HERE)
OUT = os.path.join(WP2, "out")
IMG = os.path.join(HERE, "pdf_img")
DATA = os.path.join(WP2, "..", "wp1_data", "wp1_data", "explain")
PDF = os.path.join(HERE, "WP2_Model_Overview.pdf")
os.makedirs(IMG, exist_ok=True)

# palette (dataviz reference instance, light mode)
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8985", "#e4e3df"
C_COUNT, C_CUSUM, C_TREES, C_TEST = "#8a8985", "#eb6834", "#2a78d6", "#1baf7a"
NAVY = colors.HexColor("#1f3b5c")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 200})


# ---------------------------------------------------------------- data
def wp1_profile():
    prof = {}
    daily = []
    for split in ("train", "test"):
        path = os.path.join(DATA, split)
        ncols = len(pq.ParquetFile(os.path.join(path, "part-0000.parquet")).schema_arrow.names)
        d = pd.read_parquet(path, columns=["testtime", "equipmentid", "deviceid", "fixture", "attempt_no", "failed"])
        first = d[d.attempt_no == 1]
        prof[split] = dict(cols=ncols, rows=len(d), first=len(first), start=d.testtime.min(), end=d.testtime.max(),
                           machines=d.equipmentid.nunique(), devices=d.deviceid.nunique(),
                           fixtures=d.fixture.nunique(), fail=first.failed.mean())
        daily.append(first.groupby(first.testtime.dt.floor("D")).size().rename(split))
        del d, first
        q = pd.read_parquet(path, columns=["p2output", "p2error", "p4output", "p4error", "status"],
                            filters=[("attempt_no", "==", 1)])
        for s in ("p2", "p4"):
            prof[split][f"{s}_not_measured"] = ((q[f"{s}output"] == 0) & (q[f"{s}error"] == 0)).mean()
        prof[split]["status_kinds"] = q.status.nunique()
        del q
    return prof, pd.concat(daily, axis=1).fillna(0)


EV = pd.read_csv(os.path.join(OUT, "eval_all_s0.csv"))
PR = pd.read_csv(os.path.join(OUT, "eval_all_s0_pr.csv"))
BASE = float(PR.base_rate.iloc[0])
PRAUC = {"count-rule": 0.0149, "cusum": 0.7965, "trained": 0.9471}   # from out/eval_all_s0.log (test, scored once)


def row(det, budget=None):
    e = EV[EV.detector == det]
    return (e.iloc[0] if budget is None else e[e.budget == budget].iloc[0])


# ---------------------------------------------------------------- charts
def chart_daily(daily):
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    x = daily.index
    ax.bar(x, daily["train"] / 1000, width=0.85, color=C_TREES, label="WP1 train", linewidth=0)
    ax.bar(x, daily["test"] / 1000, width=0.85, color=C_TEST, label="WP1 test", linewidth=0)
    for a, b, lab in [("2026-05-01", "2026-07-01", "fit (training)"), ("2026-07-02", "2026-07-23", "tune"),
                      ("2026-07-23", "2026-08-13", "test (scored once)")]:
        mid = pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2
        ax.text(mid, 66, lab, ha="center", va="bottom", fontsize=8, color=INK2)
    for t in ("2026-07-01", "2026-07-23"):
        ax.axvline(pd.Timestamp(t), color=INK2, lw=1, ls="--")
    ax.set_ylabel("first-pass tests per day (k)")
    ax.set_ylim(0, 74)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2, fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    p = os.path.join(IMG, "daily.png"); fig.savefig(p); plt.close(fig)
    return p


def chart_compare():
    mets = [("all_detected_pct", "Drifts\ndetected"), ("all_before_1st_pct", "Alarm before\n1st reject"),
            ("small_detected_pct", "Small drifts\ndetected"), ("all_avoidable_pct", "Drift rejects\navoidable")]
    dets = [("Count rule (today)", row("count-rule"), C_COUNT), ("CUSUM", row("cusum", 0.5), C_CUSUM),
            ("Trained trees", row("trained", 0.5), C_TREES)]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    w = 0.26
    for i, (name, r, c) in enumerate(dets):
        xs = [k + (i - 1) * (w + 0.02) for k in range(len(mets))]
        vals = [r[m] for m, _ in mets]
        ax.bar(xs, vals, width=w, color=c, label=name, linewidth=0)
        for x_, v in zip(xs, vals):
            ax.text(x_, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(mets)), [l for _, l in mets])
    ax.set_ylim(0, 110); ax.set_ylabel("% of injected drifts (test)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncols=3, fontsize=8)
    fig.tight_layout()
    p = os.path.join(IMG, "compare.png"); fig.savefig(p); plt.close(fig)
    return p


def chart_tradeoff():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, m, title in [(axs[0], "all_detected_pct", "Drifts detected"),
                         (axs[1], "all_before_1st_pct", "Alarm before the 1st reject")]:
        for det, name, c in [("cusum", "CUSUM", C_CUSUM), ("trained", "Trained trees", C_TREES)]:
            e = EV[EV.detector == det].sort_values("false_alarms_mday")
            ax.plot(e.false_alarms_mday, e[m], color=c, lw=2, marker="o", ms=4.5, label=name)
            ax.annotate(name, (e.false_alarms_mday.iloc[-1], e[m].iloc[-1]), xytext=(4, -10 if det == "cusum" else 4),
                        textcoords="offset points", fontsize=7.5, color=INK2)
        r = row("count-rule")
        ax.plot([r.false_alarms_mday], [r[m]], marker="s", ms=6, color=C_COUNT, ls="none", label="Count rule (today)")
        ax.annotate("count rule", (r.false_alarms_mday, r[m]), xytext=(6, 2), textcoords="offset points",
                    fontsize=7.5, color=INK2)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("false alarms per machine per day")
        ax.set_ylim(-3, 100)
    axs[0].set_ylabel("% of injected drifts (test)")
    axs[1].legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    p = os.path.join(IMG, "tradeoff.png"); fig.savefig(p); plt.close(fig)
    return p


def chart_real():
    e = EV[EV.detector == "trained"].sort_values("budget")
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    for col, name, c in [("all_detected_pct", "Injected drifts detected", C_TREES),
                         ("real_detected_pct", "Real reject clusters alarmed", C_CUSUM),
                         ("real_before_1st_pct", "Real clusters alarmed before 1st reject", C_TEST)]:
        ax.plot(e.budget.astype(str), e[col], color=c, lw=2, marker="o", ms=4.5, label=name)
    ax.set_xlabel("false-alarm budget (alarms per machine per day)")
    ax.set_ylabel("% (test)")
    ax.set_ylim(0, 100)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7.5)
    fig.tight_layout()
    p = os.path.join(IMG, "real.png"); fig.savefig(p); plt.close(fig)
    return p


# ---------------------------------------------------------------- pdf helpers
SS = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=SS["Heading1"], fontSize=15, textColor=NAVY, spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("h2", parent=SS["Heading2"], fontSize=11.5, textColor=NAVY, spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("body", parent=SS["BodyText"], fontSize=9.5, leading=13.2, spaceAfter=5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10.5, textColor=colors.HexColor(INK2))
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.3, leading=10.4, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
CAP = ParagraphStyle("cap", parent=SMALL, alignment=TA_CENTER, spaceAfter=8)
TITLE = ParagraphStyle("title", parent=SS["Title"], fontSize=21, textColor=NAVY, leading=26, spaceAfter=4)
SUB = ParagraphStyle("sub", parent=BODY, fontSize=10.5, textColor=colors.HexColor(INK2), alignment=TA_CENTER)


def P(t, s=BODY):
    return Paragraph(t, s)


def bullets(items):
    return [Paragraph(t, BUL, bulletText="•") for t in items]


def table(rows, widths, hl_rows=(), zebra=True):
    data = [[P(c, CELLB) for c in rows[0]]] + [[P(str(c), CELL) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9c8c3")),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        for i in range(2, len(data), 2):
            st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f4f3f0")))
    for i in hl_rows:
        st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#e3eefb")))
    t.setStyle(TableStyle(st))
    return t


def fig(path, w_mm, caption):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(path).getSize()
    return KeepTogether([Image(path, width=w_mm * mm, height=w_mm * mm * ih / iw), P(caption, CAP)])


def footer(c, doc):
    c.saveState()
    c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor(MUTED))
    c.drawString(18 * mm, 10 * mm, "WP2 - P2/P4 output drift early warning - model overview")
    c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"page {doc.page}")
    c.restoreState()


def pct(x, d=1):
    return f"{100 * x:.{d}f} %"


# ---------------------------------------------------------------- content
def build():
    prof, daily = wp1_profile()
    tr, te = prof["train"], prof["test"]
    g_daily, g_cmp, g_trade, g_real = chart_daily(daily), chart_compare(), chart_tradeoff(), chart_real()
    T05, C05, CR = row("trained", 0.5), row("cusum", 0.5), row("count-rule")
    s = []

    # ---- title + summary
    s += [Spacer(1, 6 * mm), P("WP2 - P2 / P4 Output Drift Early Warning", TITLE),
          P("Model overview: purpose, data, training and drift-prediction results", SUB),
          P("Sensata CFT tester - 20 machines - data May-Aug 2026 - report date 18 Nov 2026", SUB),
          Spacer(1, 6 * mm)]
    summ = [["At a glance", ""],
            ["What it does", "Watches every fixture's P2 and P4 output error over time and raises a <b>warning</b>, then an "
             "<b>alarm</b>, when the error starts moving towards the reject limit - before units fail."],
            ["Model", "Gradient-boosted decision trees (supervised binary classification) on 15 streaming features "
             "per machine x device x fixture x signal."],
            ["Labels", "Known drifts (steps and ramps) injected into real, healthy production data - the data has no "
             "record of when a fixture really drifted."],
            ["Headline (test)", f"At 0.5 false alarms per machine per day the trees catch <b>{T05.all_detected_pct:.0f} %</b> "
             f"of injected drifts, <b>{T05.all_before_1st_pct:.0f} %</b> before the first reject, median delay "
             f"<b>{T05.all_median_delay_units:.0f} units</b>. Today's count rule: {CR.all_detected_pct:.0f} % / "
             f"{CR.all_before_1st_pct:.0f} %."],
            ["Base rate", f"{pct(BASE, 2)} of test rows are drifting. Accuracy is never reported: \"never alarm\" would "
             f"score {pct(1 - BASE)}."],
            ["Main limitation", f"On the {int(T05.real_clusters)} <i>real</i> reject clusters in test the trees alarm on "
             f"only {T05.real_detected_pct:.0f} % at this budget. Real faults often look different from the drift we "
             "defined; a fault log is needed to fix this."]]
    t = table(summ, [36, 138], zebra=False)
    t.setStyle(TableStyle([("SPAN", (0, 0), (-1, 0)), ("BACKGROUND", (0, 1), (0, -1), colors.HexColor("#eef2f7"))]))
    s += [t, PageBreak()]

    # ---- 1 purpose
    s += [P("1. Purpose of the model", H1),
          P("At the end of the line, the CFT tester checks each pressure sensor at several test pressures. "
            "<b>P2 and P4 are output tests</b>: the sensor's electrical output at a known test pressure is compared with "
            "the expected output for that device. If the error is larger than the device's tolerance, the unit is "
            "rejected. They are <i>not</i> leak tests (P1, P3 and P5 are the leak steps)."),
          P("A fixture (the test nest a unit sits in) can slowly drift: wear, contamination or a calibration "
            "offset push its readings away from target, unit after unit. Today the floor reacts when a fixture has "
            "<b>3 rejects in its last 200 units</b>. That rule only fires after units have already been rejected."),
          P("WP2 turns this around. It follows each fixture's output error as a time series and warns when "
            "the error is <b>moving towards the limit</b>, while units are still passing."),
          P("Why it matters", H2)]
    s += bullets([
        "<b>Fewer bad rejects and retests.</b> A drifting fixture rejects good parts and sends them to retest or scrap. "
        f"On injected drifts, {T05.all_avoidable_pct:.0f} % of the drift rejects would have been avoidable with the trees, "
        f"against {CR.all_avoidable_pct:.0f} % with the count rule.",
        "<b>Earlier action.</b> Median time from drift onset to alarm falls from "
        f"{CR.all_median_delay_h:.1f} h (count rule) to {T05.all_median_delay_h:.1f} h.",
        "<b>Catches small drifts.</b> Slow, small drifts may never reach 3 rejects in 200. The count rule found "
        f"{CR.small_detected_pct:.0f} % of them, the trees {T05.small_detected_pct:.0f} %.",
        "<b>Controlled false alarms.</b> Every alarm sends someone to the machine. Thresholds are set from a "
        "false-alarm <i>budget</i> (alarms per machine per day) that Sensata chooses, not from accuracy.",
        "<b>A route to a live monitor.</b> The same code runs as a streaming monitor (live.py, Streamlit app.py)."])

    s += [P("How the pipeline is built", H2)]
    steps = [["Step", "File", "What it does"],
             ["a. Clean", "load.py", "One row per first-attempt test. Each unit gets v = 100 x error / tolerance: "
              "0 = on target, +/-100 = reject limit. Placeholders become missing, never zero."],
             ["b. Check", "check_reject_rule.py", "Confirms |v| &gt; 100 reproduces the tester's own reject verdict "
              "(99.2 % agreement for P2, 99.6 % for P4)."],
             ["c. Describe", "features.py", "15 streaming features per machine x device x fixture x signal."],
             ["d. Label", "labels.py", "Injects known drifts (steps, ramps) into real healthy data: the ground truth."],
             ["e. Score", "detectors.py", "Count rule (today), CUSUM (statistics) and trained trees (ML), plus the "
              "warning/alarm tracker."],
             ["f. Measure", "evaluate.py", "Time split, thresholds from a false-alarm budget, test slice scored once."],
             ["g. Alert", "alerts.py, live.py, app.py", "Saves the model, lists alerts, streams them in a local monitor."]]
    s += [table(steps, [22, 38, 114])]

    # ---- 2 data
    s += [PageBreak(), P("2. The data: WP1 'explain' folder", H1),
          P("WP2 uses the dataset prepared in WP1 (<font face='Courier'>wp1_data/explain/{train,test}/part-0000.parquet"
            "</font>). Each row is one test of one unit on the CFT tester. WP1 fixed the train/test split by time, "
            "with no serial number in both, and WP2 keeps it unchanged."),
          table([["", "WP1 train", "WP1 test"],
                 ["Period", f"{tr['start']:%d %b %Y} - {tr['end']:%d %b %Y}", f"{te['start']:%d %b %Y} - {te['end']:%d %b %Y}"],
                 ["Rows (all attempts)", f"{tr['rows']:,}", f"{te['rows']:,}"],
                 ["First-attempt rows (used)", f"{tr['first']:,}", f"{te['first']:,}"],
                 ["Columns", tr["cols"], te["cols"]],
                 ["Machines / devices / fixture positions", f"{tr['machines']} / {tr['devices']} / {tr['fixtures']}",
                  f"{te['machines']} / {te['devices']} / {te['fixtures']}"],
                 ["Unit failed (any reason, 1st attempt)", pct(tr["fail"], 2), pct(te["fail"], 2)],
                 ["P2 not measured (output = error = 0)", pct(tr["p2_not_measured"]), pct(te["p2_not_measured"])],
                 ["P4 not measured (output = error = 0)", pct(tr["p4_not_measured"]), pct(te["p4_not_measured"])],
                 ["Distinct status texts", f"{tr['status_kinds']:,}", f"{te['status_kinds']:,}"]],
                [70, 52, 52]),
          Spacer(1, 3 * mm),
          fig(g_daily, 172, "Figure 1 - First-attempt tests per day. WP2 cuts WP1 train into a fit slice and a "
                            "tune slice by time; WP1 test is the WP2 test slice.")]
    s += [P("What the 94 columns contain", H2),
          table([["Group", "Columns", "Meaning"],
                 ["Identity and time", "serialno, testtime, split, deviceid, equipmentid, fixture",
                  "Which unit, when, which product type, which machine, which test nest. Serial numbers are hashed "
                  "by WP2 and never written out."],
                 ["Outcome", "failed, status", "Tester verdict (0/1) and the free-text reason, e.g. 'GOOD', "
                  "'6: P2 Error Percent', 'V_Out_HighP2:', '0: P1--Leak During Meas'."],
                 ["Attempt history", "attempt_no, is_retest, prev_failed, fx_recent_fail, mc_recent_fail",
                  "Retest information and recent fail rates of the fixture and machine (WP1 features)."],
                 ["Time of day", "hour, dow", "Hour and day of week."],
                 ["Electrical", "vcc, icc, tempoutput, tempoutputmaster, scidc23", "Supply voltage/current, "
                  "temperature outputs, a device-specific reading."],
                 ["Pressure steps", "p1-p5 press; p1/p3/p5 leakrate; p2/p4 output, error; atmos* (two sets)",
                  "P1, P3, P5 are leak steps. <b>P2 and P4 are output steps</b> (output and error vs expected). "
                  "Atmos = the reading at atmospheric pressure."],
                 ["Process", "errorcode, cycletime", "Tester error code and cycle time."],
                 ["WP1 derived", "p2/p4 _tested, _rel_dev, _dev_tol; &lt;col&gt;_missing, &lt;col&gt;_dev",
                  "Whether P2/P4 ran; deviation from target relative to the target and to the tolerance; a "
                  "missing flag and a deviation for every raw reading."]],
                [28, 62, 84])]
    s += [P("Data rules applied", H2)]
    s += bullets([
        "<b>First attempts only</b> (attempt_no = 1): a retest of a rejected unit would double-count the same problem.",
        "<b>Null is not zero.</b> 65535, 9999, 999, -999 and output = 0 are placeholders. Output and error both 0 "
        "means 'not measured' (e.g. the device has no P4 step, or P4 was skipped because P2 already failed).",
        "<b>Pneumatic failures are not output rejects.</b> P2/P4 stability, fill timeout, Mensor and pressure-tolerance "
        "fails are kept out of the output label.",
        "<b>Device limits</b> (target, tolerance) were solved back from WP1's _rel_dev and _dev_tol columns and match "
        "the real limits file (DPSCFTLimits.rpt) on 127 of 127 devices.",
        "P2 output rejects are rare: 0.21 % of tested units in train; P4: 0.06 %."])

    # ---- 3 inputs/outputs
    s += [Spacer(1, 4 * mm), P("3. Input and output columns", H1),
          P("Raw columns read from WP1", H2),
          P("Of the 94 columns, WP2 reads only what it needs: <font face='Courier'>serialno</font> (hashed at once), "
            "<font face='Courier'>testtime, equipmentid, deviceid, fixture, attempt_no, failed, status</font>, and for "
            "P2 and P4 <font face='Courier'>press, output, error, _tested</font>, plus <font face='Courier'>_rel_dev, "
            "_dev_tol</font> to recover the limits. From these the cleaner builds one number per unit and signal:"),
          P("<b>v = 100 x error / tolerance</b> &nbsp; (0 = on target, +100 / -100 = at the reject limit; missing when "
            "not measured)"),
          P("The 15 model inputs (features)", H2),
          P("The model never sees a single unit in isolation. Each feature is updated as units stream in, separately for "
            "every <b>machine x device x fixture x signal</b> (P2 or P4). One feature row is produced per unit tested.", BODY)]
    feats = [["Feature", "Plain meaning"],
             ["d_s, d_m, d_l", "Departure of the fixture from its own normal, smoothed over ~30, 100 and 300 units, "
              "in noise units, with the machine-wide move removed so one bad fixture stands out."],
             ["abs_d_s, abs_d_m", "Size of the short and medium departure, either direction."],
             ["trend", "Is the departure still growing, and towards the nearer limit (sigma per 100 units)?"],
             ["toward", "+1 if the fixture is moving towards the limit it already leans to, -1 if back to target."],
             ["cusum", "Cumulative sum of small shifts that keep going (noise-corrected: units are autocorrelated, "
              "lag-1 ~0.3)."],
             ["headroom", "Distance from the current level to the limit, as a share of tolerance."],
             ["eta_log", "log10 of the estimated units until the limit is reached at the current trend."],
             ["near_g", "Share of recent units at 80-100 % of tolerance."],
             ["near_diff", "That share minus the average of the other fixtures on the same machine and device."],
             ["rej_diff", "Recent reject share minus the other fixtures' average."],
             ["rej_w200", "Rejects in the last 200 units (the count rule's own quantity)."],
             ["warm", "How much history the fixture has (trusted after ~120 units)."]]
    s += [table(feats, [32, 142])]
    s += [P("Target and outputs", H2)]
    s += bullets([
        "<b>Training target (label):</b> 1 while an injected drift has moved the unit by at least 10 % of tolerance, "
        "otherwise 0.",
        "<b>Model output per row:</b> the probability that this fixture is drifting now (0-1).",
        "<b>Alert output:</b> warnings and alarms per machine / device / fixture / signal, with start time, end time, "
        "score and the 'why' (which features drove it). A warning or alarm needs 3 scores in a row above its "
        "threshold, and clears only after 60 units in a row comfortably below."])

    # ---- 4 training
    s += [PageBreak(), P("4. How the model is trained, and why", H1),
          P("Kind of learning", H2),
          P("<b>Supervised binary classification</b> with gradient-boosted decision trees (scikit-learn "
            "HistGradientBoostingClassifier: 250 trees, learning rate 0.06, up to 31 leaves, L2 = 1.0, fixed seed)."),
          P("Why trees: the 15 features already describe the physics (departure, trend, CUSUM), so a deep model adds "
            "little. Trees train in minutes, need no scaling, handle missing values, and the features behind each alarm "
            "can be shown to an engineer. Two simple detectors are kept for comparison: today's <b>count rule</b> "
            "(3 rejects in 200) and a classical <b>CUSUM</b> change detector, which needs no training and serves as the "
            "fallback for a new machine or device."),
          P("Why an Isolation Forest was not used: it scores single units against a fixed population, so it cannot see "
            "a fixture creeping for 50 units, and single units are noisy (0.46 % of healthy units reach 80 % of "
            "tolerance by chance).", SMALL),
          P("Where the labels come from: injected drift", H2),
          P("The data has no record of when a fixture actually drifted, so known drifts were created:")]
    s += bullets([
        "Take real, healthy production data; at random times add a drift to one fixture.",
        "<b>Step</b>: a jump of 30-70 % of tolerance (large) or 10-30 % (small). <b>Ramp</b>: 6-28 % of tolerance per "
        "hour (large) or 1-6 % per hour (small). The drift goes towards the side the fixture already leans to.",
        "Units pushed past +/-100 become rejects; a P2 reject removes that unit's P4 reading, as on the tester.",
        "An episode ends as the floor would end it: after 5 drift rejects (recalibration) or after 14 hours.",
        "771 episodes across 20 machines, about 0.5 per machine per day."])
    s += [P("The noise, autocorrelation, changeovers and machine-wide moves are all real; only the drift is synthetic, "
            "and its start is known exactly.")]
    s += [P("Imbalance, splits and thresholds", H2)]
    s += bullets([
        "Only ~1.2-1.5 % of rows are positive. Positives get up to 20x weight; negatives are subsampled to 3 M rows.",
        "Rows inside a <i>real</i> reject cluster that no injected drift explains are left out of training (they could "
        "be real drifts, so they are neither positive nor negative).",
        "Split by time, never at random; the code checks that no serial number is in more than one slice.",
        "Alarm thresholds are picked on the <b>tune</b> slice as the lowest threshold that stays within each "
        "false-alarm budget (0.1, 0.25, 0.5, 1, 2 per machine per day). The test slice is scored once."])
    s += [table([["Slice", "Dates (2026)", "Feature rows", "Injected episodes", "Base rate", "Used for"],
                 ["fit", "1 May - 1 Jul", "4,129,050", "443", "1.24 %", "training the trees"],
                 ["tune", "2 Jul - 23 Jul", "1,607,684", "175", "1.32 %", "choosing alarm thresholds"],
                 ["test", "23 Jul - 12 Aug", "1,243,309", "153", "1.49 %", "reported, scored once"]],
                [16, 30, 26, 28, 22, 52])]

    # ---- 5 results
    s += [PageBreak(), P("5. Drift prediction results", H1),
          P(f"All numbers are from the test slice (23 Jul - 12 Aug 2026, all 20 machines, 153 injected drift episodes, "
            f"{int(T05.real_clusters)} real reject clusters), scored once. <b>Base rate: {pct(BASE, 2)} of rows are "
            "drifting.</b> The main operating point is a budget of 0.5 false alarms per machine per day."),
          table([["Measure (test)", "Count rule (today)", "CUSUM", "Trained trees"],
                 [f"Row-level PR-AUC (base rate {BASE:.3f})", f"{PRAUC['count-rule']:.3f}", f"{PRAUC['cusum']:.3f}",
                  f"<b>{PRAUC['trained']:.3f}</b>"],
                 ["False alarms / machine / day", f"{CR.false_alarms_mday:.2f}", f"{C05.false_alarms_mday:.2f}",
                  f"<b>{T05.false_alarms_mday:.2f}</b>"],
                 ["Drifts detected", f"{CR.all_detected_pct:.1f} %", f"{C05.all_detected_pct:.1f} %", f"<b>{T05.all_detected_pct:.1f} %</b>"],
                 ["Alarm before the 1st reject", f"{CR.all_before_1st_pct:.1f} %", f"{C05.all_before_1st_pct:.1f} %",
                  f"<b>{T05.all_before_1st_pct:.1f} %</b>"],
                 ["Median delay", f"{CR.all_median_delay_units:.0f} units / {CR.all_median_delay_h:.1f} h",
                  f"{C05.all_median_delay_units:.0f} units / {C05.all_median_delay_h:.1f} h",
                  f"<b>{T05.all_median_delay_units:.0f} units / {T05.all_median_delay_h:.1f} h</b>"],
                 ["Drift rejects avoidable", f"{CR.all_avoidable_pct:.0f} %", f"{C05.all_avoidable_pct:.0f} %",
                  f"<b>{T05.all_avoidable_pct:.0f} %</b>"],
                 ["Large drifts detected", f"{CR.large_detected_pct:.1f} %", f"{C05.large_detected_pct:.1f} %",
                  f"<b>{T05.large_detected_pct:.1f} %</b>"],
                 ["Small drifts detected", f"{CR.small_detected_pct:.1f} %", f"{C05.small_detected_pct:.1f} %",
                  f"<b>{T05.small_detected_pct:.1f} %</b>"]],
                [62, 38, 36, 38]),
          Spacer(1, 3 * mm),
          fig(g_cmp, 168, "Figure 2 - Detection on injected drifts at the 0.5 budget (count rule has no budget).")]
    pr = PR.copy()
    pr_rows = [["Detector", "Budget", "Alarm precision", "Alarm recall", "Warning precision", "Warning recall"]]
    for _, r in pr.iterrows():
        b = "-" if pd.isna(r.budget) else f"{r.budget:g}"
        wp = "-" if pd.isna(r.warn_precision) else f"{r.warn_precision:.3f}"
        wr = "-" if pd.isna(r.warn_recall) else f"{r.warn_recall:.3f}"
        name = {"count-rule": "Count rule", "cusum": "CUSUM", "trained": "Trained trees"}[r.detector]
        pr_rows.append([name, b, f"{r.alarm_precision:.3f}", f"{r.alarm_recall:.3f}", wp, wr])
    hl = [i for i, r in enumerate(pr_rows) if r[0] == "Trained trees" and r[1] == "0.5"]
    s += [PageBreak(), P("The trade-off dial", H2),
          P("A lower budget gives fewer false alarms but slightly fewer and later detections. The trees stay ahead of "
            f"CUSUM at every budget: at 0.1 false alarms per machine per day they still catch "
            f"{row('trained', 0.1).all_detected_pct:.0f} % of drifts ({row('trained', 0.1).all_before_1st_pct:.0f} % "
            f"before the first reject); at 1.0 they catch {row('trained', 1.0).all_detected_pct:.0f} %. "
            "Sensata picks the budget."),
          fig(g_trade, 172, "Figure 3 - Detection against the false alarms actually measured on test, one point per "
                            "budget (0.1, 0.25, 0.5, 1, 2)."),
          P("Row-level precision and recall", H2),
          P(f"Every test row is a unit; a row is positive when it belongs to an injected drift (base rate "
            f"{pct(BASE, 2)}, {int(PR.positives.iloc[0]):,} of {int(PR.rows.iloc[0]):,} rows). Precision = share of "
            "flagged rows that are truly drifting; recall = share of drifting rows that were flagged."),
          table(pr_rows, [32, 18, 30, 30, 32, 30], hl_rows=hl)]

    s += [PageBreak(), P("Real reject clusters: the honest limitation", H2),
          P(f"Injected drifts are the drift <i>we defined</i>: a gradual or step shift of one fixture. The test slice also "
            f"has {int(T05.real_clusters)} <b>real</b> reject clusters. At the 0.5 budget the trees alarm on only "
            f"{T05.real_detected_pct:.0f} % of them, {T05.real_before_1st_pct:.1f} % before the first reject. At a budget of "
            f"2 this rises to {row('trained', 2.0).real_detected_pct:.0f} % ({row('trained', 2.0).real_before_1st_pct:.0f} % "
            f"before the first reject). The count rule 'catches' {CR.real_detected_pct:.0f} %, but only because a reject "
            "cluster is by definition what the count rule fires on."),
          fig(g_real, 172, "Figure 4 - Trained trees by budget: injected drifts against real reject clusters."),
          P("Many real clusters look different: sudden faults, a single bad batch, pneumatic problems, and about two "
            "thirds of them hit several fixtures on the same machine at once (machine-wide). Without a fault log we "
            "cannot tell which real clusters were drifts.")]
    s += [P("6. What is needed next", H1)]
    s += bullets([
        "<b>The engineers' fault log</b>: real labels, so the model can be trained and measured on real faults, with "
        "lead time against the engineers' own mark.",
        "<b>Calibration history and CAL machine ID / time</b> (May-Aug): link each unit to its calibration and build "
        "streams in calibration order; reset at each recalibration (the recal input is already wired in).",
        "<b>Machine-level detector</b> for faults that hit several fixtures at once.",
        "<b>Shadow mode</b>: run live next to the count rule, log alerts, and compare against what the floor did."])
    s += [P("Most of the pipeline carries over: re-key the streams, swap injected labels for logged faults, and retrain.")]
    s += [Spacer(1, 4 * mm),
          P("Sources: out/eval_all_s0.csv, out/eval_all_s0_pr.csv and out/eval_all_s0.log (full run, all 20 machines, "
            "seed 0, test scored once); WP1 explain parquet (column counts and data quality). Regenerate with "
            "wp2_p2p4/docs/make_overview_pdf.py.", SMALL)]

    doc = SimpleDocTemplate(PDF, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=18 * mm, title="WP2 P2/P4 Drift Early Warning - Model Overview",
                            author="WP2", subject="Model purpose, data, training and results")
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print("wrote", PDF)


if __name__ == "__main__":
    build()
