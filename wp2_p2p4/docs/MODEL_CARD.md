# WP2 P2/P4 early warning — model card

One page on what WP2 does, the setup it is frozen at, how good it is, how to check it, and its limits.
Every number below comes from the scripts named next to it; rerun them to reproduce.

## What it does

For every CFT tester fixture stream (machine, product, fixture position, signal P2 or P4) it watches the
unit-by-unit P2/P4 **output error in % of tolerance** and raises an alert when the fixture is **drifting towards
its limit, before the floor rule fires** (3 rejects in the last 200 units on one fixture). Each alert names the
machine, product, fixture and signal, when the drift started, how far it has moved and how many units are left
before the limit at the current trend.

It never uses a unit's own result to warn about that unit. Every input comes from earlier units on the stream.

## Frozen setup — "CUSUM OR real-reject trees", about 1.5 alerts per machine per day

| part | what it is | setting |
|---|---|---|
| inputs | 15 streaming features per stream (`features.py`): short / medium / long departure from the fixture's own centre, trend, CUSUM, room left to the limit, units to the limit, share near the limit, recent rejects; the machine-wide move is removed. **From v3 the trees also get 10 more** (`extras.py`): the applied test pressure of that step (departure from its own normal, against the machine's other fixtures, how unsteady) and the same unit's other output signal (P4 for a P2 stream and the reverse: shift, CUSUM, room to the limit, share near the limit) | own centre warms up over 120 units; restarts after 12 h idle or a recalibration; pressure centre over its first 120 units |
| channel 1 | **CUSUM** on the departure towards the limit (no training) | threshold tuned on the tune slice at 1.0 false alarm / machine / day |
| channel 2 | **real-reject trees** (`realtarget.py` "real"): gradient-boosted trees taught the quiet run-up to a new real reject cluster (no reject in the previous 500 units, 3+ in the next 200) | threshold tuned on the tune slice at 1.0 / machine / day |
| alert | either channel raises (`combine.py`); 3 scores in a row over the threshold to raise; an alarm steps down to a warning after 30 scores in a row under half its alarm line; 60 quiet units to clear | pair (1.0 + 1.0) chosen on the tune slice for a total of 2.0 |
| limits | real `DPSCFTLimits.rpt` (P2/P4 OutputTarget, OutputTol per product, 528 products) | `load.limits()`; equal to the back-solved limits on all 127 product-signals in the data |

Why this setup: CUSUM's alerts are followed by the most extra real rejects but come late; the real-reject trees
warn before the first reject far more often but point less sharply. Together they keep CUSUM's extra rejects and
add most of the trees' early warning (table below). Over 5 seeds it is the steadiest of the settings tried.

Checked and **not** used (each over seeds 0–4 on both exams):
- WP1's inputs in the trees (`wp1inputs.py`): reject counts gave no reliable gain; product and machine made it
  worse.
- Lot awareness (`lotcheck.py`, LotID from WP1's raw export): lots change every ~65 units and machine-wide, which
  WP2's machine-move correction already removes; about 7 % of CUSUM's and 2 % of the frozen pair's alerts come
  right after a lot change.
- Retest-confirmed labels (`retest.py --train`): 68 % of first-test P2/P4 output rejects pass on retest (46 % on
  the same fixture, 70–80 % elsewhere), so most rejects are fixture / test rejects. Teaching the trees only those
  (or leaving bad parts out) warned before the 1st reject less often (−3 to −13 points) with no gain elsewhere:
  the current label is already mostly fixture rejects.

**Adopted in v3** (seed 0 only, `sigextra.py`; chosen by the user knowing the trade-off below):
- Applied test pressure (4 inputs: its departure from the stream's own centre, against the machine's other
  fixtures, and how unsteady it is) and the fixture's other output signal for the same unit (6 inputs: shift,
  CUSUM, room to the limit, share near the limit). Same label, fit rows and tuning as the frozen trees; paired
  with CUSUM as combine.py. On tune, both together warned before the 1st reject on 45 % of new clusters vs 34 %
  (pressure alone 40 %, other signal alone 40 %); the trees put ~40 % of their splits on the new inputs. On the
  test slice (scored once, 55 new clusters, ~1.64 alerts / machine / day): before the 1st reject **40 % vs 31 %**,
  caught 58 % vs 55 %, but extra rejects after alerts **+85 vs +130** (lift 1.24 vs 1.42). On WP1's floor-rule
  test (real data) the version alerted less (1.24 vs 1.63 / machine / day) and came first less often (17.7 % vs
  20.2 %, 4.5 h vs 6.5 h earlier). Earlier on new clusters but less sharp, and not better on WP1's test. Re-check
  it on a newer export (and the P1 / P3 / P5 leak rates in WP1's raw export, not yet tried).

## How an alarm lets go — the step-down (`stepdown.py`, from v2)

Up to v1 an alarm was latched: it stayed up until the stream had 60 readings in a row under 0.8 x the warning
line. CUSUM's warning line is low (0.26), so on the test slice an alarm stayed up a median of 138 readings after
its score last touched the alarm line (p90 448; trees 213 / 1,025). From v2 an alarm **steps down to a warning**
after 30 readings in a row under half its alarm line; the warning clears as before. (CUSUM itself forgets fast:
once the fixture is back on centre it falls by at least 0.5 per reading.)

A drift that comes back now raises a new alarm, which spends false-alarm budget, so each rule was compared with
its own re-tuned thresholds, chosen on the tune slice exactly as combine.py chooses the pair (total 2.0). Rules
tried: latched, 0.5 x alarm for 60 / 30 readings, 0.25 x alarm for 30. "0.5 x alarm, 30" warned before the
first reject on the most new clusters on tune and was taken; its alarm lines rose to CUSUM 7.19 (from 5.58) and
trees 0.380 (from 0.358); warning lines unchanged. Test slice, seed 0, scored once:

| | alerts / machine / day | new clusters warned before 1st reject | new clusters caught | extra rejects | readings in alarm after the score fell back, median / p90 (CUSUM; trees) | time in alarm |
|---|---|---|---|---|---|---|
| latched (v1) | 1.56 | 27 % (11–42) | 56 % | +126 | 138 / 448; 213 / 1,025 | 100 % |
| **step-down (v2)** | 1.63 | 31 % (14–44) | 55 % | +130 | **35 / 52; 36 / 71** | **27 %** |

Catching is the same within the ranges (one or two clusters either way); alarms let go about 4x sooner. The
seed tables below were measured with the latched rule (v1).

## Warnings that mean something — warning lines by time in warning (`warnclear.py`, from v5)

Up to v4 a warning line was priced by the warnings it RAISED (evaluate.tune, 10 x the alarm budget). A warning
that never clears is raised once, so the tuner drove the lines very low (trees 0.000233 in v3, 0.000997 in v4)
and warnings stayed open: on the test slice a stream sat in warning 57 % (CUSUM) / 88 % (trees) of the time, and
on 53 / 82 of the 107 real clusters the warning had been open since before the 24 h ahead of the first reject.
The fair board scores alarms only, so nothing had checked what warnings add.

warnclear.py keeps v3's alarm lines and changes only the warning side: the warning line is the lowest that keeps
a stream in warning (or above) at most a share of the readings, and an open warning clears after n readings in a
row under f x the line. Chosen on tune, test slice scored once (107 real clusters):

| | in warning | stuck open | warned before the alarm (median lead) | false raises / machine / day |
|---|---|---|---|---|
| CUSUM, v4 rule (0.8, 60) | 57 % | 53 | 38 (9.6 h) | 7.2 |
| CUSUM, **10 % / (1.0, 30)** | 11 % | 13 | 43 (12.0 h) | 5.3 |
| CUSUM, 5 % / (1.0, 30) | 5 % | 1 | 24 (9.0 h) | 1.1 |
| trees, v4 rule (0.8, 60) | 88 % | 82 | 21 (5.7 h) | 4.8 |
| trees, **10 % / (1.0, 30)** | 10 % | 24 | 44 (1.1 h) | 2.9 |
| trees, 5 % / (1.0, 30) | 5 % | 13 | 41 (0.5 h) | 1.3 |

Taken from v5: 10 % and (1.0, 30) (`detectors.CLEAR`, `final.WARN_SHARE`). The 10 % test row was scored after
the 5 % one had been seen on test. Each channel was scored on its own, not as the pair.

## Data

| | |
|---|---|
| source | WP1's export `data/explain` (from `data/model`): first passes only (attempt 1), 18 machines, 74 products |
| fit | 2026-05-01 → 2026-07-02 (trees learn, nothing tuned) |
| tune | 2026-07-02 → 2026-07-23 (all thresholds and the channel pair chosen here) |
| test | 2026-07-23 → 2026-08-12, 20.8 days, 1.24 M readings, 107 real reject clusters of which 55 new — looked at once |
| serials | replaced by a salted hash when loaded; never written to reports |

WP1's raw export (`AI_Data_Collection.rpt`, 5.18 M rows) covers the same May → mid-August period, so there are no
further weeks to test on until a newer export is pulled.

## How good it is — test slice, mean over injection seeds 0–4 (`seeds.py`)

| alerts / machine / day | detector | new real clusters warned **before the 1st reject** | extra real rejects after alerts | lift |
|---|---|---|---|---|
| 1.28 | CUSUM alone | 13 % (9–16) | +115 (+104 to +123) | 1.54 |
| 1.09 | real-reject trees alone | 45 % (38–49) | +42 (+15 to +67) | 1.20 |
| **1.64** | **CUSUM OR trees (frozen)** | **32 % (22–42)** | **+111 (+99 to +126)** | **1.38** |

Ranges are the lowest to highest seed. "Lift" = real rejects in the 200 units after alerts ÷ the stream's normal
rate; "extra" = rejects above that normal rate (`scoreboard.py`). The same setup also catches 77 % of injected
drift episodes. For reference, WP1's per-unit risk at its 5 % level has lift 1.00 on the same board: it
flags fixtures already rejecting.

**WP1's own early-warning test** (`leadtime.py`, the 436 times the floor rule switched on, real data, alerts
counted as alerts raised so both are compared at the same volume):

| alerts / machine / day | detector | alerted before the floor rule | when first, median |
|---|---|---|---|
| 0.98 | WP1 (risk 3.2 %+) | 17.4 % | 2.8 h earlier |
| 1.02 | WP2 real-reject trees | 17.2 % | 5.6 h earlier |
| 1.43 / 1.94 | WP1 (risk 1.5 % / 0.7 %+) | 23.4 % / 27.8 % | 4.1 / 5.4 h |
| 1.58 | **WP2 frozen setup** | 18.6 % | 6.8 h earlier |

WP1 and WP2 answer different questions: WP1 "will this unit fail" (strongest once a fixture is rejecting), WP2
"is this fixture drifting, before any reject". At about one alert a day they warn first equally often, WP2 about
twice as early.

## How to check it

```
python verify.py                     # live pipeline == offline scripts (3 machines, test slice, ~1 min)
python verify.py --machines ""       # all machines
python freeze.py                     # save the frozen pair -> out/model_pair_all_s0.joblib
python risk.py                       # risk curves + error-type test -> out/risk_all_s0.joblib
python reasons.py                    # normal values for the reasons -> out/reasons_ref.json, + test check
python final.py --budgets 0.5,1.0 --tag v5b   # the shipped model (v5b): fit to Jul 23, tuned on the last 3 weeks
python wp1split.py                   # the v5b recipe on WP1's split, tested on Jul 23 - Aug 12
python export.py --pair out/model_pair_final_s0.joblib --version wp2_drift_v4
python warnclear.py --test "share 0.1 / clear 1.0,30"   # warning lines and clear rule (table above)
python stepdown.py --test none 0.5,30   # alarm step-down rules, each re-tuned (table above)
python verify.py --model out/model_pair_all_s0.joblib   # the same check for the frozen pair
python seeds.py --summary            # the table above
python leadtime.py                   # WP1's early-warning test
```

`verify.py` feeds raw tester rows to the live pipeline (`live.Live`, what the app and server run) in chunks and
checks, stream by stream, that the same readings reach the feature engine, all 15 features and the scores are
equal, and the same warnings / alarms are raised and cleared as in the offline scripts. A deliberately broken
live side fails it. For the pair it checks each channel's warnings / alarms, and that the app's alert list holds
exactly the raises of "either channel". Check 6: each alert's reasons, reject mix and risk equal the offline numbers.

The live app (`app.py`) lists the frozen pair first. Each alert says which channel raised it ("Raised by: cusum,
trees") and a score where 1 = that channel's alarm threshold.

## Context on each alert (`risk.py`)

Each alert also carries three things, all checked on the test slice before they were shown:

- **Why** (`reasons.py`): the inputs are grouped into what an operator recognises (shifted from its own normal,
  how it is moving, CUSUM, room to the limit, different from the machine's other fixtures, recent
  rejects; from v3 also test pressure unlike its normal, and the fixture's other signal). For the trees, each group in turn is set back to a healthy fixture's value (median of the fit slice's
  healthy rows) and the fall in the trees' score is that group's weight; groups taking 15 % or more are listed,
  up to 3. For CUSUM the reason is its own statistic, with its warning and alarm lines, and the shift behind it.
  A group only counts when its values really differ from normal (at least 0.5 σ of shift, 5 % of tolerance,
  1 reject, 0.2 points of reject rate, ...): without that rule the trees' fine splits made "+0.0 %" a top reason.
  The CUSUM group is not repeated for the trees when the CUSUM channel already says it. v3, on the test slice's
  1,178 trees alerts: setting the top reason alone back to normal drops the score below the warning line in 35 % of
  them. Top reasons: room to the limit 414, no single cause 324, **the fixture's other signal 234, test pressure
  101**, different from the machine's other fixtures 78, how it is moving 19, recent rejects 7, shifted 1. (v2:
  room to the limit 543, no single cause 366, how it is moving 205, others 92.) So many trees alerts rest on
  several moderate signs together, and the message says so.

- **The fixture's recent failures**: how many of its last 500 first passes failed, and with what (P2 output, P4
  output, leak, pressure, ATMOS, serial code / grading, other). When more than half are leak / pressure, the alert
  says to check seals and pneumatics before recentring. Only about 11 % of the failures that follow on a fixture
  are P2/P4 output; leaks are about a third.
- **Reject-cluster risk band** (pair only): the trees' score made into the chance of >= 3 output rejects on this
  stream in the next 200 units (isotonic on the tune slice, one curve for quiet streams and one for streams
  already rejecting, as WP1's calibration). Shown as a band, **low** or **raised** (>= 5 %), not as a promise:
  on the test weeks the percentages ran about 2x low (said 1.8 %, saw 4.0 %; said 10.9 %, saw 17 %), and no unit
  went above about 20 % (v2 numbers). v3, at the pair's 1,498 test alerts: raised band 121 alerts, about 5.8 %
  followed by a cluster; low band 1,377 alerts, 0.8 %. Brier 0.0186 against 0.0195 for the base rate (v2: raised
  164 alerts, 7.9 %; Brier 0.0187).

Checked and not used: a trained **error-type model** (HistGradientBoosting on the 15 features, the signal and the
fixture's reject mix over 500 / 50 units, predicting the next failure's type). On the test slice it was no better
than simply showing the fixture's own recent mix (log loss 1.42 vs 1.41 on every unit, 1.27 vs 1.30 at alerts;
both far better than the plant-wide mix, 1.76), so the alert shows the mix.

## The package (`export.py`, `scorer.py`)

Everything the live engine needs ships as one versioned folder, built by `python export.py`:

```
out/wp2_drift_v5/
  model.joblib    ~1 MB; plain Python / numpy / scikit-learn objects only (loads without this repo's code):
                  CUSUM lines, the 250 real-reject trees (25 inputs) and their lines, the extra inputs' settings,
                  alarm / clear rules, risk curves and
                  band, reasons' normal values and rules, failure-mix settings, the P2/P4 limits snapshot
  spec.json       the same settings for people, input columns, training window, sha256 of model.joblib and of
                  the code files it was built with
  model_card.md   this card at export time
```

```
python scorer.py info                                # what is in it, and whether the file is intact
python scorer.py score rows.parquet alerts.csv       # raw tester rows -> alert table (no serial numbers)
python scorer.py verify [--machines ""]              # sha256 check + live == offline on the package
```

The engine that runs it is `live.Live` with features.py, extras.py, load.prepare, detectors, risk.py and
reasons.py; it refuses a package built with other feature, extra-input, reason, failure-mix, risk-band, clear or
step-down rules than the code (so v1, latched, no longer loads with this code; rebuild it with `STEP_DOWN = None` to use it;
v1–v4 were built with the clear rule (0.8, 60): rebuild with `CLEAR = (0.8, 60)` to load them).

Order for the release: finish model changes -> retrain (freeze.py, risk.py, reasons.py; for the shipped model
refit on all data, as WP1 does with its model B) -> `python export.py --version wp2_drift_vN` -> `scorer.py
verify` -> move the package and the engine code into sensata2026 (`irfan_study`, its Docker setup).

v1 = the frozen setup above with latched alarms; v2 = the same trees with the alarm step-down and its re-tuned
alarm lines; v3 = v2 with the trees retrained on 25 inputs (pressure and the other signal), trees lines 0.000233 /
0.183. v1–v3 fitted to 2026-07-02. The seed tables and WP1 comparison above are v1.

**v4** (`final.py`, as WP1's model B; the first refit on all the data): v3's recipe moved forward in time. Trees fitted on
2026-05-01 → 2026-07-23 (18,958 positives, 3 weeks more than v3); both channels' thresholds, the budget pair and
the risk curves set on the newest weeks, 2026-07-23 → 2026-08-12, held back from the trees (the weeks after the
reject rate fell). Chosen there: CUSUM at 0.5 + trees at 1.0 (CUSUM warning 1.80 / alarm 10.3, trees 0.000997 /
0.191), normal values for the reasons from the fit weeks' healthy rows. On those weeks (tuning, **not a test**):
1.59 alerts / machine / day, 49 % of new clusters warned before the 1st reject. No weeks are left to test on, so
how good it is rests on v3's test; re-test on a newer export. `scorer.py verify` on all machines: all 6 checks pass. On all machines of the test slice
`scorer.py verify` passes all 6 checks.

**v5** (`final.py` with `WARN_SHARE = 0.10`, `detectors.CLEAR = (1.0, 30)`): v4's data, trees and recipe; each
channel's warning line is then set on the same tuning weeks so a stream is in warning at most 10 % of the time,
and open alerts clear after 30 readings under the warning line. Warning lines: CUSUM 2.41 (9.3 % of readings in
warning, open median 41 readings), trees 0.0764 (9.1 %, 70). The budget pair is chosen on alarms as before, but
under the new clear rule the alarm events shift slightly and the choice moved from CUSUM 0.5 + trees 1.0 to
**CUSUM 0.1 + trees 2.0** (CUSUM alarm 28.2, trees alarm 0.117): the trees carry most alarms, the CUSUM alarms
rarely. On the tuning weeks (**not a test**): 1.90 alerts / machine / day, 64 % of new clusters warned before the
1st reject. `scorer.py verify` on all machines of the test slice: all 6 checks pass.

**v5b = the shipped model** (`final.py --budgets 0.5,1.0 --tag v5b`): v5 with v4's budget pair fixed instead of
searched, so the CUSUM stays a real alarm channel. Same trees (fitted 2026-05-01 → 2026-07-23, 18,958 positives)
and v5's warning rule. Lines set on 2026-07-23 → 2026-08-12: CUSUM warning 2.41 / alarm 10.3, trees 0.0764 /
0.210 (v5: CUSUM alarm 28.2, trees 0.117). On those weeks (tuning, **not a test**): 1.49 alerts / machine / day,
49 % of new clusters warned before the 1st reject, 58 % caught, +89 extra rejects. How good the recipe is on
weeks it has not seen is the next section.

## Tested on WP1's split (`wp1split.py`, the v5b recipe)

v4–v5b are tuned on WP1's test weeks, so they have no test of their own. To test the v5b recipe the way WP1 tested
its model, the same recipe was refitted on WP1's split and the test weeks scored once:
fit 2026-05-01 → 07-15 (17,330 positives), tune 07-15 → 07-23 (alarm lines at CUSUM 0.5 + trees 1.0 false alarms /
machine / day, warning lines at 10 % of readings in warning, clear (1.0, 30)), test 07-23 → 08-12 (WP1's test
split). The 8 tuning days set lines of CUSUM 2.36 / 14.3 and trees 0.0436 / 0.261, so this tests the **recipe**,
not v5b's exact lines.

**WP1's label gives the same model.** The trees were also trained on WP1's label (any first-test status WP1 maps
to P2 / P4: output, pressure / fill, unstable, electrical; WP1 `data/failure/status_mapping.csv`). Of the 20,189
first passes WP1 counts as P2 / P4 failures, 9,512 (47 %) have a P2 / P4 reading, and those are exactly WP2's
output rejects; the rest stop before the output is read, so no fixture stream ever sees them. Both labels gave
the same positives, the same lines and the same numbers below.

Fair board, test slice (55 new clusters; ranges are 5–95 % bootstrap over machines):

| | alarms / machine / day | false alarms | new clusters warned before 1st reject | caught | extra rejects | lift |
|---|---|---|---|---|---|---|
| **CUSUM OR trees** | 1.09 | 0.89 | **42 %** (14–65) | 47 % | +84 | 1.3 |
| trees alone | 0.81 | 0.64 | 40 % (12–63) | 40 % | +26 | 1.1 |
| CUSUM alone | 0.27 | 0.25 | 4 % (0–8) | 11 % | +58 | 2.0 |

In line with v3's test (fitted to Jul 2: 40 % before the 1st reject, 58 % caught, +85) at fewer alarms.

WP1's early-warning test (`leadtime.py`: 436 floor-rule switch-ons on WP1's own test file, real data, nothing
injected; WP2 alarms raised vs WP1 alerts raised after 60 quiet units on the fixture):

| | alerts / machine / day | first | floor rule first | no alert | median lead |
|---|---|---|---|---|---|
| **WP2 CUSUM OR trees** | 0.76 | **13.1 %** | **5.0 %** | 81.9 % | **94 units / 4.5 h** |
| WP2 trees alone | 0.52 | 11.9 % | 3.4 % | 84.6 % | 97 units / 4.6 h |
| WP1 risk 5.0 %+ | 0.72 | 11.9 % | 17.2 % | 68.6 % | 46 units / 2.6 h |
| WP1 risk 3.2 %+ | 0.98 | 17.4 % | 20.2 % | 59.4 % | 46.5 units / 2.8 h |

At the same alert volume WP2 is first about as often as WP1, is late far less often (5 % vs 17 %) and warns
almost twice as early. Files: `out/wp1split_board.csv`, `out/wp1split_floor.csv`, `out/wp1split.log`.

## Limits — read before relying on it

- **One test window.** All results rest on 3 weeks (Jul 23 – Aug 12) and 55 new clusters; v4–v5b are tuned on
  those weeks and are tested only through the recipe on WP1's split (above). Re-test on a newer export before
  trusting the percentages to a few points.
- **No record of real fixes.** Without recalibration / fixture-swap logs, R2's "recentre this fixture" list
  cannot be shown to prevent rejects, and the model cannot learn what a fix looks like.
- **Scores are not probabilities.** An alert means "drifting", not "x % chance of a reject". The risk band is
  the closest thing, and its percentages did not hold from the tune to the test weeks (see above).
- **Output rejects only.** WP2 labels P2/P4 *output* failures. Pressure / stability statuses (counted by WP1)
  have no P2 / P4 reading, so a fixture stream cannot see them: training on WP1's label gives the same model
  (above).
- **Retrain** after changes to limits, recipes or firmware, and when the real-reject rate shifts (it fell about
  1.7× after late July); the retrain gate in sensata2026 (`sentinel/retrain.py`, R3) judges a new model on
  real faults against CUSUM.
