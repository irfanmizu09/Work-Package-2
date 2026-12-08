# Prompt: explain how the WP2 early-warning model is built and trained

Paste everything below the line into a new AI chat. Then add a last line saying what you need, for example "Draft a 5-minute verbal explanation for my supervisor", "Write 6 slides", or "Write the methods section of my report".

---

## Your role

You are helping me, Irfan, explain my Work Package 2 (WP2) model to my supervisors. They are process and quality engineers. They have criticised me before for not being clear about **which model is used, why, and whether ML is even needed**. Write in plain language and use short sentences. Every claim must come from the facts below. Do not invent numbers, and do not oversell the trained model. If a fact is missing, write **[ASK IRFAN]** instead of guessing.

## 1. What WP2 is for

- **Plant problem:** a CFT tester fixture slowly drifts. Units then start failing the P2 or P4 **output** test (the sensor's output compared with the expected output at a test pressure). These are not leak tests. Today the floor reacts only after rejects pile up: the rule is **"3 rejects in the last 200 units on one fixture"**.
- **WP2's goal:** warn **before** the first reject, name the machine, device, fixture and signal (P2 or P4), and keep false alarms low.
- **Scope:** CFT data only (from WP1). WP2 does **not** use CAL data, so it cannot yet answer the newer question in my supervisor's notes: "is a **CAL** fixture miscalibrating units that fail later at CFT?" (see section 8).

## 2. Data used (WP1 dataset)

- **Source:** WP1's cleaned CFT export (`wp1_data/explain/{train,test}`), about 5.18M records, 20 CFT machines, 93 devices (products).
- **Split, fixed by WP1 and never re-split:**
  - Train runs up to 2026-07-23, test runs from 2026-07-23 to 2026-08-12.
  - No serial number appears in both. Test comes strictly after train.
- **Rules applied:**
  - **First pass only** (`attempt_no == 1`). 4.9% of units are retested, and a unit that failed once is about 10.9× as likely to fail again, so retests would leak the answer.
  - **Null is not zero.** 65535, 65534, 9999, 999, -999 and -9999 are placeholders, not readings. P2/P4 output = 0, or output and error both 0, means "not measured".
  - **Serial numbers are replaced by a salted hash** and are never printed.
- **Signal:** for each unit, the P2 and P4 error in **% of that device's tolerance**: `v = 100 × error / OutputTol`.
  - 100 means the unit sits exactly at the limit. Beyond ±100 it is an out-of-band reject.
  - Because every device is measured against its own tolerance, all 93 devices can share one feature scale.
- **Limits:** there was **no DPSCFTLimit file**. Target and tolerance were **solved backwards** for each device from WP1's derived columns (`p*_rel_dev`, `p*_dev_tol`), giving one exact value per device (`out/limits.csv`, 127 device × signal rows). This needs confirming against the real file.
- **Status families:** a P2 or P4 *output* failure (Error Percent, V_Out High/Low, Error Invalid, High Rail) counts as an output reject. Pressure or pneumatic failures (Stab, Fill timeout, Mensor, Pressure tol) are kept **out** of the label.

## 3. Features: 15 per unit, computed as a live stream

A stream is one **(CFT machine, device, tester fixture, signal)**. Each new unit updates its stream's state in time order, exactly as it would run live. No future data is used.

- **Warm-up:** a stream's "centre" is learnt as the median of its first **120** measured units (WARM). After a recalibration it is re-learnt from the next 60 units.
- **Noise (sigma):** shared by the fixtures of one machine × device × signal, estimated robustly (MAD).
- **Noise inflation:** consecutive units are not independent (lag-1 autocorrelation about 0.3). Each stream group learns an inflation factor (1–6) so that CUSUM does not false-alarm on normal wander.
- **Peer correction:** each fixture is compared with the median move of the **other warm fixtures on the same machine and device** (up to 9 peers). A shift shared by the whole machine is therefore not blamed on one fixture.
- **Idle reset:** after 12 h without tests (a device changeover), the averages and CUSUM restart at the centre.

| Feature | Meaning |
|---|---|
| d_s, d_m, d_l | Short, medium and long moving average (EWMA spans 30, 100, 300 units) of departure from the fixture's centre, minus the peers' move, in sigma |
| abs_d_s, abs_d_m | Absolute values of the above |
| trend | Slope (short − long) in sigma per 100 units, signed towards the nearer limit |
| toward | +1 if the fixture is moving towards its nearer limit, −1 if away |
| cusum | CUSUM statistic (k = 0.5, capped at 40) on the peer-corrected, noise-inflated deviation |
| headroom | Distance left to the limit (100 − \|level\|, as a fraction) |
| eta_log | log10 of the estimated units until the limit is reached at the current slope |
| near_g, near_diff | Share of recent units near the limit (≥ 80% of tolerance); the same minus the peers' share |
| rej_diff | Fixture's recent reject rate minus the peers' rate |
| rej_w200 | Rejects in the last 200 units (this is the floor's rule) |
| warm | How established the stream is (0–1) |

## 4. The three detectors compared

1. **Count-rule (baseline):** alarm at 3 rejects in 200 units. This is what the floor does today.
2. **CUSUM (statistical, no training):** alarms on the `cusum` feature, counted only when the fixture is moving towards its limit. It has a warning and an alarm threshold.
3. **Trained:** scikit-learn **HistGradientBoostingClassifier**, a supervised binary classifier (gradient-boosted decision trees) on the 15 features. Settings:
   - max_iter 250, learning_rate 0.06, max_leaf_nodes 31, l2_regularization 1.0, random_state 0
   - positive-class weight = min(20, negatives ÷ positives)
   - scores are zeroed until a stream is about one-third warm

**Alarm tracker, shared by all three detectors:**
- An alarm or warning is raised only after **3 consecutive** scores above the threshold (persist = 3).
- It clears after **60** consecutive scores below 80% of the warning level.
- So one noisy unit cannot raise an alarm, and a score sitting at the threshold cannot flap on and off.

## 5. Labels: the critical weak point

Real data has **no record of when a fixture actually started drifting**, so labels were made in two ways.

- **Injected drift episodes (used for training):** a known drift is added to real, healthy data starting at a known time.
  - **Step:** "large" 30–70% of tolerance at once, "small" 10–30%.
  - **Ramp:** "large" 6–28% of tolerance per hour, "small" 1–6%, capped at 170%.
  - The drift goes towards the side the stream already leans.
  - **Conditions:** the stream is warm (at least 360 units), quiet (no real reject from 24 h before to 14 h after the start), and episodes on the same machine are at least 24 h apart. Episodes are drawn at a rate of 0.5 per machine per day.
  - **An episode ends** after 5 drift rejects (treated as recalibrated) or after 14 h.
  - **Label = 1** while the injected drift has moved the unit by at least 10% of tolerance.
  - A P2 reject sets P4 to "not measured", because the tester stops at the P2 failure.
- **Real reject clusters (scored only, never trained on):** at least 3 out-of-band rejects within 200 units of one fixture, outside any injected episode. These are the only evidence from real faults. Note that they are *defined* by the count-rule, so the count-rule catching them is circular.

**Consequence:** the trained model learnt **drifts we simulated**. Good scores on injected episodes prove it finds that kind of drift. They do not prove it finds real faults.

## 6. Training and evaluation procedure

- **Slices, all by time:**
  - **Fit:** train data before 2026-07-02 (05-01 to 07-01). 4.13M rows, 443 episodes, base rate 1.24%.
  - **Tune:** 07-02 to 07-23. 1.61M rows, 175 episodes, base rate 1.32%.
  - **Test:** WP1 test, 07-23 to 08-12. 1.24M rows, 153 episodes, base rate 1.49%. Scored **once**.
- **Fitting the trees:**
  - Every positive row is kept, plus up to **3M** randomly sampled negatives.
  - Rows inside real reject clusters are excluded.
  - Result: 3.05M rows fitted, on all 20 machines and all devices together (one shared model).
- **Thresholds:**
  - Tuned on the tune slice so that false alarms stay within a budget of **0.1 / 0.25 / 0.5 / 1 / 2 false alarms per machine per day**.
  - The warning budget is max(2, 2 × alarm budget).
- **Metrics (never accuracy; the base rate is always quoted):**
  - episodes detected (within 3 h grace), % alarmed **before the first reject**, median delay in units and hours, % of drift rejects avoidable after the alarm
  - false alarms and warnings per machine per day
  - real clusters caught
  - row-level PR-AUC
- **Saved model:** `out/model_m9990675-9990771-20190405_s0.joblib`, trained on 3 machines at budget 0.5. It was packaged for Trace Sentinel (`sensata2026/models/incoming/`) but **not registered or active**. Trace Sentinel's tester-fixture monitor runs its built-in **CUSUM** by default.

## 7. Results (all 20 machines, test slice; `out/eval_all_s0.csv`)

At about 0.2–0.5 false alarms per machine per day:

| Detector | False alarms /m/day | Injected drifts detected | Alarm before 1st reject | Median delay | Small drifts detected | Real clusters caught |
|---|---|---|---|---|---|---|
| Count-rule | 0.08 | 35.9% | 0% | 54 units / 4.1 h | 12.5% | 96.3% (circular) |
| CUSUM (budget 0.5) | 0.39 | 84.3% | 61.3% | 13 units / 0.8 h | 73.6% | 18.7% |
| Trained (budget 0.25) | 0.12 | 86.3% | 71.0% | 10 units / 0.6 h | 80.6% | 8.4% |
| Trained (budget 0.5) | 0.20 | 86.9% | 71.0% | 9 units / 0.5 h | 79.2% | 11.2% |

- Row-level PR-AUC (base rate 1.49%): count-rule 0.015, CUSUM 0.80, trained 0.95.

**Honest reading:**
- Both CUSUM and the trees catch injected drifts far earlier than today's rule.
- The trees are somewhat better on *injected* drifts, but worse than CUSUM on *real* clusters.
- With no real drift labels, **CUSUM (statistics, no ML) is the recommended detector**. The trained model is an experiment until it is tested on real, documented fixture faults.

## 8. What WP2 does not cover, and the next step (supervisor's notes, 21 Nov 2026)

The supervisor's newer question is **CAL → CFT**: a faulty **CAL** fixture (example: Cal 4, fixture 10, T3 chamber, 3 Aug) calibrates sensors wrongly. CAL still passes them, and they fail at CFT 2–6 days later. The goal is to flag the CAL fixture at CAL time.

**Planned two-layer approach:**
- **Layer 1, peer check (no labels, no ML):**
  - Inputs: the CAL coefficients (nO0Eff, nOffset1, nOffset2, nG0Eff, G1Norm, G2Norm), the post-cal check (HiErr, LowErr, HiOutput, LowOutput) and LeakRate.
  - Each fixture is compared with its sister fixtures on the same CAL machine and chamber: robust z-score (median/MAD) plus EWMA or CUSUM.
  - This is the WP2 method moved to CAL data. WP2's feature engine and evaluation code carry over.
- **Layer 2, supervised model (ML):**
  - Data: each unit's CAL row joined to its first CFT result by serial number.
  - Labels: the CFT fail flag (`Status_1`), or preferably P2Error and AtmosError as continuous targets.
  - Model ladder, all on one date-split scorecard: today's rules → peer check → Isolation Forest / PCA-T² → logistic regression → random forest → gradient-boosted trees.
  - Keep the simplest model that comes within a few points of the best.
- **Never inputs:** Fixture, TestTime, SerialNo, LotID, DeviceID, the CAL Status, and any CFT column. These are used only to group, split and label.
- **Multi-device:** standardise the coefficients within each DeviceID, train one shared model, then check it device by device. A device gets its own model or threshold only if the per-device check shows the shared model failing it.

## 9. Crucial data still needed

| Needed | Why | Status |
|---|---|---|
| **DSCalibHistory** with **CAL Equipment ID (machine)**, **chamber**, **fixture**, TestTime, SerialNo and all CAL coefficient and check columns | Layer 1 compares fixtures within one CAL machine and chamber; without the machine ID there are no sister fixtures to compare against | Equipment ID missing |
| **DPSCFTLimit**: the actual target **X and tolerance (X ± Tol)** per device and signal | Every WP2 signal is "% of tolerance"; the values are currently solved backwards | File missing |
| **Units of every column** (%, Pa, kPa, mV, counts…) | Sanity checks, plots and engineering explanations | Missing |
| **CFT records joinable by serial number**: Status_1, P2Error, AtmosError (and P4Error / AtmosError2 only if they really are measured) | Labels for Layer 2. CAL and CFT lot IDs do not match, so the serial number is the only link | To confirm |
| **Fixture repair / recalibration log** (date, machine, fixture, action) | The only source of **real** bad-fixture episodes for training and testing. Today there are only 1–2 (3 Aug; possibly 8 Oct) | Missing |
| **Fixture path** per unit across chambers (n, n+4, n+8) | Otherwise a fault in T1 or T2 cannot be pinpointed | To confirm |
| **CFT socket / site ID** | Otherwise a bad CFT socket looks like a CAL problem | To confirm |
| **Several months of history** | More real episodes; with 1–2 episodes, model-to-model differences are mostly noise | To request |

**Candidate real episodes already visible in the WP1 figures:** machine 1890933 fixture 8 at 20.3% fail rate (that machine's other fixtures are around 6%), and 9990687 fixtures 8–9 at 9.4% and 11.3%. Ask whether these are known faults.

## 10. Key messages to land

1. **Is ML needed?** To name a drifting fixture: no. Statistics (peer check plus CUSUM) is enough, explainable and needs no labels. To predict which units will fail CFT from CAL data: yes, supervised ML, but it must beat the rules and logistic regression on the same scorecard.
2. The WP2 trees look strong only on simulated drifts. On real clusters CUSUM does better, so CUSUM is the current recommendation.
3. The single biggest blocker is **real labels**: the repair log and joined CAL–CFT data.
4. About 70% of WP2 is reusable for CAL → CFT: the loader rules, the streaming peer/CUSUM engine, and the time-split evaluation with false alarms per machine per day.
