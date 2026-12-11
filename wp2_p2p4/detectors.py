"""Step e - detectors and the alarm tracker.

Port of Trace Sentinel's sentinel/detectors.py (read-only reference). All detectors read the same
streaming features (features.py) and return one score per feature row.
  count-rule  the floor's practice: alarm when a fixture has 3 rejects in its last 200 units.
              Kept as the baseline to beat.
  cusum       CUSUM on the fixture's departure from its own centre, only when moving towards the
              limit. No training; two thresholds.
  trained     gradient-boosted trees (scikit-learn HistGradientBoosting) on the 15 features, trained
              on rows labelled by injected drift episodes.
  pair        the frozen WP2 setup (combine.py, docs/MODEL_CARD.md): CUSUM and the real-reject trees side by
              side, each with its own thresholds and tracker; a stream is in alert when either channel is.
The alarm tracker turns scores into warning / alarm / clear events with persistence, so one noisy
unit cannot raise an alarm and a score hovering at a threshold cannot flap.
The reference's z-rule (its replay demo's stand-in) is not ported: it is not a floor practice here.
"""
import numpy as np
import pandas as pd

from features import FEATS

FI = {f: i for i, f in enumerate(FEATS)}
KEY = ["equipmentid", "deviceid", "fixture", "signal"]
# Alarm step-down: (fraction of the alarm line, readings). An alarm steps down to a warning after that many
# readings in a row under fraction x alarm line, so an alarm does not stay up long after the score fell back.
# None = alarm latched until the stream is quiet (the rule up to wp2_drift_v1). Trackers read this when built.
# (0.5, 30) chosen on the tune slice with thresholds re-tuned for it (stepdown.py, docs/MODEL_CARD.md).
STEP_DOWN = (0.5, 30)
# Clear rule: (fraction of the warning line, readings). An open warning / alarm clears after that many readings in
# a row under fraction x warning line. Up to wp2_drift_v4: (0.8, 60); a warning line that low hardly ever let go.
# (1.0, 30) chosen with the warning lines set by time in warning (warnclear.py, final.py). Trackers read it when built.
CLEAR = (1.0, 30)
_DEF = object()


class CountRule:
    kind, needs_training = "count-rule", False

    def __init__(self, n_rejects=3):
        self.n = n_rejects
        self.thresholds = {"warn": None, "alarm": 1.0}

    def scores(self, F):
        return F[:, FI["rej_w200"]] / self.n


class Cusum:
    kind, needs_training = "cusum", False

    def __init__(self, warn=6.0, alarm=10.0):
        self.thresholds = {"warn": warn, "alarm": alarm}

    def scores(self, F):
        # only shifts that move the fixture towards its limit count
        return F[:, FI["cusum"]] * (F[:, FI["toward"]] > 0) * F[:, FI["warm"]]


class Trained:
    kind, needs_training = "trained", True

    def __init__(self, model=None, warn=0.5, alarm=0.8):
        self.model = model
        self.thresholds = {"warn": warn, "alarm": alarm}

    def fit(self, F, y, seed=0):
        from sklearn.ensemble import HistGradientBoostingClassifier
        pos = max(1, int(y.sum()))
        w = np.where(y == 1, min(20.0, (len(y) - pos) / pos), 1.0)
        self.model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                                                    l2_regularization=1.0, random_state=seed)
        self.model.fit(F, y, sample_weight=w)
        return self

    def scores(self, F):
        if len(F) == 0:
            return np.zeros(0)
        X = F[:, :self.model.n_features_in_]          # 15 features (up to v2) or 15 + 10 extras (extras.py)
        return self.model.predict_proba(X)[:, 1] * (F[:, FI["warm"]] >= 0.34)


class AlarmTracker:
    """Per key: ok -> warning -> alarm. Raise after `persist` consecutive scores over the threshold;
    clear after `clear_n` consecutive scores under CLEAR[0] x the warning threshold (CLEAR). step_down (f, n): an alarm
    steps down to a warning after n consecutive scores under f x alarm threshold (None: alarm latched)."""

    def __init__(self, warn, alarm, persist=3, clear_n=_DEF, step_down=_DEF):
        self.warn, self.alarm, self.persist = warn, alarm, persist
        self.clear_f, self.clear_n = CLEAR[0], CLEAR[1] if clear_n is _DEF else clear_n
        self.step_down = STEP_DOWN if step_down is _DEF else step_down
        self.st = {}

    def reset(self, key):
        self.st.pop(key, None)

    def level(self, key):
        return self.st.get(key, {"level": "ok"})["level"]

    def update(self, key, score):
        s = self.st.setdefault(key, {"level": "ok", "hi": 0, "wa": 0, "lo": 0, "dn": 0})
        hi = score >= self.alarm
        wa = self.warn is not None and score >= self.warn
        s["hi"] = s["hi"] + 1 if hi else 0
        s["wa"] = s["wa"] + 1 if (wa or hi) else 0
        low_thr = (self.warn if self.warn is not None else self.alarm) * self.clear_f
        s["lo"] = s["lo"] + 1 if score < low_thr else 0
        sd = self.step_down
        s["dn"] = s["dn"] + 1 if sd is not None and score < sd[0] * self.alarm else 0
        prev = s["level"]
        if s["hi"] >= self.persist:
            s["level"] = "alarm"
        elif s["wa"] >= self.persist and prev == "ok":
            s["level"] = "warning"
        elif s["lo"] >= self.clear_n and prev != "ok":
            s["level"] = "ok"
        elif prev == "alarm" and sd is not None and s["dn"] >= sd[1]:
            s["level"] = "warning"
        return None if s["level"] == prev else (prev, s["level"])


class Pair:
    """CUSUM OR the real-reject trees. scores(F) -> (n, 2): column 0 CUSUM, column 1 trees. Each channel keeps
    its own warning / alarm thresholds; PairTracker runs one AlarmTracker per channel, exactly as combine.py
    unions the two channels' events offline. either(S) = max of each score over its own alarm threshold
    (>= 1: at least one channel is at its alarm level), the one number shown per alert."""
    kind, needs_training = "pair", True
    names = ("cusum", "trees")

    def __init__(self, model, cusum_thr, trees_thr):
        self.channels = (Cusum(**cusum_thr), Trained(model, **trees_thr))
        self.thresholds = {"warn": None, "alarm": 1.0}            # on the either score

    def scores(self, F):
        return np.c_[self.channels[0].scores(F), self.channels[1].scores(F)]

    def either(self, S):
        S = np.atleast_2d(S)
        return np.max(S / np.array([c.thresholds["alarm"] for c in self.channels]), axis=1)


class PairTracker:
    """One AlarmTracker per Pair channel. The stream's level is the higher of the two (ok < warning < alarm);
    update returns (previous, new) when that combined level changes."""
    RANK = {"ok": 0, "warning": 1, "alarm": 2}

    def __init__(self, det, persist=3, clear_n=_DEF, step_down=_DEF):
        self.det = det
        self.tr = [AlarmTracker(c.thresholds.get("warn"), c.thresholds["alarm"], persist, clear_n, step_down)
                   for c in det.channels]
        self.step_down = self.tr[0].step_down
        self.st = {}

    def reset(self, key):
        for t in self.tr:
            t.reset(key)
        self.st.pop(key, None)

    def level(self, key):
        return max((t.level(key) for t in self.tr), key=self.RANK.get)

    def channels(self, key):
        """Names of the channels in alert on this stream now."""
        return [n for n, t in zip(self.det.names, self.tr) if t.level(key) != "ok"]

    def update(self, key, score):
        for t, x in zip(self.tr, score):
            t.update(key, x)
        prev, new = self.st.get(key, "ok"), self.level(key)
        self.st[key] = new
        return None if new == prev else (prev, new)


def alarm_events(meta, scores, thresholds, persist=3, clear_n=_DEF, resets=None, reset_times=None, step_down=_DEF):
    """Run the tracker over meta (time order). Returns level changes and each row's level.
    resets: bool per row (features.replay meta.recal) - the stream was recalibrated just before this row:
    an open warning / alarm closes (event to "ok", reason "recalibrated") and the tracker restarts.
    reset_times (meta.recal_time): the closing event carries the recalibration's own time, not the row's
    (after a relearn the next scored row can be hours later). With resets the events get a `reason` column."""
    tr = AlarmTracker(thresholds.get("warn"), thresholds["alarm"], persist=persist, clear_n=clear_n,
                      step_down=step_down)
    keys = list(zip(*(meta[k].to_numpy() for k in KEY)))
    t = meta.testtime.to_numpy()
    rt = t if reset_times is None else np.asarray(reset_times, dtype=t.dtype)
    ev, level = [], np.empty(len(meta), dtype=object)
    for i in range(len(meta)):
        if resets is not None and resets[i]:
            lv = tr.level(keys[i])
            if lv != "ok":
                ev.append((rt[i], *keys[i], lv, "ok", np.nan, i, "recalibrated"))
            tr.reset(keys[i])
        ch = tr.update(keys[i], scores[i])
        if ch:
            ev.append((t[i], *keys[i], ch[0], ch[1], scores[i], i, ""))
        level[i] = tr.level(keys[i])
    cols = ["testtime", *KEY, "from", "to", "score", "row", "reason"]
    out = pd.DataFrame(ev, columns=cols)
    return (out if resets is not None else out.drop(columns="reason")), level


def _run(b):
    """Length of the run of True ending at each position."""
    pos = np.arange(len(b))
    return pos - np.maximum.accumulate(np.where(~b, pos, -1))


def key_groups(meta):
    """[(key, row indices in time order)] once per table; reused for every threshold."""
    g = meta.groupby(KEY, sort=False).indices
    t = meta.testtime.to_numpy()
    return [(k, idx[np.argsort(t[idx], kind="stable")]) for k, idx in g.items()]


def _segment(key, idx, s, t, warn, alarm, low, persist, clear_n, ev, tag, step_down=None):
    """Tracker events of one key over one stretch of rows that starts at "ok"; returns the final level."""
    hi = s >= alarm
    wa = hi | (s >= warn) if warn is not None else hi
    if not wa.any():
        return "ok"
    A = np.flatnonzero(_run(hi) >= persist)
    W = np.flatnonzero(_run(wa) >= persist)
    C = np.flatnonzero(_run(s < low) >= clear_n)
    D = np.flatnonzero(_run(s < step_down[0] * alarm) >= step_down[1]) if step_down else np.zeros(0, int)
    nxt = lambda arr, p: arr[k] if (k := np.searchsorted(arr, p)) < len(arr) else np.inf
    p, level = 0, "ok"
    while True:
        if level == "ok":
            a, w = nxt(A, p), nxt(W, p)
            if a == np.inf and w == np.inf:
                break
            i, new = (int(a), "alarm") if a <= w else (int(w), "warning")
        elif level == "warning":
            a, c = nxt(A, p), nxt(C, p)
            if a == np.inf and c == np.inf:
                break
            i, new = (int(a), "alarm") if a <= c else (int(c), "ok")
        else:
            c, d = nxt(C, p), nxt(D, p)
            if c == np.inf and d == np.inf:
                break
            i, new = (int(c), "ok") if c <= d else (int(d), "warning")
        ev.append((t[idx[i]], *key, level, new, s[i], idx[i]) + tag)
        level, p = new, i + 1
    return level


def alarm_events_fast(meta, scores, thresholds, persist=3, clear_n=_DEF, groups=None, resets=None,
                      reset_times=None, step_down=_DEF):
    """Same events as alarm_events, but jumps from event to event with run lengths instead of
    stepping through every row (tuning runs the tracker hundreds of times). resets / reset_times as in
    alarm_events: each key's rows are cut at its resets and every stretch starts again at "ok"."""
    warn, alarm = thresholds.get("warn"), thresholds["alarm"]
    step_down = STEP_DOWN if step_down is _DEF else step_down
    groups = groups if groups is not None else key_groups(meta)
    t = meta.testtime.to_numpy()
    rt = t if reset_times is None else np.asarray(reset_times, dtype=t.dtype)
    clear_n = CLEAR[1] if clear_n is _DEF else clear_n
    low = (warn if warn is not None else alarm) * CLEAR[0]
    tag = () if resets is None else ("",)
    ev = []
    for key, idx in groups:
        s = scores[idx]
        cuts = [0] if resets is None else [0, *np.flatnonzero(resets[idx][1:]) + 1]
        cuts.append(len(idx))
        level = "ok"
        for a, b in zip(cuts[:-1], cuts[1:]):
            if a > 0 and level != "ok":                  # recalibrated with an alert open
                ev.append((rt[idx[a]], *key, level, "ok", np.nan, idx[a], "recalibrated"))
            level = _segment(key, idx[a:b], s[a:b], t, warn, alarm, low, persist, clear_n, ev, tag, step_down)
    cols = ["testtime", *KEY, "from", "to", "score", "row"] + (["reason"] if resets is not None else [])
    out = pd.DataFrame(ev, columns=cols)
    return out.sort_values("row", kind="stable").reset_index(drop=True)


def make(kind, **kw):
    return {"count-rule": CountRule, "cusum": Cusum, "trained": Trained, "pair": Pair}[kind](**kw)
