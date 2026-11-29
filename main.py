#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads each .in file (one JSON object: {"timestamps": [...], "values": [...]})
from MAKEFUN_INPUT_DIR (default /input) and writes the matching .out file
({"label": ..., "onset_time": ...}) to MAKEFUN_OUTPUT_DIR (default /output).

Method, in short:
  1. Separate inactive floor readings (a low cluster in log space, plus
     isolated dropouts) from active readings.
  2. Apply insufficient-data rules A (fewer than 15 active readings) and
     B (active span under 14 days).
  3. Drop isolated glitches from the trend analysis (they still count as
     active readings for the counting rules).
  4. Bin the active series, fit constant / step / rise / spike models to the
     bin medians in log space, and pick the departure that is both large
     enough and explains the series well enough.
  5. Refine the onset on the raw readings, then require the confirmed-change
     counts and spans before calling it a change; a clear departure confined
     to the very end falls under rule C (insufficient_data).
"""

import json
import math
import os
import sys

# A departure counts as clear only if the level moves by at least this many
# decades (log10 units): 0.06 dex is about +15%.
MIN_EFFECT = 0.06


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(sorted_xs, q):
    if not sorted_xs:
        return 0.0
    i = q * (len(sorted_xs) - 1)
    lo = int(math.floor(i))
    hi = min(lo + 1, len(sorted_xs) - 1)
    frac = i - lo
    return sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac


# --------------------------------------------------------------------------
# Inactive (floor) readings
# --------------------------------------------------------------------------

def inactive_mask(t, values, logv):
    """True where a reading looks like an inactive floor reading.

    A two-cluster (Otsu) split on log values finds the floor cluster when the
    series is bimodal; guards keep a genuine low baseline (e.g. the pre-step
    level of a large step, or the baseline around a spike) from being
    mistaken for the floor. Isolated dropouts are caught separately.
    """
    n = len(values)
    mask = [False] * n
    if n < 6:
        return mask

    order = sorted(range(n), key=lambda i: logv[i])
    logs = [logv[i] for i in order]
    # prefix sums for Otsu: minimise within-cluster SSE over split points
    ps = [0.0] * (n + 1)
    ps2 = [0.0] * (n + 1)
    for i, x in enumerate(logs):
        ps[i + 1] = ps[i] + x
        ps2[i + 1] = ps2[i] + x * x

    def sse(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        s = ps[b] - ps[a]
        return (ps2[b] - ps2[a]) - s * s / cnt

    best = None
    for k in range(2, n - 2):
        s = sse(0, k) + sse(k, n)
        if best is None or s < best[0]:
            best = (s, k)

    # Candidate splits: the Otsu optimum first, then splits at the largest
    # gaps in the sorted log values. A small tight floor cluster in front of
    # a gradual rise can lose the Otsu contest to a mid-rise split; the gap
    # splits give that floor cluster its own chance (same guards apply).
    cand_ks = []
    if best is not None:
        cand_ks.append(best[1])
    gaps = []
    for i in range(1, n - 3):
        g = logs[i + 1] - logs[i]
        if g >= 0.20:
            gaps.append((g, i + 1))
    gaps.sort(reverse=True)
    for _, k in gaps[:4]:
        if k not in cand_ks:
            cand_ks.append(k)

    def try_split(k):
        lo = logs[:k]
        hi = logs[k:]
        sep = median(hi) - median(lo)
        valley = quantile(hi, 0.10) - quantile(lo, 0.90)
        lo_spread = quantile(lo, 0.90) - quantile(lo, 0.10)
        accept = (
            sep >= 0.55
            and valley >= 0.10
            and lo_spread <= 0.80
        )
        if not accept:
            return None
        thresh = 0.5 * (logs[k - 1] + logs[k])
        cand = [logv[i] < thresh for i in range(n)]
        act = [i for i in range(n) if not cand[i]]
        ina = [i for i in range(n) if cand[i]]
        # Guard: a low block at the start (allowing a few stray dropouts
        # later) followed by a long high block is a step's or rise's
        # baseline, not a floor. (A genuine floor block at the start
        # leaves an active span under 14 days -- rule B -- so the
        # hi_span condition below keeps this guard from firing there.)
        # Exception: if the high block itself sits flat for a long
        # stretch and only later departs upward, the low block cannot be
        # a baseline (that would mean two departures); it is a floor.
        # The later departure may be sustained (tail level up) or a
        # recovered episode (a spike), so both are checked.
        if act and ina:
            late_ina = sum(1 for i in ina if i > act[0])
            if late_ina <= max(2, 0.10 * len(ina)):
                hi_span = t[act[-1]] - t[act[0]]
                lo_span = t[ina[-1]] - t[ina[0]]
                if hi_span >= 14.0 and len(ina) >= 6 and lo_span >= 10.0:
                    init_level = median([logv[i] for i in act[:5]])
                    flat_pos = 0
                    recent = []
                    for pos, i in enumerate(act):
                        recent.append(logv[i])
                        if len(recent) > 3:
                            recent.pop(0)
                        if len(recent) == 3 and median(recent) > init_level + 0.10:
                            break
                        flat_pos = pos
                    flat_span = t[act[flat_pos]] - t[act[0]]
                    tail_q = act[-max(3, len(act) // 4):]
                    tail_dep = median([logv[i] for i in tail_q]) - init_level
                    act_vals = [logv[i] for i in act]
                    window_dep = -1e9
                    for s0 in range(flat_pos, max(flat_pos, len(act_vals) - 4)):
                        wmed = median(act_vals[s0:s0 + 5])
                        if wmed - init_level > window_dep:
                            window_dep = wmed - init_level
                            if window_dep >= 0.15:
                                break
                    later_ok = tail_dep >= 0.10 or window_dep >= 0.15
                    if not (flat_span >= 14.0 and later_ok):
                        accept = False
        # Guard: a handful of high readings is glitches, not an active
        # level; likewise a few scattered isolated highs -- unless they
        # form a tight cluster (a genuine sparse active level).
        if len(act) < 5:
            accept = False
        elif len(act) < 8:
            hi_spread = quantile(hi, 0.90) - quantile(hi, 0.10)
            if hi_spread > 0.25:
                act_set = set(act)
                isolated = 0
                for i in act:
                    neigh = [j for j in (i - 1, i + 1) if 0 <= j < n]
                    if neigh and all(j not in act_set for j in neigh):
                        isolated += 1
                if isolated * 2 >= len(act):
                    accept = False
        # Guard: high readings forming one contiguous block in the
        # middle, with low readings on both sides, is a spike on a low
        # baseline, not a floor.
        if act and ina:
            before = sum(1 for i in ina if i < act[0])
            after = sum(1 for i in ina if i > act[-1])
            inside = sum(1 for i in ina if act[0] < i < act[-1])
            if before >= 5 and after >= 5 and inside <= 2:
                accept = False
        return cand if accept else None

    for k in cand_ks:
        got = try_split(k)
        if got is not None:
            mask = got
            break

    # Isolated dropouts: a reading far below the median of its neighbours.
    for i in range(n):
        if mask[i]:
            continue
        neigh = [logv[j] for j in range(max(0, i - 4), min(n, i + 5)) if j != i]
        if len(neigh) >= 4 and logv[i] < median(neigh) - 0.55:
            mask[i] = True
    return mask


# --------------------------------------------------------------------------
# Glitches (isolated spikes among active readings)
# --------------------------------------------------------------------------

def glitch_mask(logv):
    """True where an active reading is an isolated spike. Input is the active
    series' log values in time order."""
    n = len(logv)
    mask = [False] * n
    for i in range(n):
        prev = logv[max(0, i - 3) : i]
        nxt = logv[i + 1 : i + 4]
        sides = []
        if len(prev) >= 2:
            sides.append(median(prev))
        if len(nxt) >= 2:
            sides.append(median(nxt))
        if not sides:
            continue
        # A glitch towers over both sides (or the only side at the edges,
        # where the bar is higher) and over its immediate neighbours too --
        # a pair of adjacent elevated readings is a brief event, not two
        # glitches.
        bar = 0.45 if len(sides) == 2 else 0.60
        if all(logv[i] - s > bar for s in sides):
            imm = [logv[j] for j in (i - 1, i + 1) if 0 <= j < n]
            if all(logv[i] - x > 0.30 for x in imm):
                mask[i] = True
    return mask


# --------------------------------------------------------------------------
# Binning and segment fits (weighted least squares on bin medians)
# --------------------------------------------------------------------------

def make_bins(t, y, target):
    """Equal-count bins over the clean series. Returns lists of bin centre
    times, bin median y, weights, and the reading-index range of each bin."""
    n = len(t)
    nb = max(1, min(target, n))
    bt, by, bw, ranges = [], [], [], []
    for b in range(nb):
        lo = (b * n) // nb
        hi = ((b + 1) * n) // nb
        if hi <= lo:
            continue
        bt.append(median(t[lo:hi]))
        by.append(median(y[lo:hi]))
        bw.append(float(hi - lo))
        ranges.append((lo, hi))
    return bt, by, bw, ranges


class Prefix:
    """Weighted prefix sums over bins for O(1) segment SSE / level queries."""

    def __init__(self, x, y, w):
        m = len(x)
        self.x, self.y, self.w = x, y, w
        self.sw = [0.0] * (m + 1)
        self.sx = [0.0] * (m + 1)
        self.sy = [0.0] * (m + 1)
        self.sxx = [0.0] * (m + 1)
        self.sxy = [0.0] * (m + 1)
        self.syy = [0.0] * (m + 1)
        for i in range(m):
            wi, xi, yi = w[i], x[i], y[i]
            self.sw[i + 1] = self.sw[i] + wi
            self.sx[i + 1] = self.sx[i] + wi * xi
            self.sy[i + 1] = self.sy[i] + wi * yi
            self.sxx[i + 1] = self.sxx[i] + wi * xi * xi
            self.sxy[i + 1] = self.sxy[i] + wi * xi * yi
            self.syy[i + 1] = self.syy[i] + wi * yi * yi

    def const(self, a, b):
        """(sse, level) of a constant fit on bins [a, b)."""
        sw = self.sw[b] - self.sw[a]
        if sw <= 0:
            return 0.0, 0.0
        sy = self.sy[b] - self.sy[a]
        syy = self.syy[b] - self.syy[a]
        level = sy / sw
        return max(0.0, syy - sy * level), level

    def line(self, a, b):
        """(sse, intercept, slope) of a linear fit on bins [a, b)."""
        sw = self.sw[b] - self.sw[a]
        if sw <= 0:
            return 0.0, 0.0, 0.0
        sx = self.sx[b] - self.sx[a]
        sy = self.sy[b] - self.sy[a]
        sxx = self.sxx[b] - self.sxx[a]
        sxy = self.sxy[b] - self.sxy[a]
        syy = self.syy[b] - self.syy[a]
        det = sw * sxx - sx * sx
        if det <= 1e-12:
            level = sy / sw
            return max(0.0, syy - sy * level), level, 0.0
        slope = (sw * sxy - sx * sy) / det
        inter = (sy - slope * sx) / sw
        sse = syy - inter * sy - slope * sxy
        return max(0.0, sse), inter, slope


def best_step(pf, m):
    best = None
    for k in range(2, m - 1):
        s1, a = pf.const(0, k)
        s2, b = pf.const(k, m)
        s = s1 + s2
        if best is None or s < best[0]:
            best = (s, k, a, b)
    return best


def best_rise(pf, m, bt):
    best = None
    for k in range(2, m - 2):
        s1, a = pf.const(0, k)
        s2, inter, slope = pf.line(k, m)
        if slope <= 0:
            continue
        s = s1 + s2
        end_level = inter + slope * bt[m - 1]
        if best is None or s < best[0]:
            best = (s, k, a, inter, slope, end_level)
    return best


def best_spike(pf, m):
    best = None
    for k1 in range(2, m - 2):
        for k2 in range(k1 + 1, m):
            # shared base level for the two outer segments
            sw = (pf.sw[k1] - pf.sw[0]) + (pf.sw[m] - pf.sw[k2])
            sy = (pf.sy[k1] - pf.sy[0]) + (pf.sy[m] - pf.sy[k2])
            syy = (pf.syy[k1] - pf.syy[0]) + (pf.syy[m] - pf.syy[k2])
            if sw <= 0:
                continue
            a = sy / sw
            s_out = max(0.0, syy - sy * a)
            s_mid, b = pf.const(k1, k2)
            s = s_out + s_mid
            if best is None or s < best[0]:
                best = (s, k1, k2, a, b)
    return best


# --------------------------------------------------------------------------
# Onset refinement on raw clean readings
# --------------------------------------------------------------------------

def refine_step_onset(ct, cl, lo_t, hi_t):
    """Best two-constant split of clean readings in [lo_t, hi_t] window
    (widened by context); onset is the midpoint of the split bracket."""
    idx = [i for i in range(len(ct)) if lo_t <= ct[i] <= hi_t]
    if len(idx) < 4:
        return None
    # prefix sums over the window
    xs = [cl[i] for i in idx]
    n = len(xs)
    ps = [0.0] * (n + 1)
    ps2 = [0.0] * (n + 1)
    for i, v in enumerate(xs):
        ps[i + 1] = ps[i] + v
        ps2[i + 1] = ps2[i] + v * v

    def sse(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        s = ps[b] - ps[a]
        return (ps2[b] - ps2[a]) - s * s / cnt

    best = None
    for k in range(2, n - 1):
        s = sse(0, k) + sse(k, n)
        if best is None or s < best[0]:
            best = (s, k)
    k = best[1]
    return 0.5 * (ct[idx[k - 1]] + ct[idx[k]])


def refine_rise_onset(ct, cl, tau_t, base):
    """Locate a rise onset: scan raw clean readings for the best
    constant-then-line split, then walk back from the clearly departed
    stretch of a smoothed series to where it first leaves the baseline
    band near that split; the crossing is the onset."""
    n = len(ct)
    if n < 10:
        return tau_t
    # --- const + line split scan on raw readings (prefix sums, O(n)) ---
    ps = [0.0] * (n + 1)
    ps2 = [0.0] * (n + 1)
    px = [0.0] * (n + 1)
    pxx = [0.0] * (n + 1)
    pxy = [0.0] * (n + 1)
    for i in range(n):
        x, y = ct[i], cl[i]
        ps[i + 1] = ps[i] + y
        ps2[i + 1] = ps2[i] + y * y
        px[i + 1] = px[i] + x
        pxx[i + 1] = pxx[i] + x * x
        pxy[i + 1] = pxy[i] + x * y

    def sse_const(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        s = ps[b] - ps[a]
        return max(0.0, (ps2[b] - ps2[a]) - s * s / cnt)

    def sse_line(a, b):
        cnt = b - a
        if cnt < 3:
            return sse_const(a, b), 0.0
        sx = px[b] - px[a]
        sy = ps[b] - ps[a]
        sxx = pxx[b] - pxx[a]
        sxy = pxy[b] - pxy[a]
        syy = ps2[b] - ps2[a]
        det = cnt * sxx - sx * sx
        if det <= 1e-12:
            return sse_const(a, b), 0.0
        slope = (cnt * sxy - sx * sy) / det
        inter = (sy - slope * sx) / cnt
        return max(0.0, syy - inter * sy - slope * sxy), slope

    split_t = tau_t
    best = None
    for s in range(5, n - 4):
        sse_r, slope = sse_line(s, n)
        if slope <= 0:
            continue
        tot = sse_const(0, s) + sse_r
        if best is None or tot < best[0]:
            best = (tot, s)
    if best is not None:
        s = best[1]
        split_t = 0.5 * (ct[s - 1] + ct[s])

    # --- walk back on the smoothed series near the split ---
    w = max(5, min(51, (n // 100) | 1))
    h = w // 2
    sm = [median(cl[max(0, i - h): min(n, i + h + 1)]) for i in range(n)]
    end_level = median(sm[-max(3, n // 10):])
    d = end_level - base
    if d <= 0:
        return split_t
    pre = [sm[i] for i in range(n) if ct[i] < split_t]
    if len(pre) >= 5:
        med_pre = median(pre)
        sigma = median([abs(x - med_pre) for x in pre]) * 1.4826
    else:
        sigma = 0.0
    thr = base + max(0.05 * d, 1.5 * sigma)
    dep_thr = base + 0.35 * d
    start = 0
    while start < n and ct[start] < split_t - 20.0:
        start += 1
    dep = None
    for i in range(start, n):
        if sm[i] > dep_thr:
            dep = i
            break
    if dep is None:
        return split_t
    j = dep
    while j > 0 and sm[j - 1] > thr:
        j -= 1
    if j == 0:
        return ct[0]
    # interpolate the crossing between j-1 and j
    y0, y1 = sm[j - 1], sm[j]
    if y1 > y0:
        frac = (thr - y0) / (y1 - y0)
        frac = min(max(frac, 0.0), 1.0)
    else:
        frac = 0.5
    onset = ct[j - 1] + frac * (ct[j] - ct[j - 1])
    return min(max(onset, split_t - 20.0), split_t + 20.0)


# --------------------------------------------------------------------------
# Rule C: a clear departure confined to the very end
# --------------------------------------------------------------------------

def rule_c(active_t, active_logv, clean_flags):
    """active_* include glitches; clean_flags mark non-glitch active readings.
    Returns True when rule C fires."""
    n = len(active_t)
    clean_idx = [i for i in range(n) if clean_flags[i]]
    if len(clean_idx) < 8:
        return False
    # baseline from the bulk of the series (first 80% of clean readings)
    cut = max(5, int(0.8 * len(clean_idx)))
    base = median([active_logv[i] for i in clean_idx[:cut]])
    diffs = [abs(active_logv[clean_idx[i + 1]] - active_logv[clean_idx[i]])
             for i in range(cut - 1)]
    noise = median(diffs) * 1.4826 / math.sqrt(2.0) if diffs else 0.0
    thresh = base + max(MIN_EFFECT, 3.0 * noise)

    # maximal elevated suffix among clean readings
    suffix = []
    for i in reversed(clean_idx):
        if active_logv[i] > thresh:
            suffix.append(i)
        else:
            break
    suffix.reverse()
    if not (2 <= len(suffix) <= 5):
        return False
    # the suffix must be a clear departure, not borderline noise
    if median([active_logv[i] for i in suffix]) < base + MIN_EFFECT:
        return False
    # decaying suffix -> restart transient, not C
    first_v = active_logv[suffix[0]]
    last_v = active_logv[suffix[-1]]
    if last_v <= base + 0.5 * (first_v - base):
        return False
    # return to an earlier high regime -> not C
    suf_med = median([active_logv[i] for i in suffix])
    run = 0
    run_start = None
    for pos, i in enumerate(clean_idx[: clean_idx.index(suffix[0])]):
        if active_logv[i] >= suf_med - 0.03:
            if run == 0:
                run_start = active_t[i]
            run += 1
            if run >= 5 and active_t[i] - run_start >= 5.0:
                return False
        else:
            run = 0
    # time condition, on full active timestamps (glitches included)
    first_elev_t = active_t[suffix[0]]
    pre_times = [active_t[i] for i in range(n) if active_t[i] < first_elev_t]
    if not pre_times:
        return False
    last_pre_t = pre_times[-1]
    mid = 0.5 * (last_pre_t + first_elev_t)
    return (active_t[-1] - mid) < 7.0


# --------------------------------------------------------------------------
# Main classification
# --------------------------------------------------------------------------

def classify(timestamps, values):
    n = len(timestamps)
    if n == 0 or len(values) != n:
        return {"label": "insufficient_data", "onset_time": None}
    t = [float(x) for x in timestamps]
    v = [float(x) for x in values]
    logv = [math.log10(x) if x > 0 else -9.0 for x in v]

    inactive = inactive_mask(t, v, logv)
    active_idx = [i for i in range(n) if not inactive[i]]

    # Rule A: fewer than 15 active readings (glitches count as active).
    if len(active_idx) < 15:
        return {"label": "insufficient_data", "onset_time": None}
    at = [t[i] for i in active_idx]
    av = [logv[i] for i in active_idx]
    # Rule B: active span under 14 days.
    if at[-1] - at[0] < 14.0:
        return {"label": "insufficient_data", "onset_time": None}

    glitches = glitch_mask(av)
    clean_flags = [not g for g in glitches]
    ct = [at[i] for i in range(len(at)) if clean_flags[i]]
    cl = [av[i] for i in range(len(at)) if clean_flags[i]]
    if len(ct) < 10:
        return {"label": "insufficient_data", "onset_time": None}

    # --- binning and model fits ---
    target = max(10, min(160, len(ct) // 4))
    bt, by, bw, ranges = make_bins(ct, cl, target)
    m = len(bt)
    if m < 8:
        # very sparse: work on raw readings as bins
        bt, by, bw = ct[:], cl[:], [1.0] * len(ct)
        ranges = [(i, i + 1) for i in range(len(ct))]
        m = len(bt)
    pf = Prefix(bt, by, bw)
    sse_const, level_all = pf.const(0, m)

    # point-noise scale from raw first differences (robust to level shifts)
    if len(cl) >= 4:
        cdiffs = [abs(cl[i + 1] - cl[i]) for i in range(len(cl) - 1)]
        sigma = median(cdiffs) * 1.4826 / math.sqrt(2.0)
    else:
        sigma = 0.0

    def effect_bar(na, nb):
        """Minimum level move (dex) that counts as a clear departure for
        segments holding na and nb readings."""
        if na <= 0 or nb <= 0:
            return 1e9
        se = sigma * math.sqrt(1.0 / na + 1.0 / nb)
        return max(MIN_EFFECT, min(0.20, 3.0 * se))

    step = best_step(pf, m)
    rise = best_rise(pf, m, bt)
    spike = best_spike(pf, m)

    # end level from the last raw clean readings (for spike recovery)
    end_level = median(cl[-max(5, len(cl) // 10):])

    def improves(sse, ratio=0.72):
        return sse_const > 0 and sse < ratio * sse_const

    label = None
    onset = None
    base_level = level_all
    cand_d = 0.0

    # --- spike candidate ---
    if spike is not None:
        s_sse, k1, k2, a, b = spike
        d = b - a
        n_mid = pf.sw[k2] - pf.sw[k1]
        n_out = pf.sw[m] - n_mid
        elev_span = ct[ranges[k2 - 1][1] - 1] - ct[ranges[k1][0]] if k2 > k1 else 0.0
        # recovery judged on the readings after the elevated segment
        post_seg = cl[ranges[k2][0]:] if k2 < m else []
        rec_level = median(post_seg) if post_seg else end_level
        recovered = (rec_level - a) <= 0.45 * d if d > 0 else False
        # regime check: if the elevated level shows up sustained elsewhere
        # (outside the segment, allowing one bin of slack), these are
        # recurring operating levels, not a spike. The count bar scales
        # with the number of outside readings so that a plain noise tail
        # in a densely sampled series does not count as recurrence.
        regime = 0
        regime_thr = a + 0.65 * d
        n_out_readings = 0
        for bi in list(range(0, max(0, k1 - 1))) + list(range(min(m, k2 + 1), m)):
            lo_i, hi_i = ranges[bi]
            n_out_readings += hi_i - lo_i
            regime += sum(1 for j in range(lo_i, hi_i) if cl[j] >= regime_thr)
        regime_bar = max(6, 0.05 * n_out_readings)
        if (d >= effect_bar(n_out, n_mid) and improves(s_sse, 0.88)
                and recovered and elev_span >= 1.0 and regime < regime_bar
                and n_mid <= 0.40 * len(cl)):
            # must fit at least as well as the step story
            if step is None or s_sse <= 1.05 * step[0]:
                base_level = a
                cand_d = d
                tau = bt[k1]
                lo_t = bt[max(0, k1 - 2)]
                hi_t = bt[min(m - 1, k1 + 2)]
                onset = refine_step_onset(ct, cl, lo_t, hi_t)
                if onset is None:
                    onset = tau
                label = "spike_recovery"

    # --- step / rise candidate ---
    if label is None:
        cand = []
        if step is not None:
            s_sse, k, a, b = step
            if b - a >= effect_bar(pf.sw[k], pf.sw[m] - pf.sw[k]) and improves(s_sse):
                # regime check: if the post level already appears as a
                # sustained run in the pre segment, these are operating
                # levels (scattered transient bumps do not count). The
                # last pre bin is excluded: it can straddle the step
                # itself, and its post-step readings are not recurrence.
                thr = a + 0.65 * (b - a)
                run = 0
                run_start = None
                regime = False
                scan_end = ranges[k - 1][0] if k >= 1 else 0
                for j in range(scan_end):
                    if cl[j] >= thr:
                        if run == 0:
                            run_start = ct[j]
                        run += 1
                        if run >= 3 and ct[j] - run_start >= 3.0:
                            regime = True
                            break
                    else:
                        run = 0
                if not regime:
                    cand.append(("step", s_sse, k, a, b))
        if rise is not None:
            r_sse, k, a, inter, slope, end_lvl = rise
            if end_lvl - a >= effect_bar(pf.sw[k], pf.sw[m] - pf.sw[k]) and improves(r_sse):
                cand.append(("rise", r_sse, k, a, end_lvl))
        if cand:
            # decide step vs rise by the post-segment shape: compare the
            # last third with the middle third (the first post bin may hold
            # a ramp, so it must not anchor the comparison)
            k_ref = cand[0][2]
            post_bins = by[k_ref:]
            third = max(1, len(post_bins) // 3)
            late_post = median(post_bins[-third:])
            if len(post_bins) >= 3:
                mid_post = median(post_bins[third:2 * third])
            else:
                mid_post = median(post_bins[:third])
            total_d = max(c[4] - c[3] for c in cand)
            rising = (late_post - mid_post) >= max(0.045, 0.30 * total_d)
            rise_fit = next((c for c in cand if c[0] == "rise"), None)
            step_fit = next((c for c in cand if c[0] == "step"), None)
            if rise_fit is not None and step_fit is not None:
                if rise_fit[1] < 0.70 * step_fit[1]:
                    rising = True
                elif step_fit[1] < 0.70 * rise_fit[1]:
                    rising = False
                elif rise_fit[1] < 0.80 * step_fit[1] and late_post - mid_post >= 0.01:
                    # a slowing (concave) rise: the line fit clearly beats
                    # the step fit and the post segment still creeps up
                    rising = True
            if rising and rise_fit is not None:
                _, _, k, a, end_lvl = rise_fit
                base_level = a
                cand_d = end_lvl - a
                onset = refine_rise_onset(ct, cl, bt[k], a)
                label = "sustained_rise"
            elif step_fit is not None:
                _, _, k, a, b = step_fit
                base_level = a
                cand_d = b - a
                lo_t = bt[max(0, k - 3)]
                hi_t = bt[min(m - 1, k + 3)]
                onset = refine_step_onset(ct, cl, lo_t, hi_t)
                if onset is None:
                    onset = bt[k]
                label = "step_stable"
            elif rise_fit is not None:
                _, _, k, a, end_lvl = rise_fit
                base_level = a
                cand_d = end_lvl - a
                onset = refine_rise_onset(ct, cl, bt[k], a)
                label = "sustained_rise"

    # --- confirmation gate ---
    if label is not None and onset is not None:
        onset = min(max(onset, t[0]), t[-1])
        pre = [x for x in at if x < onset]
        post = [x for x in at if x >= onset]
        confirmed = (
            len(pre) >= 6
            and (pre[-1] - pre[0]) >= 10.0
            and len(post) >= 7
            and (post[-1] - post[0]) >= 14.0
        )
        if confirmed and label == "spike_recovery":
            # post-onset clean readings must show elevation and recovery
            post_clean = [cl[i] for i in range(len(ct)) if ct[i] >= onset]
            elev = any(y > base_level + 0.5 * cand_d for y in post_clean)
            rec = post_clean and median(post_clean[-max(3, len(post_clean) // 4):]) <= base_level + 0.45 * cand_d
            confirmed = bool(elev and rec)
        if confirmed and label == "step_stable":
            # post-onset readings must actually sit at the new level, and
            # cluster there (recurring operating levels oscillate instead)
            post_clean = [cl[i] for i in range(len(ct)) if ct[i] >= onset]
            if post_clean:
                med_post = median(post_clean)
                mad_post = median([abs(y - med_post) for y in post_clean]) * 1.4826
                confirmed = (med_post >= base_level + 0.5 * cand_d
                             and mad_post <= 0.6 * cand_d)
        if confirmed and label == "sustained_rise":
            # the second half of the post-onset stretch must be well above
            # baseline (a lone elevated tail is not a sustained rise)
            post_clean = [(ct[i], cl[i]) for i in range(len(ct)) if ct[i] >= onset]
            if post_clean:
                mid_t = onset + 0.5 * (post_clean[-1][0] - onset)
                late = [y for (tt, y) in post_clean if tt >= mid_t]
                if late:
                    confirmed = median(late) >= base_level + 0.5 * cand_d
        if confirmed:
            return {"label": label, "onset_time": round(float(onset), 4)}
        # not confirmed: a departure confined to the tail may be rule C
        if rule_c(at, av, clean_flags):
            return {"label": "insufficient_data", "onset_time": None}
        return {"label": "no_change", "onset_time": None}

    # --- no confirmed departure: rule C, else no_change ---
    if rule_c(at, av, clean_flags):
        return {"label": "insufficient_data", "onset_time": None}
    return {"label": "no_change", "onset_time": None}


def process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        result = classify(data["timestamps"], data["values"])
    except Exception:
        result = {"label": "insufficient_data", "onset_time": None}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if name.endswith(".in"):
            stem = name[:-3]
            process_file(os.path.join(in_dir, name),
                         os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
