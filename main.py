#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun bounty).

Reads every *.in in MAKEFUN_INPUT_DIR (default /input) -- one JSON line each:
{"timestamps": [...], "values": [...]} -- and writes the matching *.out in
MAKEFUN_OUTPUT_DIR (default /output): {"label": ..., "onset_time": ...}.

Stdlib only, deterministic, no network. Labels: sustained_rise, step_stable,
spike_recovery, no_change, insufficient_data.

Method (all in log10 amplitude space, where the generator's effects are
multiplicative):
  1. Floor split: inactive periods log a low, near-constant floor. The optimal
     1-D 2-means split of the log values separates floor from active readings;
     it is accepted as a floor only when the lower cluster is far below the
     upper one, is a minority, and either is tiny relative to the baseline,
     interleaves with active readings, or sits at an absolute floor level.
     (A plain step's low side fails these tests, so it stays active.)
  2. Rules A/B on active readings (glitches counted): <15 active readings, or
     active span <14 days -> insufficient_data.
  3. Glitch removal: an isolated reading far from its neighbours' median.
  4. Change search: an abrupt-step scan (adjacent-window jumps, validated
     as a sustained level shift, so a recurring operating level's flip is
     not mistaken for one), end-vs-start level (gradual rise), and a
     peak-vs-recovered-end test (spike).
  5. Onset: for a step, the first sustained threshold crossing near the
     validated changepoint; for a rise, the changepoint of a flat-then-linear
     fit in log space; for a spike, walking back from its peak while readings
     stay elevated. The answer is the midpoint of the bracketing readings
     (checker tolerance is 4 days around that bracket).
  6. Rise vs step: a rise is still climbing in the last part of the
     post-onset segment (level and slope); a step has reached its plateau.
  7. Rule C: a clear upward departure only at the very end, 2-5 elevated
     readings, is unconfirmed -> insufficient_data. A lone glitch, a decaying
     restart transient, or a return to an earlier high regime does not
     trigger it. Anything else flat -> no_change.
"""
import json
import math
import os
import sys


def med_sorted(s):
    """Median of an already-sorted sequence (no re-sort)."""
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def pct(xs, q):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    f = pos - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def slope(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den > 0 else 0.0


def active_mask(y):
    """True = active reading; False = low inactive (floor) reading.

    Candidate boundaries: the optimal 1-D 2-means split of the log values,
    then the largest gaps between consecutive sorted log values. A boundary
    is a floor only if the lower side is far below the upper side in a way a
    step or a rise cannot be: either the lower median is >=20x below the
    upper median, or the lower readings interleave with upper readings (or
    sit surrounded by them) at an absolute floor level (median <= 0.25), or
    the lower median is a very low absolute value (<= 0.12) with a wide
    separation. Trying the 2-means split first, then the gaps, means a big
    step never masks a smaller floor gap, and a rise is never split in half.
    """
    n = len(y)
    sy = sorted(y)
    cands = []
    # Optimal 2-means split (prefix sums, O(n)).
    ps = [0.0]
    ps2 = [0.0]
    for v in sy:
        ps.append(ps[-1] + v)
        ps2.append(ps2[-1] + v * v)
    best = None
    best_s = -1
    for s in range(1, n):
        cnt = s
        sm = ps[s]
        sq = ps2[s]
        tot = sq - sm * sm / cnt
        cnt = n - s
        sm = ps[n] - ps[s]
        sq = ps2[n] - ps2[s]
        tot += sq - sm * sm / cnt
        if best is None or tot < best:
            best, best_s = tot, s
    if best_s > 0:
        c_lo = ps[best_s] / best_s
        c_hi = (ps[n] - ps[best_s]) / (n - best_s)
        if c_hi - c_lo >= 0.30:
            cands.append((c_hi - c_lo, best_s))
    gaps = sorted(((sy[s] - sy[s - 1], s) for s in range(1, n)), reverse=True)
    for gap, s in gaps[:6]:
        if gap < 0.30:
            break
        if all(s != cs for _, cs in cands):
            cands.append((gap, s))
    for gap, s in cands:
        if s > 0.70 * n:
            continue
        thr = 0.5 * (sy[s - 1] + sy[s])
        is_lo = [v <= thr for v in y]
        med_lo = med_sorted(sy[:s])
        med_hi = med_sorted(sy[s:])
        ratio = 10.0 ** (med_lo - med_hi)
        lo_idx = [i for i in range(n) if is_lo[i]]
        trans = sum(1 for i in range(1, n) if is_lo[i] != is_lo[i - 1])
        interleaved = trans >= 3 or (
            any(not is_lo[i] for i in range(0, lo_idx[0])) and
            any(not is_lo[i] for i in range(lo_idx[-1] + 1, n)))
        if ratio <= 0.05 or \
                (interleaved and med_lo <= math.log10(0.25)) or \
                (med_lo <= math.log10(0.12) and gap >= 0.45):
            return [not x for x in is_lo]
    return [True] * n


def deglitch(ya):
    m = len(ya)
    keep = [True] * m
    step = 1 if m <= 8000 else 3
    for i in range(0, m, step):
        nb = ya[max(0, i - 4):i] + ya[i + 1:i + 5]
        if len(nb) >= 3:
            md = med(nb)
            if abs(ya[i] - md) > 0.45 and (max(nb) - min(nb)) < 0.9:
                keep[i] = False
    return keep


def find_onset(yg, thr, lo=0, hi=None):
    """First index in [lo, hi) whose 4-reading window median clears thr and
    whose *following* readings (excluding that window) also stay above thr --
    a sustained departure, not a lone glitch or a brief restart transient."""
    g = len(yg)
    if hi is None or hi > g - 3:
        hi = g - 3
    for i in range(max(0, lo), hi):
        if med(yg[i:i + 4]) > thr:
            nxt = yg[i + 4:i + 16]
            if len(nxt) >= 3 and med(nxt) > thr:
                return i
    return None


def rise_onset(tg, yg, b0):
    """Onset of a gradual rise: the first window whose 18-day slope is
    clearly positive *and stays positive in the following window* (a rise,
    not a level flip), with no abrupt jump inside it (a flip/step jumps).
    Refined by the first sustained crossing of a threshold just above the
    local pre-trigger level. Returns the split index, or None."""
    g = len(tg)
    if g < 13:
        return None
    gaps = sorted(tg[i + 1] - tg[i] for i in range(g - 1))
    mgap = gaps[len(gaps) // 2] if gaps else 1.0
    win = max(8, min(g, int(18.0 / max(mgap, 1e-9))))
    half = max(4, win // 2)
    stride = 1 if g <= 2000 else max(1, g // 2000)

    def wstat(a, b):
        if b - a < 6:
            return None
        return slope(tg[a:b], yg[a:b]), med(yg[a:b])

    trig = None
    for i in range(0, g - 6, stride):
        w1 = wstat(i, min(g, i + win))
        w2 = wstat(min(g, i + half), min(g, i + half + win))
        if w1 is None or w2 is None:
            continue
        if not (w1[0] > 0.006 and w2[0] > 0.004 and w1[1] > b0 + 0.03):
            continue
        # No abrupt jump inside the first window (a flip/step, not a rise).
        jump = 0.0
        prev = None
        for j in range(i, min(g - 3, i + win)):
            m = med(yg[j:j + 4])
            if prev is not None:
                jump = max(jump, abs(m - prev))
            prev = m
        if jump > 0.08:
            continue
        trig = i
        break
    if trig is None:
        return None
    # Refine: threshold just above the local pre-trigger level.
    lo = max(0, trig - 8)
    local = med(yg[lo:trig]) if trig > lo else b0
    thr = local + 0.06
    e = find_onset(yg, thr, max(0, trig - 4), min(g - 3, trig + win + 8))
    return e if e is not None else trig


def rise_onset_scan(tg, yg):
    """Fallback: changepoint of a flat-then-linear (in log space) rise: for
    each split k, the pre-segment is a constant and the post-segment a line;
    pick the k minimising total residual sum of squares (prefix sums, O(n))."""
    g = len(tg)
    if g < 13:
        return None
    ps1 = [0.0] * (g + 1)
    ps2 = [0.0] * (g + 1)
    pt1 = [0.0] * (g + 1)
    pt2 = [0.0] * (g + 1)
    pty = [0.0] * (g + 1)
    for i in range(g):
        y = yg[i]
        tt = tg[i]
        ps1[i + 1] = ps1[i] + y
        ps2[i + 1] = ps2[i] + y * y
        pt1[i + 1] = pt1[i] + tt
        pt2[i + 1] = pt2[i] + tt * tt
        pty[i + 1] = pty[i] + tt * y
    best = None
    best_k = None
    for k in range(6, g - 6):
        n1 = k
        ssq1 = ps2[k] - ps1[k] * ps1[k] / n1
        n2 = g - k
        st = pt1[g] - pt1[k]
        stt = pt2[g] - pt2[k]
        sy = ps1[g] - ps1[k]
        syy = ps2[g] - ps2[k]
        sty = pty[g] - pty[k]
        den = n2 * stt - st * st
        if den <= 0:
            continue
        num = n2 * sty - st * sy
        if num <= 0:  # post segment must rise
            continue
        tot = syy - sy * sy / n2
        reg = num * num / (n2 * den)
        ssq2 = tot - reg
        ssq = ssq1 + ssq2
        if best is None or ssq < best:
            best, best_k = ssq, k
    return best_k


def step_candidate(tg, yg, b0):
    """Abrupt-step changepoint: adjacent 6-reading window medians, tried in
    descending jump order; a candidate must be a *sustained* level shift
    (12-reading medians on both sides, >=7 readings each side) above the
    baseline, so a recurring operating level's flip is not mistaken for one.
    Returns the split index, or None."""
    g = len(tg)
    if g < 13:
        return None
    stride = 1 if g <= 3000 else max(1, g // 3000)
    cands = []
    for k in range(6, g - 5, stride):
        j = med(yg[k:k + 6]) - med(yg[k - 6:k])
        cands.append((j, k))
    cands.sort(reverse=True)
    for j, k in cands:
        if j < 0.05:
            break
        npre = min(12, k)
        npost = min(12, g - k)
        if npre < 7 or npost < 7:
            continue
        pre = med(yg[k - npre:k])
        post = med(yg[k:k + npost])
        if post - pre < 0.04 or post - b0 < 0.05:
            continue
        # The level must stay up further out too: a long upper-level block
        # of a recurring operating level returns to the low level, a step
        # does not.
        npost2 = min(18, g - (k + 12))
        if npost2 >= 7:
            post2 = med(yg[k + 12:k + 12 + npost2])
            if post2 - pre < 0.04:
                continue
        npost3 = min(30, g - (k + 30))
        if npost3 >= 7:
            post3 = med(yg[k + 30:k + 30 + npost3])
            if post3 - pre < 0.04:
                continue
        return k
    return None


def step_onset(yg, thr_w, k):
    """First index of the elevated run ending at the validated changepoint
    k: walk back while the previous 3 readings' median stays above thr_w
    (b0 + 0.15 dex, above a recurring operating level, so the walk stops at
    the step's start instead of wandering into an earlier high level)."""
    e = k
    while e > 0 and med(yg[max(0, e - 3):e]) > thr_w:
        e -= 1
    return e


def spike_onset(yg, p, b0):
    """Walk back from the peak while the previous readings stay elevated."""
    thr_lo = b0 + 0.10
    e = p
    while e > 0:
        prev = yg[max(0, e - 3):e]
        if prev and med(prev) <= thr_lo:
            break
        e -= 1
    return e


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    y = [math.log10(x) if x > 0 else -9.0 for x in v]
    act = active_mask(y)
    ta = [t[i] for i in range(n) if act[i]]
    ya = [y[i] for i in range(n) if act[i]]
    m = len(ta)
    # Rules A / B (glitches counted, floor excluded).
    if m < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    keep = deglitch(ya)
    aidx = [i for i in range(m) if keep[i]]
    tg = [ta[i] for i in aidx]
    yg = [ya[i] for i in aidx]
    g = len(tg)
    if g < 10:
        return "insufficient_data", None

    b0 = pct(yg[:15], 0.40)          # pre-change baseline (robust to transients)
    bend = med(yg[-10:])            # level at the end
    # Peak: best 3-reading window median (short, so a sparse spike is seen).
    bpeak = -1e18
    bpeak_i = 0
    for i in range(0, g - 2):
        wm = med(yg[i:i + 3])
        if wm > bpeak:
            bpeak, bpeak_i = wm, i

    total_end = bend - b0
    total_peak = bpeak - b0

    # ---- spike test: peaked, then recovered most of the way back ----
    spike = False
    if total_peak >= 0.15 and (bpeak - bend) >= 0.10 and \
            (bend - b0) < 0.6 * total_peak:
        # Excursion around the peak: readings above b0 + 0.15 dex.
        lo = bpeak_i
        while lo > 0 and yg[lo - 1] > b0 + 0.15:
            lo -= 1
        hi = bpeak_i + 2
        while hi < g - 1 and yg[hi + 1] > b0 + 0.15:
            hi += 1
        if hi - lo + 1 >= 3 and tg[hi] - tg[lo] >= 1.5:
            # Not a restart transient decaying from its first reading.
            exc = yg[lo:hi + 1]
            mid = len(exc) // 2
            if len(exc) >= 6:
                decaying = med(exc[:3]) - med(exc[mid - 1:mid + 2]) > 0.05
            elif len(exc) >= 4:
                decaying = med(exc[:2]) - med(exc[-2:]) > 0.05
            else:
                decaying = exc[0] > exc[1] > exc[2] and exc[0] - exc[2] > 0.05
            if not decaying:
                spike = True

    best_k = step_candidate(tg, yg, b0)
    step_like = best_k is not None
    rise_like = total_end >= 0.15

    if not spike and not step_like and not rise_like:
        return tail_check(ta, tg, yg, b0, aidx)

    if spike:
        e = spike_onset(yg, bpeak_i, b0)
        kind = "spike_recovery"
    else:
        # Onset near the validated step changepoint: walk back through the
        # elevated run ending there (threshold above the operating levels).
        thr_w = b0 + 0.15
        e = step_onset(yg, thr_w, best_k) if best_k is not None else None
        if e is None:
            b1 = bend
            thr = b0 + max(0.02, min(0.15, 0.5 * (b1 - b0)))
            e = find_onset(yg, thr)
        # Rise vs step: still climbing late in the post-onset segment?
        post_y = yg[e:]
        post_t = tg[e:]
        lp = len(post_y)
        is_rise = False
        if lp >= 8:
            q2 = med(post_y[lp // 4:lp // 2])
            q4 = med(post_y[3 * lp // 4:])
            sl = slope(post_t[2 * lp // 3:], post_y[2 * lp // 3:])
            is_rise = (q4 - q2 > 0.08 and sl > 0.004)
        elif total_end >= 0.15:
            is_rise = True
        if is_rise:
            kind = "sustained_rise"
            kr = rise_onset(tg, yg, b0)
            if kr is None:
                kr = rise_onset_scan(tg, yg)
            if kr is not None:
                e = kr
        else:
            kind = "step_stable"

    # Confirmed-change guard: >=6 pre readings spanning >=10d, >=7 post
    # readings spanning >=14d. Otherwise the change is unconfirmed.
    if e is None or e < 6 or (tg[e - 1] - tg[0]) < 10.0 or \
            (g - e) < 7 or (tg[-1] - tg[e]) < 14.0:
        return "insufficient_data", None
    onset = 0.5 * (tg[e - 1] + tg[e]) if e > 0 else tg[0]
    onset = min(max(onset, t[0]), t[-1])
    return kind, round(onset, 4)


def tail_check(ta, tg, yg, b0, aidx):
    """Rule C: a clear upward departure only at the very end."""
    g = len(tg)
    thr = b0 + 0.10
    L = 0
    i = g - 1
    while i >= 0 and yg[i] > thr:
        L += 1
        i -= 1
    if L < 2:
        return "no_change", None
    tail_med = med(yg[g - L:])
    if tail_med - b0 < 0.12:
        return "no_change", None
    # Decaying restart transient (peak at the tail's start, then falling)?
    if L >= 3:
        half = L // 2
        if med(yg[g - half:]) < med(yg[g - L:g - half]) - 0.05 and \
                yg[g - L] >= yg[g - L + 1]:
            return "no_change", None
    # Return to an earlier high regime?
    pre = yg[:g - L]
    if len(pre) >= 5:
        mx = max(med(pre[j:j + 5]) for j in range(len(pre) - 4))
        if abs(mx - tail_med) < 0.08:
            return "no_change", None
    # Abrupt departure, or a rise that only just started at the end?
    pre5 = med(yg[max(0, g - L - 5):g - L]) if g - L > 0 else b0
    if tail_med - pre5 >= 0.08:
        return "insufficient_data", None
    if g >= 12 and slope(tg[-12:], yg[-12:]) > 0.005:
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    args = [a for a in sys.argv[1:] if a.endswith(".in")]
    if args:
        files = args
    else:
        try:
            files = [os.path.join(in_dir, f) for f in sorted(os.listdir(in_dir))
                     if f.endswith(".in")]
        except OSError:
            files = []
    os.makedirs(out_dir, exist_ok=True)
    for path in files:
        stem = os.path.basename(path)[:-3]
        label, onset = "insufficient_data", None
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.loads(fh.read())
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
