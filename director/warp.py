"""Warp (director/RHYTHM_SPEC.md B, 2026-11-14): the clock map world-time <- beat for one slide, a monotone cubic
(PCHIP, Fritsch-Butland slopes) through knots (raw_beat, t_world) -- the entry, the surviving hit anchors, the exit. Its
slope is the clock rate; build_warp keeps it inside [floor, ceil] by dropping the lightest anchor until it is, checked
EXACTLY per segment (the derivative of a cubic Hermite segment is a quadratic: its extrema are the knots and at most one
vertex), so a shot's moments land on hits without the clock ever running backwards or lurching past the bounds.
numpy only: the phone brain imports director.engine and the Pixel has no scipy (reviewer, 2026-11-14). Knots are plain
tuples (they ride on the plan across the planner's process boundary); the interpolator is built where it is used.
End slopes are the end secants (never zeroed), so the slide enters and leaves at the neighbouring segment's rate.
"""
import numpy as np

RATE_SAMPLES = 64
WARP_JERK = 1.5          # 2026-11-15 (user: slow slides see-saw between a slower and a faster speed): the clock rate may change
                         # by at most this much per second of wall time, RELATIVE (|d ln rate / dt| -- 1.5 = 5 % per frame at
                         # 30 fps); anchors that need more are dropped like out-of-bounds ones. Measured before: p90 10-15 %
                         # per frame, 2-6 direction reversals per second inside slides.
JERK_SAMPLES = 9


def _slopes(bs, ts):
    """Fritsch-Butland shape-preserving slopes: harmonic mean of neighbouring secants, 0 at a sign change, the end
    secants at the ends."""
    n = len(bs)
    h = np.diff(bs)
    delta = np.diff(ts) / h
    d = np.zeros(n)
    if n == 2:
        d[:] = delta[0]
        return d
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] <= 0.0:
            d[i] = 0.0
        else:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
    d[0] = delta[0]
    d[-1] = delta[-1]
    return d


class Warp:
    def __init__(self, knots):
        self.knots = [(float(b), float(t)) for b, t in knots]
        self._b = np.array([k[0] for k in self.knots])
        self._t = np.array([k[1] for k in self.knots])
        self._d = _slopes(self._b, self._t)
        self.b0, self.b1 = float(self._b[0]), float(self._b[-1])

    def _seg(self, b):
        i = int(np.searchsorted(self._b, b, side="right") - 1)
        return min(max(i, 0), len(self._b) - 2)

    def t(self, b):
        """world time at raw beat b (linear beyond the ends, at the end slopes)."""
        if b <= self.b0:
            return float(self._t[0] + (b - self.b0) * self._d[0])
        if b >= self.b1:
            return float(self._t[-1] + (b - self.b1) * self._d[-1])
        i = self._seg(b)
        h = self._b[i + 1] - self._b[i]
        s = (b - self._b[i]) / h
        h00 = 2 * s ** 3 - 3 * s ** 2 + 1
        h10 = s ** 3 - 2 * s ** 2 + s
        h01 = -2 * s ** 3 + 3 * s ** 2
        h11 = s ** 3 - s ** 2
        return float(h00 * self._t[i] + h10 * h * self._d[i] + h01 * self._t[i + 1] + h11 * h * self._d[i + 1])

    def _dtdb(self, b):
        if b <= self.b0:
            return float(self._d[0])
        if b >= self.b1:
            return float(self._d[-1])
        i = self._seg(b)
        A, B, C = self._quad(i)
        s = (b - self._b[i]) / (self._b[i + 1] - self._b[i])
        return float(A * s * s + B * s + C)

    def _quad(self, i):
        """dt/db on segment i as a quadratic in s in [0, 1]: A s^2 + B s + C."""
        h = self._b[i + 1] - self._b[i]
        delta = (self._t[i + 1] - self._t[i]) / h
        d0, d1 = self._d[i], self._d[i + 1]
        return (-6.0 * delta + 3.0 * d0 + 3.0 * d1, 6.0 * delta - 4.0 * d0 - 2.0 * d1, d0)

    def rate(self, b, beat_s, tu_s):
        """clock rate (x real time) at raw beat b: dt_world/db x tu_s / beat_s."""
        return self._dtdb(b) * tu_s / beat_s

    def rate_bounds(self, beat_s, tu_s):
        """EXACT (min, max) of the clock rate over the whole warp: per segment the knots and the quadratic's vertex."""
        lo, hi = float("inf"), float("-inf")
        for i in range(len(self._b) - 1):
            A, B, C = self._quad(i)
            cands = [C, A + B + C]
            if abs(A) > 1e-18:
                sv = -B / (2.0 * A)
                if 0.0 < sv < 1.0:
                    cands.append(A * sv * sv + B * sv + C)
            lo, hi = min(lo, min(cands)), max(hi, max(cands))
        return lo * tu_s / beat_s, hi * tu_s / beat_s

    def seg_jerk(self, i, beat_s):
        """EXACT max |d ln(rate) / d wall-second| on segment i (review 2026-11-15). rate ~ q(s) = A s^2 + B s + C > 0,
        f(s) = |2As + B| / q(s); f' = 0 <=> 2A^2 s^2 + 2AB s + (B^2 - 2AC) = 0 <=> s = (-B +- sqrt(4AC - B^2)) / (2A)
        (real only when 4AC > B^2), so the max is at s = 0, 1 or one of those roots inside (0, 1)."""
        A, B, C = self._quad(i)
        h = self._b[i + 1] - self._b[i]
        cands = [0.0, 1.0]
        if abs(A) > 1e-18:
            disc = 4.0 * A * C - B * B
            if disc > 0.0:
                r = np.sqrt(disc)
                cands += [x for x in ((-B + r) / (2.0 * A), (-B - r) / (2.0 * A)) if 0.0 < x < 1.0]
        m = 0.0
        for x in cands:
            q = A * x * x + B * x + C
            if q > 1e-18:
                m = max(m, abs(2.0 * A * x + B) / q)
        return m / (h * beat_s)

    def max_jerk(self, beat_s):
        """max over segments of seg_jerk (exact)."""
        return max(self.seg_jerk(i, beat_s) for i in range(len(self._b) - 1))

    def worst_jerk_seg(self, beat_s):
        """(segment index, its jerk) of the worst segment."""
        js = [self.seg_jerk(i, beat_s) for i in range(len(self._b) - 1)]
        i = int(np.argmax(js))
        return i, js[i]

    def max_jerk_sampled(self, beat_s, n=JERK_SAMPLES):
        """the old sampled estimate (tests compare the exact one against a dense sampling)."""
        m = 0.0
        ss = np.linspace(0.0, 1.0, n)
        for i in range(len(self._b) - 1):
            A, B, C = self._quad(i)
            h = self._b[i + 1] - self._b[i]
            r = A * ss * ss + B * ss + C
            dr = 2.0 * A * ss + B
            m = max(m, float(np.max(np.abs(dr) / np.maximum(r, 1e-12))) / (h * beat_s))
        return m

    def rates(self, beat_s, tu_s, n=RATE_SAMPLES):
        bs = np.linspace(self.b0, self.b1, n)
        return np.array([self._dtdb(float(b)) for b in bs]) * tu_s / beat_s


def build_warp(entry, exit, anchors, beat_s, tu_s, floor=0.25, ceil=4.0, jerk="default"):
    """knots [(raw_b, t_world), ...] through entry, the anchors (raw_b, t_world, weight) strictly inside, and exit, whose
    slope stays in [floor, ceil] everywhere (exact per-segment check) and changes by at most `jerk` (relative, per wall
    second; None = no limit). A bounds / order failure drops the lightest anchor (global); a see-saw failure drops,
    of the two anchors bounding the WORST segment, the one whose removal leaves the least see-saw (weight breaks ties)
    (review 2026-11-15: the lightest anchor anywhere was often not the one causing it).
    None if even entry -> exit is out of bounds (the caller keeps its constant slide)."""
    if jerk == "default":
        jerk = WARP_JERK                                 # read at call time (tests switch it off for the shape maths)
    (b0, t0), (b1, t1) = entry, exit
    if b1 <= b0 or t1 <= t0:
        return None
    bare = (t1 - t0) / (b1 - b0) * tu_s / beat_s
    if not (floor - 1e-9 <= bare <= ceil + 1e-9):
        return None
    pool = [(float(b), float(t), float(w)) for b, t, w in anchors if b0 < b < b1 and t0 < t < t1]
    pool.sort(key=lambda a: a[0])
    while True:
        knots = [(float(b0), float(t0))] + [(b, t) for b, t, _ in pool] + [(float(b1), float(t1))]
        ok = all(knots[i + 1][0] > knots[i][0] and knots[i + 1][1] > knots[i][1] for i in range(len(knots) - 1))
        victim = None
        if ok:
            w = Warp(knots)
            lo, hi = w.rate_bounds(beat_s, tu_s)
            ok = lo >= floor - 1e-9 and hi <= ceil + 1e-9
            if ok and jerk is not None and len(knots) > 2:
                seg, jmax = w.worst_jerk_seg(beat_s)
                if jmax > jerk:
                    ok = False
                    adj = [k for k in (seg - 1, seg) if 0 <= k < len(pool)]   # knot k + 1 = pool[k] (knot 0 = entry)

                    def after(k):                             # the see-saw left when pool[k] goes (Fable P5a)
                        kn = [(float(b0), float(t0))] + [(b, t) for j, (b, t, _) in enumerate(pool) if j != k] \
                            + [(float(b1), float(t1))]
                        return Warp(kn).max_jerk(beat_s) if len(kn) > 2 else 0.0
                    victim = min(adj, key=lambda k: (round(after(k), 6), pool[k][2])) if adj else None
        if ok:
            return knots
        if not pool:
            return None
        if victim is None:
            victim = min(range(len(pool)), key=lambda i: pool[i][2])
        pool.pop(victim)
