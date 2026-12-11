"""Alignment trains (director/RHYTHM_SPEC.md C, §7.4; 2026-11-14): the times at which a satellite crosses the line from a
camera seat on its host through the host -- "front" (a transit across the host's disc) or "behind" (occulted). From a
seat in the satellite's orbit plane these come two per lap, so at clock rate v they fall v x 2 / period apart: the
instrument for snare rolls (user: "when the camera speeds up, the moons and planets rotating around a star are the
perfect thing to display fast beat hits"). numpy + math only (the phone brain imports director/).

Geometry: `off` = the camera's offset from the host (world). The lateral axis e = unit(off x n) lies in the orbit
plane (n = the orbit normal); the satellite is on the camera-host plane when dot(sat - host, e) = 0. Zero crossings are
bracketed at period / SAMPLES per step and bisected. The seat is lifted ROLL_ELEV_DEG out of the plane so a transit
crosses the disc a hair off centre instead of dead through it.
"""
import math

import numpy as np

ROLL_HALF_DEG = 10.0            # the widest satellite orbit spans +- this from the seat
ROLL_ELEV_DEG = 3.0             # the seat sits this far above the orbit plane
SAMPLES = 32                    # per satellite period, to bracket the crossings
BISECT = 48
BISECT_NP = 48                  # the array path keeps the same 48 halvings: 26 changed 3 of 173 picks (tie-breaks), 2026-11-16
D_H = 1e-4                      # tu, finite-difference step for the orbit normal


def _pos(E, i, t):
    return np.array(E.bodyCalc(i, t)[:3], dtype=float)


def _rel(E, sat, host, t):
    return _pos(E, sat, t) - _pos(E, host, t)


def _unit(v):
    nv = np.linalg.norm(v)
    return v / nv if nv > 1e-15 else v


def orbit_normal(E, sat, host, t):
    """unit normal of the satellite's orbit round its host at t (r x v, finite differences)."""
    r = _rel(E, sat, host, t)
    v = (_rel(E, sat, host, t + D_H) - _rel(E, sat, host, t - D_H)) / (2.0 * D_H)
    n = np.cross(r, v)
    return _unit(n)


def alignments(E, sat, host, off, t0, t1):
    """[(t, "front" | "behind"), ...] in [t0, t1), increasing: the satellite on the camera-host plane (camera = host + off)."""
    P = E.period(sat)
    if P <= 0.0 or t1 <= t0:
        return []
    o = _unit(np.asarray(off, dtype=float))
    n = orbit_normal(E, sat, host, t0)
    e = _unit(np.cross(o, n))
    if np.linalg.norm(e) < 1e-9:
        return []
    dt = P / SAMPLES

    def lat(t):
        return float(np.dot(_rel(E, sat, host, t), e))

    out = []
    grid = np.arange(t0, t1 + dt, dt)
    if hasattr(E, "bodyCalc_np"):
        lats = (E.bodyCalc_np(sat, grid) - E.bodyCalc_np(host, grid)) @ e
    else:
        lats = np.array([lat(t) for t in grid])
    if hasattr(E, "bodyCalc_np"):
        # 2026-11-16 FAST PLAN: every crossing's bisection runs in ONE array (the same 48 halvings; it was 48 x 2 single
        # bodyCalc calls per crossing -- over half of the planner's time on the hole world)
        la, lb = lats[:-1], lats[1:]
        ix = np.nonzero((grid[:-1] < t1) & ((la == 0.0) | (la * lb < 0.0)))[0]
        if len(ix) == 0:
            return out
        a, b, fa = grid[ix].astype(float), grid[ix + 1].astype(float), la[ix].astype(float)
        exact = fa == 0.0
        for _ in range(BISECT_NP):
            m = 0.5 * (a + b)
            fm = (E.bodyCalc_np(sat, m) - E.bodyCalc_np(host, m)) @ e
            left = fa * fm <= 0.0
            b = np.where(left, m, b)
            a, fa = np.where(left, a, m), np.where(left, fa, fm)
        tc = np.where(exact, grid[ix], 0.5 * (a + b))
        side = (E.bodyCalc_np(sat, tc) - E.bodyCalc_np(host, tc)) @ o
        return [(float(t), "front" if sd > 0.0 else "behind") for t, sd in zip(tc, side) if t0 <= t < t1]
    for gi in range(len(grid) - 1):
        ta, tb, la, lb = grid[gi], grid[gi + 1], lats[gi], lats[gi + 1]
        if ta >= t1:
            break
        if la == 0.0 or la * lb < 0.0:
            a, b, fa = ta, tb, la
            if fa == 0.0:
                tc = ta
            else:
                for _ in range(BISECT):
                    m = 0.5 * (a + b)
                    fm = lat(m)
                    if fa * fm <= 0.0:
                        b = m
                    else:
                        a, fa = m, fm
                tc = 0.5 * (a + b)
            if t0 <= tc < t1:
                tag = "front" if float(np.dot(_rel(E, sat, host, tc), o)) > 0.0 else "behind"
                out.append((float(tc), tag))
    return out


def train(E, sats, host, off, t0, t1):
    """the merged alignments of several satellites: [(t, tag, sat), ...] by time."""
    out = []
    for s in sats:
        out += [(t, tag, s) for t, tag in alignments(E, s, host, off, t0, t1)]
    out.sort(key=lambda x: x[0])
    return out


def roll_seat(E, sats, host, t, toward=None):
    """the camera's offset from the host for a roll on `sats`: in the (mean) orbit plane, pointing toward `toward` (a
    world point, e.g. where the camera is now) when given, lifted ROLL_ELEV_DEG, at the distance that makes the widest
    orbit span ROLL_HALF_DEG -- never closer than the solver's camera floor for the host."""
    from . import align as A                                           # lazy: align imports this module
    n = _unit(sum((orbit_normal(E, s, host, t) for s in sats), np.zeros(3)))
    slowest = max(sats, key=lambda s: E.period(s))
    P = E.period(slowest)
    d_max = 0.0
    tg = t + np.arange(64) * P / 64.0
    for s in sats:
        if hasattr(E, "bodyCalc_np"):
            d_max = max(d_max, float(np.linalg.norm(E.bodyCalc_np(s, tg) - E.bodyCalc_np(host, tg), axis=1).max()))
        else:
            d_max = max(d_max, max(float(np.linalg.norm(_rel(E, s, host, x))) for x in tg))
    d_max *= 1.03
    ph = _pos(E, host, t)
    w = None
    if toward is not None:
        w = np.asarray(toward, dtype=float) - ph
        w = w - float(np.dot(w, n)) * n
        if np.linalg.norm(w) < 1e-9:
            w = None
    if w is None:
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        w = np.cross(n, ref)
    u = _unit(w)
    el = math.radians(ROLL_ELEV_DEG)
    direction = math.cos(el) * u + math.sin(el) * n
    cam_min = A.CAM_MIN_R_STAR if host < E.B_PL else A.CAM_MIN_R
    D = max(d_max / math.tan(math.radians(ROLL_HALF_DEG)), cam_min * E.bodyRadius(host))
    return tuple(float(x) for x in D * direction)
