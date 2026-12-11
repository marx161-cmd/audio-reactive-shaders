"""Two-body orbit math for the ships' guidance (ctrl_ringbox_v2 scope.md 2026-10-24 "SHIPS CALCULATE, NEVER SIMULATE").
Formulas only -- no integration: universal-variable Kepler propagation (Curtis, Orbital Mechanics for Engineering
Students, alg. 3.4 / 3.3) and Lambert's problem (alg. 5.2). Positions/velocities RELATIVE TO THE STAR, mu = G M."""
import math

import numpy as np

def stumpff_c(z):
    if z > 1e-8:
        s = math.sqrt(z)
        return (1.0 - math.cos(s)) / z
    if z < -1e-8:
        s = math.sqrt(-z)
        return (math.cosh(s) - 1.0) / -z
    return 0.5 - z / 24.0

def stumpff_s(z):
    if z > 1e-8:
        s = math.sqrt(z)
        return (s - math.sin(s)) / s ** 3
    if z < -1e-8:
        s = math.sqrt(-z)
        return (math.sinh(s) - s) / s ** 3
    return 1.0 / 6.0 - z / 120.0

def propagate(r0, v0, dt, mu):
    """Where a body on its current (osculating) orbit is after dt -> (r, v). Exact for two bodies."""
    r0 = np.asarray(r0, float); v0 = np.asarray(v0, float)
    rn = float(np.linalg.norm(r0)); vn = float(np.linalg.norm(v0))
    vr = float(r0 @ v0) / rn
    alpha = 2.0 / rn - vn * vn / mu
    sm = math.sqrt(mu)
    x = sm * abs(alpha) * dt if abs(alpha) > 1e-9 else sm * dt / rn
    for _ in range(60):
        z = alpha * x * x
        C, S = stumpff_c(z), stumpff_s(z)
        F = rn * vr / sm * x * x * C + (1.0 - alpha * rn) * x ** 3 * S + rn * x - sm * dt
        dF = rn * vr / sm * x * (1.0 - alpha * x * x * S) + (1.0 - alpha * rn) * x * x * C + rn
        step = F / dF
        x -= step
        if abs(step) < 1e-11:
            break
    z = alpha * x * x
    C, S = stumpff_c(z), stumpff_s(z)
    f = 1.0 - x * x / rn * C
    g = dt - x ** 3 * S / sm
    r = f * r0 + g * v0
    r1 = float(np.linalg.norm(r))
    fd = sm / (r1 * rn) * (alpha * x ** 3 * S - x)
    gd = 1.0 - x * x / r1 * C
    return r, fd * r0 + gd * v0

def lambert(r1, r2, tof, mu, retro=False):
    """Lambert's problem (single revolution): the velocity at r1 (and the arrival velocity at r2) of the orbit that
    goes from r1 to r2 in time tof, around +z (retro=False) or backwards (retro=True). None if it does not solve."""
    r1 = np.asarray(r1, float); r2 = np.asarray(r2, float)
    a1, a2 = float(np.linalg.norm(r1)), float(np.linalg.norm(r2))
    cth = max(-1.0, min(1.0, float(r1 @ r2) / (a1 * a2)))
    th = math.acos(cth)
    cz = r1[0] * r2[1] - r1[1] * r2[0]
    if (not retro and cz < 0.0) or (retro and cz >= 0.0):
        th = 2.0 * math.pi - th
    if abs(1.0 - math.cos(th)) < 1e-9 or abs(math.sin(th)) < 1e-6:
        return None
    A = math.sin(th) * math.sqrt(a1 * a2 / (1.0 - math.cos(th)))
    sm = math.sqrt(mu)

    def y(z):
        C = stumpff_c(z)
        return a1 + a2 + A * (z * stumpff_s(z) - 1.0) / math.sqrt(C)

    def F(z):
        yy = y(z)
        if yy < 0.0:
            return None
        C, S = stumpff_c(z), stumpff_s(z)
        return (yy / C) ** 1.5 * S + A * math.sqrt(yy) - sm * tof

    z = -4.0 * math.pi ** 2 + 1e-3
    zmax = 4.0 * math.pi ** 2 - 1e-3
    lo = None
    for zz in np.linspace(z, zmax, 400):
        f = F(zz)
        if f is None:
            continue
        if f >= 0.0:
            lo = zz
            break
        z = zz
    if lo is None:
        return None
    a, b = z, lo
    fa = F(a)
    for _ in range(80):
        m = 0.5 * (a + b)
        fm = F(m)
        if fm is None or fm < 0.0:
            a = m
        else:
            b = m
        if b - a < 1e-10:
            break
    z = b
    yy = y(z)
    f = 1.0 - yy / a1
    g = A * math.sqrt(yy / mu)
    gd = 1.0 - yy / a2
    if abs(g) < 1e-12:
        return None
    return (r2 - f * r1) / g, (gd * r2 - r1) / g

def periapsis(r, v, mu):
    """Closest distance to the star of the orbit through (r, v)."""
    r = np.asarray(r, float); v = np.asarray(v, float)
    h = np.cross(r, v)
    hn2 = float(h @ h)
    e = np.cross(v, h) / mu - r / float(np.linalg.norm(r))
    return hn2 / mu / (1.0 + float(np.linalg.norm(e)))

def min_r_on_arc(r1, v1, r2, v2, mu):
    """Closest approach to the star between (r1, v1) and (r2, v2) on one conic: the periapsis if it is passed
    on the way (falling at the start, rising at the end), else the nearer end."""
    if float(np.dot(r1, v1)) < 0.0 and float(np.dot(r2, v2)) > 0.0:
        return periapsis(r1, v1, mu)
    return min(float(np.linalg.norm(r1)), float(np.linalg.norm(r2)))

def elements(r, v, mu):
    """-> (a, e, E, n): semi-major axis, eccentricity, eccentric anomaly now, mean motion (bound orbits only)."""
    r = np.asarray(r, float); v = np.asarray(v, float)
    rn = float(np.linalg.norm(r))
    en = 0.5 * float(v @ v) - mu / rn
    if en >= 0.0:
        return None
    a = -mu / (2.0 * en)
    evec = np.cross(v, np.cross(r, v)) / mu - r / rn
    e = float(np.linalg.norm(evec))
    if e < 1e-9:
        return a, 0.0, 0.0, math.sqrt(mu / a ** 3)
    cE = max(-1.0, min(1.0, (1.0 - rn / a) / e))
    E = math.acos(cE)
    if float(r @ v) < 0.0:
        E = 2.0 * math.pi - E
    return a, e, E, math.sqrt(mu / a ** 3)

def crossing_times(r, v, mu, R, horizon):
    """When (from now, within horizon) the orbit through (r, v) is at distance R from the star. Kepler's equation."""
    el = elements(r, v, mu)
    if el is None or el[1] < 1e-9:
        return []
    a, e, E0, n = el
    cE = (1.0 - R / a) / e
    if abs(cE) > 1.0:
        return []
    M0 = E0 - e * math.sin(E0)
    P = 2.0 * math.pi / n
    out = []
    for E in (math.acos(cE), 2.0 * math.pi - math.acos(cE)):
        t = ((E - e * math.sin(E)) - M0) / n % P
        while t <= horizon:
            out.append(t)
            t += P
    return sorted(out)
