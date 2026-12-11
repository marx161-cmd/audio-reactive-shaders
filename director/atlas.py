"""OCCASION ATLAS v3 (scope.md 2026-11-12 ~18:00). Viewer-INDEPENDENT events over world time, ALL of them (size is no
object; lookups are a binary search on t_peak, memory-mapped on the phone). Viewer-dependent crossings (transits,
occultations, limb plunges, ring passes in projection) are computed LIVE along the ship's predicted path instead.

Kinds (bodies = ephemeris indices, padded with -1):
  line     3..N bodies truly on one line in 3D (grown from trios: two k-lines sharing k-1 bodies -> test the k+1-line)
  pass     two bodies physically close
  shadow   [star, caster, receiver]: the caster's shadow (penumbra) touches the receiver; depth = umbra dot / receiver
  ringshad [star, caster, ring planet]: the caster's shadow falls on a ring (moons: a streak when the star is low)
  plunge   [body, ring planet]: a body physically through a ring
Sweep: coarse grid (DT_COARSE) with a linear bound -> refine (DT_FINE) only where a metric can dip below 1.
Score at the peak (the viewer the planner would aim for): looks / sizes, a star in it, backlit, extra bodies in the
cone, rarity (the same combination recurring costs). cam / aim = a suggested camera and look point at the peak;
anchor + cam_off = the body that camera rides (offset fixed at the peak) for the matcher's pose.
Build:  python3 -m director.atlas EPH_DIR OUT.npz [--t0 0] [--t1 1000] [--jobs 8]
"""
import argparse
import importlib
import itertools
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np

SUBJECT_MIN_R = 0.0012
DT_COARSE = 0.0025
DT_FINE = 0.0005
CHUNK_TU = 5.0
LINE_TOL = 0.5          # worst off-line distance < LINE_TOL x (sum of the two smallest radii)
LINE_SPAN_MAX = 0.5     # world units
LINE_N_MAX = 8
PASS_TOL = 8.0          # separation < PASS_TOL x (Ra + Rb)
DUTY_MAX = 0.02         # inside the test more than this fraction of the time = a permanent feature, dropped
TARGET_DEG = 7.0
CAM_MIN_R = 2.0
PASS_HALF_DEG = 17.0
PASS_MIN_DEG = 2.5
CONE_DEG = 15.0
CONE_MIN_DEG = 0.15
RING_SAMPLES = 24       # points along a shadow axis tested against a ring plane
# rings (binary_orrery.mp common.glsl PL_RIN / PL_ROUT, x BODY_SCALE): planet index k -> (inner, outer)
RINGS = {4: (0.0165, 0.0280), 5: (0.0170, 0.0230), 7: (0.0085, 0.0150)}
# star light at a point (image.glsl starLight: ST_COL * ST_INT * (0.40 / max(d, 0.05))^0.7), as luminance
ST_LUMA = (1.30 * (0.2126 * 0.80 + 0.7152 * 0.88 + 0.0722 * 1.00), 0.65 * (0.2126 * 1.00 + 0.7152 * 0.17 + 0.0722 * 0.05))
# not targets (2026-11-12, user): the horseshoe pair's swap (castor / pollux closest) is invisible at our speeds
EXCLUDE_PASS = lambda E: {(E.B_PL + E.HS_K1, E.B_PL + E.HS_K2)} if hasattr(E, "HS_K1") else set()
KIND_CODE = {"line": 0, "pass": 1, "shadow": 2, "ringshad": 3, "plunge": 4}


def _load(eph_dir):
    if eph_dir not in sys.path:
        sys.path.insert(0, eph_dir)
    name = [f[:-3] for f in os.listdir(eph_dir) if f.endswith("_ephemeris.py")][0]
    return importlib.import_module(name)


def _bodies(E):
    return [i for i in E.visible_bodies() if E.bodyRadius(i) >= SUBJECT_MIN_R]


def _positions(E, ids, ts):
    P = np.empty((len(ts), len(ids), 3))
    for j, i in enumerate(ids):
        for k, t in enumerate(ts):
            P[k, j] = E.bodyCalc(i, float(t))[:3]
    return P


def _windows(m, ts):
    """coarse metric m (nt, ncol), event where m < 1 -> (col, t_a, t_b) windows (linear bound between samples)."""
    lo = np.minimum(m[:-1], m[1:]) - np.abs(m[1:] - m[:-1])
    hit = lo < 1.0
    out = []
    for col in np.nonzero(hit.any(axis=0))[0]:
        ks = np.nonzero(hit[:, col])[0]
        start = prev = ks[0]
        for k in ks[1:]:
            if k > prev + 1:
                out.append((int(col), ts[start], ts[prev + 1]))
                start = k
            prev = k
        out.append((int(col), ts[start], ts[prev + 1]))
    return out


def _runs(mask):
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


# ---------------------------------------------------------------- metrics (all vectorised over leading axes)
def line_metric(P, R):
    """P (..., k, 3), R (..., k): worst off-line distance from the farthest pair's line / tolerance radius; span."""
    k = P.shape[-2]
    pairs = list(itertools.combinations(range(k), 2))
    D = np.stack([np.linalg.norm(P[..., a, :] - P[..., b, :], axis=-1) for a, b in pairs], axis=-1)
    jmax = np.argmax(D, axis=-1)
    span = np.max(D, axis=-1)
    h = np.zeros_like(span)
    for j, (a, b) in enumerate(pairs):
        A = P[..., a, :]
        u = (P[..., b, :] - A) / np.maximum(D[..., j], 1e-12)[..., None]
        hj = np.zeros_like(span)
        for c in range(k):
            if c not in (a, b):
                hj = np.maximum(hj, np.linalg.norm(np.cross(P[..., c, :] - A, u), axis=-1))
        h = np.where(jmax == j, hj, h)
    ref = np.sort(R, axis=-1)[..., :2].sum(axis=-1)
    m = h / (LINE_TOL * ref)
    return np.where(span < LINE_SPAN_MAX, m, 1e9), span


def shadow_metric(S, Rs, A, Ra, C, Rc):
    """star S, caster A, receiver C (..., 3): d / (penumbra radius at C + Rc) (< 1 = the shadow touches C), and the
    umbra-dot depth (umbra radius at C / Rc, <= 0 = no umbra there)."""
    u = A - S
    L = np.maximum(np.linalg.norm(u, axis=-1), 1e-12)
    u = u / L[..., None]
    w = C - A
    x = np.sum(w * u, axis=-1)
    d = np.linalg.norm(w - x[..., None] * u, axis=-1)
    rp = Ra + (Rs + Ra) * x / L
    ru = Ra - (Rs - Ra) * x / L
    m = np.where(x > 0.0, d / (rp + Rc), 1e9)
    return m, ru / Rc, d / Rc


def ringshadow_metric(S, Rs, A, Ra, c, n, rin, rout):
    """the caster's shadow axis vs a ring plane (centre c, normal n): min over the axis samples inside the annulus
    of |height over the plane| / penumbra radius there (< 1 = shadow on the ring)."""
    u = A - S
    L = np.maximum(np.linalg.norm(u, axis=-1), 1e-12)
    u = u / L[..., None]
    smax = 4.0 * rout
    best = np.full(A.shape[:-1], 1e9)
    for s in np.linspace(0.0, smax, RING_SAMPLES):
        p = A + s * u
        dv = p - c
        hgt = np.abs(np.sum(dv * n, axis=-1))
        rad = np.linalg.norm(dv - np.sum(dv * n, axis=-1)[..., None] * n, axis=-1)
        rp = Ra + (Rs + Ra) * s / L
        ok = (rad > rin) & (rad < rout) & (s > Ra)
        best = np.minimum(best, np.where(ok, hgt / rp, 1e9))
    return best


# ---------------------------------------------------------------- sweep
def _sweep(args):
    eph_dir, t0, t1 = args
    E = _load(eph_dir)
    bodies = _bodies(E)
    bi = {b: j for j, b in enumerate(bodies)}
    R = np.array([E.bodyRadius(i) for i in bodies])
    nb = len(bodies)
    stars = [j for j, i in enumerate(bodies) if i < E.B_PL]
    ts = np.arange(t0, t1 + DT_COARSE * 0.5, DT_COARSE)
    P = _positions(E, bodies, ts)
    ev, duty = [], {}

    def refine(kind, ids, ta, tb, metric_fn, extra_fn=None):
        tf = np.arange(ta, tb + DT_FINE * 0.5, DT_FINE)
        Pf = _positions(E, ids, tf)
        m = metric_fn(Pf)
        for a, b in _runs(m < 1.0):
            k = a + int(np.argmin(m[a:b]))
            e = dict(kind=kind, bodies=tuple(int(i) for i in ids), t_in=float(tf[a]), t_peak=float(tf[k]),
                     t_out=float(tf[b - 1]), q=float(m[k]), depth=0.0)
            if extra_fn is not None:
                e.update(extra_fn(Pf[k]))
            ev.append(e)

    # ---- lines: trios, then grow (two k-lines sharing k-1 bodies at the same time -> test the k+1 line)
    tri = np.array(list(itertools.combinations(range(nb), 3)))
    mt, _ = line_metric(P[:, tri], R[tri])
    for c, v in enumerate((mt < 1.0).mean(axis=0)):
        duty[("line",) + tuple(int(bodies[x]) for x in tri[c])] = float(v)
    level = []
    for col, ta, tb in _windows(mt, ts):
        ids = [bodies[x] for x in tri[col]]
        if duty[("line",) + tuple(ids)] > DUTY_MAX:
            continue
        n0 = len(ev)
        refine("line", ids, ta, tb, lambda Pf, ids=ids: line_metric(Pf, np.array([E.bodyRadius(i) for i in ids]))[0])
        level += [(frozenset(e["bodies"]), e["t_in"], e["t_out"]) for e in ev[n0:]]
    k = 3
    while level and k < LINE_N_MAX:
        by_sub = defaultdict(list)
        for s, a, b in level:
            for sub in itertools.combinations(sorted(s), k - 1):
                by_sub[sub].append((s, a, b))
        cand = {}
        for lst in by_sub.values():
            for (s1, a1, b1), (s2, a2, b2) in itertools.combinations(lst, 2):
                lo, hi = max(a1, a2), min(b1, b2)
                u = s1 | s2
                if hi >= lo - DT_FINE and len(u) == k + 1:
                    key = (u, round(lo, 3))
                    cand[key] = (min(lo, hi) - DT_COARSE, max(lo, hi) + DT_COARSE)
        level = []
        for (u, _), (ta, tb) in cand.items():
            ids = sorted(u)
            n0 = len(ev)
            refine("line", ids, ta, tb, lambda Pf, ids=ids: line_metric(Pf, np.array([E.bodyRadius(i) for i in ids]))[0])
            level += [(frozenset(e["bodies"]), e["t_in"], e["t_out"]) for e in ev[n0:]]
        k += 1

    # ---- passes
    prs = np.array(list(itertools.combinations(range(nb), 2)))
    mp_ = np.linalg.norm(P[:, prs[:, 0]] - P[:, prs[:, 1]], axis=-1) / (PASS_TOL * (R[prs[:, 0]] + R[prs[:, 1]]))[None, :]
    for c, v in enumerate((mp_ < 1.0).mean(axis=0)):
        duty[("pass",) + tuple(int(bodies[x]) for x in prs[c])] = float(v)
    excl = EXCLUDE_PASS(E)
    for col, ta, tb in _windows(mp_, ts):
        ids = [bodies[x] for x in prs[col]]
        if duty[("pass",) + tuple(ids)] > DUTY_MAX or tuple(sorted(ids)) in excl:
            continue
        rr = PASS_TOL * (E.bodyRadius(ids[0]) + E.bodyRadius(ids[1]))
        refine("pass", ids, ta, tb, lambda Pf, rr=rr: np.linalg.norm(Pf[:, 0] - Pf[:, 1], axis=-1) / rr)

    # ---- shadows: every star x caster x receiver (casters / receivers not stars)
    nonstar = [j for j in range(nb) if j not in stars]
    for s in stars:
        Rs = R[s]
        trip = np.array([(a, c) for a in nonstar for c in nonstar if a != c])
        m, _, _ = shadow_metric(P[:, s][:, None], Rs, P[:, trip[:, 0]], R[trip[:, 0]][None], P[:, trip[:, 1]], R[trip[:, 1]][None])
        for c, v in enumerate((m < 1.0).mean(axis=0)):
            duty[("shadow", bodies[s], int(bodies[trip[c, 0]]), int(bodies[trip[c, 1]]))] = float(v)
        for col, ta, tb in _windows(m, ts):
            a, cc = trip[col]
            ids = [bodies[s], bodies[a], bodies[cc]]
            Ra, Rc = R[a], R[cc]

            def met(Pf, Ra=Ra, Rc=Rc):
                return shadow_metric(Pf[:, 0], Rs, Pf[:, 1], Ra, Pf[:, 2], Rc)[0]

            def ext(Pk, Ra=Ra, Rc=Rc):
                _, dep, dd = shadow_metric(Pk[0], Rs, Pk[1], Ra, Pk[2], Rc)
                return dict(depth=float(dep), offc=float(dd))
            refine("shadow", ids, ta, tb, met, ext)

    # ---- ring shadows + plunges
    for k, (rin, rout) in RINGS.items():
        rb = E.B_PL + k
        if rb not in bi:
            continue
        rin, rout = rin * E.BODY_SCALE, rout * E.BODY_SCALE
        n = np.array(E.spinAxis(k))
        cpos = P[:, bi[rb]]
        own = {rb} | {E.B_MO + m for m in range(len(E.MO_HOST)) if E.MO_HOST[m] == k}
        for s in stars:
            for a in nonstar:
                if bodies[a] == rb:
                    continue                                          # the planet's own shadow on its ring: always there
                m = ringshadow_metric(P[:, s], R[s], P[:, a], R[a], cpos, n, rin, rout)[:, None]
                ids = [bodies[s], bodies[a], rb]
                duty[("ringshad",) + tuple(ids)] = float((m < 1.0).mean())
                for _, ta, tb in _windows(m, ts):
                    refine("ringshad", ids, ta, tb, lambda Pf, Rs=R[s], Ra=R[a]: ringshadow_metric(
                        Pf[:, 0], Rs, Pf[:, 1], Ra, Pf[:, 2], n, rin, rout))
        for b in nonstar:
            if bodies[b] in own:
                continue
            dv = P[:, b] - cpos
            hgt = dv @ n
            rad = np.linalg.norm(dv - hgt[:, None] * n, axis=-1)
            cross = np.nonzero((np.sign(hgt[:-1]) != np.sign(hgt[1:])) & (rad[:-1] < rout + R[b]) & (rad[:-1] > rin - R[b]))[0]
            for ki in cross:
                ev.append(dict(kind="plunge", bodies=(int(bodies[b]), int(rb)), t_in=float(ts[ki]), t_peak=float(ts[ki] + 0.5 * DT_COARSE),
                               t_out=float(ts[ki + 1]), q=0.0, depth=0.0))
    return ev, duty


def _merge(evs):
    evs.sort(key=lambda e: (e["kind"], e["bodies"], e["t_in"]))
    out = []
    for e in evs:
        p = out[-1] if out else None
        if p and p["kind"] == e["kind"] and p["bodies"] == e["bodies"] and e["t_in"] - p["t_out"] <= 2.5 * DT_FINE:
            if e["q"] < p["q"]:
                p.update(t_peak=e["t_peak"], q=e["q"], depth=e.get("depth", 0.0))
            p["t_out"] = max(p["t_out"], e["t_out"])
        else:
            out.append(dict(e))
    return out


# ---------------------------------------------------------------- scoring at the peak
def _rho(R, d):
    return np.arcsin(np.minimum(R / np.maximum(d, 1e-12), 1.0))


def _ctx(E, t):
    ids = list(E.visible_bodies())
    return ids, np.array([E.bodyCalc(i, t)[:3] for i in ids]), np.array([E.bodyRadius(i) for i in ids])


def _extras(cam, view, ids, pos, R, skip):
    v = pos - cam
    d = np.linalg.norm(v, axis=1)
    ang = np.degrees(np.arccos(np.clip((v @ view) / np.maximum(d, 1e-12), -1, 1)))
    rho = np.degrees(_rho(R, d))
    return int(sum(1 for k, i in enumerate(ids) if i not in skip and ang[k] < CONE_DEG and rho[k] > CONE_MIN_DEG))


def _near_star(E, ids, pos, p):
    st = [k for k, i in enumerate(ids) if i < E.B_PL]
    return pos[min(st, key=lambda k: np.linalg.norm(pos[k] - p))]


def view_line(E, bodies, side, t):
    """camera beyond the front end of the line (the end chosen by side), looking down the line."""
    ids = [i for i in bodies if i >= 0]
    pos = np.array([E.bodyCalc(i, t)[:3] for i in ids])
    R = np.array([E.bodyRadius(i) for i in ids])
    ctr = pos.mean(axis=0)
    dd = np.linalg.norm(pos[:, None] - pos[None, :], axis=2)
    i0, i1 = np.unravel_index(np.argmax(dd), dd.shape)
    ax = (pos[i1] - pos[i0]) / max(dd[i0, i1], 1e-12)
    order = list(np.argsort(-side * ((pos - ctr) @ ax)))
    f = order[0]
    dist0 = max(R[f] / math.tan(math.radians(TARGET_DEG)), CAM_MIN_R * R[f])
    back = pos[order[1:]].mean(axis=0)
    u = pos[f] - back
    u /= max(np.linalg.norm(u), 1e-12)
    return [ids[k] for k in order], pos[f] + u * dist0, back


def view_pass(E, bodies, side, t):
    a, b = bodies[:2]
    pa, pb = np.array(E.bodyCalc(a, t)[:3]), np.array(E.bodyCalc(b, t)[:3])
    Ra, Rb = E.bodyRadius(a), E.bodyRadius(b)
    mid = 0.5 * (pa + pb)
    ax = pb - pa
    sep = max(np.linalg.norm(ax), 1e-12)
    ax /= sep
    ids, pos, _ = _ctx(E, t)
    s = _near_star(E, ids, pos, mid) - mid
    perp = s - (s @ ax) * ax
    if np.linalg.norm(perp) < 1e-9:
        perp = np.cross(ax, (0.0, 1.0, 0.0))
    perp = side * perp / np.linalg.norm(perp)
    D = min(0.5 * sep / math.tan(math.radians(PASS_HALF_DEG)), max(Ra, Rb) / math.tan(math.radians(PASS_MIN_DEG)))
    D = max(D, CAM_MIN_R * max(Ra, Rb) + 0.5 * sep)
    return ([a, b] if Ra >= Rb else [b, a]), mid + perp * D, mid


def view_lit(E, star, focus, t, other=None, size_deg=TARGET_DEG, side=1.0):
    """a camera on the lit side of `focus` (from its star), offset sideways so `other` (the caster) shares the frame."""
    pf = np.array(E.bodyCalc(focus, t)[:3])
    ps = np.array(E.bodyCalc(star, t)[:3])
    Rf = E.bodyRadius(focus)
    u = (ps - pf) / max(np.linalg.norm(ps - pf), 1e-12)
    if other is not None:
        po = np.array(E.bodyCalc(other, t)[:3])
        w = po - pf
        w = w - (w @ u) * u
        if np.linalg.norm(w) > 1e-12:
            u = u + side * 0.35 * w / np.linalg.norm(w)
            u /= np.linalg.norm(u)
    D = max(Rf / math.tan(math.radians(size_deg)), CAM_MIN_R * Rf)
    return pf + u * D, pf


def light_share(E, star, p, t):
    """the fraction of the light at p that comes from `star` (a shadow from it darkens p by this much)."""
    I = []
    for s in range(len(ST_LUMA)):
        d = np.linalg.norm(np.array(E.bodyCalc(s, t)[:3]) - p)
        I.append(ST_LUMA[s] * (0.40 / max(d, 0.05)) ** 0.7)
    return I[star] / max(sum(I), 1e-12)


def _score(E, e):
    t = e["t_peak"]
    ids, pos, Rall = _ctx(E, t)
    kind = e["kind"]
    b = [i for i in e["bodies"] if i >= 0]
    best = None
    for side in (1.0, -1.0):
        if kind == "line":
            order, cam, aim = view_line(E, b, side, t)
            P = np.array([E.bodyCalc(i, t)[:3] for i in order])
            R = np.array([E.bodyRadius(i) for i in order])
            rho = _rho(R, np.linalg.norm(P - cam, axis=1))
            terms = []
            for k in range(1, len(order)):
                r = rho[k] / rho[0]
                vis = 1.0 - (1.0 / r) ** 2 if r > 1.05 else 0.35
                size = max(0.0, 1.0 - abs(math.log(r) - math.log(2.0)) / math.log(6.0))
                terms.append(size * (0.4 + 0.6 * vis))
            look = float(np.mean(terms))
            anchor = order[0]
        elif kind == "pass":
            order, cam, aim = view_pass(E, b, side, t)
            P = np.array([E.bodyCalc(i, t)[:3] for i in order])
            R = np.array([E.bodyRadius(i) for i in order])
            rho = _rho(R, np.linalg.norm(P - cam, axis=1))
            look = max(0.0, 1.0 - abs(math.log(rho[1] / rho[0])) / math.log(4.0)) * min(math.degrees(rho[0]) / PASS_MIN_DEG, 1.0)
            anchor = order[0]
        elif kind == "shadow":
            star, caster, recv = b
            order = b
            cam, aim = view_lit(E, star, recv, t, other=caster, side=side)
            dep = e.get("depth", 0.0)
            # an umbra dot of 0.1..0.5 of the receiver reads best; a moon swallowed whole (eclipse) is its own good shot
            look = max(0.0, 1.0 - abs(math.log(max(dep, 0.02) / 0.25)) / math.log(10.0)) if dep > 0 else 0.25
            if dep >= 1.0:
                look = 0.8
            look *= min(light_share(E, star, np.array(E.bodyCalc(recv, t)[:3]), t) / 0.6, 1.0)   # shadow strength
            anchor = recv
        elif kind == "ringshad":
            star, caster, rp = b
            order = b
            cam, aim = view_lit(E, star, rp, t, other=caster, size_deg=TARGET_DEG * 1.6, side=side)
            look = 0.6 * min(light_share(E, star, np.array(E.bodyCalc(rp, t)[:3]), t) / 0.6, 1.0)
            anchor = rp
        else:                                                         # plunge
            body, rp = b
            order = b
            cam, aim = view_pass(E, [body, rp], side, t)[1:]
            look = 0.9
            anchor = rp
        star = _near_star(E, ids, pos, np.array(E.bodyCalc(anchor, t)[:3]))
        pa = np.array(E.bodyCalc(anchor, t)[:3])
        dcam = pa - cam
        backlit = float(np.dot(dcam / max(np.linalg.norm(dcam), 1e-12), (star - pa) / max(np.linalg.norm(star - pa), 1e-12)))
        view = (aim - cam) / max(np.linalg.norm(aim - cam), 1e-12)
        extra = _extras(cam, view, ids, pos, Rall, set(b))
        rank = look + (0.3 * (backlit > 0.7) if kind in ("line", "pass") else 0.0) + 0.15 * min(extra, 3)
        if best is None or rank > best["rank"]:
            best = dict(rank=rank, look=look, side=side, order=order, cam=cam, aim=aim, backlit=backlit, extra=extra,
                        anchor=anchor, cam_off=cam - pa)
    star_in = any(i < E.B_PL for i in b) and kind in ("line", "pass")
    dur = (e["t_out"] - e["t_in"]) * 1000.0
    base = {"line": 0.4 * (len(b) - 3), "pass": 0.3, "shadow": 0.6, "ringshad": 0.8, "plunge": 1.5}[kind]
    tight = 1.0 - min(e["q"], 1.0)
    best["score"] = (base + 1.5 * best["look"] + 0.4 * tight + 0.4 * star_in
                     + (0.3 * (best["backlit"] > 0.7) if kind in ("line", "pass") else 0.0)
                     + 0.15 * min(best["extra"], 3) + 0.2 * min(dur / 10.0, 1.0))
    del best["rank"]
    return best


def _score_one(a):
    eph_dir, e = a
    return _score(_load(eph_dir), e)


def build(eph_dir, t0, t1, jobs):
    import multiprocessing as mp
    edges = list(np.arange(t0, t1, CHUNK_TU)) + [t1]
    tasks = [(eph_dir, a, b) for a, b in zip(edges[:-1], edges[1:])]
    c = time.time()
    evs, duty = [], defaultdict(list)
    with mp.get_context("fork").Pool(jobs) as pool:
        for k, (ev, du) in enumerate(pool.imap_unordered(_sweep, tasks)):
            evs += ev
            for key, v in du.items():
                duty[key].append(v)
            if k % 20 == 0:
                print(f"  sweep {k + 1}/{len(tasks)} chunks, {len(evs)} raw events, {time.time() - c:.0f} s", flush=True)
    perm = {k for k, v in duty.items() if np.mean(v) > DUTY_MAX}
    evs = [e for e in _merge(evs) if (e["kind"],) + e["bodies"] not in perm]
    freq = defaultdict(int)
    for e in evs:
        freq[(e["kind"], e["bodies"])] += 1
    print(f"  {len(evs)} events after merge, {len(perm)} permanent combinations dropped; scoring", flush=True)
    with mp.get_context("fork").Pool(jobs) as pool:
        scored = pool.map(_score_one, [(eph_dir, e) for e in evs], chunksize=256)
    per100 = (t1 - t0) / 100.0
    fmed = {}
    for kd in KIND_CODE:
        v = [n / per100 for (k2, _), n in freq.items() if k2 == kd]
        fmed[kd] = float(np.median(v)) if v else 1.0
    for e, s in zip(evs, scored):
        e.update(s)
        f = freq[(e["kind"], e["bodies"])] / per100
        e["rarity"] = float(np.clip(-0.3 * math.log10(max(f, 1e-6) / fmed[e["kind"]]), -0.6, 0.4))
        e["score"] += e["rarity"]
    evs.sort(key=lambda e: e["t_peak"])
    return evs, time.time() - c


def save(out, evs, t0, t1):
    n = len(evs)
    bodies = np.full((n, LINE_N_MAX), -1, dtype=np.int16)
    for k, e in enumerate(evs):
        bodies[k, :len(e["order"])] = e["order"]
    col = lambda key, dt=np.float64: np.array([e.get(key, 0.0) for e in evs], dtype=dt)
    np.savez(out, t0=t0, t1=t1, kind=np.array([KIND_CODE[e["kind"]] for e in evs], dtype=np.int8),
             kind_names=np.array(list(KIND_CODE)), bodies=bodies,
             t_in=col("t_in"), t_peak=col("t_peak"), t_out=col("t_out"), q=col("q", np.float32),
             depth=col("depth", np.float32), score=col("score", np.float32), look=col("look", np.float32),
             rarity=col("rarity", np.float32), side=col("side", np.float32), backlit=col("backlit", np.float32),
             extra=np.array([e["extra"] for e in evs], dtype=np.int8),
             anchor=np.array([e["anchor"] for e in evs], dtype=np.int16),
             cam=np.array([e["cam"] for e in evs], dtype=np.float32).reshape(n, 3),
             aim=np.array([e["aim"] for e in evs], dtype=np.float32).reshape(n, 3),
             cam_off=np.array([e["cam_off"] for e in evs], dtype=np.float64).reshape(n, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eph_dir")
    ap.add_argument("out")
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=1000.0)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    eph = os.path.abspath(a.eph_dir)
    evs, secs = build(eph, a.t0, a.t1, a.jobs)
    save(a.out, evs, a.t0, a.t1)
    E = _load(eph)
    span_s = (a.t1 - a.t0) * E.TU_S
    print(f"atlas {a.t0:g}..{a.t1:g} TU in {secs:.0f} s: {len(evs)} events, {os.path.getsize(a.out) / 1e6:.1f} MB -> {a.out}")
    for kd in KIND_CODE:
        sub = [e for e in evs if e["kind"] == kd]
        if not sub:
            print(f"  {kd:8s} 0")
            continue
        sc = np.array([e["score"] for e in sub])
        extra = ""
        if kd == "line":
            ns = np.array([len([i for i in e["bodies"] if i >= 0]) for e in sub])
            extra = " lengths " + ", ".join(f"{n}:{int((ns == n).sum())}" for n in sorted(set(ns)))
        print(f"  {kd:8s} {len(sub):7d} (one per {span_s / len(sub):6.2f} s at 1x; score>=2: {int((sc >= 2).sum())}, "
              f">=2.5: {int((sc >= 2.5).sum())}){extra}")
    for e in sorted(evs, key=lambda e: -e["score"])[:15]:
        print(f"  {e['kind']:8s} t {e['t_peak']:9.4f} dur {(e['t_out'] - e['t_in']) * 1000:6.1f} mTU score {e['score']:.2f} "
              f"look {e['look']:.2f} extra {e['extra']} rarity {e['rarity']:+.2f} depth {e.get('depth', 0):.2f} "
              f"{'/'.join(E.NAMES[i] for i in e['order'])}")


if __name__ == "__main__":
    main()
