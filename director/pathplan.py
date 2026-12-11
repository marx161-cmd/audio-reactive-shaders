"""pathplan.py -- the HAND-OFF: a path from the path model becomes a director plan (2026-11-16).

HOW THE PATH IS FLOWN (the director's own way, DIRECTOR_PLANNING_MATH.md section 7: "moves run in beats, not in world time;
endpoints move with world time"): the camera's own motion (offset, look direction) is a function of the BEAT; the body it
sits by carries it with the WORLD clock: camera(b, t) = ride-weights(b) . bodies(t) + offset(b). So the clock may be
re-timed (hits pinned) without the camera's own movement speeding up or slowing down, and the camera never slips off its
body. The clock is the director's warp (monotone cubic, see-saw limit) through the model's knots + the pinned hits.

The model (director/scout/path_v1.py, weights exported to .npz by scout/export_np.py) is asked: the camera is here, moving
like this, the clock runs at this rate, these are the song's next hits -- where to go for the next WIN_S seconds? Its
answer (clock, camera position, look direction on knots) is packed as a plan of the engine's usual shape, a SLIDE:
  pose(t)    the path as a function of WORLD time (so the director's own warp may re-time it freely)
  moments    every contact / deepest point of a looked-at pair along the path (what a shot's c1 / mid / c4 are)
  warp       the director's build_warp through the hits those moments were pinned to (+ the model's clock as light knots)
numpy only (the phone brain has no torch). The constants mirror path_v1.py; export_np.py refuses a mismatch.
"""
import math

import numpy as np

from . import pose as P
from .warp import build_warp, Warp, WARP_JERK

KNOT_S, WIN_S, NK = 0.25, 8.0, 33
HOP_S = 4.0
CONE_DEG = 24.0
MIN_DEG, TARGET_DEG = 1.0, 7.0   # align.EXTRA_MIN_DEG, align.TARGET_DEG
TURN_DEG_PER_BEAT = 160.0        # engine.LEAD_PEAK_DEG_PER_BEAT
CLK_S, NCK = 1.0, 9              # the clock: the director's warp through knots this far apart
CLOCK_JERK, KNOT_FRAC = 4.0, 0.35  # align.ROLL_JERK: the see-saw limit of a path's clock; a knot's share of it (path_v1)
V_REL, V_FLOOR, V_CAP = 2.0, 0.05, 1.5
TAU_MOVE, TAU_TURN = 0.5, 0.35
RIDE_POW, RIDE_FREE_DEG = 4.0, 1.5
FAR_MAX = 6.0
RAST_HZ = 100
N_RAW = 6
N_OUT = (NK - 1) * N_RAW + (NCK - 1)
SPEED_FLOOR, SPEED_CEIL = 0.25, 4.0
RATE_LO, RATE_HI = 0.25, 20.0    # the model's clock range = the director's whole range (rolls reach 20x)
WORLD_S, WORLD_NT = WIN_S * RATE_HI, 65
DRUM_IX = {"kick": 0, "snare": 1, "hat": 2}
CFG = dict(KNOT_S=KNOT_S, WIN_S=WIN_S, NK=NK, HOP_S=HOP_S, CONE_DEG=CONE_DEG, MIN_DEG=MIN_DEG,
           TARGET_DEG=TARGET_DEG, TURN_DEG_PER_BEAT=TURN_DEG_PER_BEAT, CLK_S=CLK_S, NCK=NCK, CLOCK_JERK=CLOCK_JERK, KNOT_FRAC=KNOT_FRAC, V_REL=V_REL, V_FLOOR=V_FLOOR, V_CAP=V_CAP, TAU_MOVE=TAU_MOVE,
           TAU_TURN=TAU_TURN, RIDE_POW=RIDE_POW, RIDE_FREE_DEG=RIDE_FREE_DEG, FAR_MAX=FAR_MAX, RAST_HZ=RAST_HZ,
           WORLD_S=WORLD_S, WORLD_NT=WORLD_NT, N_RAW=N_RAW, RATE_LO=RATE_LO, RATE_HI=RATE_HI)

PIN_TOL_S = 0.12                 # a hit may pull a moment this far (wall s) from where the model's clock puts it
SHAPE_CLEAR_S = 0.3              # a model clock knot this near a pinned hit gives way to it
MOMENT_N = 1601                  # samples along a path for the moment scan (5 ms of wall time at a steady clock)
PATH_BASE = 1.0                  # plan score: this + ANCHOR_W x pinned weight
ANCHOR_W = 0.6


# ---- the world as the model saw it in training -------------------------------------------------------------------------
class Bodies:
    def __init__(self, E):
        self.E = E
        self.ids = [i for i in E.visible_bodies() if E.bodyRadius(i) > 0.0]
        self.hole = getattr(E, "HOLE", None)
        if self.hole is not None and self.hole not in self.ids:
            self.ids.append(self.hole)
        self.R = np.array([E.bodyRadius(i) for i in self.ids])
        iu = np.triu_indices(len(self.ids), 1)
        self.i0, self.i1 = iu
        from . import align                                              # the flags the director's shot score reads
        self.is_hole = np.array([i == self.hole for i in self.ids])
        self.is_star = np.array([i < E.B_PL for i in self.ids]) & ~self.is_hole
        self.is_bigpl = np.array([E.B_PL <= i < E.B_MO and E.bodyRadius(i) > 0.006 for i in self.ids]) & ~self.is_hole
        self.is_moon = np.array([i >= E.B_MO for i in self.ids]) & ~self.is_hole
        st = [align._star_of(E, i) for i in self.ids]
        self.star_ix = np.array([self.ids.index(x) if x in self.ids and x >= 0 else -1 for x in st])

    def pos(self, ts):
        """(len(ts), NB, 3) at world times ts (tu)."""
        ts = np.atleast_1d(np.asarray(ts, dtype=float))
        return np.stack([np.zeros((len(ts), 3)) if i == self.hole else np.asarray(self.E.bodyCalc_np(i, ts), dtype=float)
                         for i in self.ids], axis=1)


def ride_weights(R, dist):
    a = (R / np.maximum(dist, 1e-6)) ** RIDE_POW
    return a / (a.sum(-1, keepdims=True) + math.tan(math.radians(RIDE_FREE_DEG)) ** RIDE_POW)


def _squash(v):
    return v / math.sqrt(1.0 + float(np.dot(v, v)))


def model_clock(lnr0, raw_c):
    """the model's clock knots: world seconds at wall seconds 0, CLK_S, ... (path_v1.clock)."""
    lo, hi = math.log(RATE_LO * 1.1), math.log(RATE_HI * 0.9)
    ln = [min(max(lnr0, lo), hi)]
    for j in range(NCK - 1):
        ln.append(min(max(ln[-1] + KNOT_FRAC * CLOCK_JERK * CLK_S * math.tanh(raw_c[j]), lo), hi))
    r = np.exp(np.array(ln))
    return np.concatenate([[0.0], np.cumsum(0.5 * (r[:-1] + r[1:]) * CLK_S)])


def rollout(Bd, t0, st, raw, beat_s):
    """raw (N_OUT,), start state st = dict(cam, view, lnr, u, om) at world time t0 (tu) -> the path (path_v1.rollout):
    dict wk (clock knots, world s), ws / lnr at the camera knots, cam, view, u, om, rw (ride weights), off."""
    rc, rk = raw[:NCK - 1], raw[NCK - 1:].reshape(NK - 1, N_RAW)
    wk = model_clock(float(st["lnr"]), rc)
    cw = Warp(list(zip(np.arange(NCK) * CLK_S, wk)))                       # the director's cubic, "beats" = wall seconds here
    tau_k = np.arange(NK) * KNOT_S
    ws = np.array([cw.t(float(x)) for x in tau_k]); rate = np.array([max(cw._dtdb(float(x)), 1e-4) for x in tau_k])
    pos = Bd.pos(t0 + ws / Bd.E.TU_S)
    a_m, a_t = 1.0 - math.exp(-KNOT_S / TAU_MOVE), 1.0 - math.exp(-KNOT_S / TAU_TURN)
    turn = math.radians(TURN_DEG_PER_BEAT) / beat_s
    c, v, u, om = (np.array(st[k], dtype=float) for k in ("cam", "view", "u", "om"))
    cams, views, us, oms, rws = [c], [v], [u], [om], []
    for k in range(NK - 1):
        dist = np.linalg.norm(pos[k] - c, axis=-1)
        rw = ride_weights(Bd.R, dist); rws.append(rw)
        drift = (rw[:, None] * (pos[k + 1] - pos[k])).sum(0)
        vmax = min(max(V_REL * max(float((dist - Bd.R).min()), 1e-4), V_FLOOR), V_CAP)
        u = u + (_squash(rk[k, 0:3]) * vmax - u) * a_m
        u = u * min(vmax / max(float(np.linalg.norm(u)), 1e-9), 1.0)
        om = om + (_squash(rk[k, 3:6]) * turn - om) * a_t
        sv = om * KNOT_S
        sv = sv - np.dot(sv, v) * v
        ang = math.sqrt(float(np.dot(sv, sv)) + 1e-12)
        v = v * math.cos(ang) + sv / ang * math.sin(ang)
        v = v / np.linalg.norm(v)
        c = c + drift + u * KNOT_S
        cams.append(c); views.append(v); us.append(u); oms.append(om)
    cam = np.array(cams)
    rws.append(ride_weights(Bd.R, np.linalg.norm(pos[-1] - cam[-1], axis=-1)))
    rw = np.array(rws)
    off = cam - (rw[..., None] * pos).sum(1)
    return dict(wk=wk, ws=ws, lnr=np.log(rate), cam=cam, view=np.array(views), u=np.array(us), om=np.array(oms), rw=rw, off=off)


def state_at(path, k):
    return dict(cam=path["cam"][k], view=path["view"][k], lnr=float(path["lnr"][k]), u=path["u"][k], om=path["om"][k])


# ---- the model, numpy forward --------------------------------------------------------------------------------------------
def _erf(x):
    s = np.sign(x); x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return s * y


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def _conv1d(x, w, b, stride, pad):
    """x (C, L), w (O, C, K) -> (O, L_out)"""
    xp = np.pad(x, ((0, 0), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(xp, w.shape[2], axis=1)[:, ::stride]      # (C, L_out, K)
    return np.einsum("clk,ock->ol", win, w, optimize=True) + b[:, None]


class Net:
    def __init__(self, path):
        z = np.load(path)
        self.w = {k: z[k].astype(np.float32) for k in z.files if k != "cfg_json"}
        import json
        cfg = json.loads(bytes(z["cfg_json"]).decode())
        bad = {k: (cfg.get(k), v) for k, v in CFG.items() if cfg.get(k) != v}
        if bad:
            raise ValueError(f"path model {path} was trained with other constants: {bad}")

    def __call__(self, grid, wfeat, state):
        w = self.w
        m = grid.astype(np.float32)
        for i in (0, 2, 4):
            m = _gelu(_conv1d(m, w[f"music.{i}.weight"], w[f"music.{i}.bias"], 2, 4))
        x = _gelu(_conv1d(wfeat.astype(np.float32), w["world.0.weight"], w["world.0.bias"], 1, 2))
        x = _gelu(_conv1d(x, w["world.2.weight"], w["world.2.bias"], 2, 2))
        h = np.concatenate([m.ravel(), x.ravel(), state.astype(np.float32)])
        h = _gelu(w["trunk.0.weight"] @ h + w["trunk.0.bias"])
        h = _gelu(w["trunk.2.weight"] @ h + w["trunk.2.bias"])
        return (w["trunk.4.weight"] @ h + w["trunk.4.bias"]).astype(np.float64)


def raster(hits_s):
    """hits_s = [(seconds from the path's start, drum name, weight)] -> (3, WIN_S x RAST_HZ)"""
    n = int(WIN_S * RAST_HZ)
    g = np.zeros((3, n), dtype=np.float32)
    for t, d, wt in hits_s:
        if 0.0 <= t < WIN_S and d in DRUM_IX:
            g[DRUM_IX[d], min(int(t * RAST_HZ), n - 1)] += wt
    return g


def world_features(Bd, t0, cam0):
    ts = WORLD_S * np.linspace(0.0, 1.0, WORLD_NT) ** 2
    pos = Bd.pos(t0 + ts / Bd.E.TU_S)                                                       # (NT, NB, 3)
    wr = ride_weights(Bd.R, np.linalg.norm(pos[0] - cam0, axis=-1))
    cam = cam0 + (wr[None, :, None] * (pos - pos[:1])).sum(1)                               # (NT, 3)
    D = pos - cam[:, None, :]
    dist = np.maximum(np.linalg.norm(D, axis=-1, keepdims=True), 1e-6)
    f = np.concatenate([D / dist, np.log(np.arctan(Bd.R[None, :, None] / dist) * 57.3 + 1e-3) / 3.0], -1)   # (NT, NB, 4)
    return f.reshape(len(ts), -1).T


def state_vec(st, beat_s):
    return np.concatenate([np.asarray(st["cam"]) / FAR_MAX, st["view"], [st["lnr"]], np.asarray(st["u"]) / V_CAP,
                           np.asarray(st["om"]) * beat_s / math.radians(TURN_DEG_PER_BEAT), [beat_s]])


def model_path(net, Bd, t0, st, hits_s, beat_s):
    """the model's path from state st at world time t0 (tu); net None = zero controls (the camera just rides on)."""
    raw = np.zeros(N_OUT) if net is None else net(raster(hits_s), world_features(Bd, t0, np.asarray(st["cam"], dtype=float)), state_vec(st, beat_s))
    return rollout(Bd, t0, st, raw, beat_s)


# ---- the path as the engine plays it: camera(beat, world time) ---------------------------------------------------------
def _lin(yk, x):
    """knots (NK, ...) at wall seconds x (m,) -> (m, ...), straight between knots (as the trainer scores it)."""
    x = np.clip(np.atleast_1d(np.asarray(x, dtype=float)) / KNOT_S, 0.0, NK - 1 - 1e-9)
    i = x.astype(int); f = (x - i).reshape((-1,) + (1,) * (yk.ndim - 1))
    return yk[i] * (1 - f) + yk[i + 1] * f


def cam_view(Bd, path, tau, ts):
    """camera position and look direction at wall seconds tau (m,) with the WORLD at times ts (m,) (tu)."""
    c = (_lin(path["rw"], tau)[..., None] * Bd.pos(ts)).sum(1) + _lin(path["off"], tau)
    v = _lin(path["view"], tau)
    return c, v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def path_pose_bt(E, plan):
    """pose(b, t) for the engine: the camera at local beat b with the world at time t."""
    Bd, path, dk = Bodies(E), plan["path"], np.asarray(plan["pose_args"][4], dtype=float)
    b0, beat_s = plan["b_entry"], plan["beat_s"]

    def pose(b, t):
        tau = min(max((b - b0) * beat_s, 0.0), WIN_S)
        c, v = cam_view(Bd, path, [tau], [t])
        c, v = c[0], v[0]
        d = float(np.interp(tau, np.arange(NK) * KNOT_S, dk))
        return ((float(c[0] + d * v[0]), float(c[1] + d * v[1]), float(c[2] + d * v[2])), (float(v[0]), float(v[1]), float(v[2])), d, 0.0)
    return pose


def path_pose(E, tk, cams, views, dk):
    """pose(t) from the picklable pose_args (align.pose_of): the knots by world time -- only for the engine's lead / detour
    planning, which wants a pose from a world time alone; the slide itself flies path_pose_bt."""
    tk = np.asarray(tk, dtype=float); cams = np.asarray(cams, dtype=float); views = np.asarray(views, dtype=float)
    dk = np.asarray(dk, dtype=float)

    def pose(t):
        x = min(max(t, tk[0]), tk[-1])
        c = np.array([np.interp(x, tk, cams[:, i]) for i in range(3)]); v = np.array([np.interp(x, tk, views[:, i]) for i in range(3)])
        v = v / max(np.linalg.norm(v), 1e-9)
        d = float(np.interp(x, tk, dk))
        return ((float(c[0] + d * v[0]), float(c[1] + d * v[1]), float(c[2] + d * v[2])), (float(v[0]), float(v[1]), float(v[2])), d, 0.0)
    return pose


def find_moments(Bd, t0, path):
    """every moment of a looked-at pair along the played path, the director's kinds and weights: c1 / c4 (outer contacts),
    c2 / c3 (inner contacts), mid / ring (deepest), each MOMENT_W x the pair's shot quality (align._occultations' score).
    [(name, t_world, weight, a, b, tau)], by time; tau = the wall second it happens at on the model's own clock."""
    from . import align
    MW = align.MOMENT_W
    cw = Warp(list(zip(np.arange(NCK) * CLK_S, path["wk"])))
    taus = np.linspace(0.0, WIN_S, MOMENT_N)
    ts = t0 + np.array([cw.t(float(x)) for x in taus]) / Bd.E.TU_S
    pos = Bd.pos(ts)
    c = (_lin(path["rw"], taus)[..., None] * pos).sum(1) + _lin(path["off"], taus)
    v = _lin(path["view"], taus); v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    return moments_on(Bd, ts, taus, c, v)


def moments_on(Bd, ts, taus, c, v):
    """the director's moments on ANY flown camera track: world times ts (tu), wall seconds taus, camera c, look v (m, 3)."""
    from . import align
    MW = align.MOMENT_W
    pos = Bd.pos(ts)
    D = pos - c[:, None, :]
    dist = np.maximum(np.linalg.norm(D, axis=-1), 1e-9)
    U = D / dist[..., None]
    rho = np.arctan(Bd.R / dist)
    inv = (U * v[:, None, :]).sum(-1) > math.cos(math.radians(CONE_DEG))
    to_star = pos[:, np.maximum(Bd.star_ix, 0)] - pos
    lit_b = -(to_star / np.maximum(np.linalg.norm(to_star, axis=-1, keepdims=True), 1e-9) * U).sum(-1) * (Bd.star_ix >= 0)
    i0, i1 = Bd.i0, Bd.i1
    A, B = U[:, i0], U[:, i1]
    sep = np.arctan2(np.linalg.norm(np.cross(A, B), axis=-1), (A * B).sum(-1))
    r0, r1 = rho[:, i0], rho[:, i1]
    f0 = dist[:, i0] < dist[:, i1]
    pick = lambda x: np.where(f0, x[i0], x[i1])
    back = lambda x: np.where(f0, x[i1], x[i0])
    rF, rB = np.where(f0, r0, r1), np.where(f0, r1, r0)
    holeF = pick(Bd.is_hole)
    ratio = rF / np.maximum(rB, 1e-9)
    big = np.degrees(np.maximum(r0, r1))
    ok = inv[:, i0] & inv[:, i1] & (big >= MIN_DEG) & (ratio > 0.25) & (ratio < np.where(holeF, align.HOLE_RATIO, 4.0))
    lit = np.where(f0, lit_b[:, i0], lit_b[:, i1])
    q = (1.3 * np.minimum(big, TARGET_DEG) / TARGET_DEG - 0.6 * np.abs(np.log(ratio)) / math.log(4.0) * np.where(holeF, 0.25, 1.0)
         + align.HOLE_LENS * holeF + align.HOLE_SIL * back(Bd.is_hole) + 0.5 * (0.5 - 0.5 * lit)
         + 0.35 * back(Bd.is_star) + 0.25 * back(Bd.is_bigpl) - 0.3 * pick(Bd.is_moon))
    ok &= q > 0.0
    g, gi = sep - (r0 + r1), sep - np.abs(r0 - r1)
    out = []

    def roots(F, p, names):
        fp = F[:, p]
        for k in np.nonzero(np.sign(fp[:-1]) != np.sign(fp[1:]))[0]:
            if ok[k, p] and ok[k + 1, p]:
                f = fp[k] / (fp[k] - fp[k + 1])
                n = names[0] if fp[k] > 0.0 else names[1]
                out.append((n, float(ts[k] + f * (ts[k + 1] - ts[k])), float(MW[n] * q[k, p]), Bd.ids[i0[p]], Bd.ids[i1[p]],
                            float(taus[k] + f * (taus[k + 1] - taus[k]))))
    for p in np.nonzero((g.min(0) < 0.0) & ok.any(0))[0]:
        roots(g, p, ("c1", "c4"))
        if not holeF[:, p].any():
            roots(gi, p, ("c2", "c3"))
        sp, gp = sep[:, p], g[:, p]
        for k in np.nonzero((sp[1:-1] < sp[:-2]) & (sp[1:-1] <= sp[2:]) & (gp[1:-1] < 0.0))[0] + 1:
            if ok[k, p]:
                n = "ring" if holeF[k, p] else "mid"
                out.append((n, float(ts[k]), float(MW[n] * q[k, p]), Bd.ids[i0[p]], Bd.ids[i1[p]], float(taus[k])))
    out.sort(key=lambda m: m[1])
    return out


MODEL_KNOT_W = 0.05              # the model's own clock knots in the warp: lighter than any pinned hit (dropped first)


def pin(moments, path, t0, b0, beat_s, hits, tu_s, ceil=SPEED_CEIL):
    """the plan's clock: the director's warp (build_warp: monotone cubic, bounds + see-saw checked exactly) through the
    model's clock knots AND the hits its moments are pinned to. A moment may be pulled PIN_TOL_S (wall) onto a hit;
    greedy by hit weight x moment weight, each once, order kept -- as align._anchor does for a shot.
    hits = [(raw beat, drum, weight)]. Returns (knots, anchors [(name, drum, beat)], pinned weight)."""
    wk = path["wk"]
    b1, t1 = b0 + WIN_S / beat_s, t0 + wk[-1] / tu_s
    inner = [(n, t, w, tau) for n, t, w, _, _, tau in moments if t0 < t < t1]
    hs = [(b, d, w) for b, d, w in hits if b0 < b < b1]
    chosen = {}
    if inner and hs:
        tau_m = np.array([m[3] for m in inner])
        tau_h = np.array([(b - b0) * beat_s for b, _, _ in hs])
        cand = []
        for i, tm in enumerate(tau_m):
            for j in np.nonzero(np.abs(tau_h - tm) <= PIN_TOL_S)[0]:
                cand.append((inner[i][2] * hs[j][2], i, int(j)))
        used = set()
        for _, i, j in sorted(cand, reverse=True):
            if i in chosen or j in used:
                continue
            if any((i2 < i and j2 >= j) or (i2 > i and j2 <= j) for i2, j2 in chosen.items()):
                continue
            if any(abs(inner[i][1] - inner[i2][1]) < 1e-9 or abs(hs[j][0] - hs[j2][0]) < 1e-9 for i2, j2 in chosen.items()):
                continue
            chosen[i] = j; used.add(j)
    anchors = [(hs[j][0], inner[i][1], inner[i][2] * hs[j][2]) for i, j in sorted(chosen.items())]
    pinned_tau = [(b - b0) * beat_s for b, _, _ in anchors]
    own = [(b0 + j * CLK_S / beat_s, t0 + wk[j] / tu_s, MODEL_KNOT_W) for j in range(1, NCK - 1)
           if all(abs(j * CLK_S - x) > SHAPE_CLEAR_S for x in pinned_tau)]
    knots = build_warp((b0, t0), (b1, t1), anchors + own, beat_s, tu_s, floor=SPEED_FLOOR, ceil=ceil, jerk=CLOCK_JERK)
    if knots is None:
        return None, [], 0.0
    kept = {(round(b, 9), round(t, 12)) for b, t in knots[1:-1]}
    names, gain = [], 0.0
    for i, j in sorted(chosen.items()):
        if (round(hs[j][0], 9), round(inner[i][1], 12)) in kept:
            names.append((inner[i][0], hs[j][1], hs[j][0])); gain += inner[i][2] * hs[j][2]
    return knots, names, gain, sum(1 for b, t, _ in own if (round(b, 9), round(t, 12)) in kept), len(own)


def make_plan(E, Bd, net, t0, st, b0, beat_s, hits):
    """the plan for the path that starts at raw beat b0 = world time t0 (tu) in state st. hits: the song snapshot's."""
    hits_s = [((b - b0) * beat_s, d, w) for b, d, w in hits if b0 <= b < b0 + WIN_S / beat_s]
    path = model_path(net, Bd, t0, st, hits_s, beat_s)
    tk = t0 + path["ws"] / E.TU_S
    moments = find_moments(Bd, t0, path)
    ceil = min(RATE_HI, float(getattr(E, "SPEED_MAX", RATE_HI)))
    res = pin(moments, path, t0, b0, beat_s, hits, E.TU_S, ceil)
    knots, names, gain = res[0], res[1], res[2]
    b1, t1 = b0 + WIN_S / beat_s, float(t0 + path["wk"][-1] / E.TU_S)
    pos = Bd.pos(tk)
    dist = np.linalg.norm(pos - path["cam"][:, None, :], axis=-1)                           # (NK, NB)
    dk = np.clip(dist.min(1), 0.01, getattr(E, "CAM_D_MAX", FAR_MAX))
    subj = Bd.ids[int(np.argmax(path["rw"][0]))]
    backs = [b if a == subj else a for _, _, _, a, b, _ in moments if subj in (a, b)]
    plan = dict(kind="path", name=f"path/{E.NAMES[subj]}", subject=subj, back=(max(set(backs), key=backs.count) if backs else None),
                N=b1 - b0, b_entry=b0, b_center=0.5 * (b0 + b1), b_exit=b1, t0=float(t0), t1=t1, beat_s=float(beat_s),
                moments=[(n, t, w) for n, t, w, _, _, _ in moments],
                speed_floor=SPEED_FLOOR, speed_ceil=ceil, slide_speed=(t1 - t0) * E.TU_S / WIN_S, lead_speed=float(math.exp(path["lnr"][0])),
                score=PATH_BASE + ANCHOR_W * gain, aim=tuple(float(x) for x in path["cam"][0] + dk[0] * path["view"][0]),
                pose_args=("path", tuple(float(x) for x in tk), tuple(map(tuple, path["cam"].tolist())),
                           tuple(map(tuple, path["view"].tolist())), tuple(float(x) for x in dk)),
                path=path, clock_kept=(res[3], res[4]) if len(res) > 3 else (0, 0))
    if knots is not None and len(knots) > 2:
        plan["warp"] = knots
        plan["anchors"] = names
    return plan


def state_from_plan(E, plan, b):
    """the state a flying path plan is in at beat b (the plan's own beat frame), for the next plan to start from: (t, st)."""
    path, beat_s = plan["path"], plan["beat_s"]
    tau = min(max((b - plan["b_entry"]) * beat_s, 0.0), WIN_S)
    if plan.get("warp"):
        w = Warp(plan["warp"]); t = w.t(b); rate = w.rate(b, beat_s, E.TU_S)
    else:
        t = plan["t0"] + tau / WIN_S * (plan["t1"] - plan["t0"]); rate = plan["slide_speed"]
    c, v = cam_view(Bodies(E), path, [tau], [t])
    return float(t), dict(cam=c[0], view=v[0], lnr=float(math.log(min(max(rate, RATE_LO), RATE_HI))), u=_lin(path["u"], tau)[0], om=_lin(path["om"], tau)[0])


# ---- FLIGHT MODEL hand-off (2026-11-16, scout/flight_v1.py): bends + look draws for a director lead ------------------------
FL_NS, FL_T_MIN, FL_T_MAX = 33, 1.5, 16.0
FL_RAST_HZ, FL_N_BUMP, FL_N_LOOK = 50, 4, 3
FL_SIGMA, FL_XC_LO, FL_XC_HI, FL_AMP_MAX = 0.25, 0.15, 0.85, 1.5
FL_CFG = dict(NS=FL_NS, T_MIN=FL_T_MIN, T_MAX=FL_T_MAX, RAST_HZ=FL_RAST_HZ, N_BUMP=FL_N_BUMP, N_LOOK=FL_N_LOOK, SIGMA=FL_SIGMA,
              XC_LO=FL_XC_LO, XC_HI=FL_XC_HI, AMP_MAX=FL_AMP_MAX, LOOK_SIGMA=FL_SIGMA)
# PACE (2026-11-16, user-approved rule): the model may shift the flight's TIMETABLE -- at beat fraction x the camera stands
# where the un-shifted flight stands at x + shift(x). Start, end, arrival beat, the last (snap) beat and the world clock are
# untouched: shift = 0 with no kick at x = 0 and from the start of the snap on. Limits: |shift| <= FL_PACE_SHIFT of the
# flight, the timetable never runs slower than FL_PACE_MIN nor faster than FL_PACE_MAX times normal (never backwards);
# a model asking for more has ALL its shifts scaled down together.
FL_N_PACE, FL_PACE_SIGMA, FL_PACE_SHIFT, FL_PACE_MIN, FL_PACE_MAX, FL_PACE_GRID = 3, 0.15, 0.15, 0.4, 2.5, 97
FL_PACE_CFG = dict(N_PACE=FL_N_PACE, PACE_SIGMA=FL_PACE_SIGMA, PACE_SHIFT=FL_PACE_SHIFT, PACE_MIN=FL_PACE_MIN, PACE_MAX=FL_PACE_MAX,
                   PACE_GRID=FL_PACE_GRID)


def pace_main(den):
    """the share of a lead of `den` beats before its snap (pose.ease_heavy_beats' 1 - r)."""
    from .pose import SNAP_BEATS
    return 1.0 - min(SNAP_BEATS / max(float(den), 1e-3), 0.5)


def pace_shift(pace, x):
    """shift(x) of pace = (main, [(xc, amount)]): bells in the main part's own fraction, zero outside it."""
    if not pace:
        return 0.0
    m, bells = pace
    if x <= 0.0 or x >= m:
        return 0.0
    xn = x / m
    sx = math.sin(math.pi * xn)
    return sum(a * math.exp(-((xn - xc) / FL_PACE_SIGMA) ** 2) * (sx / math.sin(math.pi * xc)) ** 2 for xc, a in bells)


def pace_limited(m, bells):
    """the bells scaled down together until the limits hold (checked on FL_PACE_GRID points) -> pace, or None if all zero."""
    xs = np.linspace(0.0, 1.0, FL_PACE_GRID)
    d = np.array([pace_shift((m, bells), float(x)) for x in xs])
    g = np.diff(d) * (FL_PACE_GRID - 1)
    k = min(1.0, FL_PACE_SHIFT / max(float(np.abs(d).max()), 1e-9), (1.0 - FL_PACE_MIN) / max(float(-g.min()), 1e-9),
            (FL_PACE_MAX - 1.0) / max(float(g.max()), 1e-9))
    bells = [(xc, a * k) for xc, a in bells]
    return (m, bells) if max(abs(a) for _, a in bells) > 1e-6 else None


class FlightNet:
    def __init__(self, path):
        import json
        z = np.load(path)
        self.w = {k: z[k].astype(np.float32) for k in z.files if k != "cfg_json"}
        cfg = json.loads(bytes(z["cfg_json"]).decode())
        bad = {k: (cfg.get(k), v) for k, v in FL_CFG.items() if cfg.get(k) != v}
        self.n_pace = int(cfg.get("N_PACE", 0))                        # a model from before the pace rule: no shifts
        if self.n_pace:
            bad.update({k: (cfg.get(k), v) for k, v in FL_PACE_CFG.items() if cfg.get(k) != v})
        if bad:
            raise ValueError(f"flight model {path} was trained with other constants: {bad}")

    def __call__(self, grid, seq, vec):
        w = self.w
        m = grid.astype(np.float32)
        for i in (0, 2, 4):
            m = _gelu(_conv1d(m, w[f"music.{i}.weight"], w[f"music.{i}.bias"], 2, 4))
        x = _gelu(_conv1d(seq.astype(np.float32), w["world.0.weight"], w["world.0.bias"], 1, 2))
        x = _gelu(_conv1d(x, w["world.2.weight"], w["world.2.bias"], 2, 2))
        h = np.concatenate([m.ravel(), x.ravel(), vec.astype(np.float32)])
        h = _gelu(w["trunk.0.weight"] @ h + w["trunk.0.bias"])
        h = _gelu(w["trunk.2.weight"] @ h + w["trunk.2.bias"])
        return (w["trunk.4.weight"] @ h + w["trunk.4.bias"]).astype(np.float64)


def flight_controls(net, Bd, cams, views, ts, hits_s, T, den, beat_s, snap, scale, v_end):
    """the model's bends and look draws for one flight. cams / views / ts: the director's un-bent flight at FL_NS beat
    fractions (world times ts, tu); hits_s = [(seconds from the flight's start, drum, weight)].
    Returns (bumps [(xc, sigma, vec, sin(pi xc), False)] as engine.plan_detour's, looks [(xc, sigma, body id, strength)],
    pace (main, [(xc, amount)]) or None -- see pace_shift)."""
    n = int(FL_T_MAX * FL_RAST_HZ)
    grid = np.zeros((3, n), dtype=np.float32)
    for t, d, wt in hits_s:
        if 0.0 <= t < T and d in DRUM_IX:
            grid[DRUM_IX[d], min(int(t * FL_RAST_HZ), n - 1)] += wt
    D = Bd.pos(ts) - cams[:, None, :]
    dist = np.maximum(np.linalg.norm(D, axis=-1, keepdims=True), 1e-6)
    f = np.concatenate([D / dist, np.log(np.arctan(Bd.R[None, :, None] / dist) * 57.3 + 1e-3) / 3.0], -1).reshape(FL_NS, -1)
    Dw = max((ts[-1] - ts[0]) * Bd.E.TU_S, 1e-6)
    seq = np.concatenate([f, views, (((ts - ts[0]) * Bd.E.TU_S) / Dw)[:, None]], -1).T
    vec = np.array([T / FL_T_MAX, den / 32.0, beat_s, math.log(Dw / T), snap * 20.0, math.log(scale) / 3.0, math.log(max(v_end, 0.05))])
    raw = net(grid, seq, vec)
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))
    rb = raw[:FL_N_BUMP * 4].reshape(FL_N_BUMP, 4)
    bumps = []
    for k in range(FL_N_BUMP):
        xc = FL_XC_LO + (FL_XC_HI - FL_XC_LO) * float(sig(rb[k, 0]))
        v = rb[k, 1:4]
        vec3 = v / math.sqrt(1.0 + float(np.dot(v, v))) * FL_AMP_MAX * scale
        bumps.append((xc, FL_SIGMA, tuple(float(q) for q in vec3), math.sin(math.pi * xc), False))
    rl = raw[FL_N_BUMP * 4:FL_N_BUMP * 4 + FL_N_LOOK * 2].reshape(FL_N_LOOK, 2)
    nb = len(Bd.ids)
    logit = raw[FL_N_BUMP * 4 + FL_N_LOOK * 2:FL_N_BUMP * 4 + FL_N_LOOK * 2 + FL_N_LOOK * nb].reshape(FL_N_LOOK, -1)
    looks = [(FL_XC_LO + (FL_XC_HI - FL_XC_LO) * float(sig(rl[k, 0])), FL_SIGMA, Bd.ids[int(np.argmax(logit[k]))], float(sig(rl[k, 1] - 2.0)))
             for k in range(FL_N_LOOK)]
    pace = None
    if getattr(net, "n_pace", 0):                                      # PACE: the model's timetable shifts (after the look picks)
        rp = raw[FL_N_BUMP * 4 + FL_N_LOOK * 2 + FL_N_LOOK * nb:].reshape(FL_N_PACE, 2)
        pace = pace_limited(pace_main(den), [(FL_XC_LO + (FL_XC_HI - FL_XC_LO) * float(sig(rp[k, 0])), FL_PACE_SHIFT * math.tanh(float(rp[k, 1])))
                                             for k in range(FL_N_PACE)])
    return bumps, looks, pace
