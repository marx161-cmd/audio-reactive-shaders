"""ctrl_ringhole.mp -- the ringbox with a KERR-NEWMAN BLACK HOLE in the middle (scope.md 2026-10-23: "sun becomes a black
hole, ring an accretion disk, moons become stars"). 2026-10-25 (scope.md "CATCH UP, THEN DIVERGE"): this file is a LAYER
on ../ctrl_ringbox.mp/sim.py (was ctrl_ringbox_v2.mp until the 2026-11-01 folding) -- that module is loaded as `base` and re-exported (setup / step are the ringbox's), and
the hole replaces entries of base.EXT + a few constants. Every ringbox rule, ship, mode and training fix applies here
without porting; hole mechanics are ADDED below (and may diverge as far as wanted: replace a base function, never patch
it in two places). The GPU side is this directory's own ring.comp (grains on exact KN geodesics, the disk-plane map)
and image.glsl (the lensed renderer); they carry the ringbox kernel/HUD additions (ported, see scope.md).
Real vs scripted: light paths and grain orbits exact (kn_analytic); moons + ships Newtonian about a point mass whose
collision radius is the horizon; viscous drift declared; jets PARKED (code behind JET_ON in ring.comp / image.glsl, not
wired by this layer)."""
import importlib.util
import math
import os
import sys

import moderngl
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = os.path.normpath(os.path.join(HERE, "..", "ringbox.mp"))
os.environ.setdefault("RINGBOX_GW", "1024")
_spec = importlib.util.spec_from_file_location("ringbox_base", os.path.join(_BASE_DIR, "sim.py"))
base = importlib.util.module_from_spec(_spec)
sys.modules["ringbox_base"] = base
_spec.loader.exec_module(base)
globals().update({k: v for k, v in vars(base).items() if not k.startswith("__")})

RS_SU = base.STAR_R
KN_RP = 0.5165151
C_SU = math.sqrt(2.0 / RS_SU)
RING_R0 = 0.35
VISC_K = 3.0e-4
KN_A_RS = 0.997 * 0.5
KN_Q_RS = 0.07 * 0.5
MAP_N = 2048
MAP_HALF = base.R_OUT * 1.15
JET_HALF = (0.9, 0.9, 1.3)
MOONS_OFF_FILE = os.path.expanduser("~/.cache/shader-backdrop/ringhole_moons_off")

base.PR_K = 0.0
base.R_SUB0 = 0.0

def hole_keepout(w):
    """The ships' no-fly radius = 3 Rs (the ISCO; Newtonian thrust 6 loses to gravity inside ~0.4), never less than
    the horizon + STAR_ROUTE."""
    st = w["sim"].particles[0]
    return max(st.r + base.STAR_ROUTE, 3.0 * RS_SU * st.m)

def _grains_init_kn(n):
    """Grains on exact prograde circular orbits of the Kerr-Newman hole (geometric units Rs = 1, c = 1):
    Omega = sqrt(M r - Q^2) / (r^2 + a sqrt(M r - Q^2)); Kerr-Schild position (r cos ph - a sin ph, r sin ph + a cos ph).
    Surface density ~ flat between RING_R0 and R_OUT; incoherent epicycles (a random radial kick per grain, 0.4 % of the
    orbital speed) or every grain breathes in lockstep and the phases wind into concentric rings within a minute."""
    rng = np.random.default_rng(1)
    r = np.sqrt(rng.uniform(RING_R0 ** 2, base.R_OUT ** 2, n))
    th = rng.uniform(0.0, 2.0 * math.pi, n)
    z = rng.normal(0.0, 0.004, n)
    rr = r / RS_SU
    wq = np.sqrt(np.maximum(0.5 * rr - KN_Q_RS ** 2, 1e-9))
    om = wq / (rr * rr + KN_A_RS * wq) * (1.0 + rng.normal(0.0, 0.001, n))
    xk = rr * np.cos(th) - KN_A_RS * np.sin(th)
    yk = rr * np.sin(th) + KN_A_RS * np.cos(th)
    P = np.zeros((n, 4), dtype="f4")
    V = np.zeros((n, 4), dtype="f4")
    P[:, 0], P[:, 1], P[:, 2], P[:, 3] = xk * RS_SU, yk * RS_SU, z, 1.0
    V[:, 0], V[:, 1] = -om * yk * C_SU, om * xk * C_SU
    vr = rng.normal(0.0, 0.004, n) * om * rr * C_SU
    V[:, 0] += vr * np.cos(th); V[:, 1] += vr * np.sin(th)
    V[:, 2] = rng.normal(0.0, 0.002, n)
    return P, V

def _setup(api, s):
    """The disk-plane map (count + v_phi sum, fixed point) the grain kernel bins into, and its resolved float copy."""
    for nm_, un_ in (("map", "u_map"), ("mapv", "u_mapv")):
        g = api.ctx.texture((MAP_N, MAP_N), 1, dtype="u4")
        g.filter = (moderngl.NEAREST, moderngl.NEAREST)
        s[nm_] = g
        api.expose(un_, g)
    s["k_mapresolve"] = api.kernel("ring.comp", "MAPRESOLVE")
    gf = api.ctx.texture((MAP_N, MAP_N), 4, dtype="f2")
    gf.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    gf.repeat_x = gf.repeat_y = False
    s["mapf"] = gf
    api.expose("u_mapf", gf)
    s["rs_now"] = RS_SU

def _pre_frame(api, s, w, star_m):
    """Rs follows the hole's mass (it eats grains and moons: the shadow grows, real) and so does the horizon it
    swallows with."""
    rs_now = RS_SU * star_m
    s["rs_now"] = rs_now
    if w["sim"] is not None:
        w["sim"].particles[0].r = KN_RP * rs_now
    return KN_RP * rs_now

def _pre_grains(api, s, w):
    api.run(s["k_clear"], (MAP_N // 16, MAP_N // 16, 1), images={0: s["map"], 5: s["mapv"]},
            uniforms={"u_canvas": (MAP_N, MAP_N)})

def _grain_images(s, imgs):
    imgs = dict(imgs)
    imgs[2], imgs[5] = s["map"], s["mapv"]
    return imgs

def _grain_uniforms(s, w, gu):
    gu = dict(gu)
    gu.update({"u_mapHalf": float(MAP_HALF), "u_rs": float(s["rs_now"]), "u_c": float(C_SU), "u_visc": float(VISC_K),
               "u_moonsOff": int(os.path.exists(MOONS_OFF_FILE))})
    return gu

def _post_grains(api, s, w, h, gu):
    api.run(s["k_mapresolve"], (MAP_N // 16, MAP_N // 16, 1), images={2: s["map"], 5: s["mapv"], 6: s["mapf"]})
    s["mapf"].build_mipmaps()

def _render(api, s, w):
    api.render_uniform("u_rs", float(s["rs_now"]))
    api.render_uniform("u_c", float(C_SU))
    api.render_uniform("u_mapHalf", float(MAP_HALF))
    api.render_uniform("u_jetHalf", JET_HALF)
    api.render_uniform("u_starV", tuple(map(float, w["sim"].particles[0].vxyz)) if w["sim"] is not None else (0.0, 0.0, 0.0))

GUARD_R = 1.0
_base_fall_guard = base._fall_guard

def _fall_guard_hole(w, x, v):
    st = w["sim"].particles[0]
    if float(np.linalg.norm(np.asarray(x) - np.array(st.xyz))) > GUARD_R:
        return None
    return _base_fall_guard(w, x, v)

base._fall_guard = _fall_guard_hole

base.EXT.update(star_r=lambda m: KN_RP * RS_SU * m, keepout=hole_keepout, grains_init=_grains_init_kn, setup=_setup,
                pre_frame=_pre_frame, pre_grains=_pre_grains, grain_images=_grain_images,
                grain_uniforms=_grain_uniforms, post_grains=_post_grains, render=_render)
