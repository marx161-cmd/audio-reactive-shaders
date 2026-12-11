"""The director's phase machine (lifted from binary_hole_music/sim.py, 2026-11-09, generalised).

Phases: idle -> lead (travel to the shot pose, world space) -> slide (the event, world clock rate-warped) -> glide (to a
wide REST pose centred on a body, the rest anchor REST_HOLE_DEG above/below centre) -> rest (follow that body) -> lead...
Beat clock: `bl` is LOCAL and forward-only; the music's u_beat_count wraps at 1024 and jumps at song changes, so a step
>= JUMP_BEATS or a real step back = song change -> shot dropped, replanned at once. The solver works on the music's own
grid through b_off = raw - bl.

Ephemeris API (a module): bodyCalc(i, t) -> (x, y, z, r); visible_bodies(); NAMES; bodyRadius(i); TU_S; CAM_D_MAX;
B_MO (first moon index); rest_anchor(i, t) -> world point the rest pose keeps in frame; home_quat().
Solver API: plan_shot(eph, t, b_raw, bpm, base_speed, last_subject, drop_beat) -> plan dict with name, subject,
b_entry/b_center/b_exit (music beats), lead_speed, slide_speed, score, pose(t) -> (ctr, view, d, roll); or None.
Uniforms (declared in the shader's common.glsl): u_bh_auto, u_bh_cam_q, u_bh_cam_d, u_bh_lock, u_bh_speed, u_bh_ctr.
"""
import math
import multiprocessing
import os
import sys
import threading
import time

import numpy as np

from . import pose as P
from .songclock import SongClock
from .warp import Warp
from . import flight as F
from . import flight_dir as FD
from . import webplay as WP

BASE_SPEED = 1.0
BASE_SLIDER = 0.5
# 2026-11-16 (user: "Why would we want to force the stupid director to pause and not do shit?"; the waits were never his rule --
# an earlier session turned a remark about lingering into fixed numbers). COOLDOWN_HERE 4 -> 0: the next shot is planned from the
# exit beat on, no dead wait. COOLDOWN_BEATS stays 12 and is NOT a pause: for that long after a shot only shots seen from where the
# camera is (here / chase) are searched. Measured on 36 whole songs (scout numbers, planner's own): 12,4 (old) = 7.9 shots / min,
# 21 % of the time in a shot, median gap 5.5 s; 12,0 = 10.3 / min, 27 %, 3.7 s; 0,0 = 5.3 / min, 15 %, 6.0 s (without the window the
# planner takes far line shots with long flights instead of the near ones). env DIRECTOR_COOLDOWN="12,4" = the old behaviour.
COOLDOWN_BEATS, COOLDOWN_HERE = (float(x) for x in __import__("os").environ.get("DIRECTOR_COOLDOWN", "12,0").split(","))
# CHAIN (2026-11-16, user: "Why when it finishes and not immediately when finishing computing the shot"): as soon as a shot is
# accepted the NEXT one is planned in the background from that shot's exit pose / beat / world time. At the exit, a ready plan is
# taken over directly (no glide to a rest); shots seen from the exit seat may start CHAIN_LEAD_BEATS later. env DIRECTOR_CHAIN=0 = off.
CHAIN = __import__("os").environ.get("DIRECTOR_CHAIN", "0") == "1"   # OFF by default: first headless run (18 songs x 200 s) gave 9.6
#   shots / min vs 9.2 without, but the shot score median fell 3.07 -> 2.28 (chained shots are seen from the frozen exit spot)
CHAIN_LEAD_BEATS = 1.0            # the shortest flight into a chained shot (the camera only turns; the engine's snap is one beat)
CHAIN_LEFT_BEATS = 0.5            # a chained plan is still taken with this much of its flight left (others: 1 beat)
RETRY_BEATS = 2.0
READ_FRAME = 3
SPEED_TAU = 0.35
SLIDE_CATCH_S = 0.10              # RHYTHM: a slide closes its world-time error against the warp in this much wall time (0.25 -> 0.10,
                                  # 2026-11-14 headless sweep: median anchor error 27 -> 11 ms at 150 bpm; 0.08 and a slope lookahead were worse)
SLIDE_CATCH_LO, SLIDE_CATCH_HI = 0.8, 1.25   # 2026-11-15 review: the catch may move the slide rate only within these factors of the
                                  # planned rate (a big entry error is recovered over the slide, never as a slam)
CONST_CATCH_S = 0.4               # ... a CONSTANT slide (no hits to land) catches gently: 0.10 s made 0.2-1 % wobbles from beat-clock jitter
SLIDE_TAU = 0.06                  # ... and its speed low-pass is this short (the warp is already smooth; SPEED_TAU lagged its slope changes)
DEBUG_EVERY = 0.2
GLIDE_BEATS = 1.5                 # exit -> rest: at least this long, ends on the REST_GRID
REST_GRID = 2.0
REST_D_R = 9.0                    # rest camera distance in body radii (shader CAM_LOCK_D_R)
REST_D_R_STAR = 14.0              # ... for a star (2026-11-13 user: "parking a bit too close to stars"; chase seats follow)
REST_STAR_MIN_R = 7.0             # a rest seat at least this many star radii from any star (else that body is no rest subject)
GLIDE_DEG_PER_BEAT = 40.0         # a glide into a rest takes at least move/this beats (2026-11-13: 150 deg turns in 2 beats whipped)
KO_R = 2.5                        # KEEP-OUT (2026-11-13 user: "diving through bodies"): the camera never closer than this many
POLE_HOLD_DEG = 4.0               # stable_q: within this of the system axis the up vector is carried over ...
ROLL_CATCH_DEG_S = 180.0          # ... the roll never swings faster than this toward level (any roll step anywhere, too)
LEAD_PEAK_DEG_PER_BEAT = 160.0    # a shot whose lead detour would turn the view faster than this is dropped (replanned)
GLIDE_PEAK_DEG_PER_BEAT = 120.0   # a glide whose detoured path turns the view faster than this is lengthened
DETOUR_SAMPLES = 48               # plan_detour: samples along a move ...
DETOUR_PASSES = 4                 # ... bumps added at most ...
DETOUR_SIGMA = 0.25               # ... each a gaussian this wide (in move fraction) ...
DETOUR_CLEAR = 1.1                # ... clearing the soft keep-out radius by 10 %
SWING_LOOK = 0.85                 # SWING (2026-11-14): a move bent round the HOLE (it joins the detour bodies at 13 Rs) draws the look
                                  # onto the hole by this much at the pass (the lensed field sweeps through), back to the destination after
POLE_FREE_DEG = 25.0              # ... beyond this it is horizon level again (faded in between)
KO_R_STAR = 5.0                   # radii (stars: this many) to a body; soft from twice that, pushed SIDEWAYS of its path
REST_HOLE_DEG = 16.0              # the rest anchor this far above / below the frame centre
REST_MIN_R = 0.0009               # moons rest too (2026-11-12 user: chase shots -- "moons move pretty far")
BEAT_WRAP = 1024.0
JUMP_BEATS = 4.0
REAL_TU_S = 5.28e6
SPEED_MAX = 10.0
STAGE_SPEED_MAX = 10.0            # STAGED leads (2026-11-14, align._staged): the clock may run this fast when the camera is LOOSE ...
LOOSE_LO, LOOSE_HI = 5.0, 25.0    # ... (nearest body farther than LOOSE_HI radii; the hole counts by its shadow); glued (< LOOSE_LO) = the solver's 4x
D_FLOOR = 0.006                   # a moon rest at 9 radii is ~0.009 (the hole has its own floor, E.HOLE_CAM_MIN)
REST_MIN_PERIOD_S = 6.0           # bodies that orbit their anchor faster than this make dizzying rests (12 -> 6, 2026-11-12: the user wants the sweeps)
HISTORY = 6
TRAVEL_RELAX_AFTER = 16.0         # beats after a shot's exit before the travel cost starts to relax (8 -> 16: it was half-price when the planner opened) ...
TRAVEL_RELAX_OVER = 16.0          # ... and is gone this many beats later (nothing local for 4 bars -> a sweep is fine)
VIEW_HALF_DEG = 30.0              # a rest body already on screen is preferred over a nearer one off screen
PATH_MODEL = os.environ.get("DIRECTOR_PATH_MODEL", "")   # PATH MODEL (2026-11-16, director/pathplan.py): a model .npz (or "ride" = zero
                                  # controls) -> the model picks WHERE TO GO: it hands back a path from where the camera is, the
                                  # director pins hits to it and flies it as a slide, re-planning every pathplan.HOP_S. Unset = off.
CLOCK_DIRECT = os.environ.get("DIRECTOR_CLOCK_DIRECT", "0") == "1"   # DIRECT CLOCK (2026-11-16, user: "the plan itself should be
                                  # the clock"): during a slide the world time is READ from the shot's plan (warp.t(beat)) and sent
                                  # to the shader as the time itself (u_bh_tset), instead of steering the shader's counter with the
                                  # speed and correcting the drift (the catch loop pumped the speed when frames were uneven).
                                  # Needs a shader that takes u_bh_tset / u_bh_tset2 (binary_hole_music_res). Off = as before.
CLOCK_FADE_S = 0.3                # the clock's offset from the plan at a slide's entry fades out over this (no jump)
FLIGHT_MODEL = os.environ.get("DIRECTOR_FLIGHT_MODEL", "")   # FLIGHT MODEL (2026-11-16, scout/flight_v1.py): a model .npz -> each LEAD
                                  # (the flight from the rest to the next shot) gets the model's bends (bumps, as plan_detour's) and
                                  # look draws (as the hole's SWING, onto any body). The shot, its beat, the clock, the easing and the
                                  # keep-out stay the director's. Unset = off = the director's own flight.
PATH_LEAD_BEATS = 3.0             # the first path starts this many beats after it was asked for (the engine's usual lead joins it)
PATH_AHEAD_BEATS = 1.0            # the next path is planned this long before the switch
LEAD_PROFILE = True               # 2026-11-15 (user: slow speeds stutter): the lead flies a speed PROFILE that ends at the slide's
                                  # entry rate and lands the clock on t0 (lead_profile_speed), set directly each frame; the old
                                  # closed loop (lead_speed_for + SPEED_TAU) blew up near the entry (T - g -> 0: 9x into a 1.9x
                                  # slide) and handed over at the wrong rate -> the slide's catch loop dipped to the floor
LEAD_RAMP = 0.25                  # ... its ramps: this fraction of the lead at each end ...
LEAD_RAMP_S = 1.2                 # ... but at most this many seconds each
LEAD_FREEZE = 0.3                 # ... the cruise is re-solved while it still carries this share of the remaining lead
PLL_TAU_S = 0.5                   # local beat clock -> music count: rate-only correction (same shape as beat_track's PLL)
PLL_CLAMP = 0.3                   # ...never more than this fraction of the tempo, so the clock stays forward and smooth


def _f(au, k, d=0.0):
    v = au.get(k, None)
    try:
        return float(v) if v is not None else d
    except (TypeError, ValueError):
        return d


class Director:
    def __init__(self, eph, solver, state_buffer="B", debug_file=None, tag="director", log=print,
                 rest_subjects=None, planner="thread", flight=False, rhythm=False, clock_direct=False):
        self._t_for_rest = 0.0
        self._bpm = 120.0
        self.clock_direct = CLOCK_DIRECT and bool(clock_direct)   # only for a shader that takes u_bh_tset (its sim.py says so)
        self.flight_beat = flight == "beat"     # FLIGHT MODE (director/flight_dir.py): per-beat reach-first atlas choice
        self.fd = None
        self.flight = bool(flight) and not self.flight_beat   # v0: the ship chases the shot script (director/flight.py)
        self.ship = None
        self.t_start = 0.0                      # world time when there is no state to read (the phone brain sets it)
        self.planner = planner                  # "thread" (desktop renderer) or "process" (Termux brain: no GIL stalls)
        self._pool = None
        self.E = eph
        self.solver = solver
        self.state_buffer = state_buffer
        self.debug_file = debug_file
        self.tag = tag
        self._log_fn = log
        self._rest_subjects_fn = rest_subjects
        self.rhythm = bool(rhythm)               # RHYTHM (RHYTHM_SPEC): opt-in per Director -- the renderer hands inputs['song']
        self.song = SongClock()                  # to EVERY sim; only a rhythm Director reads it (the twin stays as it was)
        self._song_logged = None
        self.speed_min = eph.TU_S / REAL_TU_S
        self._pp, self.path_net, self._bd = None, None, None
        self.flight_net = None
        if FLIGHT_MODEL and self.rhythm and hasattr(eph, "bodyCalc_np"):
            from . import pathplan as PPf
            self._ppf, self._bdf = PPf, PPf.Bodies(eph)
            self.flight_net = PPf.FlightNet(FLIGHT_MODEL)
            need = 4 * len(self._bdf.ids) + 4                    # the model reads a fixed slot per body: it fits ONE world
            if self.flight_net.w["world.0.weight"].shape[1] != need:
                self.flight_net = None
                log(f"[{tag}] FLIGHT MODEL off: {FLIGHT_MODEL} was trained for another world (this one has {len(self._bdf.ids)} bodies)")
            else:
                log(f"[{tag}] FLIGHT MODEL on: {FLIGHT_MODEL}")
        if PATH_MODEL and self.rhythm and hasattr(eph, "bodyCalc_np"):
            from . import pathplan as PP
            self._pp, self._bd = PP, PP.Bodies(eph)
            self.path_net = None if PATH_MODEL == "ride" else PP.Net(PATH_MODEL)
            log(f"[{tag}] PATH MODEL on: {PATH_MODEL}")
        self.speed_max = float(getattr(eph, "SPEED_MAX", SPEED_MAX))   # the shader's SPEED_MAX (res 20x for rolls, orrery 10x)

    def wrap_clock(self, api, t0, t1, rng, margin=30.0):
        """only while nobody watches (wallpaper hidden): put the world clock back inside the atlas window
        [t0, t1 - margin) if it ran out, and drop the shot / ship (a teleport nobody sees)."""
        s = api.state
        if s.get("t") is None or t0 <= s["t"] < t1 - margin:
            return False
        s["t"] = float(rng.uniform(t0, t1 - margin))
        s["plan"], s["phase"], s["rest"], s["glide"] = None, "idle", None, None
        if self.ship is not None:
            self.ship.p = None
        if self.fd is not None:
            self.fd.reset()
        return True

    def log(self, msg):
        self._log_fn(f"{self.tag}: {msg}", flush=True) if self._log_fn is print else self._log_fn(f"{self.tag}: {msg}")

    # ---- speed slider (shader speedOf / inverse)
    def speed_to_slider(self, v):
        v = max(float(v), self.speed_min)
        if v <= 1.0:
            u = 0.5 * (1.0 - math.log(v) / math.log(self.speed_min))
        else:
            u = 0.5 * (1.0 + math.log(v) / math.log(self.speed_max))
        return min(max(u, 0.0), 1.0)

    # ---- lifecycle
    def setup(self, api):
        s = api.state
        s.update(t=None, read_done=False, frame=0, auto=True, err=False,
                 plan=None, phase="idle", plan_b0=0.0, speed=BASE_SPEED,
                 pose=((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.7, 0.0),
                 pose_a=None, src_rest=None, lead_via=None, rest=None, glide=None, rest_sign=1.0, last_rest=None,
                 pub_q=(0.0, 0.0, 0.0, 1.0), pub_d=1.7, pub_ctr=(0.0, 0.0, 0.0),
                 last_subject=None, history=[], planning=None, last_press={}, raw_prev=None, raw_u=None, bl=0.0, b_off=0.0, jumps=0,
                 settle_until=-1e9, next_try=-1e9, shots=0, debug_t=0.0, resync_after=-1)
        api.render_uniform("u_bh_auto", 0.0)
        api.render_uniform("u_bh_cam_q", (0.0, 0.0, 0.0, 1.0))
        api.render_uniform("u_bh_cam_d", 1.7)
        api.render_uniform("u_bh_lock", 0.0)
        api.render_uniform("u_bh_speed", BASE_SLIDER)
        api.render_uniform("u_bh_ctr", (0.0, 0.0, 0.0))

    def advance_beat(self, s, raw, dt, bpm):
        """advance the LOCAL beat clock s["bl"] by one frame; returns True on a jump (new song / lock / real step back).

        The music's count (u_beat_count) comes from the audio thread at its own ~60 Hz cadence, so a render frame sees
        0, 1 or 2 new samples: its per-frame delta is a staircase (live 2026-11-12: 7 % of frames with no beat, bursts
        up to 7x). bl runs at the nominal tempo every frame and a rate-only PLL keeps bl + b_off on the music's count
        (unwrapped: raw_u), so shots still land on the grid and the camera never steps. Wrap at BEAT_WRAP is not a jump."""
        prev = s["raw_prev"]
        rate = bpm / 60.0
        if raw < 0.0:
            raw = (prev if prev is not None else 0.0) + dt * rate
        jump = False
        if prev is None:
            s["raw_u"] = raw
            s["b_off"] = raw - s["bl"]
        else:
            step = raw - prev
            if step < -0.5 * BEAT_WRAP:
                step += BEAT_WRAP
            if -0.5 <= step < JUMP_BEATS:
                s["raw_u"] = s["raw_u"] + step if s.get("raw_u") is not None else raw
                bl_pred = s["bl"] + dt * rate                              # the nominal advance of this frame
                err = s["raw_u"] - (bl_pred + s["b_off"])                  # measured AFTER it: no one-frame bias
                corr = min(max(err / PLL_TAU_S, -PLL_CLAMP * rate), PLL_CLAMP * rate)
                s["bl"] = bl_pred + dt * corr
            else:
                jump = True
                s["jumps"] += 1
                s["raw_u"] = raw
                s["b_off"] = raw - s["bl"]
        s["raw_prev"] = raw
        return jump

    def read_state(self, api, s):
        """world clock (+ the stick camera's pose at start) from the state buffer; the mirror is checked per body."""
        E = self.E
        if hasattr(api, "read_buffer_rows"):                     # rows 0-2 only: a full-canvas readback stalled 60-70 ms
            a = api.read_buffer_rows(self.state_buffer, 3)
            if a is None or a.shape[0] < 3:
                return False
        else:
            tex = api.buffer(self.state_buffer)
            w, h = tex.size
            arr = np.frombuffer(tex.read(), dtype=np.float32)
            if arr.size < w * h * 4:
                return False
            a = arr.reshape(h, w, 4)
        q = tuple(float(x) for x in a[0, 0])
        if sum(x * x for x in q) < 1e-6:
            q = E.home_quat()
            d = 1.7
        else:
            q = P.qnorm(q)
            d = min(max(math.exp(float(a[0, 1, 3])), 0.06), E.CAM_D_MAX)
        clk, w10, w11 = a[0, 2], a[0, 10], a[0, 11]
        t = (float(clk[0]) * 60.0 + float(clk[1])
             + float(w10[0]) * 3600.0 + float(w10[1]) * 60.0 + float(w10[2])
             + float(w10[3]) * 1e-3 + float(w11[0]) * 1e-6) / E.TU_S
        s["t"] = max(0.0, t)
        if not s["read_done"]:
            s["pose"] = P.pose_from_q(q, d)
        s["read_done"] = True
        try:
            worst = (0.0, -1)
            rep = []
            for i in E.visible_bodies():
                pos = (float(a[1, i, 0]) + float(a[2, i, 0]), float(a[1, i, 1]) + float(a[2, i, 1]),
                       float(a[1, i, 2]) + float(a[2, i, 2]))
                pred = E.bodyCalc(i, s["t"])[:3]
                err = max(abs(pos[k] - pred[k]) for k in range(3))
                if err > worst[0]:
                    worst = (err, i)
                if err > 1e-3:
                    rep.append(f"{E.NAMES[i]} {err:.1e}")
            if rep:
                self.log(f"ephemeris check at t {s['t']:.3f}: mirror off -- " + ", ".join(rep))
        except Exception as e:
            self.log(f"ephemeris check failed: {e!r}")
        return True

    def publish(self, api, s, on, q=None, d=None, slider=None, ctr=None):
        api.render_uniform("u_bh_auto", 1.0 if on else 0.0)
        if q is not None:
            api.render_uniform("u_bh_cam_q", q)
        if d is not None:
            api.render_uniform("u_bh_cam_d", float(d))
        if ctr is not None:
            api.render_uniform("u_bh_ctr", tuple(float(x) for x in ctr))
        api.render_uniform("u_bh_lock", 0.0)
        api.render_uniform("u_bh_speed", float(BASE_SLIDER if slider is None else slider))
        if self.clock_direct:                                          # the world time itself, as the shader stores it (exact fields)
            if on and s.get("t_pub") is not None and s.get("read_done"):
                us = int(round(max(s["t_pub"], 0.0) * self.E.TU_S * 1e6))
                sec, us = divmod(us, 1000000); ms, us = divmod(us, 1000)
                mn, sec = divmod(sec, 60); hr, mn = divmod(mn, 60)
                api.render_uniform("u_bh_tset", (float(hr), float(mn), float(sec), float(ms)))
                api.render_uniform("u_bh_tset2", (float(us), 1.0))
            else:
                api.render_uniform("u_bh_tset2", (0.0, 0.0))

    def toggle_auto(self, api, s):
        """AUTO on/off, one press each way (2026-11-14: the remote's d-pad LEFT / the controller's View).

        OFF publishes u_bh_auto 0 from then on, so the shader's own stick / touch path owns the camera. ON drops the
        shot and resyncs to whatever pose the manual half left, so the next shot starts from where the user flew to
        instead of snapping back to a stale planned pose."""
        s["auto"] = not s["auto"]
        s["err"] = False
        self.log(f"AUTO {'ON' if s['auto'] else 'OFF'}")
        if s["auto"]:
            s["plan"], s["phase"], s["rest"], s["glide"] = None, "idle", None, None
            s["vetting"] = None                                  # a shot waiting for its detour check goes too
            s["resync_after"] = s["frame"] + 6
            if self.ship is not None:
                self.ship.p = None
            if self.fd is not None:
                self.fd.reset()

    def debug(self, s):
        if not self.debug_file:
            return
        now = time.monotonic()
        if now - s["debug_t"] < DEBUG_EVERY:
            return
        s["debug_t"] = now
        p = s["plan"]
        shot = "-" if not p else p["name"]
        if s["rest"] is not None:
            shot += f"+rest:{self.E.NAMES[s['rest']['body']]}"
        try:
            with open(self.debug_file, "w") as f:
                f.write(f"auto {int(s['auto'])} phase {s['phase']} shot {shot} "
                        f"t {s['t'] if s['t'] is not None else -1:.3f} speed {s['speed']:.3f} "
                        f"d {s['pub_d']:.3f} shots {s['shots']} bl {s['bl']:.2f} raw {s['bl'] + s['b_off']:.2f} "
                        f"gate {s['settle_until']:.2f}/{s['next_try']:.2f} jumps {s['jumps']} "
                        f"pose q {' '.join(f'{x:.5f}' for x in s['pub_q'])} d {s['pub_d']:.5f} "
                        f"ctr {' '.join(f'{x:.5f}' for x in s['pub_ctr'])} t {s['t'] if s['t'] is not None else -1:.5f}\n")
        except OSError:
            pass

    def step(self, api, dt):
        s = api.state
        try:
            self._step(api, dt, s)
        except Exception as e:
            if not s.get("err"):
                self.log(f"director error: {e!r}")
                import traceback
                traceback.print_exc()
                s["err"] = True
            try:
                api.render_uniform("u_bh_auto", 0.0)
            except Exception:
                pass

    # ---- rests
    def _fly(self, api, s, dt, dt_raw, b, bpm, au):
        """FLIGHT MODE: the ship chooses + flies, the world clock warps so each chosen peak lands on its beat."""
        E = self.E
        if self.fd is None:
            self.fd = FD.FlightDirector(E, log=self.log, submit=self._submit)
        drop_in = _f(au, "u_ms_drop_in", -1.0)
        drop_beat = b + drop_in if drop_in >= 0.0 else None
        t_now = s["t"] or 0.0
        bar0 = (-s["b_off"]) % 4.0                       # local beat of the music's bar grid (raw count % 4 == 0)
        pose, rate_tgt, st = self.fd.step(dt_raw, t_now, b, bpm, s["speed"], s["pose"], drop_beat, bar0)
        s["phase"] = st
        s["pose"] = pose
        k = 1.0 - math.exp(-dt / SPEED_TAU)
        s["speed"] += (rate_tgt - s["speed"]) * k
        s["speed"] = min(max(s["speed"], self.speed_min), self.speed_max)
        q = P.pose_q(pose)
        d = min(max(pose[2], D_FLOOR), E.CAM_D_MAX)
        s["t"] = t_now + s["speed"] * dt / E.TU_S
        cyc = getattr(E, "CYCLE_TU", None)
        if cyc and s["t"] >= cyc:                       # exact cycle (2026-11-12): the world at t and t - CYCLE is identical
            s["t"] -= cyc
            if self.fd is not None:
                self.fd.cycle_wrapped(cyc)
        s["pub_q"], s["pub_d"], s["pub_ctr"] = q, d, pose[0]
        self.publish(api, s, True, q=q, d=d, slider=self.speed_to_slider(s["speed"]), ctr=pose[0])
        self.debug(s)

    def _submit(self, fn, args):
        """run fn(*args) off the frame loop: the planner process on the phone (no GIL stall), a thread on the desktop."""
        if self.planner == "process":
            if self._pool is None:
                self._pool = multiprocessing.get_context("fork").Pool(1)
            return self._pool.apply_async(fn, args)
        box = {}

        class _F:
            def ready(self_):
                return "r" in box or "e" in box

            def get(self_):
                if "e" in box:
                    raise box["e"]
                return box["r"]

        def run():
            try:
                box["r"] = fn(*args)
            except Exception as e:
                box["e"] = e
        threading.Thread(target=run, daemon=True).start()
        return _F()

    def keep_out(self, s, pose, ends, t, only=None):
        """SAFETY push (2026-11-13): the camera is pushed radially out of every body's keep-out ball (KO_R / KO_R_STAR
        radii, soft from twice that; C1, continuous except at a body's exact centre -- the planned detours keep move
        paths away from those). Endpoints (pose, time) of the current move are what was designed: a body they sit closer
        to (at THEIR time) gets a smaller ball; `only` limits that exemption to a shot's own bodies. A side held per body
        flipped when a body circled the seat (tide's rest inside the white dwarf's zone) -- radial has no side to flip."""
        E = self.E
        cam = P.pose_cam(pose)
        end_cams = [(P.pose_cam(e), te) for e, te in ends]
        moved = cam
        for i in E.visible_bodies():
            R = E.bodyRadius(i)
            if R <= 0.0:
                continue
            Pb = E.bodyCalc(i, t)[:3]
            L = 2.0 * (KO_R_STAR if i < E.B_PL else KO_R) * R
            if only is None or i in only:
                for ec, te in end_cams:
                    L = min(L, 0.95 * P.norm(P.sub(ec, E.bodyCalc(i, te)[:3])))
            rel = P.sub(moved, Pb)
            dist = P.norm(rel)
            if dist >= L or L <= 0.0:
                continue
            F = 0.5 * L
            want = F + dist * dist / (4.0 * F)                   # C1 soft floor: F at the centre, = dist at L
            out = P.scale(rel, 1.0 / dist) if dist > 1e-12 else P.scale(pose[1], -1.0)
            moved = P.add(Pb, P.scale(out, want))
        if moved is cam:
            return pose
        return P.pose_look(moved, pose[0], pose[3])

    def _ko_L(self, i, ends_cams_at):
        """soft keep-out radius of body i for a move, shrunk for a body the move's endpoints sit closer to."""
        E = self.E
        L = 2.0 * (KO_R_STAR if i < E.B_PL else KO_R) * E.bodyRadius(i)
        for ec, Pb in ends_cams_at:
            L = min(L, 0.95 * P.norm(P.sub(ec, Pb)))
        return L

    def clock_ahead(self, t0, beats, v0, v1, bpm):
        """world time `beats` from now: the clock rate eases from v0 to v1 with SPEED_TAU (as _step does)."""
        T = beats * 60.0 / bpm
        return t0 + (v1 * T + (v0 - v1) * SPEED_TAU * (1.0 - math.exp(-T / SPEED_TAU))) / self.E.TU_S

    def lead_speed_for(self, t_now, t0, beats, v0, bpm):
        """the clock rate whose SPEED_TAU ramp from v0 lands the world clock on t0 after `beats` (clock_ahead inverted):
        a 10x lead ramped from 1x would otherwise arrive ~3 s of world late -- half a star's crossing (2026-11-14)."""
        T = max(beats * 60.0 / bpm, 1e-6)
        g = SPEED_TAU * (1.0 - math.exp(-T / SPEED_TAU))
        v1 = ((t0 - t_now) * self.E.TU_S - v0 * g) / max(T - g, 1e-6)
        return min(max(v1, self.speed_min), self.speed_max, STAGE_SPEED_MAX)   # leads never above the stage ceiling (review I3)

    def _lp_ab(self, lp, x, v_end):
        """the lead profile at lead fraction x as alpha + beta * v1 (linear in the cruise v1)."""
        a, v0 = lp["a"], lp["v0"]
        if x < a:
            u = x / a; S = u * u * (3.0 - 2.0 * u)
            return v0 * (1.0 - S), S
        if x > 1.0 - a:
            u = (x - (1.0 - a)) / a; S = u * u * (3.0 - 2.0 * u)
            return v_end * S, 1.0 - S
        return 0.0, 1.0

    def _lp_integral(self, lp, x0, x1, v_end, n=24):
        """(P, Q): integral of alpha and beta over lead fractions [x0, x1], in wall seconds. EXACT since 2026-11-16 (closed
        form of the smoothstep ramps; `n` is unused): the old midpoint rule (12 / 24 samples over the whole span) under-
        sampled a steep final ramp -- a lead into a 15x roll was predicted up to 0.2 s off its own arrival time, and the
        cruise had to be re-corrected every frame."""
        if x1 <= x0:
            return 0.0, 0.0
        a, v0 = lp["a"], lp["v0"]
        I = lambda u: u * u * u - 0.5 * u * u * u * u            # integral of the smoothstep 3u^2 - 2u^3 from 0 to u

        def cum(x):                                              # integrals of alpha / beta from 0 to x (lead fractions)
            u1 = min(max(x / a, 0.0), 1.0)
            u3 = min(max((x - (1.0 - a)) / a, 0.0), 1.0)
            mid = max(min(x, 1.0 - a) - a, 0.0)
            return v0 * a * (u1 - I(u1)) + v_end * a * I(u3), a * I(u1) + mid + a * (u3 - I(u3))
        (A0, B0), (A1, B1) = cum(x0), cum(x1)
        return (A1 - A0) * lp["T"], (B1 - B0) * lp["T"]

    def lead_profile_solve(self, plan, b, t_now, v_now, v_end, bpm, ceil=None):
        """RAMP -> CRUISE -> RAMP lead (2026-11-15): ease (smoothstep) from the speed the lead started at to the cruise v1
        over the first LEAD_RAMP of the lead, cruise, ease into the slide's entry rate v_end over the last LEAD_RAMP.
        Creates plan["_lp"] on first use (start beat, start speed, length, ramp share, CEILING = the camera's own lead
        ceiling, review 2026-11-15: a glued camera's cruise stays <= 4x). v1 is re-solved so the world clock lands on t0
        (the integral is linear in v1) while it still carries LEAD_FREEZE of the rest; then frozen (no vanishing divisor).
        Held in [SPEED_FLOOR, ceiling]. Returns the lp dict."""
        lp = plan.get("_lp")
        if lp is None:
            T = max((plan["b_entry"] - b) * 60.0 / bpm, 1e-3)
            cap = min(self.speed_max, STAGE_SPEED_MAX, ceil if ceil is not None else STAGE_SPEED_MAX)
            lp = plan["_lp"] = dict(b0=b, v0=v_now, v1=v_now, T=T, a=min(LEAD_RAMP, LEAD_RAMP_S / T, 0.5), ceil=cap)
        x = min(max((b - lp["b0"]) * 60.0 / bpm / lp["T"], 0.0), 1.0)
        if x < 1.0:
            P, Q = self._lp_integral(lp, x, 1.0, v_end)
            if Q > LEAD_FREEZE * (1.0 - x) * lp["T"]:
                floor = getattr(self.solver, "SPEED_FLOOR", 0.25)
                lp["v1"] = min(max(((plan["t0"] - t_now) * self.E.TU_S - P) / Q, floor), lp["ceil"])
        return lp

    def lead_profile_speed(self, plan, b, t_now, v_now, v_end, bpm, dt, ceil=None):
        """the clock rate for the NEXT frame of a lead (see lead_profile_solve)."""
        lp = self.lead_profile_solve(plan, b, t_now, v_now, v_end, bpm, ceil)
        x = min(max((b - lp["b0"]) * 60.0 / bpm / lp["T"], 0.0), 1.0)
        al, be = self._lp_ab(lp, min(x + dt / lp["T"], 1.0), v_end)
        return min(max(al + be * lp["v1"], self.speed_min), self.speed_max)

    def lead_profile_time(self, plan, b, t_now, b_at, v_end, bpm):
        """world time at local beat b_at during the lead, from the profile as it stands now (the clock the lead flies;
        review 2026-11-15: the detour vetting predicted bodies with the old exponential clock)."""
        lp = plan["_lp"]
        x = min(max((b - lp["b0"]) * 60.0 / bpm / lp["T"], 0.0), 1.0)
        x1 = min(max((b_at - lp["b0"]) * 60.0 / bpm / lp["T"], 0.0), 1.0)
        P, Q = self._lp_integral(lp, x, x1, v_end, n=12)
        return t_now + (P + Q * lp["v1"]) / self.E.TU_S

    def _path_entry_state(self, s, bpm, lead_beats):
        """the state the camera will be in when the first path starts (lead_beats from now, clock held): (t0, state)."""
        E, PP = self.E, self._pp
        rate = min(max(s["speed"], PP.RATE_LO), PP.RATE_HI)
        t0 = (s["t"] or 0.0) + lead_beats * 60.0 / bpm * rate / E.TU_S
        r = s["rest"] if s["glide"] is None else None
        pose_at = (lambda t: self.rest_frame(r["body"], t, r["D"], r["sign"])) if r is not None else (lambda t: s["pose"])
        h = 0.05 / E.TU_S
        wall = h * E.TU_S / rate
        p0, p1 = pose_at(t0), pose_at(t0 + h)
        c0, c1 = np.array(P.pose_cam(p0)), np.array(P.pose_cam(p1))
        pos = self._bd.pos([t0, t0 + h])
        wr = PP.ride_weights(self._bd.R, np.linalg.norm(pos[0] - c0, axis=-1))
        u = (c1 - c0) / wall - (wr[:, None] * (pos[1] - pos[0])).sum(0) / wall
        v0, v1 = np.array(p0[1]), np.array(p1[1])
        return t0, dict(cam=c0, view=v0, lnr=math.log(rate), u=u, om=np.cross(v0, v1) / wall)

    def _path_chain(self, s, plan, b, bpm):
        """a flying path plan: plan the next path from the state this one reaches HOP_S in, switch to it there."""
        E, PP = self.E, self._pp
        sw = plan.setdefault("_sw", plan["b_entry"] + PP.HOP_S * bpm / 60.0)
        job = s.get("path_next")
        if job is not None and job["plan"] is not plan:
            job = s["path_next"] = None
        if job is None and sw - PATH_AHEAD_BEATS <= b < sw and sw < plan["b_exit"] - 0.25:
            b_off = s["b_off"]
            t_sw, st = PP.state_from_plan(E, plan, sw)
            snap = self.song.snapshot(sw + b_off, sw + b_off + 64.0)
            hits = (snap or {}).get("hits", [])
            job = s["path_next"] = dict(done=False, result=None, sw=sw, b_off=b_off, plan=plan)

            def run(job=job):
                try:
                    job["result"] = PP.make_plan(E, self._bd, self.path_net, t_sw, st, sw + b_off, 60.0 / bpm, hits)
                except Exception as e:
                    self.log(f"path model error: {e!r}")
                job["done"] = True
            if self.planner == "sync":
                run()
            else:
                threading.Thread(target=run, daemon=True).start()
        if job is not None and job["done"] and b >= job["sw"]:
            s["path_next"] = None
            new = job["result"]
            if new is None or job["b_off"] != s["b_off"] or b - job["sw"] > 0.5:
                plan["_sw"] = b + PATH_AHEAD_BEATS + 0.25                # late or failed: try again a little further on
                return plan
            for k in ("b_entry", "b_center", "b_exit"):
                new[k] -= job["b_off"]
            if new.get("warp"):
                new["warp"] = [(bk - job["b_off"], tk) for bk, tk in new["warp"]]
                new["anchors"] = [(n, d, bk - job["b_off"]) for n, d, bk in new.get("anchors", [])]
                new["_anchor_i"] = 0
            new["pose"] = self.solver.pose_of(E, new)
            new["pose_bt"] = PP.path_pose_bt(E, new)
            s["plan"] = plan = new
            s["plan_b0"] = new["b_entry"]
            s["shots"] += 1
            s["last_subject"] = new["subject"]
            self.log(f"shot {s['shots']}: {new['name']} beats {new['b_entry'] + s['b_off']:.2f}->{new['b_exit'] + s['b_off']:.2f} "
                     f"slide {new['slide_speed']:.2f} moments {len(new['moments'])} score {new['score']:.2f}"
                     + ("" if not new.get("anchors") else " anchors " + " ".join(
                         f"{n}@{d}+{bk - new['b_entry']:.2f}" for n, d, bk in new["anchors"])))
        return plan

    def song_input(self, inputs):
        """the renderer's inputs["song"] -- only for a Director built with rhythm=True, else None."""
        return inputs.get("song") if self.rhythm else None

    def slide_rate(self, plan, b, t_now=None):
        """the clock rate during the slide at local beat b: the warp's slope when the plan carries hit anchors
        (RHYTHM_SPEC B), else the constant slide_speed. With t_now, CLOSED LOOP: the world-time error against the warp
        (the clock still easing down from a fast lead ran the world ~150 ms ahead, live 2026-11-14) is closed in
        SLIDE_CATCH_S of wall time. A warp slide is held to the solver's slide bounds [SPEED_FLOOR, SPEED_CEIL]."""
        knots = plan.get("warp")
        beat_s = 60.0 / self._bpm
        if not knots:                                            # constant slide: its schedule is the straight line t0 -> t1
            v0 = plan["slide_speed"]
            if t_now is None or plan.get("t0") is None:
                return v0
            t_sched = plan["t0"] + v0 * (b - plan["b_entry"]) * beat_s / self.E.TU_S
            v = v0 + (t_sched - t_now) * self.E.TU_S / CONST_CATCH_S   # review 2026-11-15: constant slides were open loop
            v = min(max(v, v0 * SLIDE_CATCH_LO), v0 * SLIDE_CATCH_HI)
            floor = max(getattr(self.solver, "SPEED_FLOOR", 0.25), self.speed_min)
            ceil = min(getattr(self.solver, "SPEED_CEIL", 4.0), self.speed_max)
            return min(max(v, floor), ceil)
        w = plan.get("_warp")
        if w is None or w.knots != [(float(x), float(y)) for x, y in knots]:
            w = plan["_warp"] = Warp(knots)
        v = w.rate(b, beat_s, self.E.TU_S)
        if t_now is not None:
            v0 = v
            v += (w.t(b) - t_now) * self.E.TU_S / SLIDE_CATCH_S
            v = min(max(v, v0 * SLIDE_CATCH_LO), v0 * SLIDE_CATCH_HI)   # the catch never slams (2026-11-15 review)
        floor = max(plan.get("speed_floor", getattr(self.solver, "SPEED_FLOOR", 0.25)), self.speed_min)
        ceil = min(plan.get("speed_ceil", getattr(self.solver, "SPEED_CEIL", 4.0)), self.speed_max)   # a roll's own bounds
        return min(max(v, floor), ceil)

    def _glide_end(self, raw_b):
        """a glide's end: raw_b ceiled to the REST_GRID, then snapped to a near downbeat (also after a stretch)."""
        return self.rest_end_beat(math.ceil(raw_b / REST_GRID) * REST_GRID)

    def rest_end_beat(self, raw_b1):
        """the first downbeat at or after raw_b1 within +1 beat (SongClock), else raw_b1 itself."""
        dbs = self.song.downbeats(raw_b1, raw_b1 + 1.0 + 1e-9)
        return min(dbs) if dbs else raw_b1

    def speed_tau(self, s, plan):
        """the speed low-pass time constant: SLIDE_TAU during a warp slide (RHYTHM), SPEED_TAU otherwise."""
        if plan and s.get("phase") == "slide":                   # every slide is closed loop now (2026-11-15)
            return SLIDE_TAU
        return SPEED_TAU

    def lead_ceiling(self, s):
        """how fast a lead may run the clock from where the camera is: 4x glued to a body, STAGE_SPEED_MAX loose."""
        E = self.E
        ceil4 = getattr(self.solver, "SPEED_CEIL", 4.0)
        cam = P.pose_cam(s["pose"])
        t = s["t"] or 0.0
        loose = 1e9
        for i in E.visible_bodies():
            r = E.bodyRadius(i)
            if r > 0.0:
                loose = min(loose, P.norm(P.sub(cam, E.bodyCalc(i, t)[:3])) / r)
        if getattr(E, "HOLE", None) is not None:
            loose = min(loose, P.norm(cam) / max(getattr(E, "HOLE_R", getattr(E, "HOLE_CAM_MIN", 1.0)), 1e-6))
        u = (math.log(max(loose, 1e-6)) - math.log(LOOSE_LO)) / (math.log(LOOSE_HI) - math.log(LOOSE_LO))
        u = min(max(u, 0.0), 1.0)
        return ceil4 * (STAGE_SPEED_MAX / ceil4) ** u

    def flight_shape(self, plan, b, raw_b, bpm, src_fn, dst_fn, via, den, snap, t_of_x):
        """the flight model's bends, look draws and pace for this lead: (bumps as plan_detour's, looks [(xc, sigma, body,
        strength)], pace (pathplan.pace_shift) or None).
        The un-bent flight is sampled with the same code that flies it; the model sees that + the song's hits on the way."""
        PP = self._ppf
        T = den * 60.0 / bpm
        if not (PP.FL_T_MIN <= T <= PP.FL_T_MAX):
            return [], [], None
        xs = np.linspace(0.0, 1.0, PP.FL_NS)
        t00 = t_of_x(0.0)
        da, db = P.Drift(src_fn(t00)[1]), P.Drift(dst_fn(t00)[1])
        cams, views, ts, first, last = [], [], [], None, None
        for x in xs:
            t = t_of_x(float(x))
            a, b_ = src_fn(t), dst_fn(t)
            da.update(a[1]); db.update(b_[1])
            mp = P.move_pose(a, b_, P.ease_heavy_beats(float(x), den, A=snap), via, da, db)
            cams.append(P.pose_cam(mp)); views.append(mp[1]); ts.append(t)
            first = first or (a, b_); last = (a, b_)
        scale = max(P.norm(P.sub(P.pose_cam(last[1]), P.pose_cam(first[0]))), first[0][2], last[1][2])
        snap_ = self.song.snapshot(raw_b, raw_b + den) if self.song.ok else None
        hits_s = [((hb - raw_b) * 60.0 / bpm, d, w) for hb, d, w in (snap_ or {}).get("hits", [])]
        v_end = self.slide_rate(plan, plan["b_entry"])
        return PP.flight_controls(self.flight_net, self._bdf, np.array(cams), np.array(views), np.array(ts), hits_s,
                                  T=T, den=den, beat_s=60.0 / bpm, snap=snap, scale=scale, v_end=v_end)

    def plan_detour(self, src_fn, dst_fn, via, den, snap, drifts, t_of_x, pre=(), looks=(), pace=None):
        """2026-11-13: a lead / glide is a lerp between two poses; where that path (bodies at their predicted positions)
        runs through a keep-out ball, bend it ONCE, at the move's start, with a smooth sideways bump (zero at both ends)
        -- a per-frame push cannot route round a body the path goes straight through without switching sides somewhere.
        Returns (bumps [(x_c, sigma, vec, norm)] in beat fraction x, peak view turn deg/beat); detour_offset() sums them."""
        E = self.E
        bodies = [i for i in E.visible_bodies() if E.bodyRadius(i) > 0.0]
        hole = getattr(E, "HOLE", None)
        if hole is not None:
            bodies.append(hole)                                       # SWING: a path through the hole bends round it
        tA, tB = t_of_x(0.0), t_of_x(1.0)
        if pace:                                                  # PACE (flight model): the camera's place on its flight at beat
            from .pathplan import pace_shift                      # fraction x = the un-shifted flight's at xw(x); the world stays at x
            xw = lambda x: x + pace_shift(pace, x)
        else:
            xw = lambda x: x

        t00 = t_of_x(0.0)
        dr = [P.Drift(src_fn(t00)[1]) if drifts[0] else None, P.Drift(dst_fn(t00)[1]) if drifts[1] else None]

        def raw_cam(x):                                          # called in increasing x (the drifts accumulate)
            t = t_of_x(x)
            u = P.ease_heavy_beats(xw(x), den, A=snap)
            a, b_ = src_fn(t), dst_fn(t)
            if dr[0] is not None:
                dr[0].update(a[1])
            if dr[1] is not None:
                dr[1].update(b_[1])
            mp = P.move_pose(a, b_, u, via, dr[0], dr[1])
            return P.pose_cam(mp), t, mp[0], {i: E.bodyCalc(i, t)[:3] for i in bodies}
        camA, camB = P.pose_cam(src_fn(tA)), P.pose_cam(dst_fn(tB))      # (before raw_cam: the drifts start at x = 0)
        Lb = {i: self._ko_L(i, ((camA, E.bodyCalc(i, tA)[:3]), (camB, E.bodyCalc(i, tB)[:3]))) for i in bodies}
        xs = [k / DETOUR_SAMPLES for k in range(1, DETOUR_SAMPLES)]
        base = [raw_cam(x) for x in xs]
        bumps = list(pre)                                         # the flight model's bends come first; keep-out bends on top
        for _ in range(DETOUR_PASSES):
            worst = None
            for j, x in enumerate(xs):
                c = P.add(base[j][0], self.detour_offset(bumps, xw(x)))
                for i in bodies:
                    L = Lb[i]
                    if L <= 0.0:
                        continue
                    r = P.norm(P.sub(c, base[j][3][i])) / L
                    if r < 1.0 and (worst is None or r < worst[0]):
                        worst = (r, j, i)
            if worst is None:
                break
            _, j, i = worst
            x = xw(xs[j])                                        # (bends live in the flight's own fraction)
            sx = math.sin(math.pi * x)
            if sx < 0.15:                                        # right at an endpoint: the runtime push handles it
                break
            jm, jp = max(j - 1, 0), min(j + 1, len(xs) - 1)
            cm = P.add(base[jm][0], self.detour_offset(bumps, xw(xs[jm])))
            cp = P.add(base[jp][0], self.detour_offset(bumps, xw(xs[jp])))
            bm, bp = base[jm][3][i], base[jp][3][i]
            tang = P.sub(P.sub(cp, cm), P.sub(bp, bm))           # the path relative to the body
            c = P.add(base[j][0], self.detour_offset(bumps, x))
            rel = P.sub(c, base[j][3][i])
            if P.norm(tang) > 1e-12:
                th = P.unit(tang)
                perp = P.sub(rel, P.scale(th, P.dot(rel, th)))
            else:
                th, perp = None, rel
            lat = P.norm(perp)
            if lat > 1e-6 * Lb[i]:
                side = P.scale(perp, 1.0 / lat)
            else:
                side = P.cross(th or (1.0, 0.0, 0.0), P.WORLD_UP)
                side = P.unit(side if P.norm(side) > 1e-6 else P.cross(th or (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)))
            amp = DETOUR_CLEAR * Lb[i] - lat
            bumps.append((x, DETOUR_SIGMA, P.scale(side, amp), sx, i == hole))
            if i == hole:
                self.log(f"swing: the move bends round the hole ({Lb[i] / max(getattr(E, 'RS_W', 1.0), 1e-9):.0f} Rs) at x {x:.2f}")
        peak = 0.0                                               # peak view turn of the bent path, deg per beat
        prev = None
        for j, x in enumerate(xs):
            v = P.unit(P.sub(self.detour_ctr(bumps, base[j][2], xw(x), looks, base[j][1]), P.add(base[j][0], self.detour_offset(bumps, xw(x)))))
            if prev is not None:
                peak = max(peak, math.degrees(P.angle(prev, v)) * DETOUR_SAMPLES / den)
            prev = v
        return bumps, peak

    def _bg(self, fn):
        """run fn() off the frame (a thread; ~12 ms desktop, several times that on the phone) -- inline for the
        offline render ("sync": deterministic). Returns a job dict: done, result."""
        job = dict(done=False, result=None)
        if self.planner == "sync":
            job["result"], job["done"] = fn(), True
            return job

        def run():
            try:
                job["result"] = fn()
            except Exception as e:
                self.log(f"detour error: {e!r}")
            job["done"] = True
        threading.Thread(target=run, daemon=True).start()
        return job

    @staticmethod
    def detour_offset(bumps, x):
        off = (0.0, 0.0, 0.0)
        sx = math.sin(math.pi * min(max(x, 0.0), 1.0))
        for b_ in bumps:
            xc, sig, vec, sc = b_[:4]
            w = math.exp(-((x - xc) / sig) ** 2) * (sx / sc) ** 2
            off = P.add(off, P.scale(vec, w))
        return off

    def detour_ctr(self, bumps, ctr, x, looks=(), t=0.0):
        """the look point under the SWING: drawn onto the hole by SWING_LOOK x the hole bump's bell. `looks` (flight model,
        2026-11-16) = the same draw onto ANY body: [(xc, sigma, body, strength)], the body where it is at world time t."""
        if looks:
            sxl = math.sin(math.pi * min(max(x, 0.0), 1.0))
            ws_ = [st * math.exp(-((x - xc) / sig) ** 2) * (sxl / math.sin(math.pi * xc)) ** 2 for xc, sig, _, st in looks]
            tot = sum(ws_)
            if tot > 1e-9:
                k = min(tot, 1.0)
                tg = [self.E.bodyCalc(body, t)[:3] for _, _, body, _ in looks]
                ctr = tuple(ctr[i] * (1.0 - k) + sum(w_ * g[i] for w_, g in zip(ws_, tg)) * k / tot for i in range(3))
        w = 0.0
        sx = math.sin(math.pi * min(max(x, 0.0), 1.0))
        for b_ in bumps:
            if len(b_) > 4 and b_[4]:
                xc, sig, _, sc = b_[:4]
                w = max(w, math.exp(-((x - xc) / sig) ** 2) * (sx / sc) ** 2)
        if w <= 0.0:
            return ctr
        w = min(SWING_LOOK * w, 1.0)
        h = self.E.bodyCalc(self.E.HOLE, 0.0)[:3]
        return (ctr[0] + (h[0] - ctr[0]) * w, ctr[1] + (h[1] - ctr[1]) * w, ctr[2] + (h[2] - ctr[2]) * w)

    def apply_detour(self, pose, bumps, x, looks=(), t=0.0):
        if not bumps and not looks:
            return pose
        cam = P.add(P.pose_cam(pose), self.detour_offset(bumps or [], x))
        return P.pose_look(cam, self.detour_ctr(bumps or [], pose[0], x, looks, t), pose[3])

    def stable_q(self, s, pose, dt):
        """the published orientation. Away from the system's axis = pose_q (roll from horizon level). Looking nearly
        straight up / down the axis, "level" is undefined and its reference flips: there the up vector is carried over
        from the last frame instead, faded in between POLE_HOLD_DEG and POLE_FREE_DEG (2026-11-13: 100-170 deg one-frame
        spins in the replay)."""
        q_ref = P.pose_q(pose)
        v = P.unit(pose[1])
        up_ref = P.qrot(P.qconj(q_ref), (0.0, 1.0, 0.0))
        prev = s.get("pub_up")
        pole = math.degrees(math.acos(min(abs(P.dot(v, P.WORLD_UP)), 1.0)))
        if prev is None:
            s["pub_up"] = up_ref
            return q_ref
        tr = P.sub(prev, P.scale(v, P.dot(prev, v)))
        if P.norm(tr) < 1e-6:
            s["pub_up"] = up_ref
            return q_ref
        tr = P.unit(tr)
        x = min(max((pole - POLE_HOLD_DEG) / (POLE_FREE_DEG - POLE_HOLD_DEG), 0.0), 1.0)
        w = x * x * (3.0 - 2.0 * x)                                   # weight of the level reference
        th = math.atan2(P.dot(P.cross(tr, up_ref), v), P.dot(tr, up_ref))
        if abs(th) < 1e-6:
            s["pub_up"] = up_ref
            return q_ref
        step = w * math.radians(ROLL_CATCH_DEG_S) * max(dt, 1e-4)   # catch up with level at a bounded roll rate
        a = max(-step, min(step, th))
        up = P.add(P.scale(tr, math.cos(a)), P.scale(P.cross(v, tr), math.sin(a)))
        up = P.unit(up)
        s["pub_up"] = up
        right = P.cross(up, v)
        return P.qnorm(P.qconj(P._quat_from_basis(P.unit(right), up, v)))

    def rest_subjects(self, exclude=None):
        E = self.E
        if self._rest_subjects_fn is not None:
            return self._rest_subjects_fn(exclude)
        out = []
        t = self._t_for_rest
        for i in E.visible_bodies():
            r = E.bodyRadius(i)
            if r < REST_MIN_R or i == exclude:
                continue
            # angular rate about the rest anchor: fast movers spin the frame round (tide: 2.8 s orbits)
            e = 2e-4
            v0 = P.sub(E.bodyCalc(i, t)[:3], E.rest_anchor(i, t))
            v1 = P.sub(E.bodyCalc(i, t + e)[:3], E.rest_anchor(i, t + e))
            w = P.angle(v0, v1) / e                                      # rad per tu
            period_s = (2.0 * math.pi / w) * E.TU_S if w > 1e-9 else 1e9
            if period_s < REST_MIN_PERIOD_S:
                continue
            # 2026-11-13: a planet hugging its star (halo: 1.6 star radii out) put the rest seat 2.3 star radii from it
            D = (REST_D_R_STAR if i < E.B_PL else REST_D_R) * r
            seat = P.pose_cam(self.rest_frame(i, t, D, 1.0))
            # ... and any other body: a rest on a Saturn moon put the seat inside Saturn (0.48 R, replay 2026-11-13)
            if any(P.norm(P.sub(seat, E.bodyCalc(k, t)[:3])) < (REST_STAR_MIN_R if k < E.B_PL else 2.0 * KO_R) * E.bodyRadius(k)
                   for k in E.visible_bodies() if k != i and E.bodyRadius(k) > 0.0):
                continue
            out.append((r, i))
        for i in getattr(E, "SEATS", ()):                                  # COUNTERPOINT seats (2026-11-14): always rest-able
            if i != exclude:
                out.append((0.0, i))
        out.sort(reverse=True)
        return [i for _, i in out]

    def rest_frame(self, j, t, D, sign):
        """wide pose centred on body j at time t: camera D off it, the rest anchor REST_HOLE_DEG above/below centre.
        A COUNTERPOINT seat (E.SEATS, 2026-11-14): the camera stands ON it and looks at the hole (its star stays ringed)."""
        E = self.E
        if j in getattr(E, "SEATS", ()):
            return P.pose_look(E.bodyCalc(j, t)[:3], E.bodyCalc(E.HOLE, t)[:3], 0.0)
        Pj = E.bodyCalc(j, t)[:3]
        A = E.rest_anchor(j, t)
        h = P.unit(P.sub(A, Pj))                                          # body -> anchor
        a = (0.0, 1.0, 0.0) if abs(h[1]) < 0.9 else (1.0, 0.0, 0.0)
        e = P.unit(P.cross(h, a))
        theta = math.radians(REST_HOLE_DEG)

        def view_of(phi):
            return P.unit((h[0] * math.cos(phi) - e[0] * math.sin(phi),
                           h[1] * math.cos(phi) - e[1] * math.sin(phi),
                           h[2] * math.cos(phi) - e[2] * math.sin(phi)))

        def anchor_angle(phi):
            v = view_of(phi)
            cam = (Pj[0] - D * v[0], Pj[1] - D * v[1], Pj[2] - D * v[2])
            return P.angle(v, P.sub(A, cam))

        lo, hi = 0.0, 0.5 * math.pi
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            if anchor_angle(mid) < theta:
                lo = mid
            else:
                hi = mid
        view = view_of(0.5 * (lo + hi))
        cam = (Pj[0] - D * view[0], Pj[1] - D * view[1], Pj[2] - D * view[2])
        return (Pj, view, D, P.roll_to_vertical(view, cam, A, sign))

    def nearest_rest(self, s, exclude=None):
        """the rest-able body closest to where the camera is now (2026-11-12: rests used to jump to the LARGEST body every
        time = a cross-system glide after every shot; the user wants small motions between nearby bodies)."""
        E = self.E
        subjects = self.rest_subjects(exclude=exclude)
        if not subjects:
            return None
        cam = P.pose_cam(s["pose"])
        view = s["pose"][1]
        t = self._t_for_rest
        d0 = max(s["pose"][2], 1e-6)

        def cost(i):
            rel = P.sub(E.bodyCalc(i, t)[:3], cam)
            if i in getattr(E, "SEATS", ()) or P.norm(rel) < 1e-6:                      # a seat: by distance only
                return P.norm(rel) / (3.0 * d0)
            off = 0.0 if math.degrees(P.angle(view, rel)) <= VIEW_HALF_DEG else 1.0   # on screen first ...
            return off + P.norm(rel) / (3.0 * d0)                                       # ... then by distance
        return min(subjects, key=cost)

    def _plan_ahead(self, s, plan, bpm, drop_in, b):
        """CHAIN: start planning the shot AFTER `plan`, from where and when `plan` leaves the camera. Returns the ahead record."""
        E = self.E
        b_x, t_x = plan["b_exit"], plan["t1"]
        raw_x = b_x + s["b_off"]
        pose_x = plan["pose_bt"](b_x, t_x) if plan.get("pose_bt") else plan["pose"](t_x)
        pa = plan.get("pose_args") or ()
        chase = (pa[1], tuple(pa[2])) if pa and pa[0] == "chase" else None     # the camera rides that seat through the exit
        kw = dict(base_speed=BASE_SPEED, last_subject=plan["subject"],
                  drop_beat=(b + s["b_off"] + drop_in) if drop_in >= 0.0 else None, history=tuple(s["history"]),
                  cam=tuple(P.pose_cam(pose_x)), view=tuple(pose_x[1]), d_now=float(pose_x[2]),
                  travel_relax=0.0, local_only=COOLDOWN_BEATS > 0.0, chase=chase,
                  lead_ceil=self.lead_ceiling(dict(pose=pose_x, t=t_x)),
                  song=self.song.snapshot(raw_x, raw_x + 64.0), chain_lead=CHAIN_LEAD_BEATS)
        job = dict(result=None, done=False, t=t_x, b=b_x, b_off=s["b_off"], future=None, chain=True)
        if self.planner == "sync":
            try:
                job["result"] = self.solver.plan_shot(E, t_x, raw_x, bpm, **kw)
            except Exception as e:
                self.log(f"solver error (ahead): {e!r}")
            job["done"] = True
        elif self.planner == "process":
            if self._pool is None:
                self._pool = multiprocessing.get_context("fork").Pool(1)
            job["future"] = self._pool.apply_async(_plan_in_worker, (self.solver.__name__, E.__name__, t_x, raw_x, bpm, kw))
        else:
            def run():
                try:
                    job["result"] = self.solver.plan_shot(E, t_x, raw_x, bpm, **kw)
                except Exception as e:
                    self.log(f"solver error (ahead): {e!r}")
                job["done"] = True
            threading.Thread(target=run, daemon=True).start()
        return dict(plan_id=id(plan), job=job)

    def go_rest(self, api, s, b, subject, back=None):
        E = self.E
        pose = s["pose"]
        try:
            self.read_state(api, s)
        except Exception:
            pass
        s["pose"] = pose
        t_now = s["t"] or 0.0
        self._t_for_rest = t_now
        ok = self.rest_subjects()
        seats = getattr(E, "SEATS", ())
        if subject is not None and subject in ok:
            body = subject                                   # stay with the shot's subject ...
        elif subject == getattr(E, "HOLE", None) and back is not None and back < E.B_PL and seats \
                and seats[back] in ok:
            body = seats[back]                               # a LENS shot: stay on the ringed star's counterpoint (2026-11-14)
        elif back is not None and back in ok:
            body = back                                      # ... or its partner (a lens shot's subject is the hole)
        else:
            body = self.nearest_rest(s, exclude=s["last_rest"])
            if body is None:
                return
        s["rest_sign"] = -s["rest_sign"]
        D = (REST_D_R_STAR if body < E.B_PL else REST_D_R) * E.bodyRadius(body)
        if body in getattr(E, "SEATS", ()):
            D = P.norm(E.bodyCalc(body, t_now)[:3])                   # a seat: the camera's distance to the hole
        s["rest"] = dict(body=body, D=D, sign=s["rest_sign"])
        s["last_rest"] = body
        rest0 = self.rest_frame(body, t_now, D, s["rest_sign"])
        glide_beats = max(GLIDE_BEATS, P.move_deg(s["pose"], rest0) / GLIDE_DEG_PER_BEAT)
        raw_b1 = self._glide_end(b + s["b_off"] + glide_beats)       # REST_GRID, then a near downbeat (RHYTHM E)
        g_pose, g_via = s["pose"], P.route(s["pose"][1], rest0[1])
        g_snap = P.snap_amplitude(s["pose"], rest0, raw_b1 - s["b_off"] - b)
        rest_d = dict(body=body, D=D, sign=s["rest_sign"])
        b_off, v0, bpm = s["b_off"], s["speed"], self._bpm

        def glide_detour(raw_b1=raw_b1):
            """the glide's detour; a glide whose detour would swing the view faster than GLIDE_PEAK_DEG_PER_BEAT is
            stretched on the REST_GRID (glides are not tied to the music). Returns (bumps, raw_b1)."""
            bumps = []
            for _ in range(3):
                gden = max(raw_b1 - b_off - b, 1e-3)
                bumps, peak = self.plan_detour(
                    lambda t: g_pose, lambda t: self.rest_frame(rest_d["body"], t, rest_d["D"], rest_d["sign"]),
                    g_via, gden, g_snap, (False, True),
                    lambda x, gd=gden: self.clock_ahead(t_now, x * gd, v0, BASE_SPEED, bpm))
                if peak <= GLIDE_PEAK_DEG_PER_BEAT or not bumps:
                    break
                raw_b1 = self._glide_end(b + b_off + gden * peak / GLIDE_PEAK_DEG_PER_BEAT)
            return bumps, raw_b1
        s["glide"] = dict(b0=b, b1=raw_b1 - s["b_off"], pose=s["pose"], t0=t_now, vb0=tuple(rest0[1]), via=g_via,
                          job=self._bg(glide_detour), bumps=None,
                          snap=g_snap)
        self.log(f"rest: {E.NAMES[body]} {'above' if s['rest_sign'] > 0 else 'below'} D {D:.3f}, "
                 f"glide {b:.2f}->{s['glide']['b1']:.2f}")

    # ---- the frame
    def _step(self, api, dt, s):
        E = self.E
        s["frame"] += 1
        dt_raw = float(dt)
        dt = min(max(float(dt), 0.0), 0.1)
        if not s["read_done"]:
            if s["frame"] < READ_FRAME:
                self.publish(api, s, False)
                return
            try:
                if not self.read_state(api, s):
                    self.publish(api, s, False)
                    return
            except Exception:
                s["t"], s["read_done"] = self.t_start, True        # no state readback (phone brain): start here
                s["pose"] = P.pose_from_q(E.home_quat(), 1.7)
        if s["resync_after"] >= 0 and s["frame"] >= s["resync_after"]:
            s["resync_after"] = -1
            pose = s["pose"]
            try:
                s["read_done"] = False                       # take the stick's pose too
                self.read_state(api, s)
            except Exception:
                s["read_done"] = True
                s["pose"] = pose

        if WP.WebPlayer.enabled():                       # 2026-11-12 ~21:10 curve-web eye check (director/WEBPLAY flag)
            if getattr(self, "wp", None) is None:
                self.wp = WP.WebPlayer(E, self.log)
            pose, spd = self.wp.step(s["t"] or 0.0, dt, s["pose"])
            s["pose"], s["speed"], s["phase"] = pose, spd, "webplay"
            s["t"] = (s["t"] or 0.0) + spd * dt / E.TU_S
            q = P.pose_q(pose); d = min(max(pose[2], D_FLOOR), E.CAM_D_MAX)
            s["pub_q"], s["pub_d"], s["pub_ctr"] = q, d, pose[0]
            self.publish(api, s, True, q=q, d=d, slider=self.speed_to_slider(spd), ctr=pose[0])
            return
        elif getattr(self, "wp", None) is not None:
            self.wp = None
        au = api.inputs.get("audio") or {}
        bpm = _f(au, "u_beat_bpm", 120.0)
        bpm = bpm if bpm >= 40.0 else 120.0
        self._bpm = bpm
        raw = _f(au, "u_beat_count", -1.0)
        jumped = self.advance_beat(s, raw, dt, bpm)
        b = s["bl"]
        # RHYTHM: the song clock first (a jump frame's rest_end_beat below reads it; plan-1 review)
        self.song.update(self.song_input(api.inputs), b + s["b_off"])
        if self.song.ok and self._song_logged != self.song.path:
            self._song_logged = self.song.path
            self.log(f"song: {self.song.name} bpm {self.song.bpm:.1f}")
        if jumped:
            self.log(f"beat jump {s['raw_prev']:.2f}: new song/lock, replanning "
                     f"(shot dropped: {s['plan']['name'] if s['plan'] else '-'})")
            s["plan"], s["phase"] = None, "idle"
            s["settle_until"], s["next_try"] = s["bl"], s["bl"]
            s["vetting"] = None                                  # a shot waiting for its detour check goes too
            s["planning"] = None                                 # ... and a plan still being computed for the old song
                                                                 # (review 2026-11-15: it would be adopted with the old b_off)
            if self.ship is not None:
                self.ship.p = None
            if self.fd is not None:
                self.fd.reset()
            if s["rest"] is None:
                self.go_rest(api, s, s["bl"], None)

        xb = api.inputs.get("xb") or {}
        press = xb.get("press") or {}
        for name in ("view", "y"):
            cnt = int(press.get(name, 0) or 0)
            prevc = s["last_press"].get(name)
            if prevc is not None and cnt != prevc:
                if name == "view":
                    self.toggle_auto(api, s)
                else:
                    s["plan"], s["phase"] = None, "idle"
                    s["settle_until"] = -1e9
                    s["vetting"] = None                                  # a shot waiting for its detour check goes too
            s["last_press"][name] = cnt
        if not s["auto"]:
            self.publish(api, s, False)
            self.debug(s)
            return
        if s["err"]:
            self.publish(api, s, False)
            return
        if self.flight_beat:
            self._fly(api, s, dt, dt_raw, b, bpm, au)
            return

        plan = s["plan"]
        if plan is not None and plan.get("kind") == "path" and self._pp is not None and b >= plan["b_entry"]:
            plan = self._path_chain(s, plan, b, bpm)
        if CHAIN and self.rhythm and plan is not None and (s.get("ahead") is None or s["ahead"]["plan_id"] != id(plan)) \
                and b < plan["b_exit"] \
                and plan.get("kind") != "path" and plan.get("t1") is not None and self.song.ok:
            s["ahead"] = self._plan_ahead(s, plan, bpm, _f(au, "u_ms_drop_in", -1.0), b)
        if plan is not None and b >= plan["b_exit"] and s["rest"] is None:
            s["last_exit"] = plan["b_exit"]
            ah, s["ahead"] = s.get("ahead"), None
            take = None
            if ah is not None and ah["plan_id"] == id(plan) and ah["job"]["b_off"] == s["b_off"] and s["planning"] is None \
                    and s.get("vetting") is None:
                j = ah["job"]
                if j["future"] is not None and j["future"].ready():
                    try:
                        j["result"] = j["future"].get(timeout=0)
                    except Exception as e:
                        self.log(f"solver error (worker, ahead): {e!r}")
                    j["future"], j["done"] = None, True
                if j["done"] and j["result"] is not None:
                    take = j
            if take is not None:                                  # CHAIN: the plan made ahead takes over at the exit, no rest
                s["planning"] = take
                s["chain_from"] = (plan.get("kind"), plan["subject"], plan.get("back"), plan["name"])
                plan = s["plan"] = None
                s["phase"] = "idle"
                s["settle_until"] = b
        if plan is not None and b >= plan["b_exit"] and s["rest"] is None:
            if plan.get("kind") in ("here", "chase"):                 # the chain: ride on with the body we were watching
                self.go_rest(api, s, b, plan.get("back"), plan["subject"])
            else:
                self.go_rest(api, s, b, plan["subject"], plan.get("back"))
        if plan is not None and b >= plan["b_exit"] + COOLDOWN_HERE:
            plan = s["plan"] = None
            s["phase"] = "idle"
            s["settle_until"] = b

        if plan is None and b >= s["settle_until"] and b >= s["next_try"] and s["planning"] is None \
                and s.get("vetting") is None:
            # plan in a worker thread: the solver takes tens of ms, a frame is 16-50 (the lead is >= 4 beats away)
            drop_in = _f(au, "u_ms_drop_in", -1.0)
            raw_now = b + s["b_off"]
            drop_beat = raw_now + drop_in if drop_in >= 0.0 else None
            job = dict(result=None, done=False, t=s["t"], b=b, b_off=s["b_off"], future=None)
            since = b - s.get("last_exit", -1e9)
            relax = min(max((since - TRAVEL_RELAX_AFTER) / TRAVEL_RELAX_OVER, 0.0), 1.0)
            chase = None
            if s["rest"] is not None:                                  # riding a body: events may be staged from the moving seat
                r_ = s["rest"]
                rf = self.rest_frame(r_["body"], s["t"] or 0.0, r_["D"], r_["sign"])
                chase = (r_["body"], tuple(P.sub(P.pose_cam(rf), E.bodyCalc(r_["body"], s["t"] or 0.0)[:3])))
            kw = dict(base_speed=BASE_SPEED, last_subject=s["last_subject"], drop_beat=drop_beat,
                      history=tuple(s["history"]),
                      cam=tuple(P.pose_cam(s["pose"])), view=tuple(s["pose"][1]), d_now=float(s["pose"][2]),
                      travel_relax=relax, local_only=since < COOLDOWN_BEATS, chase=chase,
                      lead_ceil=self.lead_ceiling(s),
                      song=self.song.snapshot(raw_now, raw_now + 64.0))   # RHYTHM: hits / downbeats, raw beats
            path_fn = None
            if self._pp is not None:                                  # PATH MODEL: the model picks the path from where the camera will be
                lead_b = max(PATH_LEAD_BEATS, 1.5 * bpm / 60.0)
                t0p, stp = self._path_entry_state(s, bpm, lead_b)
                hits_p = (kw["song"] or {}).get("hits", [])
                path_fn = lambda: self._pp.make_plan(E, self._bd, self.path_net, t0p, stp, raw_now + lead_b, 60.0 / bpm, hits_p)
            if self.planner == "sync":                                # OFFLINE render (binary_hole_hq) / headless tests: inline -> deterministic
                try:
                    job["result"] = path_fn() if path_fn else self.solver.plan_shot(E, s["t"], raw_now, bpm, **kw)
                except Exception as e:
                    self.log(f"solver error: {e!r}")
                    job["result"] = None
                job["done"] = True
            elif self.planner == "process" and path_fn is None:
                if self._pool is None:
                    ctx = multiprocessing.get_context("fork")
                    self._pool = ctx.Pool(1)
                job["future"] = self._pool.apply_async(_plan_in_worker, (self.solver.__name__, E.__name__, s["t"], raw_now, bpm, kw))
            else:
                args = (E, s["t"], raw_now, bpm)

                def run():
                    try:
                        job["result"] = path_fn() if path_fn else self.solver.plan_shot(*args, **kw)
                    except Exception as e:                           # a solver bug must not kill the director
                        self.log(f"solver error: {e!r}")
                        job["result"] = None
                    job["done"] = True
                th = threading.Thread(target=run, daemon=True)
                th.start()
            s["planning"] = job
        if plan is None and s["planning"] is not None and s["planning"]["future"] is not None and s["planning"]["future"].ready():
            job = s["planning"]
            try:
                job["result"] = job["future"].get(timeout=0)
            except Exception as e:
                self.log(f"solver error (worker): {e!r}")
                job["result"] = None
            job["done"] = True
        if plan is None and s["planning"] is not None and s["planning"]["done"]:
            job = s["planning"]
            s["planning"] = None
            plan = job["result"]
            if plan is not None:
                plan["pose"] = self.solver.pose_of(E, plan)
            if plan is not None:
                for k in ("b_entry", "b_center", "b_exit"):
                    plan[k] -= job["b_off"]
                if plan.get("kind") == "path" and self._pp is not None:   # the path flies on the BEAT, its seat on the world clock
                    plan["pose_bt"] = self._pp.path_pose_bt(E, plan)
                if plan.get("warp"):                                  # RHYTHM: the warp knots are raw beats too
                    plan["warp"] = [(bk - job["b_off"], tk) for bk, tk in plan["warp"]]
                    plan["anchors"] = [(n, d, bk - job["b_off"]) for n, d, bk in plan.get("anchors", [])]
                    plan["_anchor_i"] = 0
                if job.get("chain"):
                    plan["_chain"] = True
                if b > plan["b_entry"] - (CHAIN_LEFT_BEATS if job.get("chain") else 1.0):   # took too long: this entry is gone
                    plan = None
                else:                                                # re-aim the lead from where we are now
                    plan["lead_speed"] = self.lead_speed_for(s["t"] or 0.0, plan["t0"], plan["b_entry"] - b, s["speed"], bpm)
            if plan is not None:                                     # 2026-11-13: VET the lead's detour first (off the
                t_l = s["t"] or 0.0                                  # frame): a lead is locked to the music, so one that
                den_l = max(plan["b_entry"] - b, 1e-3)               # would swing round a body too fast is dropped
                r_l = s["rest"] if s["glide"] is None else None
                src_l = self.rest_frame(r_l["body"], t_l, r_l["D"], r_l["sign"]) if r_l is not None else s["pose"]
                shot_l = plan["pose"](t_l)
                snap_l = P.snap_amplitude(src_l, shot_l, den_l)
                via_l = P.route(s["pose"][1], shot_l[1])
                src_fn_l = (lambda t, rr=dict(r_l): self.rest_frame(rr["body"], t, rr["D"], rr["sign"])) if r_l is not None \
                    else (lambda t, p0=s["pose"]: p0)
                v0_l, v1_l, pf = s["speed"], plan["lead_speed"], plan["pose"]
                if LEAD_PROFILE:
                    ve_l = self.slide_rate(plan, plan["b_entry"]); b_l = b
                    tmp_l = dict(b_entry=plan["b_entry"], t0=plan["t0"])
                    self.lead_profile_solve(tmp_l, b_l, t_l, v0_l, ve_l, bpm, self.lead_ceiling(s))
                    clk_l = lambda x: self.lead_profile_time(tmp_l, b_l, t_l, b_l + x * den_l, ve_l, bpm)
                else:
                    clk_l = lambda x: self.clock_ahead(t_l, x * den_l, v0_l, v1_l, bpm)
                def vet_l(plan=plan, b_l2=b, raw_l=b + s["b_off"]):
                    if self.flight_net is not None:                   # FLIGHT MODEL: its bends + look draws, keep-out bends on top
                        try:
                            fb, fl_, fp = self.flight_shape(plan, b_l2, raw_l, bpm, src_fn_l, pf, via_l, den_l, snap_l, clk_l)
                            out = self.plan_detour(src_fn_l, pf, via_l, den_l, snap_l, (True, True), clk_l, pre=fb, looks=fl_, pace=fp)
                            if out[1] <= LEAD_PEAK_DEG_PER_BEAT:      # too fast a turn: fly the director's own flight instead
                                plan["_looks"], plan["_fshape"], plan["_pace"] = fl_, len(fb), fp
                                return out
                        except Exception as e:
                            self.log(f"flight model error: {e!r}")
                    return self.plan_detour(src_fn_l, pf, via_l, den_l, snap_l, (True, True), clk_l)
                s["vetting"] = dict(plan=plan, snap=snap_l, job=self._bg(vet_l))
                plan = None
            else:
                s["phase"] = "idle"
                s["next_try"] = b + RETRY_BEATS
        if plan is None and s.get("vetting") is not None and s["vetting"]["job"]["done"]:
            vet = s.pop("vetting")
            plan = vet["plan"]
            bumps_l, peak_l = vet["job"]["result"] or ([], 0.0)
            if b > plan["b_entry"] - (CHAIN_LEFT_BEATS if plan.get("_chain") else 1.0):   # vetting took too long: this entry is gone
                plan = None
            elif bumps_l and peak_l > LEAD_PEAK_DEG_PER_BEAT:
                self.log(f"shot dropped: {plan['name']} -- its lead detour turns {peak_l:.0f} deg/beat")
                plan = None
            else:
                plan["lead_speed"] = self.lead_speed_for(s["t"] or 0.0, plan["t0"], plan["b_entry"] - b, s["speed"], bpm)
                if LEAD_PROFILE:
                    plan.pop("_lp", None)
                    lp_ = self.lead_profile_solve(plan, b, s["t"] or 0.0, s["speed"], self.slide_rate(plan, plan["b_entry"]),
                                                  bpm, self.lead_ceiling(s))
                    plan["lead_speed"] = lp_["v1"]                    # logged: the cruise this lead will fly
                plan["_lead"] = (vet["snap"], bumps_l)
            if plan is None:
                s["phase"] = "idle"
                s["next_try"] = b + RETRY_BEATS
            else:
                s["plan"] = plan
                s["phase"] = "lead"
                s["plan_b0"] = b
                s["pose_a"], s["src_rest"] = s["pose"], (s["rest"] if s["glide"] is None else None)
                s["lead_via"] = P.route(s["pose"][1], plan["pose"](s["t"] or 0.0)[1])
                s["lead_v0"] = (tuple(s["pose"][1]), tuple(plan["pose"](s["t"] or 0.0)[1]))
                s["lead_drift"] = None
                s["lead_snap"], s["lead_bumps"] = plan.pop("_lead")
                s["lead_t0"] = s["t"] or 0.0
                s["rest"], s["glide"] = None, None
                s["last_subject"] = plan["subject"]
                s["history"] = (s["history"] + [(plan.get("kind", "?"), plan["subject"], plan.get("back"))])[-HISTORY:]
                s["shots"] += 1
                if plan.get("funnel"):
                    self.log(f"plan funnel: {plan['funnel']}")
                if plan.get("_fshape") is not None:
                    self.log(f"flight model: {plan['_fshape']} bends, looks at " + ", ".join(
                        f"{E.NAMES[bd]}@{xc:.2f}x{st:.2f}" for xc, _, bd, st in plan.get("_looks") or ())
                             + ("" if not plan.get("_pace") else "; pace " + " ".join(f"{a:+.3f}@{xc:.2f}" for xc, a in plan["_pace"][1])))
                self.log(f"shot {s['shots']}: {plan['name']} beats {plan['b_entry'] + s['b_off']:.2f}->"
                         f"{plan['b_exit'] + s['b_off']:.2f} lead {plan['lead_speed']:.2f} slide {plan['slide_speed']:.2f} "
                         f"d {plan['pose'](s['t'] or 0.0)[2]:.3f} score {plan['score']:.2f}"
                         + ("" if not plan.get("anchors") else " anchors " + " ".join(
                             f"{n}@{d}+{bk - plan['b_entry']:.2f}" for n, d, bk in plan["anchors"])))

        if s.get("chain_from") is not None and s["planning"] is None and s.get("vetting") is None:
            cf = s.pop("chain_from")
            if plan is not None:
                self.log(f"chain: {cf[3]} -> {plan['name']} ({plan['b_entry'] - s.get('last_exit', b):.2f} beats after its exit)")
            elif s["rest"] is None:                                # the plan made ahead fell through: rest as after any shot
                if cf[0] in ("here", "chase"):
                    self.go_rest(api, s, b, cf[2], cf[1])
                else:
                    self.go_rest(api, s, b, cf[1], cf[2])
        t_now = s["t"] or 0.0
        if self.clock_direct and plan is not None and plan["b_entry"] <= b < plan["b_exit"] and plan.get("kind") != "path" \
                and plan.get("t0") is not None:
            # DIRECT CLOCK: in a slide the plan IS the clock -- this frame shows the world at the plan's time for this beat
            beat_s_ = 60.0 / bpm
            if plan.get("warp"):
                w_ = plan.get("_warp")
                if w_ is None:
                    w_ = plan["_warp"] = Warp(plan["warp"])
                t_plan, r_plan = w_.t(b), w_.rate(b, beat_s_, E.TU_S)
            else:
                t_plan, r_plan = plan["t0"] + plan["slide_speed"] * (b - plan["b_entry"]) * beat_s_ / E.TU_S, plan["slide_speed"]
            if "_toff" not in plan:
                plan["_toff"] = t_now - t_plan                    # where the lead left the clock, against the plan
            fade = math.exp(-max(b - plan["b_entry"], 0.0) * beat_s_ / CLOCK_FADE_S)
            t_now = s["t"] = max(t_plan + plan["_toff"] * fade, s.get("t_pub", 0.0))   # never behind what was last shown
            s["_direct_rate"], s["_direct_r"] = True, r_plan
        s["t_pub"] = t_now                                        # the world time THIS frame shows (CLOCK_DIRECT sends it)
        speed_target = BASE_SPEED
        ko_only = None
        if plan is not None and b < plan["b_exit"]:
            shot = plan["pose_bt"](b, t_now) if plan.get("pose_bt") else plan["pose"](t_now)
            if b < plan["b_entry"]:
                s["phase"] = "lead"
                den = max(plan["b_entry"] - s["plan_b0"], 1e-3)
                r = s["src_rest"]
                src_pose = self.rest_frame(r["body"], t_now, r["D"], r["sign"]) if r is not None else (s["pose_a"] or s["pose"])
                if s.get("lead_snap") is None:
                    s["lead_snap"] = P.snap_amplitude(src_pose, shot, den)
                    rr = r
                    src_fn = (lambda t, rr=rr: self.rest_frame(rr["body"], t, rr["D"], rr["sign"])) if rr is not None \
                        else (lambda t, p0=src_pose: p0)
                    x0 = (b - s["plan_b0"]) / den
                    v0, v1 = s["speed"], plan["lead_speed"]
                    if LEAD_PROFILE and plan.get("_lp") is not None:
                        ve_ = self.slide_rate(plan, plan["b_entry"]); pb0 = s["plan_b0"]
                        clk = lambda x: self.lead_profile_time(plan, b, t_now, pb0 + x * den, ve_, bpm) if x >= x0 else t_now
                    else:
                        clk = lambda x: self.clock_ahead(t_now, (x - x0) * den, v0, v1, bpm) if x >= x0 else t_now
                    s["lead_bumps"] = self.plan_detour(
                        src_fn, plan["pose"], s["lead_via"], den, s["lead_snap"], (True, True), clk)
                x = (b - s["plan_b0"]) / den
                if plan.get("_pace"):                                    # PACE (flight model): the flight's timetable, shifted
                    x = x + self._ppf.pace_shift(plan["_pace"], x)
                u = P.ease_heavy_beats(x, den, A=s["lead_snap"])
                if s.get("lead_drift") is None:
                    s["lead_drift"] = (P.Drift(src_pose[1]), P.Drift(shot[1]))
                da, db = s["lead_drift"]
                da.update(src_pose[1]); db.update(shot[1])
                pose = self.apply_detour(P.move_pose(src_pose, shot, u, s["lead_via"], da, db), s.get("lead_bumps"), x,
                                         plan.get("_looks") or (), t_now)
                if LEAD_PROFILE:
                    v_end = self.slide_rate(plan, plan["b_entry"])         # the slide's entry rate (open loop)
                    speed_target = self.lead_profile_speed(plan, b, t_now, s["speed"], v_end, bpm, dt)
                    plan["lead_speed"] = plan["_lp"]["v1"]                    # the cruise actually flown (debug / log)
                    s["_speed_direct"] = True
                else:
                    if plan["b_entry"] - b > 0.05:                        # CLOSED-LOOP lead (review I5): re-aim the clock every frame
                        plan["lead_speed"] = self.lead_speed_for(t_now, plan["t0"], plan["b_entry"] - b, s["speed"], bpm)
                    speed_target = plan["lead_speed"]
                t_lead0 = s.get("lead_t0", t_now)
                src0 = self.rest_frame(r["body"], t_lead0, r["D"], r["sign"]) if r is not None else src_pose
                ends = ((src0, t_lead0), (plan["pose"](plan["t0"]), plan["t0"]))
            else:
                s["phase"] = "slide"
                pose = shot
                speed_target = self.slide_rate(plan, b, t_now)
                anc = plan.get("anchors") or []
                while plan.get("_anchor_i", 0) < len(anc) and b >= anc[plan["_anchor_i"]][2]:
                    name, drum, ba = anc[plan["_anchor_i"]]
                    plan["_anchor_i"] += 1
                    ta = dict((bk, tk) for bk, tk in plan["warp"]).get(ba)
                    if ta is not None:                                # world-time error at the anchor, frame overshoot removed
                        over = (b - ba) * 60.0 / bpm * s["speed"] / E.TU_S
                        err_ms = (t_now - over - ta) * E.TU_S * 1000.0 / max(s["speed"], 1e-6)
                        self.log(f"anchor {name}@{drum}: {err_ms:+.0f} ms")
                ends = ((plan["pose"](plan["t0"]), plan["t0"]), (plan["pose"](plan["t1"]), plan["t1"]))
                pa = plan.get("pose_args") or ()
                ko_only = {plan.get("subject"), plan.get("back")}
                if pa and pa[0] == "row":
                    ko_only |= set(pa[2])
                if pa and pa[0] == "chase":
                    ko_only.add(pa[1])
                if pa and pa[0] == "path":
                    ko_only = None                                    # a free path: every body keeps the camera out
        elif s["rest"] is not None:
            r = s["rest"]
            rest = self.rest_frame(r["body"], t_now, r["D"], r["sign"])
            g = s["glide"]
            if g is not None and b < g["b1"]:
                s["phase"] = "glide"
                gden = max(g["b1"] - g["b0"], 1e-3)
                x = (b - g["b0"]) / gden
                if g.get("bumps") is None and g.get("job") is not None and g["job"]["done"]:
                    bumps_g, raw_b1g = g["job"]["result"] or ([], None)
                    g["bumps"] = bumps_g
                    if raw_b1g is not None and raw_b1g - s["b_off"] > g["b1"]:   # stretched (lands within a few frames)
                        g["b1"] = raw_b1g - s["b_off"]
                        gden = max(g["b1"] - g["b0"], 1e-3)
                        x = (b - g["b0"]) / gden
                u = P.ease_heavy_beats(x, gden, A=g.get("snap", P.SNAP_A))
                if g.get("drift") is None:
                    g["drift"] = P.Drift(rest[1])
                g["drift"].update(rest[1])
                pose = self.apply_detour(P.move_pose(g["pose"], rest, u, g["via"], None, g["drift"]), g.get("bumps"), x)
                t_g1 = t_now + (g["b1"] - b) * s["speed"] * 60.0 / bpm / E.TU_S
                ends = ((g["pose"], g.get("t0", t_now)), (self.rest_frame(r["body"], t_g1, r["D"], r["sign"]), t_g1))
            else:
                s["phase"] = "rest"
                s["glide"] = None
                pose = rest
                ends = ()                                         # resting: anything coming at the seat is pushed
        else:
            pose = s["pose"]
            ends = ((pose, t_now),)
        pose = self.keep_out(s, pose, ends, t_now, only=ko_only)
        # an ephemeris with a hole at the origin (binary_hole_music): the camera never dips inside HOLE_CAM_MIN during a
        # lead / glide (a straight move between poses on opposite sides passed through the photon shell: black frames)
        floor = getattr(E, "HOLE_CAM_MIN", 0.0)
        if floor > 0.0:
            cam = P.pose_cam(pose)
            rc = P.norm(cam)
            if rc < floor:
                out = P.unit(cam) if rc > 1e-6 else P.scale(pose[1], -1.0)
                pose = P.pose_look(P.scale(out, floor), pose[0], pose[3])
        s["pose"] = pose                                     # the SCRIPTED pose (the planner and the lerps keep using it)
        pub = pose
        if self.flight:
            if self.ship is None:
                self.ship = F.Ship(E)
            lead = None
            if plan is not None and s["phase"] == "lead":
                T_s = (plan["b_entry"] - b) * 60.0 / bpm
                t0 = plan["t0"]
                gp = plan["pose"](t0)
                h = 1e-5
                vg = P.scale(P.sub(P.pose_cam(plan["pose"](t0 + h)), P.pose_cam(gp)), plan["slide_speed"] / E.TU_S / h)
                lead = (gp, vg, T_s, t0)
            pub = self.ship.step(dt_raw, t_now, s["speed"] / E.TU_S, pose, lead)
        q = self.stable_q(s, pub, dt)
        d = min(max(pub[2], D_FLOOR), E.CAM_D_MAX)

        k = 1.0 if s.pop("_speed_direct", False) else 1.0 - math.exp(-dt / self.speed_tau(s, plan))
        s["speed"] += (speed_target - s["speed"]) * k
        s["speed"] = min(max(s["speed"], self.speed_min), self.speed_max)
        slider = self.speed_to_slider(s["speed"])
        t_prev = s["t"] or 0.0
        s["t"] = t_prev + s["speed"] * dt / E.TU_S
        if self.clock_direct and s.pop("_direct_rate", None) is not None:
            s["speed"] = min(max(s["_direct_r"], self.speed_min), self.speed_max)   # the plan's own rate (slider, blur, the next ease)
            slider = self.speed_to_slider(s["speed"])
            s["t"] = t_prev + s["speed"] * dt / E.TU_S                            # a guess for the next frame; the plan overrides it there
        s["pub_q"], s["pub_d"], s["pub_ctr"] = q, d, pub[0]
        self.publish(api, s, True, q=q, d=d, slider=slider, ctr=pub[0])
        self.debug(s)


def _plan_in_worker(solver_name, eph_name, t, raw_now, bpm, kw):
    """runs in the planner process (forked: the modules are already imported there)."""
    solver = sys.modules[solver_name]
    eph = sys.modules[eph_name]
    plan = solver.plan_shot(eph, t, raw_now, bpm, **kw)
    return plan
