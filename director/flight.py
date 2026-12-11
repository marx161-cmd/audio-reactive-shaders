"""FLIGHT DIRECTOR v0 (2026-11-12, scope: shader-musicvideo/scope.md ~09:40 + phone-orrery 2026-11-12).

The camera is a SHIP: position + velocity in world units, integrated in SONG (real) seconds; the bodies stay on the
warped world clock. The shot planner still picks the events; the ship FLIES to them instead of the scripted lerp:
  - lead (travel to a shot): ZEM/ZEV guidance -- predict the coast under the bodies' (exaggerated) gravity until the
    shot's entry beat, thrust only the miss away. Gravity therefore bends the legs (fly-bys / slingshot look) and the
    ship still arrives on the beat with the shot's velocity.
  - slide / glide / rest: the same guidance on a short rolling horizon toward the scripted pose (heavy follow, overshoot).
  - VIEW = a gimbal: its own spring toward the scripted look point, never tied to the travel direction.
SCRIPTED motion that reads as orbital mechanics -- not real physics (G_FEEL is a look knob, masses ~ radius^3).
"""
import math

from . import pose as P

G_FEEL = 180.0          # v0 gravity: a = G_FEEL * R^3 / x^2 (made the red dwarf ~90x the white dwarf -- 2026-11-12 live)
G_MASS = 0.0125         # v2 (2026-11-12 ~19:45): a = G_MASS * GM / x^2 from the real masses (ST_GM / PL_GM; moons and
                        # Trojans at their host's density): ~2 s free fall from 0.05 off a big planet, stars dominate
KEEP_OUT_STAR = 2.5     # stars: keep-out in star radii (the glare; the red dwarf is 0.05 wide)
SOFT_R = 1.5            # gravity softened inside this many radii
INFLUENCE_R = 80.0      # planets / moons fade out (C1 smoothstep) between 0.7x and 1x this many radii (stars always pull)
N_STARS = 2
PRED_N = 10             # coast prediction steps
TRACK_T = 0.6           # s: rolling guidance horizon outside a lead (sqrt(6)/T ~ 4 rad/s, damping ~0.8)
LEAD_T_MIN = 0.05       # s: the lead keeps its goal to the end; its GAIN horizon never drops below TRACK_T (review 2026-11-12)
THRUST_K = 10.0         # thrust cap = THRUST_K * scene scale (max(goal distance, view distance)) per s^2: generous
KEEP_OUT_R = 1.3        # radii: never inside a body
VIEW_W = 7.0            # gimbal spring (rad/s) ...
VIEW_Z = 0.85           # ... and damping
ROLL_TAU = 0.35
GAIN_FLOOR = 0.3        # s: the guidance gain horizon never drops below this (A/B 2026-11-12: 0.6 arrived soft)
DT_RESET = 0.25         # s: a frame gap longer than this (wallpaper pause) resets the ship onto the script
JUMP_FRAC = 0.5         # a goal step larger than this fraction of the view distance in one frame = a cut (no feed-forward)


def _len(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


class Ship:
    def __init__(self, E):
        self.E = E
        self.p = None
        self.v = (0.0, 0.0, 0.0)
        self.w = (0.0, 0.0, 1.0)
        self.wv = (0.0, 0.0, 0.0)
        self.roll = 0.0
        self.u_prev = None
        self.goal_prev = None
        self.vg_prev = None
        self.ag = (0.0, 0.0, 0.0)
        self.mode = "-"
        self.thrust = 0.0
        self.R = {i: E.bodyRadius(i) for i in E.visible_bodies()}
        self.GM = self._masses(E)
        self.mass_mode = hasattr(E, "ST_GM")

    def _masses(self, E):
        if not hasattr(E, "ST_GM"):
            return {}
        gm = {}
        for i in self.R:
            if i < E.B_PL:
                gm[i] = E.ST_GM[i]
            elif i < E.B_MO:
                gm[i] = E.PL_GM[i - E.B_PL]
            else:
                host = E.MO_HOST[i - E.B_MO] if i < E.B_MO + len(E.MO_HOST) else \
                    E.TR_HOST[i - E.B_MO - len(E.MO_HOST)]
                Rh = E.PL_R[host]
                gm[i] = E.PL_GM[host] * (self.R[i] / max(Rh, 1e-9)) ** 3
        return gm

    def reset(self, pose):
        self.p = P.pose_cam(pose)
        self.v = (0.0, 0.0, 0.0)
        self.w = tuple(pose[1])
        self.wv = (0.0, 0.0, 0.0)
        self.roll = pose[3]
        self.u_prev = None
        self.goal_prev = None
        self.vg_prev = None
        self.ag = (0.0, 0.0, 0.0)

    # ---- gravity
    def _bodies(self, t):
        return {i: self.E.bodyCalc(i, t)[:3] for i in self.R}

    def _active(self, p, pos):
        out = []
        for i, c in pos.items():
            x = _len(P.sub(c, p))
            if i < N_STARS or x < 1.2 * INFLUENCE_R * self.R[i]:        # margin: the fade, not the cull, decides
                out.append(i)
        return out

    def _grav(self, p, pos, act):
        ax = ay = az = 0.0
        for i in act:
            c = pos[i]
            R = self.R[i]
            dx, dy, dz = c[0] - p[0], c[1] - p[1], c[2] - p[2]
            x = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
            xe = max(x, SOFT_R * R)
            if self.mass_mode:
                a = G_MASS * self.GM.get(i, 0.0) / (xe * xe) / x
            else:
                a = G_FEEL * R * R * R / (xe * xe) / x
            if i >= N_STARS:                                             # C1 fade: no body pops in with a pull
                u = min(max((INFLUENCE_R * R - x) / (0.3 * INFLUENCE_R * R), 0.0), 1.0)
                a *= u * u * (3.0 - 2.0 * u)
            ax += a * dx
            ay += a * dy
            az += a * dz
        return (ax, ay, az)

    def _coast(self, T, t0, wrate, act, t_goal=None):
        """position + velocity after coasting T seconds (bodies at 3 sampled times, lerped); t_goal = the world time
        the goal is evaluated at (the plan's t0 in a lead), else the current rate is extrapolated."""
        t_end = t0 + T * wrate if t_goal is None else t_goal
        ts = (t0, 0.5 * (t0 + t_end), t_end)
        S = [self._bodies(tt) for tt in ts]
        p, v = self.p, self.v
        h = T / PRED_N
        for k in range(PRED_N):
            u = (k + 0.5) / PRED_N * 2.0
            j = 0 if u < 1.0 else 1
            f = u - j
            pos = {i: P.lerp3(S[j][i], S[j + 1][i], f) for i in act}
            a = self._grav(p, pos, act)
            v = P.add(v, P.scale(a, h))
            p = P.add(p, P.scale(v, h))
        return p, v

    # ---- one frame
    def step(self, dt, t, wrate, target, lead=None, horizon=None):
        """dt real s (raw, unclamped); t world time; wrate world time units per real s; target = scripted pose now;
        lead = (goal_pose, goal_vel, T_seconds, t_goal) while travelling to a shot, else None."""
        if self.p is None or dt > DT_RESET:
            self.reset(target)
        dt = min(max(dt, 1e-4), 0.1)
        g_now = P.pose_cam(target)
        scene = max(target[2], 1e-4)
        # goal velocity (feed-forward) from the scripted motion; a jump = a cut
        if self.goal_prev is None or _len(P.sub(g_now, self.goal_prev)) > JUMP_FRAC * scene:
            vg_now = (0.0, 0.0, 0.0)
            self.vg_prev = None
        else:
            vg_now = P.scale(P.sub(g_now, self.goal_prev), 1.0 / dt)
        self.goal_prev = g_now
        # the subject's own acceleration (smoothed): following it is free, only the relative motion is "felt"
        if lead is not None:                                             # the target is the ship itself in a lead: no feed-forward
            self.vg_prev, self.ag = None, (0.0, 0.0, 0.0)
        elif self.vg_prev is not None:
            ag = P.scale(P.sub(vg_now, self.vg_prev), 1.0 / dt)
            k = 1.0 - math.exp(-dt / 0.15)
            self.ag = P.add(self.ag, P.scale(P.sub(ag, self.ag), k))
        else:
            self.ag = (0.0, 0.0, 0.0)
        self.vg_prev = vg_now
        t_goal = None
        if lead is not None and lead[2] > LEAD_T_MIN:
            goal_pose, v_goal, T, t_goal = lead
            goal = P.pose_cam(goal_pose)
            self.mode = "fly"
        else:
            T = TRACK_T if horizon is None else horizon
            goal = P.add(P.add(g_now, P.scale(vg_now, T)), P.scale(self.ag, 0.5 * T * T))
            v_goal = P.add(vg_now, P.scale(self.ag, T))
            self.mode = "track"
        pos0 = self._bodies(t)
        act = self._active(self.p, pos0)
        p_c, v_c = self._coast(T, t, wrate, act, t_goal)
        zem = P.sub(goal, p_c)
        zev = P.sub(v_goal, v_c)
        Tg = max(T, GAIN_FLOOR)                                          # gain horizon: no 1/T^2 kick before the beat
        a_th = P.add(P.scale(zem, 6.0 / (Tg * Tg)), P.scale(zev, -2.0 / Tg))
        cap = THRUST_K * max(scene, _len(P.sub(goal, self.p))) + 1.5 * _len(self.ag)
        n = _len(a_th)
        if n > cap:
            a_th = P.scale(a_th, cap / n)
        self.thrust = n / max(cap, 1e-9)
        # integrate (2 substeps, gravity live)
        h = dt / 2.0
        for k in range(2):
            pos = pos0 if k == 0 else self._bodies(t + h * wrate)
            a = P.add(self._grav(self.p, pos, act), a_th)
            self.v = P.add(self.v, P.scale(a, h))
            self.p = P.add(self.p, P.scale(self.v, h))
        # keep-out: never inside a body (slide along its surface)
        posn = self._bodies(t + dt * wrate)
        for i in act:
            c = posn[i]
            rel = P.sub(self.p, c)
            x = _len(rel)
            lim = (KEEP_OUT_STAR if i < N_STARS else KEEP_OUT_R) * self.R[i]
            if x < lim:
                nrm = P.scale(rel, 1.0 / max(x, 1e-12))
                self.p = P.add(c, P.scale(nrm, lim))
                vb = P.scale(P.sub(c, pos0[i]), 1.0 / dt)                # the body's own velocity: slide relative to it
                vn = P.dot(P.sub(self.v, vb), nrm)
                if vn < 0.0:
                    self.v = P.sub(self.v, P.scale(nrm, vn))
        floor = getattr(self.E, "HOLE_CAM_MIN", 0.0)
        if floor > 0.0:
            rc = _len(self.p)
            if rc < floor:
                self.p = P.scale(P.unit(self.p), floor)
        # gimbal: aim at the scripted look point from where the ship really is
        ctr = target[0]
        u = P.unit(P.sub(ctr, self.p))
        cdot = max(-1.0, min(1.0, P.dot(u, self.w)))
        tang = P.sub(u, P.scale(self.w, cdot))
        tl = _len(tang)
        if tl < 1e-6 and cdot < 0.0:                                     # exactly behind: pick any perpendicular
            tang = P.cross(self.w, (0.0, 1.0, 0.0) if abs(self.w[1]) < 0.9 else (1.0, 0.0, 0.0))
            tl = _len(tang)
        err = P.scale(tang, math.acos(cdot) / tl) if tl > 1e-9 else (0.0, 0.0, 0.0)   # angle, not chord: no stall near 180
        # feed-forward: the look direction's own turn rate (a subject sweeping past is followed, not chased)
        wt = (0.0, 0.0, 0.0) if self.u_prev is None else P.scale(P.sub(u, self.u_prev), 1.0 / dt)
        self.u_prev = u
        acc = P.add(P.scale(err, VIEW_W * VIEW_W), P.scale(P.sub(wt, self.wv), 2.0 * VIEW_Z * VIEW_W))
        self.wv = P.add(self.wv, P.scale(acc, dt))
        self.w = P.unit(P.add(self.w, P.scale(self.wv, dt)))
        self.wv = P.sub(self.wv, P.scale(self.w, P.dot(self.wv, self.w)))   # keep it tangent
        self.roll += (target[3] - self.roll) * (1.0 - math.exp(-dt / ROLL_TAU))
        d = max(_len(P.sub(ctr, self.p)), 1e-4)
        return (P.add(self.p, P.scale(self.w, d)), self.w, d, self.roll)
