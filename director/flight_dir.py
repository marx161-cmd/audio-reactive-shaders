"""FLIGHT MODE v2 (scope.md 2026-11-12 ~19:45; ~20:10 user: no phrase-bound regions, no fixed one-beat gimbal lead).
Order: smooth flight first, events from the path, warp last (full range, only among moments that really happen from
where the ship is), gimbal onto each hit just in time (lead = the turn it needs, rounded up to a note value).

  REGION   the ship cruises a body system (slow orbit round its anchor at a distance that frames it, off the stars);
           re-chosen every EVENT_EVERY beats from the coming atlas events, near and good -- staying is just cheaper
           (the switch costs its distance, no time rule). A change = a gravity-bent transit (ZEM guidance, light thrust).
  EVENTS   from the predicted path (camera ~ anchor(t) + the current offset): live crossings between ALL bodies
           big enough from there (complete ones only: a cover already running when the scan starts is not a moment) (first contact / centre / last contact of covers + transits, limb
           plunges behind the anchor) + atlas events of that system visible from there (shadows on the lit side, ring
           shadows, passes). Recomputed every EVENT_EVERY beats.
  WARP     each hit: over the next 1..HIT_MAX beats, the event + beat with the best score - warp change - warp extreme;
           the world rate then runs so its time lands on that beat (the shader's full range).
  GIMBAL   stays on the last hit's subject; turns to the next one LEAD before its beat, LEAD = the turn time
           (angle / TURN_DEG_S + settle) rounded up to the next note value in NOTE_VALUES.
"""
import math

import numpy as np

from . import pose as P
from . import flight as F
from . import atlas_match as AM

CRUISE_ORBIT_BEATS = 64.0   # one slow cruise orbit round the system per this many beats
REGION_LOOK_BEATS = 32.0    # systems are judged by their atlas events this far ahead
CRUISE_ELEV = 25.0       # deg above the anchor's orbital plane
TRANSIT_SPEED = 0.12     # world units per real second: a transit lasts as long as its distance needs ...
TRANSIT_MIN_S = 2.0      # ... but at least this
CRUISE_T = 1.5           # s: the ship's tracking horizon while cruising (soft, smooth)
EVENT_EVERY = 2.0        # beats
LOOK_BEATS = 16.0
HIT_MAX = 8.0            # a hit is planned 1..this many beats ahead
EV_DT = 0.0015           # TU: sampling of the crossings
MIN_RHO_DEG = 0.25       # bodies smaller than this from the path do not make crossings
RATE_MIN, RATE_MAX = 0.05, 10.0
RATE_CHANGE_W = 0.35     # cost per |log(rate / current)|
RATE_ABS_W = 0.12        # cost per |log(rate)|
WAIT_W = 0.05            # cost per beat of waiting (prefer filling beats)
DOWNBEAT_BONUS = 0.3
DROP_BONUS = 1.0
TURN_DEG_S = 120.0       # gimbal turn speed used to time the lead
TURN_SETTLE_S = 0.12
NOTE_VALUES = (0.25, 0.5, 1.0, 2.0, 4.0)   # beats: sixteenth .. whole
REPEAT_W = 1.0           # cost of hitting the same crossing / event again soon (last REPEAT_N hits)
REPEAT_N = 4
SWITCH_W = 1.5           # region change cost per world unit of travel
STAR_CLEAR = 4.0         # cruise points stay this many star radii off a star


def _np(v):
    return np.array(v, dtype=float)


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


_WORKER_FD = {}


def events_job(eph_name, anchor, ship_p, t, rate, beat_s):
    """the event scan in a worker (thread or forked process): no GIL stall in the brain's frame loop."""
    import sys
    E = sys.modules[eph_name]
    fd = _WORKER_FD.get(eph_name)
    if fd is None:
        fd = _WORKER_FD[eph_name] = FlightDirector(E, log=lambda m: None)
    fd.region = anchor
    fd.ship.p = tuple(ship_p)
    return fd._events(t, rate, beat_s)


class FlightDirector:
    def __init__(self, E, log=print, submit=None):
        self.E = E
        self.log = log
        self.ship = F.Ship(E)
        self.R = {i: E.bodyRadius(i) for i in E.visible_bodies()}
        self.regions = self._regions()
        self.region = None
        self.region_b0 = -1e9
        self.transit = None
        self.theta = 0.0
        self.events = []
        self.events_b = -1e9
        self.hit = None
        self.hist = []
        self.hist_hits = []
        self.aim_subj = None
        self.n_hits = 0
        self.submit = submit                    # submit(fn, args) -> object with .ready() / .get(); None = inline
        self.job = None
        self.region_since = -1e9

    def cycle_wrapped(self, cyc):
        """the world clock jumped back by one exact cycle: shift every stored world time with it."""
        self.events = [(te - cyc,) + tuple(e[1:]) for e in [(x[0],) + tuple(x[1:]) for x in self.events]]
        if self.hit is not None:
            self.hit["t"] -= cyc

    def reset(self):
        self.ship.p = None
        self.region, self.transit, self.hit, self.events = None, None, None, []
        self.region_b0 = self.events_b = -1e9

    # ---------------------------------------------------------------- regions
    def _regions(self):
        """anchor -> (members, cruise distance). Planets with their moons / Trojans / ring; each star's inner group."""
        E = self.E
        regs = {}
        for k in range(len(E.PL_A)):
            pl = E.B_PL + k
            if pl not in self.R:
                continue
            mem = [pl] + [E.B_MO + m for m in range(len(E.MO_HOST)) if E.MO_HOST[m] == k and E.B_MO + m in self.R]
            mem += [E.B_MO + len(E.MO_HOST) + j for j in range(len(E.TR_HOST))
                    if E.TR_HOST[j] == k and E.B_MO + len(E.MO_HOST) + j in self.R]
            ext = max([E.MO_D[m] for m in range(len(E.MO_HOST)) if E.MO_HOST[m] == k] + [6.0 * self.R[pl]])
            regs[pl] = (mem, ext / math.tan(math.radians(22.0)))
        for s in range(E.B_PL):
            inner = [E.B_PL + k for k in range(len(E.PL_A)) if E.PL_HOST[k] == s and E.PL_A[k] < 0.14 and E.B_PL + k in self.R]
            ext = max([E.PL_A[i - E.B_PL] for i in inner] + [10 * self.R[s]])
            regs[s] = ([s] + inner, ext / math.tan(math.radians(24.0)))
        return regs

    def _cruise_point(self, anchor, t, theta):
        E = self.E
        D = self.regions[anchor][1]
        pa = _np(E.bodyCalc(anchor, t)[:3])
        up = np.array([0.0, 1.0, 0.0])
        el = math.radians(CRUISE_ELEV)
        d = np.array([math.cos(theta) * math.cos(el), math.sin(el), math.sin(theta) * math.cos(el)])
        cam = pa + d * D
        for s in range(E.B_PL):                                         # keep clear of the stars' glare
            ps = _np(E.bodyCalc(s, t)[:3])
            clear = STAR_CLEAR * self.R[s] + (0.0 if anchor != s else D)
            v = cam - ps
            if np.linalg.norm(v) < clear:
                cam = ps + _unit(v) * clear
        return cam, pa

    def _pick_region(self, t, b, rate, beat_s):
        """the system with the best atlas events coming up, near enough; leaving the current one costs the trip."""
        E = self.E
        at = AM.load(E)
        here = _np(self.ship.p)
        best = None
        t_hi = t + REGION_LOOK_BEATS * beat_s * max(rate, 1.0) / E.TU_S
        if at is not None:
            lo, hi = np.searchsorted(at["t_peak"], [t, t_hi])
            anch = at["anchor"][lo:hi]
            sc = at["score"][lo:hi]
        scores = {}
        for a, (mem, D) in self.regions.items():
            q = 0.0
            if at is not None and len(anch):
                m = np.isin(anch, mem)
                q = float(np.sum(np.maximum(sc[m] - 1.5, 0.0))) / 4.0
            q += 0.3 * (len(mem) - 1)                                    # moons make crossings
            dist = np.linalg.norm(_np(E.bodyCalc(a, t)[:3]) - here)
            if a != self.region:
                q -= SWITCH_W * dist                                     # leaving costs the trip (world units)
            if a in self.hist[-3:-1] and a != self.region:              # not straight back to where we just were
                q -= 1.0
            scores[a] = q
            if best is None or q > best[0]:
                best = (q, a)
        return best[1]

    # ---------------------------------------------------------------- events from the path
    def _events(self, t, rate, beat_s):
        """[(t_world, score, subject, label)] in the next LOOK_BEATS (at up to RATE_MAX), seen from anchor(t) + offset."""
        E = self.E
        anchor = self.region
        mem, D = self.regions[anchor]
        off = _np(self.ship.p) - _np(E.bodyCalc(anchor, t)[:3])
        span = LOOK_BEATS * beat_s * min(max(rate * 3.0, 1.0), RATE_MAX) / E.TU_S
        ts = np.arange(t, t + span, EV_DT)
        ids = sorted(self.R)
        Pb = np.array([[E.bodyCalc(i, float(tt))[:3] for i in ids] for tt in ts])          # (nt, nb, 3)
        cam = Pb[:, ids.index(anchor)] + off
        v = Pb - cam[:, None]
        dist = np.linalg.norm(v, axis=2)
        u = v / dist[..., None]
        R = np.array([self.R[i] for i in ids])
        rho = np.arcsin(np.minimum(R[None] / dist, 1.0))
        out = []
        n = len(ids)
        for a in range(n):
            for c in range(a + 1, n):
                big = np.degrees(np.minimum(rho[:, a], rho[:, c]))
                if big.max() < MIN_RHO_DEG:
                    continue
                sep = np.arccos(np.clip(np.sum(u[:, a] * u[:, c], axis=1), -1, 1))
                m = sep / (rho[:, a] + rho[:, c])                        # < 1: overlapping on screen
                ov = m < 1.0
                if not ov.any():
                    continue
                front = np.where(dist[:, a] < dist[:, c], a, c)
                star = ids[a] < E.B_PL or ids[c] < E.B_PL
                d_ov = np.diff(np.concatenate([[0], ov.astype(np.int8), [0]]))
                for s0, s1 in zip(np.nonzero(d_ov == 1)[0], np.nonzero(d_ov == -1)[0]):
                    if s0 == 0 or s1 >= len(ts):
                        continue                                         # incomplete: already running / not over yet
                    k = s0 + int(np.argmin(m[s0:s1]))
                    fi = int(front[k])
                    bi = c if fi == a else a
                    size = min(np.degrees(rho[k, fi]) / 2.0, 1.0) * min(np.degrees(rho[k, bi]) / 1.0, 1.0)
                    base = 0.6 + 0.8 * size + (0.5 if star else 0.0) + (0.3 if ids[fi] != anchor and ids[bi] == anchor else 0.0)
                    lab = f"{E.NAMES[ids[fi]]} {'over' if not star or ids[bi] < E.B_PL else 'in front of'} {E.NAMES[ids[bi]]}"
                    # contacts: entering, centre, leaving -- three beatable moments of one crossing
                    for tt, w, nm in ((ts[s0], 0.8, "contact"), (ts[k], 1.0, "centre"), (ts[s1 - 1], 0.6, "release")):
                        out.append((float(tt), base * w, ids[bi], f"{lab} ({nm})", (ids[fi], ids[bi], float(ts[s0]))))
        # atlas events of this system visible from the path
        at = AM.load(E)
        if at is not None:
            lo, hi = np.searchsorted(at["t_peak"], [t, t + span])
            for j in range(lo, hi):
                if int(at["anchor"][j]) not in mem:
                    continue
                kind = AM.KIND_NAMES[int(at["kind"][j])]
                tp = float(at["t_peak"][j])
                a_id = int(at["anchor"][j])
                pa = _np(E.bodyCalc(a_id, tp)[:3])
                camp = _np(E.bodyCalc(anchor, tp)[:3]) + off
                if kind in ("shadow", "ringshad"):
                    st = int(at["bodies"][j][0])
                    if float(_unit(camp - pa) @ _unit(_np(E.bodyCalc(st, tp)[:3]) - pa)) < 0.15:
                        continue                                        # the shadow is on the far side from here
                elif kind == "line":
                    continue                                            # lines read only from their ends (later)
                bod = [int(i) for i in at["bodies"][j] if i >= 0]
                out.append((tp, float(at["score"][j]), a_id, f"{kind} {'/'.join(E.NAMES[i] for i in bod)}", (kind, tuple(bod), round(tp, 3))))
        out.sort()
        return out

    # ---------------------------------------------------------------- the next hit
    def _plan_hit(self, t, b, rate, beat_s, bar0, drop_beat):
        best = None
        b_next = math.floor(b) + 1.0
        recent = [h_["key"] for h_ in self.hist_hits[-REPEAT_N:]]
        recent_pairs = [h_["key"][:2] for h_ in self.hist_hits[-REPEAT_N:]]
        for (te, sc, subj, lab, key) in self.events:
            if te <= t or key in recent:
                continue                                                 # this very moment was already hit
            if key[:2] in recent_pairs:
                sc -= REPEAT_W
            for kb in range(int(HIT_MAX)):
                bb = b_next + kb
                T = (bb - b) * beat_s
                r = (te - t) * self.E.TU_S / T
                if not (RATE_MIN <= r <= RATE_MAX):
                    continue
                v = sc - RATE_CHANGE_W * abs(math.log(r / max(rate, 1e-3))) - RATE_ABS_W * abs(math.log(r)) - WAIT_W * kb
                if (bb - bar0) % 4.0 < 0.5:
                    v += DOWNBEAT_BONUS
                if drop_beat is not None and abs(bb - drop_beat) < 0.5:
                    v += DROP_BONUS
                if best is None or v > best["v"]:
                    best = dict(v=v, t=te, b=bb, rate=r, subj=subj, lab=lab, key=key)
        return best

    # ---------------------------------------------------------------- per frame
    def step(self, dt_raw, t, b, bpm, rate, script_pose, drop_beat=None, bar0=0.0):
        E = self.E
        beat_s = 60.0 / bpm
        if self.ship.p is None:
            self.ship.reset(script_pose)
        # region: re-judged every EVENT_EVERY beats
        slot = math.floor(b / EVENT_EVERY)
        if self.region is None or slot > self.region_b0:
            new = self._pick_region(t, b, rate, beat_s)
            if new != self.region:
                pa = _np(E.bodyCalc(new, t)[:3])
                rel = _np(self.ship.p) - pa
                self.theta = math.atan2(rel[2], rel[0])                  # enter the orbit from where we come
                if self.region is not None:
                    trip = float(np.linalg.norm(pa - _np(self.ship.p)))
                    self.transit = dict(b0=b, b1=b + max(TRANSIT_MIN_S, trip / TRANSIT_SPEED) / beat_s)
                self.region = new
                self.region_since = slot
                self.hist = (self.hist + [new])[-4:]
                self.events_b = -1e9
                self.events = []
                self.hit = None
                self.log(f"flight: region {E.NAMES[new]}")
            self.region_b0 = slot
        # cruise angle runs in SONG time
        self.theta += 2.0 * math.pi * dt_raw / (CRUISE_ORBIT_BEATS * beat_s)
        # events + the next hit
        if b - self.events_b >= EVENT_EVERY and self.job is None:
            if self.submit is None:
                self.events = self._events(t, rate, beat_s)
            else:
                self.job = (self.region, self.submit(events_job, (E.__name__, self.region, tuple(self.ship.p), t, rate, beat_s)))
            self.events_b = b
        if self.job is not None and self.job[1].ready():
            reg, fut = self.job
            self.job = None
            try:
                ev = fut.get()
                if reg == self.region:
                    self.events = ev
            except Exception as e:
                self.log(f"flight: event scan failed: {e!r}")
        if self.hit is None or b >= self.hit["b"]:
            if self.hit is not None and b >= self.hit["b"]:
                self.aim_subj = self.hit["subj"]                         # the gimbal stays on what it just hit
            self.hit = self._plan_hit(t, b, rate, beat_s, bar0, drop_beat)
            if self.hit is not None:
                self.n_hits += 1
                self.hist_hits = (self.hist_hits + [self.hit])[-8:]
                # lead: the turn it needs, rounded up to a note value
                u = _unit(_np(E.bodyCalc(self.hit["subj"], t)[:3]) - _np(self.ship.p))
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(u @ _np(self.ship.w))))))
                need = (ang / TURN_DEG_S + TURN_SETTLE_S) / beat_s
                self.hit["lead"] = next((nv for nv in NOTE_VALUES if nv >= need), NOTE_VALUES[-1])
                self.log(f"flight hit {self.n_hits}: {self.hit['lab']} on beat {self.hit['b']:.0f} rate {self.hit['rate']:.2f}")
        # warp: land the hit's time on its beat
        rate_tgt = 1.0
        h = self.hit
        if h is not None and b < h["b"]:
            rate_tgt = min(max((h["t"] - t) * E.TU_S / max((h["b"] - b) * beat_s, 1e-3), RATE_MIN), RATE_MAX)
        # where to fly
        cam_t, pa = self._cruise_point(self.region, t, self.theta)
        subj = self.aim_subj
        if h is not None and b >= h["b"] - h["lead"]:
            subj = h["subj"]
        aim = pa if subj is None else _np(E.bodyCalc(subj, t)[:3])
        target = P.pose_look(tuple(cam_t), tuple(aim), 0.0)
        tr = self.transit
        if tr is not None and b < tr["b1"]:
            T = (tr["b1"] - b) * beat_s
            t_arr = t + T * rate / E.TU_S
            g, _ = self._cruise_point(self.region, t_arr, self.theta + 2.0 * math.pi * T / (CRUISE_ORBIT_BEATS * beat_s))
            h_ = 1e-3
            g2, _ = self._cruise_point(self.region, t_arr + h_ * rate / E.TU_S, self.theta + 2.0 * math.pi * (T + h_) / (CRUISE_ORBIT_BEATS * beat_s))
            vg = (g2 - g) / h_
            lead = (P.pose_look(tuple(g), tuple(aim), 0.0), tuple(vg), T, t_arr)
            pose = self.ship.step(dt_raw, t, rate / E.TU_S, P.pose_look(tuple(self.ship.p), tuple(aim), 0.0), lead)
            return pose, rate_tgt, "transit"
        self.transit = None
        return self.ship.step(dt_raw, t, rate / E.TU_S, target, None, horizon=CRUISE_T), rate_tgt, "cruise"
