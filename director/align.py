"""The alignment-event solver (scope.md 2026-11-09 "DIRECTOR GENERALISED").

Every shot is an alignment seen from a camera this solver places at the event's centre time t_c, which sits on the
note grid (N in {2, 1, 0.5} beats = two 1/4, two 1/8, two 1/16 notes); the world clock is rate-warped so the pass
(first contact -> last contact) fills exactly N beats. The camera is FIXED in world during the shot; the look-at point
follows the background body (occultation) or the row's centroid (row).

OCCULTATION (A in front of B): camera on the line through A and B beyond A, offset sideways by f * (rhoA + rhoB)
  perpendicular to the relative motion (f = 0 central, 0.6 a bite, 1.0 the limbs kiss). B may be a star (transit).
ROW (3 bodies): camera on the plane through them (they project onto one screen line), broadside to the row, rolled so
  the row lies along the frame's long (vertical) axis.
Scores reward: apparent size near TARGET_DEG, size ratio within 1:4, the front body lit from behind/side (crescent or
silhouette over a lit disc), rows evenly spaced, variety (not the same subject twice), drops.
"""
import bisect
import math

import numpy as np

from . import pose as P
from .warp import build_warp, Warp
from . import trains as TR
from . import atlas as AT                    # shadow / ring-shadow metrics, view_lit (RHYTHM D, 2026-11-14)

N_OPTIONS = (2.0, 1.0, 0.5)       # the old fixed list (tests / fallback); the planner uses n_options() since 2026-11-15
N_CANDIDATES = (4.0, 2.0, 1.0, 0.5)   # Fable P1 (2026-11-15): slide lengths in SECONDS -- these beats, kept when the slide lasts
SLIDE_MIN_S, SLIDE_MAX_S = 0.4, 3.2   # ... between these (150 bpm capped every slide at 0.8 s); + 3 beats in a 3/4 song


def n_options(beat_s, song=None):
    """the slide lengths (beats) for this tempo: N_CANDIDATES (+ 3.0 when the song's downbeats are 3 beats apart) whose wall
    length lies in [SLIDE_MIN_S, SLIDE_MAX_S]; longest first."""
    if song is None:
        return N_OPTIONS                                           # no song (classic orrery): the frozen planner stays as it was
    opts = list(N_CANDIDATES)
    dbs = sorted(float(d) for d in (song or {}).get("downbeats", ()) or ())
    if len(dbs) >= 3 and abs(float(np.median(np.diff(dbs))) - 3.0) < 0.25:
        opts.append(3.0)
    keep = sorted((N for N in opts if SLIDE_MIN_S - 1e-9 <= N * beat_s <= SLIDE_MAX_S + 1e-9), reverse=True)
    return tuple(keep) or N_OPTIONS
ENTRY_TRIES = 2
LEAD_S = 3.0
LEAD_S_LOCAL = 1.5               # Fable P3 (2026-11-15): here / chase shots only RE-AIM the camera -- their lead may be this short
LEAD_BEATS_LOCAL_MIN = 2.0       # ... but at least this many beats (song only; the turn-rate vetting still drops whips)
SPEED_FLOOR = 0.25
SPEED_CEIL = 4.0
SUBJECT_MIN_R = 0.0015                       # moons count (user: ring moons are prime targets)
TARGET_DEG = 7.0                             # apparent radius of the bigger body of a pair
ROW_HALF_DEG = 17.0                          # a row spans +-this on the frame's vertical axis (half-FOV 26.6)
OFFSETS = ((0.0, "central"), (0.6, "bite"), (0.9, "kiss"))   # kiss 1.0 -> 0.9 (2026-11-15 review: f = 1 made the pass length 0, never a shot)
PASS_MARGIN = 1.08
ROW_K = 7                                    # rows are searched among the K largest bodies
CAM_MIN_R = 2.0                              # camera never closer than this many radii to the front body
CAM_MIN_R_STAR = 10.0                        # ... a star in front: this many (2026-11-13 user: too close to stars)
SEAT_SAMPLES = 12                            # _here: the seat is checked at this many times from now to the shot's end
KO_R, KO_R_STAR = 2.5, 5.0                   # no seat inside another body's keep-out ball (engine.py KO_R*, same numbers)
E_DT = 2e-4                                  # tu, finite differences for velocities
PAIR_TOP = 36                                # pairs scored in detail per grid time (prefiltered on size / ratio / kind)
HOLE_LENS = 0.7                              # an ephemeris with E.HOLE (binary_hole_music): the hole IN FRONT of a body = the lensing shot
HOLE_SIL = 0.4                               # ... a body in front of the hole (silhouette on the disk / ring)
HOLE_RATIO = 24.0                            # a lensed source may be this much smaller than the shadow (a thin ring is still a ring)
HOLE_ROW = 0.3                               # ... a row through the hole
TRAVEL_LOCAL = 3.0                           # a move up to this many times the current camera distance is free ...
TRAVEL_W = 0.6                               # ... beyond it each extra "local" costs this (user 2026-11-12: stage, don't sweep)
TRAVEL_MAX = 1.6
TURN_W = 0.5                                 # per 90 deg of re-aim beyond the frame (0.25 -> 0.5, 2026-11-12)
VIEW_HALF_DEG = 30.0                         # "on screen": the target within this of the current view direction ...
INFRAME_BONUS = 0.4                          # ... is favoured (user: switch to bodies already visible, no full turns)
HERE_BONUS = 0.45                            # an occultation seen from where the camera already is (the staging shot)
HERE_MIN_SCORE = 0.8                         # inside the short cooldown a from-here event must be at least this good (specks far away wait)
CHASE_BONUS = 0.3                            # the event staged from the MOVING seat on the body the camera rides (user: chase shots)
CHAIN_BONUS = 0.2                            # ... whose back body can be ridden next (sweep -> pass -> sweep)
# STAGED (2026-11-14, binary_hole_music_res): an ephemeris that publishes `occasions(t0, t1)` (closed-form star clock: the
# stars' meetings) gets its lens seats PLANNED -- the camera's clock is set, up to lead_ceil (engine: 10x when the camera is
# loose, 4x glued to a body), so the meeting lands on the bar. User: "the speed-up can pre-plan the star offset to stage".
STAGE_MAX_BEATS = 48.0                       # an occasion may be this many beats of lead away (at lead_ceil)
STAGE_EVENTS = 4                             # the first this many occasions in the horizon are tried ...
STAGE_SLOTS = 4                              # ... at this many entry slots each, from the fastest lead allowed
STAGE_BONUS = 0.5                            # a staged lens seat
HOLE_DOUBLE = 0.8                            # ... with BOTH stars inside DOUBLE_SHADOW of the shadow's apparent radius: the double lens
# MOMENTS + ANCHORS (2026-11-14, director/RHYTHM_SPEC.md B): a shot's sharp moments -- contacts c1..c4, the central pass
# ("mid"; the lens "ring") -- are anchored to the song's drum hits (SongClock snapshot) and the slide's clock runs a
# monotone warp through them (director/warp.py) instead of one constant rate.
ANCHOR_W = 0.6                               # score per unit of anchored weight (hit weight x moment weight)
EDGE_TOL = 0.06                              # beats: a hit this close to b_entry / b_exit lands the slide's first / last contact
ANCHOR_TOL = 0.35                            # beats: a hit may pull a moment this far from where the constant slide puts it
MOMENT_W = {"c1": 1.0, "c2": 0.6, "mid": 1.0, "ring": 1.2, "c3": 0.6, "c4": 1.0,
            "arc": 0.8, "s_in": 0.8, "s_mid": 1.0, "s_out": 0.8}   # arc = a partial lens; s_* = a shadow's touch / peak / leave
DOUBLE_SHADOW = 0.9                          # (the red dwarf's 8 deg tilt puts it a few deg off the line at most meetings: arcs, still lensed)
# ROLL shots (RHYTHM_SPEC C, §7.2-7.4, 2026-11-14): a satellite train's alignments on a drum roll's hits, from a seat on the host
ROLL_SPEED_MAX = 20.0                        # the clock during a roll (the res shader's SPEED_MAX; E.SPEED_MAX caps it per mode)
ROLL_SPREAD = 1.6                            # the warp may run between v / this and v x this round the roll's mean rate v
ROLL_MIN_KEPT = 3                            # a roll keeps at least this many anchors or is no shot
ROLL_PRE_BEATS = 1.0                         # the slide starts this long before the first hit ...
ROLL_POST_BEATS = 1.0                        # ... and ends this long after the last
ROLL_BONUS = 1.8                             # base score; the anchors add ANCHOR_W x hit weight each (as every shot's anchors do);
                                             # 1.0 -> 1.8 (review I1: real snare weights are ~0.5, a 7-hit roll scored 2.85 and lost to every dlens)
ROLL_SET_RATIO = 2.0                         # a host's train = its fastest satellite + those within this ratio of its period
ROLL_HORIZON_BEATS = 48.0                    # rolls starting within this many beats are candidates
DROP_LEAD_BONUS = 0.4                        # a roll that ends in the DROP_LEAD_BEATS before a drop, or lives inside a build
DROP_LEAD_BEATS = 8.0
# EVENT shots (RHYTHM_SPEC D, §7.5): shadows and ring shadows found live with the atlas metrics over the planning horizon
EV_HORIZON_BEATS = 32.0                      # at lead_ceil
EV_DT = 0.005                                # tu, the coarse metric grid (0.3 s at 1x; a moon shadow crossing lasts ~2 s)
EV_FINE = 48                                 # fine samples across a window (+- one coarse step) for the edges and the peak
EV_PAD = 0.25                                # the slide starts / ends this fraction of the window before / after it
EVENT_BASE = {"shadow": 0.6, "ringshad": 0.8}
EV_SHARE_MIN = 0.25                          # the lighting star must give at least this share of the light at the receiver (atlas.light_share)
ARC_F = 1.5                                  # the hole in front: an extra offset beyond the ring zone -> an arc ...
ARC_ZONE = 2.0                               # ... whose pass window is this many ring zones wide
# FORM (RHYTHM_SPEC E / §7.6): a slide may start ON a downbeat (downbeats join the entry slots) ...
DOWNBEAT_BONUS = 0.2
SMOOTH_W = 0.15                              # ... and a warp that lurches (rate_max / rate_min) costs this per e-fold (RHYTHM B)


# IN-FRAME MOMENTS (2026-11-16; measured in scout/extra_anchors.py: a 2 s slide has ~31 hits inside, the shot's own pair
# gives ~3 moments and lands ~1 of them, while ~13 events of OTHER pairs happen in the same frame): the best occultation
# candidates are anchored a second time with those events added as moments. Clock rules unchanged (build_warp decides).
# OFF by default: DIRECTOR_EXTRA_MOMENTS=1 in the renderer's environment (or align.EXTRA_MOMENTS = True) switches it on.
import os as _os
EXTRA_MOMENTS = _os.environ.get("DIRECTOR_EXTRA_MOMENTS", "0") == "1"
EXTRA_TOP = 6                                    # this many of the best occultation candidates get the second pass
EXTRA_CONE_DEG = 24.0                            # the pair inside this of the view axis (the camera looks at the back body)
EXTRA_MIN_DEG = 1.0                              # the bigger body of the extra pair at least this apparent radius
EXTRA_DT_S = 0.01
EXTRA_W = {"x1": 0.6, "xmid": 0.8, "x4": 0.6}    # moment weights (own pair: MOMENT_W), scaled by size up to 3 deg


def _extra_moments(E, bodies, cam, B, t0, t1, own):
    """(name, t, w) for first contact / deepest / last contact of every OTHER pair of `bodies` that overlaps inside the
    frame while the camera stands at `cam` looking at body B, t0..t1 (world tu)."""
    if not hasattr(E, "bodyCalc_np") or B not in bodies or t1 <= t0:
        return []
    hole = _hole(E)
    nt = max(int((t1 - t0) * E.TU_S / EXTRA_DT_S) + 1, 8)
    ts = np.linspace(t0, t1, nt)
    pos = np.stack([np.zeros((nt, 3)) if i == hole else np.asarray(E.bodyCalc_np(i, ts), dtype=float) for i in bodies], axis=1)
    R = np.array([E.bodyRadius(i) for i in bodies])
    D = pos - np.asarray(cam, dtype=float)[None, None, :]
    dist = np.maximum(np.linalg.norm(D, axis=2), 1e-12)
    U = D / dist[..., None]
    rho = np.arctan(R[None] / dist)
    inc = np.einsum("tbk,tk->tb", U, U[:, bodies.index(B)]) > math.cos(math.radians(EXTRA_CONE_DEG))
    iu0, iu1 = np.triu_indices(len(bodies), 1)
    solid = (R[iu0] > 0.0) & (R[iu1] > 0.0)
    sep = np.arccos(np.clip(np.einsum("tpk,tpk->tp", U[:, iu0], U[:, iu1]), -1.0, 1.0))
    g = sep - (rho[:, iu0] + rho[:, iu1])                             # < 0: the two discs overlap
    big = np.degrees(np.maximum(rho[:, iu0], rho[:, iu1]))
    vis = inc[:, iu0] & inc[:, iu1] & (big >= EXTRA_MIN_DEG) & solid[None, :]
    out = []
    for mask, name, sh in (((g[:-1] > 0) & (g[1:] <= 0), "x1", 0), ((g[:-1] <= 0) & (g[1:] > 0), "x4", 0),
                           ((sep[1:-1] <= sep[:-2]) & (sep[1:-1] < sep[2:]) & (g[1:-1] < 0), "xmid", 1)):
        ti, pi = np.nonzero(mask & vis[sh:sh + mask.shape[0]])
        for t_i, p in zip(ti, pi):
            if {bodies[iu0[p]], bodies[iu1[p]]} == set(own):
                continue
            if sh == 0:                                               # linear root of g between the two samples
                g0, g1 = g[t_i, p], g[t_i + 1, p]
                tt = ts[t_i] + (ts[t_i + 1] - ts[t_i]) * (g0 / (g0 - g1) if g0 != g1 else 0.0)
            else:
                tt = ts[t_i + 1]
            out.append((name, float(tt), EXTRA_W[name] * min(big[t_i + sh, p] / 3.0, 1.0)))
    return sorted(out, key=lambda m: m[1])


def _second_pass(E, bodies, short, song, beat_s, best):
    """re-anchor the EXTRA_TOP best occultation candidates with the in-frame events of other pairs as extra moments."""
    for cand in sorted(short, key=lambda c: -c["score"])[:EXTRA_TOP]:
        ext = _extra_moments(E, bodies, cand["pose_args"][1], cand["back"], cand["t0"], cand["t1"], (cand["subject"], cand["back"]))
        if not ext:
            continue
        c2 = {k: v for k, v in cand.items() if k not in ("warp", "anchors", "edge_hits")}
        c2["score"] = cand["_pre"]
        c2["moments"] = tuple(sorted(tuple(cand.get("moments", ())) + tuple(ext), key=lambda m: m[1]))
        _anchor(c2, song, beat_s, E.TU_S)
        if c2["score"] > cand["score"]:
            c2["extra_moments"] = len(ext)
            if best is None or c2["score"] > best["score"]:
                best = c2
    return best


def subject_min(E):
    """the smallest body the director plans with: SUBJECT_MIN_R unless the ephemeris says otherwise (the hole mode's
    BODY_SCALE 0.55 put every moon under the orrery's floor -- no moon shots, no moon trains; found 2026-11-14)."""
    return float(getattr(E, "SUBJECT_MIN_R", SUBJECT_MIN_R))


def _ko(E, i):
    return KO_R_STAR if i < E.B_PL else KO_R


def _positions(E, bodies, t):
    pos = np.array([E.bodyCalc(i, t)[:3] for i in bodies])
    return pos


_PAT = {}


def _positions_at(E, bodies, ts):
    """positions (len(ts), len(bodies), 3) of the bodies at the times ts. 2026-11-16 FAST PLAN: one array call per body
    (E.bodyCalc_np) and remembered -- the candidates of one plan ask for the same times again and again."""
    key = (id(E), tuple(bodies), tuple(float(t) for t in ts))
    P = _PAT.get(key)
    if P is None:
        if hasattr(E, "bodyCalc_np"):
            P = np.stack([E.bodyCalc_np(i, np.asarray(ts, dtype=float)) for i in bodies], axis=1)
        else:
            P = np.array([[E.bodyCalc(i, t)[:3] for i in bodies] for t in ts])
        if len(_PAT) > 256:
            _PAT.clear()
        _PAT[key] = P
    return P


def _hole(E):
    return getattr(E, "HOLE", None)


def _star_of(E, i):
    h = _hole(E)
    if h is not None and i > h:                                      # a COUNTERPOINT seat: its star
        return i - h - 1
    """index of the star lighting body i (its host system's star; stars light themselves -> the other star)."""
    if i == _hole(E):
        return -1
    if i < E.B_PL:
        return 1 - i if E.N_STAR > 1 else i
    if i < E.B_MO:
        return E.PL_HOST[i - E.B_PL]
    if i < E.B_TR:
        return E.PL_HOST[E.MO_HOST[i - E.B_MO]]
    return E.PL_HOST[E.TR_HOST[i - E.B_TR]]


CAND_LOG = None                 # scout/candidates.py: a list -> plan_shot appends EVERY candidate it compares (training data)


def _seen(cand):
    if CAND_LOG is not None:
        CAND_LOG.append(cand)
    return True


def plan_shot(E, t_now, b_now, bpm, base_speed=1.0, last_subject=None, drop_beat=None, history=(),
              cam=None, view=None, d_now=None, travel_relax=1.0, local_only=False, chase=None, lead_ceil=SPEED_CEIL,
              song=None, chain_lead=None):
    """cam / view / d_now = where the camera is now (world); travel_relax 0..1 scales the travel cost away (1 = free);
    local_only = inside the short cooldown: only events seen from here (the camera stays) may be planned."""
    beat_s = 60.0 / max(bpm, 40.0)
    lead_beats = max(4.0, LEAD_S / beat_s)
    lead_ceil = lead_ceil * LEAD_HEADROOM          # the engine's lead ramps need cruise above the mean (2026-11-15)
    bodies = [i for i in E.visible_bodies() if E.bodyRadius(i) >= subject_min(E)]
    if _hole(E) is not None:
        bodies.append(_hole(E))
    bodies += [i for i in getattr(E, "SEATS", ()) if i not in bodies]   # COUNTERPOINT seats (radius 0): chase seats only
    if len(bodies) < 2:
        return None
    n = len(bodies)
    R = np.array([E.bodyRadius(i) for i in bodies])
    stars = [bodies.index(_star_of(E, i)) if _star_of(E, i) in bodies else -1 for i in bodies]
    tan_t = math.tan(math.radians(TARGET_DEG))
    best = None
    trav0 = (np.array(cam, dtype=float), np.array(view, dtype=float), float(d_now), 1.0 - float(travel_relax)) \
        if cam is not None and view is not None and d_now else None
    if song is not None and song.get("drops"):                      # RHYTHM E: the song's drops join u_ms_drop_in's
        drop_beat = tuple(sorted(({drop_beat} if drop_beat is not None else set()) | {float(d) for d in song["drops"]}))
    if not local_only:                                                # STAGED: the star clock's occasions, clock set to land them
        for cand in _staged(E, bodies, R, tan_t, t_now, b_now, beat_s, lead_beats, lead_ceil, last_subject, drop_beat, history,
                            song=song):
            if song is not None:
                _anchor(cand, song, beat_s, E.TU_S)
            if trav0 is not None:
                cand["score"] += _travel_cost(trav0, cand)
            if _seen(cand) and (best is None or cand["score"] > best["score"]):
                best = cand
    if not local_only:                                                # EVENT shots: shadows / ring shadows in the horizon
        for cand in _events(E, bodies, R, tan_t, t_now, b_now, beat_s, lead_beats, lead_ceil, last_subject, drop_beat, history,
                            song=song):
            if song is not None:
                _anchor(cand, song, beat_s, E.TU_S)
            if trav0 is not None:
                cand["score"] += _travel_cost(trav0, cand)
            if _seen(cand) and (best is None or cand["score"] > best["score"]):
                best = cand
    if song is not None and song.get("rolls"):                      # ROLL shots: a satellite train on a drum roll (the song schedules
        # these, not the camera's place: they run inside the cooldown too -- review I1)
        for cand in _rolls(E, bodies, R, t_now, b_now, beat_s, lead_beats, lead_ceil, song,
                           None if cam is None else np.array(cam, dtype=float), last_subject, history):
            if trav0 is not None:
                cand["score"] += _travel_cost(trav0, cand)
            if _seen(cand) and (best is None or cand["score"] > best["score"]):
                best = cand
    lead_local = max(LEAD_BEATS_LOCAL_MIN, LEAD_S_LOCAL / beat_s) if song is not None else lead_beats
    if chain_lead is not None and song is not None:                 # CHAIN (2026-11-16): planned ahead from a shot's exit -- a shot seen
        lead_local = float(chain_lead)                              # from that seat only needs the camera turned onto it
    short = []                                                        # occultation candidates for the in-frame second pass

    def grid_slots(N):
        long_ = [(sl, False) for sl in _entry_slots(b_now, lead_beats, N, song)]
        short = [(sl, True) for sl in _entry_slots(b_now, lead_local, N, song) if sl[0] < b_now + lead_beats - 1e-9] \
            if lead_local < lead_beats else []
        return long_ + short
    for N, ((b_entry, on_db), local_lead), m in ((N, sl, m) for N in n_options(beat_s, song) for sl in grid_slots(N)
                                                 for m in GRID_RATES):
        if True:
            b_center = b_entry + N / 2.0
            b_exit = b_entry + N
            t_c = t_now + (b_center - b_now) * beat_s * base_speed * m / E.TU_S   # m: the clock line the event sits on
            if t_c <= t_now:
                continue
            Pm, Pp = _positions(E, bodies, t_c - E_DT), _positions(E, bodies, t_c + E_DT)
            Pc = 0.5 * (Pm + Pp)
            V = (Pp - Pm) / (2.0 * E_DT)
            common = dict(N=N, b_entry=b_entry, b_center=b_center, b_exit=b_exit, t_c=t_c, beat_s=beat_s, local_lead=local_lead)
            if chain_lead is not None and local_lead:
                common["lead_min_s"] = float(chain_lead) * beat_s
            trav = (np.array(cam, dtype=float), np.array(view, dtype=float), float(d_now), 1.0 - float(travel_relax)) \
                if cam is not None and view is not None and d_now else None
            if local_only and trav is None:
                return None
            moving_ok = not local_only and not local_lead                 # a short (re-aim) lead: here / chase only
            cands = [] if not moving_ok else list(_occultations(E, bodies, Pc, V, R, stars, tan_t, t_now, b_now, common, last_subject, drop_beat, history))
            if moving_ok:
                cands += list(_rows(E, bodies, Pc, V, R, t_now, b_now, common, last_subject, drop_beat, history))
            if trav is not None:
                n_line = len(cands)
                cands += list(_here(E, bodies, Pc, V, R, trav[0], tan_t, t_now, b_now, common, drop_beat, history))
                if chase is not None and chase[0] in bodies:        # the seat moves with body X: camera = X(t) + offset
                    ix = bodies.index(chase[0])
                    camc = Pc[ix] + np.array(chase[1], dtype=float)
                    cands += list(_here(E, bodies, Pc, V, R, camc, tan_t, t_now, b_now, common, drop_beat, history,
                                        cam_vel=V[ix], chase=chase))
                for cand in cands:
                    cand["score"] += _travel_cost(trav, cand)            # here/chase: no travel, only the in-frame term
            for cand in cands:
                if on_db:
                    cand["score"] += DOWNBEAT_BONUS                      # RHYTHM E: the slide starts on the bar
                    cand["downbeat"] = True
                if song is not None:
                    cand["_pre"] = cand["score"]
                    _anchor(cand, song, beat_s, E.TU_S)                # RHYTHM: moments onto the song's hits
                    if EXTRA_MOMENTS and cand.get("kind") == "occult":
                        short.append(cand)
                if local_only and cand["score"] < HERE_MIN_SCORE:
                    continue
                if _seen(cand) and (best is None or cand["score"] > best["score"]):
                    best = cand
    if EXTRA_MOMENTS and short and song is not None:
        best = _second_pass(E, bodies, short, song, beat_s, best)
    return best


def _travel_cost(trav, cand):
    """<= 0: how far the camera must go for this shot, in units of the current distance (free inside TRAVEL_LOCAL), plus the
    re-aim. Scaled by (1 - travel_relax): after two bars without a shot a sweep costs nothing."""
    cam0, view0, d0, w = trav
    cam1 = np.array(cand.get("cam", cand["pose_args"][1]))
    dist = np.linalg.norm(cam1 - cam0) / max(d0 * TRAVEL_LOCAL, 1e-6)
    cost = TRAVEL_W * max(dist - 1.0, 0.0)
    bonus = 0.0
    tgt = cand.get("aim")
    if tgt is not None:
        v1 = _unit(np.array(tgt) - cam0)                                 # where the target is NOW, from the current seat
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(view0, v1))))))
        if ang <= VIEW_HALF_DEG:
            bonus = INFRAME_BONUS                                        # already on screen: not scaled away by relax
        else:
            cost += TURN_W * (ang - VIEW_HALF_DEG) / 90.0
    return bonus - min(cost, TRAVEL_MAX) * w


def _here(E, bodies, Pc, V, R, cam, tan_t, t_now, b_now, c, drop_beat, history=(), cam_vel=None, chase=None):
    """occultations as seen from where the camera IS: two bodies whose apparent paths cross from here, around the grid
    time; the camera stays put and only re-aims (the staging shot, user 2026-11-12)."""
    TU_S_OF[0] = E.TU_S
    hole = _hole(E)
    n = len(bodies)
    D = Pc - cam[None, :]
    L = np.linalg.norm(D, axis=1)
    U = D / np.maximum(L, 1e-9)[:, None]
    rho = np.arctan2(R, np.maximum(L, 1e-9))
    # apparent angular velocity of each body from here (the perpendicular part of V over the distance)
    Vr = V if cam_vel is None else V - np.asarray(cam_vel, dtype=float)[None, :]      # relative to a moving seat
    Wv = (Vr - np.sum(Vr * U, axis=1, keepdims=True) * U) / np.maximum(L, 1e-9)[:, None]
    kind = "chase" if chase is not None else "here"
    on_seat = chase is not None and chase[0] in getattr(E, "SEATS", ())    # riding a COUNTERPOINT: on the hole's line by design
    out = []
    # 2026-11-13: the seat is not placed by the solver, so check it: no body inside its keep-out ball at the grid time,
    # and the front body no nearer than CAM_MIN_R (a star: CAM_MIN_R_STAR) -- a white dwarf passed a chase seat at 2.5 R
    hole_ = _hole(E)
    for k in range(n):
        if bodies[k] != hole_ and L[k] < R[k] * _ko(E, bodies[k]):
            return out
    # 2026-11-16 FAST PAIRS: the pairs that can pass the tests below are found in ONE array step (front body nearer, both
    # real bodies, separation within 4 bands -- with a hair of slack, so the exact scalar tests below still decide)
    cosm = np.clip(U @ U.T, -1.0, 1.0)
    bandm = (rho[:, None] + rho[None, :]) * PASS_MARGIN
    if hole is not None and hole in bodies:
        bandm[bodies.index(hole), :] = np.maximum(3.0 * rho, math.radians(1.0)) * PASS_MARGIN
    okm = (L[:, None] < L[None, :]) & (R[:, None] > 0.0) & (R[None, :] > 0.0) & (np.arccos(cosm) <= 4.0 * bandm * (1.0 + 1e-6) + 1e-9)
    near = [np.nonzero(okm[a])[0].tolist() for a in range(n)]
    for a in range(n):
        for b in near[a]:
            if a == b or L[a] >= L[b]:                                   # a = the nearer (front) body
                continue
            A, B = bodies[a], bodies[b]
            if R[a] <= 0.0 or R[b] <= 0.0:                               # seats are never a pair member
                continue
            if B == hole:                                                # the hole behind a body from here is a silhouette: fine
                pass
            if A == hole and hole is not None and not on_seat:
                continue                                                 # lensing from here = the camera would be on the hole's line; the line shots do that
            if A != hole and L[a] < R[a] * (CAM_MIN_R_STAR if A < E.B_PL else CAM_MIN_R):
                continue
            cosang = float(np.dot(U[a], U[b]))
            sep = math.acos(max(-1.0, min(1.0, cosang)))
            band = (rho[a] + rho[b]) * PASS_MARGIN
            if A == hole:                                                # from a seat: the ring / arcs live within a few source radii
                band = max(3.0 * rho[b], math.radians(1.0)) * PASS_MARGIN
            if sep > 4.0 * band:
                continue
            # relative apparent motion: project onto the tangent plane at U[a]
            w = Wv[a] - Wv[b]
            rate = float(np.linalg.norm(w))
            if rate < 1e-6:
                continue
            # separation vector (small-angle, in the tangent plane) and the time of closest approach relative to t_c
            svec = U[b] - U[a] * cosang
            svec = svec * (sep / max(np.linalg.norm(svec), 1e-12))
            dt_min = -float(np.dot(svec, w)) / (rate * rate)
            smin2 = max(sep * sep - (float(np.dot(svec, w)) / rate) ** 2, 0.0)
            zone = band * (ARC_ZONE if A == hole else 1.0)                 # RHYTHM D: from a seat, a miss beyond the ring zone is an arc
            if smin2 >= zone * zone:
                continue
            arc = A == hole and smin2 >= band * band
            half = math.sqrt((zone if arc else band) ** 2 - smin2) / rate   # a ring pass keeps the ring-zone window (review I4)
            t_min = c["t_c"] + dt_min
            if t_min - half <= t_now + c.get("lead_min_s", LEAD_S_LOCAL if c.get("local_lead") else LEAD_S) / E.TU_S * 0.5:
                continue
            sp = _speeds_ok(t_min - half, t_min + half, t_now, b_now, c)
            if sp is None:
                continue
            slide_speed, lead_speed = sp
            sizeq = min(math.degrees(max(rho[a], rho[b])), TARGET_DEG) / TARGET_DEG
            ratio = rho[a] / max(rho[b], 1e-9)
            if B != hole and not (0.1 < ratio < (HOLE_RATIO if A == hole else 10.0)):
                continue
            if sizeq < 0.25:                                              # two specks crossing far away: not a shot
                continue
            sc = 1.3 * sizeq - 0.4 * abs(math.log(max(ratio, 1e-9), 4.0)) + HERE_BONUS
            sc += _common_score(slide_speed, lead_speed, c["N"], drop_beat, c["b_center"], *_walls(c, b_now))
            sc += 0.35 if B < E.B_PL else 0.0
            sc += HOLE_SIL if B == hole else (HOLE_LENS if A == hole else 0.0)
            if chase is not None:
                sc += CHASE_BONUS + (CHAIN_BONUS if B != hole else 0.0)
            sc += _variety(history, kind, A, B)
            camT = tuple(float(x) for x in cam)
            moments = _moments(t_min - half, t_min + half, t_min, math.sqrt(smin2), abs(rho[a] - rho[b]), rate,
                               A == hole, smin2 < (0.1 * band) ** 2, arc=arc)
            out.append(dict(
                kind=kind, name=f"{kind}:{E.NAMES[A]}/{E.NAMES[B]}{'/arc' if arc else ''}/N{c['N']:g}", subject=A, back=B,
                N=c["N"], b_entry=c["b_entry"], b_center=c["b_center"], b_exit=c["b_exit"],
                t0=t_min - half, t1=t_min + half, moments=moments,
                lead_speed=lead_speed, slide_speed=slide_speed, score=sc, cam=camT, aim=tuple(float(x) for x in Pc[b]),
                pose_args=("chase", chase[0], tuple(chase[1]), B) if chase is not None else ("occult", camT, B, 0.0)))
    if not out:                                                      # 2026-11-16 LAZY SEAT: nothing to film from here -> the seat
        return out                                                   # needs no checking (same result: the check only ever empties `out`)
    # ... and over the whole lead + shot: bodies move into a fixed seat, and a chase seat (fixed world offset from a body)
    # swings round with it -- riding tide, the seat passed the white dwarf at 2 R mid-lead (2026-11-13 replay)
    t_end = c["t_c"] + c["N"] * c["beat_s"] * SPEED_CEIL / E.TU_S
    off = np.asarray(chase[1], dtype=float) if chase is not None else None
    tss = [t_now + (t_end - t_now) * j / SEAT_SAMPLES for j in range(1, SEAT_SAMPLES + 1)]
    Pss = _positions_at(E, bodies, tss)
    Pch = None if chase is None else _positions_at(E, (chase[0],), tss)[:, 0, :]
    kov = np.array([R[k] * _ko(E, bodies[k]) for k in range(n)])
    chk = np.array([bodies[k] != hole_ and bodies[k] != (chase[0] if chase is not None else None) for k in range(n)])
    for j in range(SEAT_SAMPLES):
        Ps = Pss[j]
        seat = cam if chase is None else Pch[j] + off
        dk = np.linalg.norm(Ps - seat[None, :], axis=1)
        if bool(np.any(chk & (dk < kov))):
            return []
    return out


def _walls(c, b_now):
    """(lead, slide) wall seconds of candidate c."""
    return (c["b_entry"] - b_now) * c["beat_s"], c["N"] * c["beat_s"]


def _speeds_ok(t0, t1, t_now, b_now, c, base_speed=1.0):
    if t0 <= t_now:
        return None
    slide = (t1 - t0) * 1.0
    N = c["N"]
    slide_speed = slide * TU_S_OF[0] / (N * c["beat_s"])
    lead_speed = (t0 - t_now) * TU_S_OF[0] / ((c["b_entry"] - b_now) * c["beat_s"])
    if not (SPEED_FLOOR <= slide_speed <= SPEED_CEIL and SPEED_FLOOR <= lead_speed <= c.get("lead_ceil", SPEED_CEIL)):
        return None
    if lead_cruise(lead_speed, (c["b_entry"] - b_now) * c["beat_s"], slide_speed) < SPEED_FLOOR:
        return None                                   # the engine's cruise would sit under the floor (lands early, crawls)
    return slide_speed, lead_speed


TU_S_OF = [60.0]                              # set from the ephemeris on first use (plan_shot callers share one E)


def _variety(history, kind, subject, back):
    """repeats cost: same back body / same kind as the last shots (history = newest last, (kind, subject, back))."""
    sc = 0.0
    for age, (k0, s0, b0) in enumerate(reversed(history[-4:])):          # age 0 = the last shot
        w = (1.0, 0.6, 0.35, 0.2)[age]
        if subject == s0:
            sc -= 0.9 * w
        if back == b0:
            sc -= 0.5 * w
    if len(history) >= 3 and all(h[0] == kind for h in history[-3:]):
        sc -= 0.6
    return sc


def _near_drop(drop_beat, b_center):
    """distance (beats) to the nearest drop: `drop_beat` = None, a float (u_ms_drop_in) or a tuple of raw beats (+ the song's drops)."""
    if drop_beat is None:
        return float("inf")
    if isinstance(drop_beat, (tuple, list)):
        return min((abs(b_center - d) for d in drop_beat), default=float("inf"))
    return abs(b_center - drop_beat)


ROLL_JERK = 4.0           # 2026-11-15 (user: fast triplet rolls look rough): rolls' own warp see-saw limit (slides: WARP_JERK 1.5);
                          # measured before: a roll swung 7.3 -> 13 -> 8.4x, 9 reversals in 2 s, 15 % in one frame
GRID_RATES = (1.0, 2.0, 3.0)  # 2026-11-15 review (step 4): grid events are also searched where a 2x / 3x clock would be at the slide's
                          # centre, not only 1x -- on the 1x line lead = 1 + (N/2)(1 - slide)/L, so a fast slide FORCED a crawl
LEAD_HEADROOM = 0.8       # 2026-11-15: a lead's MEAN rate stays under this share of its ceiling (engine ramp-cruise-ramp)
LOITER_V = 0.6            # 2026-11-15 (user: "it abuses going ultra slow ... penalise loitering"): clock rates below this count
LOITER_GRACE_S = 2.0      # as slow time; this much slow wall time per shot is free (a short breather) ...
LOITER_W = 0.3            # ... each further second costs this much score at the floor (SPEED_FLOOR), scaled by log depth


def _loiter(speed, wall_s):
    """slow-time weight of `wall_s` seconds at `speed`: wall_s x depth, depth 0 at LOITER_V .. 1 at SPEED_FLOOR."""
    if speed >= LOITER_V or wall_s <= 0.0:
        return 0.0
    return wall_s * min(math.log(LOITER_V / max(speed, 1e-6)) / math.log(LOITER_V / SPEED_FLOOR), 1.0)


LEAD_RAMP, LEAD_RAMP_S = 0.25, 1.2   # MIRROR of engine.LEAD_RAMP / LEAD_RAMP_S (the engine's ramp-cruise-ramp lead)


def lead_cruise(lead_mean, lead_s, v_end, v0=1.0):
    """the cruise the engine's lead will fly for a planned MEAN lead rate: the ramps from v0 (a rest runs ~1x) and into
    the slide's entry rate v_end take their share a of the lead at their average speed (review P4, 2026-11-15: a 0.85x
    mean into a 16.7x roll cruised at the 0.25x floor for 17 s -- the planner only saw the mean)."""
    a = min(LEAD_RAMP, LEAD_RAMP_S / max(lead_s, 1e-3), 0.5)
    return (lead_mean - a * 0.5 * (v0 + v_end)) / (1.0 - a)


def loiter_cost(lead_speed, lead_s, slide_speed, slide_s):
    """score cost of a shot's slow time (lead + slide) beyond LOITER_GRACE_S."""
    return LOITER_W * max(_loiter(lead_speed, lead_s) + _loiter(slide_speed, slide_s) - LOITER_GRACE_S, 0.0)


def _common_score(slide_speed, lead_speed, N, drop_beat, b_center, lead_s=0.0, slide_s=0.0):
    # slow motion is welcome (0.25x of a fast inner transit is beautiful), fast-forward less so
    pen = (0.25 if slide_speed < 1.0 else 0.6) * abs(math.log(slide_speed))
    sc = -pen - 0.35 * abs(math.log(lead_speed)) - 0.3 * abs(math.log(slide_speed / lead_speed))
    sc += 0.25 if N == 1.0 else (0.3 if N >= 2.0 else 0.0)                 # a pass you can watch beats a flicker (2, 3, 4: Fable P1)
    if _near_drop(drop_beat, b_center) < 1.5:
        sc += 0.6 + (0.4 if N <= 1.0 else 0.0)
    return sc - loiter_cost(lead_cruise(lead_speed, lead_s, slide_speed), lead_s, slide_speed, slide_s)


def _entry_slots(b_now, lead_beats, N, song):
    """[(b_entry, on_downbeat)]: the N/2 grid's first ENTRY_TRIES slots from the lead, plus the song's first ENTRY_TRIES
    downbeats at or after the lead (a grid slot on a downbeat is marked, not doubled). RHYTHM E: slides may start on a bar."""
    grid = N / 2.0
    first = math.ceil((b_now + lead_beats) / grid) * grid
    slots = [[first + j * grid, False] for j in range(ENTRY_TRIES)]
    for db in _downbeats_in(song, b_now + lead_beats, float("inf"))[:ENTRY_TRIES]:
        for sl in slots:
            if abs(sl[0] - db) < 1e-9:
                sl[1] = True
                break
        else:
            slots.append([float(db), True])
    return [(b, db) for b, db in slots]


def _downbeats_in(song, b_lo, b_hi):
    if not song or not song.get("downbeats"):
        return []
    return sorted(float(b) for b in song["downbeats"] if b_lo - 1e-9 <= b <= b_hi + 1e-9)


def _occultations(E, bodies, Pc, V, R, stars, tan_t, t_now, b_now, c, last_subject, drop_beat, history=()):
    TU_S_OF[0] = E.TU_S
    n = len(bodies)
    out = []
    # pair geometry, vectorised: A (front, rows) x B (back, cols)
    D = Pc[:, None, :] - Pc[None, :, :]                              # A - B
    L = np.linalg.norm(D, axis=2) + np.eye(n)                        # |AB| (diag padded)
    U = D / L[:, :, None]                                            # unit B -> A
    RA, RB = R[:, None], R[None, :]
    isstar_ = np.array([i < E.B_PL for i in bodies])
    camin = np.where(isstar_, CAM_MIN_R_STAR, CAM_MIN_R)[:, None]
    dA = np.maximum.reduce([RA / tan_t * np.ones_like(L), RB / tan_t - L, camin * RA * np.ones_like(L)])
    dA = np.maximum(dA, 1e-6)                                        # (a radius-0 seat as A: no division by zero)
    rhoA = np.arctan2(RA, dA)
    rhoB = np.arctan2(RB, dA + L)
    ratio = rhoA / np.maximum(rhoB, 1e-9)
    # relative angular rate at alignment: transverse velocities over distances from the camera
    VA, VB = V[:, None, :], V[None, :, :]
    def perp(X):
        return X - np.sum(X * U, axis=2, keepdims=True) * U
    W = perp(VA) / dA[:, :, None] - perp(VB) / (dA + L)[:, :, None]
    rate = np.linalg.norm(W, axis=2)
    sizeq = np.minimum(np.degrees(np.maximum(rhoA, rhoB)), TARGET_DEG) / TARGET_DEG
    hole = _hole(E)
    ishole = np.array([i == hole for i in bodies])
    okpair = (ratio > 0.25) & (ratio < 4.0) & (rate > 1e-6) & ~np.eye(n, dtype=bool)
    if hole is not None:                                             # the hole in front: a much smaller source still rings
        okpair |= ishole[:, None] & (ratio < HOLE_RATIO) & (rate > 1e-6) & ~np.eye(n, dtype=bool)
    solid = R > 0.0                                                  # counterpoint seats (radius 0) are never a pair member
    okpair &= solid[:, None] & solid[None, :]
    # prefilter: a cheap vectorised score, the detailed loop only sees the top PAIR_TOP pairs
    isstar = np.array([i < E.B_PL for i in bodies])
    pre = (1.3 * sizeq - 0.6 * np.abs(np.log(np.maximum(ratio, 1e-9)) / math.log(4.0)) + 0.35 * isstar[None, :]
           + HOLE_SIL * ishole[None, :] + HOLE_LENS * ishole[:, None])
    pre = np.where(okpair, pre, -1e9)
    flat = np.argsort(pre, axis=None)[::-1][:PAIR_TOP]
    pairs = [(int(k // n), int(k % n)) for k in flat if pre.flat[k] > -1e8]
    for a, b in pairs:
            A, B = bodies[a], bodies[b]
            u = U[a, b]
            cam0 = Pc[a] + dA[a, b] * u
            w = W[a, b]
            wn = w / rate[a, b]
            e = np.cross(u, wn)
            if np.linalg.norm(e) < 1e-6:
                continue
            e /= np.linalg.norm(e)
            band = rhoA[a, b] + rhoB[a, b]
            if A == hole:                                            # the ring / arcs live within a few source radii of exact alignment
                band = max(3.0 * rhoB[a, b], math.radians(1.0))
            # light on the front body
            si = stars[a]
            lit = 0.0
            if si >= 0 and si != a:
                lit = float(np.dot(_unit(Pc[si] - Pc[a]), _unit(cam0 - Pc[a])))
            offsets = OFFSETS + (((ARC_F, "arc"),) if A == hole else ())      # RHYTHM D: a partial lens beyond the ring zone
            for f, oname in offsets:
                zone = band * (ARC_ZONE if oname == "arc" else 1.0)
                chord = 2.0 * zone * math.sqrt(max(1.0 - (f * band / zone) ** 2, 0.0)) * PASS_MARGIN
                if chord < 1e-6:
                    continue
                half = 0.5 * chord / rate[a, b]
                sp = _speeds_ok(c["t_c"] - half, c["t_c"] + half, t_now, b_now, c)
                if sp is None:
                    continue
                slide_speed, lead_speed = sp
                cam = cam0 + e * (f * band * dA[a, b])
                # another body in front of the pair line?
                blocked = _blocked(E, bodies, Pc, R, cam, -u, dA[a, b] + L[a, b], (A, B), 0.5 * RA[a, 0])
                if blocked or (A == hole and dA[a, b] < E.HOLE_CAM_MIN):
                    continue
                sc = 1.3 * sizeq[a, b] - 0.6 * abs(math.log(ratio[a, b], 4.0)) * (0.25 if A == hole else 1.0)
                sc += HOLE_LENS if A == hole else (HOLE_SIL if B == hole else 0.0)
                sc += 0.5 * (0.5 - 0.5 * lit)                              # backlit / crescent front body
                sc += _common_score(slide_speed, lead_speed, c["N"], drop_beat, c["b_center"], *_walls(c, b_now))
                sc += 0.35 if B < E.B_PL else 0.0                            # a transit across a star reads best
                sc += 0.25 if (B >= E.B_PL and B < E.B_MO and E.bodyRadius(B) > 0.006) else 0.0
                sc += 0.15 if oname == "central" else (0.1 if oname == "bite" else 0.0)
                sc -= 0.3 if (A >= E.B_MO and A != hole) else 0.0             # moons: a little rarer as the front body
                sc += _variety(history, "occult", A, B)
                camT = tuple(float(x) for x in cam)
                moments = _moments(c["t_c"] - half, c["t_c"] + half, c["t_c"], f * band, abs(rhoA[a, b] - rhoB[a, b]),
                                   rate[a, b], A == hole, f == 0.0, arc=(oname == "arc"))
                out.append(dict(
                    kind="occult", name=f"{E.NAMES[A]}/{E.NAMES[B]}/{oname}/N{c['N']:g}", subject=A, back=B,
                    N=c["N"], b_entry=c["b_entry"], b_center=c["b_center"], b_exit=c["b_exit"],
                    t0=c["t_c"] - half, t1=c["t_c"] + half, moments=moments,
                    lead_speed=lead_speed, slide_speed=slide_speed, score=sc, aim=tuple(float(x) for x in Pc[b]),
                    pose_args=("occult", camT, B, 0.0)))
    return out


def _staged(E, bodies, R, tan_t, t_now, b_now, beat_s, lead_beats, lead_ceil, last_subject, drop_beat, history=(), song=None):
    """lens seats at the ephemeris' published occasions (the stars' meetings): for each, entry slots from the fastest lead
    allowed (lead_ceil) outward; the seat geometry is the ordinary hole-in-front occultation at the meeting time, scored
    with STAGE_BONUS, and HOLE_DOUBLE when both stars sit within DOUBLE_DEG of the hole's line from the seat."""
    occ = getattr(E, "occasions", None)
    hole = _hole(E)
    if occ is None or hole is None:
        return []
    TU_S_OF[0] = E.TU_S
    t_min = t_now + lead_beats * beat_s * SPEED_FLOOR / E.TU_S
    horizon = t_now + STAGE_MAX_BEATS * beat_s * lead_ceil / E.TU_S
    try:
        evs = [e for e in occ(t_min, horizon) if e.get("kind") == "meet"][:STAGE_EVENTS]
    except Exception:
        return []
    if not evs:
        return []
    small = [i for i in bodies if i < E.B_PL or i == hole]           # stars + hole: planets do not block a seat 0.4 out
    idx = [bodies.index(i) for i in small]
    Rs = R[idx]
    stars_s = [small.index(_star_of(E, i)) if _star_of(E, i) in small else -1 for i in small]
    ih = small.index(hole)
    out = []
    for ev in evs:
        t_c = ev["t"]
        Pm, Pp = _positions(E, small, t_c - E_DT), _positions(E, small, t_c + E_DT)
        Pc = 0.5 * (Pm + Pp)
        V = (Pp - Pm) / (2.0 * E_DT)
        wall = (t_c - t_now) * E.TU_S                                  # seconds to the meeting at 1x
        for N in n_options(beat_s, song):
            grid = N / 2.0
            b_entry_min = max(b_now + lead_beats, b_now + wall / (lead_ceil * beat_s))
            b_entry_max = b_now + wall / (LOITER_V * beat_s)     # 2026-11-15: no crawl to a meeting (was SPEED_FLOOR: 17 s at 0.25x)
            first = math.ceil(b_entry_min / grid) * grid
            slots = [(first + j * grid, False) for j in range(STAGE_SLOTS) if first + j * grid <= b_entry_max]
            slots += [(db, True) for db in _downbeats_in(song, b_entry_min, b_entry_max)[:STAGE_SLOTS]
                      if all(abs(db - b) > 1e-9 for b, _ in slots)]
            for b_entry, on_db in slots:
                c = dict(N=N, b_entry=b_entry, b_center=b_entry + N / 2.0, b_exit=b_entry + N, t_c=t_c, beat_s=beat_s,
                         lead_ceil=lead_ceil)
                for cand in _occultations(E, small, Pc, V, Rs, stars_s, tan_t, t_now, b_now, c, last_subject, drop_beat, history):
                    if cand["subject"] != hole:
                        continue
                    if on_db:
                        cand["score"] += DOWNBEAT_BONUS
                        cand["downbeat"] = True
                    camv = np.array(cand["pose_args"][1], dtype=float)
                    uh = _unit(Pc[ih] - camv)
                    angs = [math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(uh, _unit(Pc[k] - camv)))))))
                            for k in range(len(small)) if k != ih]
                    rho_h = math.degrees(math.atan2(Rs[ih], np.linalg.norm(Pc[ih] - camv)))     # the shadow's apparent radius
                    double = bool(angs) and all(a < DOUBLE_SHADOW * rho_h for a in angs)
                    # a staged lead is MEANT to run fast (the camera is loose, the ceiling said so): refund _common_score's
                    # lead-speed terms, keep the slide's own
                    ls, ss = cand["lead_speed"], cand["slide_speed"]
                    if ls >= 1.0:                                     # 2026-11-15: only a FAST lead is refunded (slow ones paid nothing)
                        cand["score"] += 0.35 * abs(math.log(ls)) + 0.3 * abs(math.log(ss / ls)) - 0.3 * abs(math.log(ss))
                    cand["score"] += STAGE_BONUS + (HOLE_DOUBLE if double else 0.0)
                    cand["staged"] = True                                 # kind stays "occult": variety / chain rules apply as usual
                    cand["name"] = ("dlens:" if double else "stage:") + cand["name"]
                    cand["stage_t"] = float(t_c)
                    cand["stage_lon"] = float(ev.get("lon", 0.0))
                    out.append(cand)
    return out


def _seat_clear(E, bodies, R, t_now, t_end, seat_fn, host):
    """no visible body (but the host itself) inside its keep-out ball at the moving seat, at SEAT_SAMPLES times to t_end."""
    hole = _hole(E)
    tss = [t_now + (t_end - t_now) * j / SEAT_SAMPLES for j in range(SEAT_SAMPLES + 1)]
    Pss = _positions_at(E, bodies, tss)
    for j in range(SEAT_SAMPLES + 1):
        ts = tss[j]
        seat = np.asarray(seat_fn(ts), dtype=float)
        Ps = Pss[j]
        dk = np.linalg.norm(Ps - seat[None, :], axis=1)
        for k in range(len(bodies)):
            if bodies[k] == host or R[k] <= 0.0:
                continue
            lim = E.HOLE_CAM_MIN if bodies[k] == hole else R[k] * _ko(E, bodies[k])
            if dk[k] < lim:
                return False
    return True


def _roll_sets(E, bodies):
    """(host, [sats]) sets: every satellite alone, and per host its fastest one with all within ROLL_SET_RATIO of its period."""
    hosts = sorted({E.host_of(i) for i in bodies if E.host_of(i) >= 0})
    out = []
    for h in hosts:
        sats = [i for i in E.satellites(h) if i in bodies and E.period(i) > 0.0]
        if not sats:
            continue
        for s_ in sats:
            out.append((h, [s_]))
        fast = min(sats, key=lambda i: E.period(i))
        group = [i for i in sats if E.period(i) <= ROLL_SET_RATIO * E.period(fast)]
        if len(group) >= 2:
            out.append((h, group))
    return out


def _rolls(E, bodies, R, t_now, b_now, beat_s, lead_beats, lead_ceil, song, cam, last_subject, history=()):
    """roll candidates: for each roll in song["rolls"] (raw-beat hits) and each (host, satellites) set, the camera on the
    roll seat (trains.roll_seat) and the train's alignments matched one-to-one to the hits from the start that gives a
    legal lead; the clock runs at the mean-gap ratio v (1x .. ROLL_SPEED_MAX, E.SPEED_MAX), the warp through the
    (hit, alignment) anchors within [v / ROLL_SPREAD, v x ROLL_SPREAD] (build_warp drops what does not fit; fewer than
    ROLL_MIN_KEPT kept = no shot). Score = ROLL_BONUS + ANCHOR_W x kept hit weights - lead penalty + variety (+ DROP_LEAD_BONUS)."""
    TU_S_OF[0] = E.TU_S
    vmax = min(ROLL_SPEED_MAX, float(getattr(E, "SPEED_MAX", ROLL_SPEED_MAX)))
    rolls = [r for r in song.get("rolls", ()) if r.get("hits") and len(r["hits"]) >= 2
             and b_now + lead_beats + ROLL_PRE_BEATS <= r["hits"][0] <= b_now + ROLL_HORIZON_BEATS]
    if not rolls:
        return []
    out = []
    t_min = t_now + lead_beats * beat_s * SPEED_FLOOR / E.TU_S
    drops, builds = song.get("drops", ()), song.get("builds", ())
    for h, sats in _roll_sets(E, bodies):
        try:
            off = TR.roll_seat(E, sats, h, t_now, None if cam is None else tuple(cam))
        except Exception:
            continue
        best = None
        for r in rolls:
            hits = [float(x) for x in r["hits"]]
            n = len(hits)
            span_b = hits[-1] - hits[0]
            b_entry, b_exit = hits[0] - ROLL_PRE_BEATS, hits[-1] + ROLL_POST_BEATS
            t_hor = t_now + (b_entry - b_now) * beat_s * lead_ceil / E.TU_S + (b_exit - b_entry) * beat_s * vmax / E.TU_S
            tr = TR.train(E, sats, h, off, t_min, t_hor + 1e-9)
            if len(tr) < n:
                continue
            ta = [x[0] for x in tr]
            for k0 in range(len(ta) - n + 1):
                a0, a1 = ta[k0], ta[k0 + n - 1]
                if span_b <= 0.0 or a1 <= a0:
                    continue
                v = (a1 - a0) * E.TU_S / (span_b * beat_s)
                if not (1.0 <= v <= vmax):
                    continue
                t0 = a0 - v * ROLL_PRE_BEATS * beat_s / E.TU_S
                t1 = a1 + v * ROLL_POST_BEATS * beat_s / E.TU_S
                if t0 <= t_now:
                    continue
                lead = (t0 - t_now) * E.TU_S / ((b_entry - b_now) * beat_s)
                if not (LOITER_V <= lead <= lead_ceil):              # 2026-11-15: no crawl into a roll (17 s at 0.25x -> 16.7x)
                    continue
                if lead_cruise(lead, (b_entry - b_now) * beat_s, v) < LOITER_V:
                    continue                                      # ... nor a cruise that crawls under the ramp into the roll
                w = float(r.get("weight", 0.5))
                anchors = [(hits[k], ta[k0 + k], w) for k in range(n)]
                floor_, ceil_ = v / ROLL_SPREAD, min(v * ROLL_SPREAD, vmax)
                knots = build_warp((b_entry, t0), (b_exit, t1), anchors, beat_s, E.TU_S, floor=floor_, ceil=ceil_,
                                   jerk=ROLL_JERK)   # rolls: hit trains -- a looser see-saw limit than slides
                if knots is None or len(knots) - 2 < ROLL_MIN_KEPT:
                    continue
                kept = {(b, t) for b, t in knots[1:-1]}
                names = [(f"x{k + 1}", r["drum"], hits[k]) for k in range(n) if (hits[k], ta[k0 + k]) in kept]
                sc = ROLL_BONUS + ANCHOR_W * w * len(names) - 0.35 * abs(math.log(lead))
                sc -= loiter_cost(lead_cruise(lead, (b_entry - b_now) * beat_s, v), (b_entry - b_now) * beat_s, v,
                                  (b_exit - b_entry) * beat_s)
                sc += _variety(history, "roll", h, sats[0])
                if any(0.0 <= d - b_exit <= DROP_LEAD_BEATS for d in drops) or any(a <= b_entry <= z for a, z in builds):
                    sc += DROP_LEAD_BONUS
                if best is not None and sc <= best["score"]:
                    continue
                if not _seat_clear(E, bodies, R, t_now, t1, lambda t: np.asarray(E.bodyCalc(h, t)[:3]) + np.asarray(off), h):
                    break                                                 # the seat is swept during this roll: next roll
                p0 = np.asarray(E.bodyCalc(h, t0)[:3])
                best = dict(
                    kind="roll", name=f"roll:{r['drum']}x{n}:{E.NAMES[h]}/" + "+".join(E.NAMES[i] for i in sats),
                    subject=h, back=sats[0], N=b_exit - b_entry, b_entry=b_entry, b_center=0.5 * (b_entry + b_exit),
                    b_exit=b_exit, t0=t0, t1=t1, lead_speed=lead, slide_speed=v, speed_floor=floor_, speed_ceil=ceil_,
                    warp=knots, anchors=names, moments=[(f"x{k + 1}", ta[k0 + k], 1.0) for k in range(n)], score=sc,
                    cam=tuple(float(x) for x in p0 + np.asarray(off)), aim=tuple(float(x) for x in p0),
                    pose_args=("chase", h, tuple(float(x) for x in off), h))
        if best is not None:
            out.append(best)
    return out


def _blocked(E, bodies, Pc, R, cam, dirn, length, skip, tol, ko_skip=None):
    """a body (not in `skip`, radius > 0) within R + tol of the camera ray `dirn` over `length`, or a body (not in
    `ko_skip`, default `skip`) inside its keep-out ball round the camera (the hole: HOLE_CAM_MIN)."""
    hole = _hole(E)
    ko_skip = skip if ko_skip is None else ko_skip
    for k in range(len(bodies)):
        if R[k] <= 0.0:
            continue
        pk = Pc[k] - cam
        if bodies[k] not in skip:
            tproj = float(np.dot(pk, dirn))
            if 0.0 < tproj < length and np.linalg.norm(pk - dirn * tproj) < R[k] + tol:
                return True
        if bodies[k] not in ko_skip and np.linalg.norm(pk) < (E.HOLE_CAM_MIN if bodies[k] == hole else R[k] * _ko(E, bodies[k])):
            return True
    return False


def _ev_refine(metric, t_a, t_b, t_lo, t_hi):
    """metric(ts) -> (m, depth) arrays over a time array. Two vectorised passes over [t_a - EV_DT, t_b + EV_DT] (clipped to
    the horizon): the coarse pass finds the m < 1 run, a fine pass round each edge pins touch / leave to ~1e-5 tu; the
    peak = the run's minimum strictly inside. None when the run is clipped by the horizon (the shot would run past the
    computed metric) or never dips below 1."""
    ts = np.linspace(max(t_a - EV_DT, t_lo), min(t_b + EV_DT, t_hi), EV_FINE)
    m, dep = metric(ts)
    k = np.nonzero(m < 1.0)[0]
    if len(k) == 0 or k[0] == 0 or k[-1] == len(ts) - 1:
        return None

    def edge(i0, i1, first):
        tf = np.linspace(ts[i0], ts[i1], EV_FINE)
        mf, _ = metric(tf)
        kk = np.nonzero(mf < 1.0)[0]
        if len(kk) == 0:
            return float(ts[i1] if first else ts[i0])
        return float(tf[kk[0]] if first else tf[kk[-1]])
    t_in, t_out = edge(k[0] - 1, k[0], True), edge(k[-1], k[-1] + 1, False)
    kp = k[np.argmin(m[k])]
    t_peak = float(ts[kp]) if t_in < ts[kp] < t_out else 0.5 * (t_in + t_out)
    return t_in, t_peak, t_out, float(dep[kp])


def _ev_runs(m, dep):
    """(col, k_first, k_last) of every run of coarse samples with m < 1 (and, when `dep` is given, an umbra -- dep > 0 --
    somewhere in the run): the real events, not the linear-bound near misses of atlas._windows."""
    out = []
    hit = m < 1.0
    for col in np.nonzero(hit.any(axis=0))[0]:
        for a, b in AT._runs(hit[:, col]):
            if dep is None or np.any(dep[a:b, col] > 0.0):
                out.append((int(col), int(a), int(b - 1)))
    return out


def _pos_np(E, i, ts):
    return E.bodyCalc_np(i, ts) if hasattr(E, "bodyCalc_np") else np.array([E.bodyCalc(i, float(t))[:3] for t in ts])


def _events(E, bodies, R, tan_t, t_now, b_now, beat_s, lead_beats, lead_ceil, last_subject, drop_beat, history=(), song=None):
    """SHADOW and RING-SHADOW shots (RHYTHM_SPEC D): the atlas metrics evaluated live over the planning horizon
    [t_min, t_hor] on an EV_DT grid (every star x caster x receiver of one system; every ring planet x caster), each
    window refined to its touch / peak / leave moments; the camera from atlas.view_lit (lit side of the receiver, the
    caster in frame), the slide = the window padded EV_PAD, entry slots as _staged (fastest lead first). One candidate
    (the best slot) per event."""
    TU_S_OF[0] = E.TU_S
    rings = getattr(E, "RINGS", None)
    t_min = t_now + lead_beats * beat_s * SPEED_FLOOR / E.TU_S
    t_hor = t_now + EV_HORIZON_BEATS * beat_s * lead_ceil / E.TU_S
    if t_hor <= t_min:
        return []
    ids = [i for i in bodies if i < E.N_BODY and R[bodies.index(i)] > 0.0]
    stars = [i for i in ids if i < E.B_PL]
    non = [i for i in ids if i >= E.B_PL]
    if not stars or len(non) < 2:
        return []
    idx = {i: k for k, i in enumerate(ids)}
    Rb = np.array([R[bodies.index(i)] for i in ids])
    ts = np.arange(t_min, t_hor + 0.5 * EV_DT, EV_DT)
    if hasattr(E, "bodyCalc_np"):
        P = np.stack([E.bodyCalc_np(i, ts) for i in ids], axis=1)                   # (nt, nb, 3), vectorised rails
    else:
        P = np.array([[E.bodyCalc(i, t)[:3] for i in ids] for t in ts])
    events = []                                                                      # (kind, star, caster, recv, t_in, t_peak, t_out, depth)
    # ---- shadows: star s, caster a, receiver c (a != c, same system)
    pairs = [(a, c) for a in non for c in non if a != c and E.host_star(a) == E.host_star(c)]
    if pairs:
        ia = np.array([idx[a] for a, _ in pairs]); ic = np.array([idx[c] for _, c in pairs])
        for s in stars:
            S = P[:, idx[s]][:, None, :]
            m, dep, _ = AT.shadow_metric(S, Rb[idx[s]], P[:, ia], Rb[ia][None, :], P[:, ic], Rb[ic][None, :])
            for col, k_a, k_b in _ev_runs(m, dep):                 # runs with an UMBRA on the receiver (the dark dot the renderer draws)
                a, c = pairs[col]
                Ra, Rc, Rs = Rb[idx[a]], Rb[idx[c]], Rb[idx[s]]

                def met(tt, s=s, a=a, c=c, Ra=Ra, Rc=Rc, Rs=Rs):
                    ps, pa, pc = (_pos_np(E, i, tt) for i in (s, a, c))
                    mm, dd, _ = AT.shadow_metric(ps, Rs, pa, Ra, pc, Rc)
                    return mm, dd
                r = _ev_refine(met, ts[k_a], ts[k_b], t_min, t_hor)
                if r is not None:
                    events.append(("shadow", s, a, c) + r)
    # ---- ring shadows: ring planet rb, caster a (same system, not rb)
    if rings:
        for k, (rin, rout) in rings.items():
            rb = E.B_PL + k
            if rb not in idx:
                continue
            n_ax = np.array(E.spinAxis(k), dtype=float)
            cpos = P[:, idx[rb]]
            for s in stars:
                for a in non:
                    if a == rb or E.host_star(a) != E.host_star(rb):
                        continue
                    m = AT.ringshadow_metric(P[:, idx[s]], Rb[idx[s]], P[:, idx[a]], Rb[idx[a]], cpos, n_ax, rin, rout)
                    # the caster's UMBRA must reach the rings (a far body's penumbra barely dims them): |caster - ring centre|
                    # within the umbra length L Ra / (Rs - Ra) plus the ring's outer radius
                    Ls = np.linalg.norm(P[:, idx[a]] - P[:, idx[s]], axis=1)
                    Ra_, Rs_ = Rb[idx[a]], Rb[idx[s]]
                    reach = Ls * Ra_ / max(Rs_ - Ra_, 1e-9) + rout
                    m = np.where(np.linalg.norm(P[:, idx[a]] - cpos, axis=1) <= reach, m, 1e9)
                    for _, k_a, k_b in _ev_runs(m[:, None], None):
                        def met(tt, s=s, a=a, rb=rb, Ra=Rb[idx[a]], Rs=Rb[idx[s]], n_ax=n_ax, rin=rin, rout=rout):
                            ps, pa, pr = (_pos_np(E, i, tt) for i in (s, a, rb))
                            return AT.ringshadow_metric(ps, Rs, pa, Ra, pr, n_ax, rin, rout), np.ones(len(tt))
                        r = _ev_refine(met, ts[k_a], ts[k_b], t_min, t_hor)
                        if r is not None:
                            events.append(("ringshad", s, a, rb) + r)
    out = []
    for kind, s, caster, recv, t_in, t_peak, t_out, depth in events:
        dur = max(t_out - t_in, 1e-6)
        t0, t1 = t_in - EV_PAD * dur, t_out + EV_PAD * dur
        if t0 <= t_now:
            continue
        try:
            cam, _ = AT.view_lit(E, s, recv, t_peak, other=caster, size_deg=TARGET_DEG * (1.6 if kind == "ringshad" else 1.0))
        except Exception:
            continue
        cam = np.asarray(cam, dtype=float)
        Pp = _positions(E, bodies, t_peak)
        pr = Pp[bodies.index(recv)]
        dirn = pr - cam
        dist = float(np.linalg.norm(dirn))
        if dist < 1e-9 or _blocked(E, bodies, Pp, R, cam, dirn / dist, dist, (recv, caster), 0.5 * R[bodies.index(recv)],
                                   ko_skip=(recv,)):               # the caster may sit on the ray (a transit + its shadow), never in the camera's lap (an eclipsed moon)
            continue
        sizeq = min(math.degrees(math.atan2(R[bodies.index(recv)], dist)), TARGET_DEG) / TARGET_DEG
        if sizeq < 0.25:
            continue
        share = float(AT.light_share(E, s, pr, t_peak))                # a shadow from the far, dim star barely shows
        if share < EV_SHARE_MIN:
            continue
        wall0 = (t0 - t_now) * E.TU_S
        best = None
        for N in n_options(beat_s, song):
            grid = N / 2.0
            b_entry_min = max(b_now + lead_beats, b_now + wall0 / (lead_ceil * beat_s))
            b_entry_max = b_now + wall0 / (LOITER_V * beat_s)    # 2026-11-15: no crawl to an event (was SPEED_FLOOR)
            first = math.ceil(b_entry_min / grid) * grid
            slots = [(first + j * grid, False) for j in range(STAGE_SLOTS) if first + j * grid <= b_entry_max]
            slots += [(db, True) for db in _downbeats_in(song, b_entry_min, b_entry_max)[:STAGE_SLOTS]
                      if all(abs(db - b) > 1e-9 for b, _ in slots)]
            for b_entry, on_db in slots:
                c = dict(N=N, b_entry=b_entry, b_center=b_entry + N / 2.0, b_exit=b_entry + N, t_c=t_peak, beat_s=beat_s,
                         lead_ceil=lead_ceil)
                sp = _speeds_ok(t0, t1, t_now, b_now, c)
                if sp is None:
                    continue
                slide_speed, lead_speed = sp
                sc = EVENT_BASE[kind] * min(share / 0.6, 1.0) + 1.3 * sizeq + _common_score(slide_speed, lead_speed, N, drop_beat, c["b_center"], *_walls(c, b_now))
                sc += _variety(history, kind, recv, caster)                 # (no lead refund: unlike a star meeting these recur every lap)
                sc += DOWNBEAT_BONUS if on_db else 0.0
                if best is None or sc > best["score"]:
                    best = dict(
                        kind=kind, name=f"{kind}:{E.NAMES[caster]}/{E.NAMES[recv]}/N{N:g}", subject=recv, back=caster, star=s,
                        N=N, b_entry=b_entry, b_center=c["b_center"], b_exit=c["b_exit"], t0=t0, t1=t1,
                        moments=[("s_in", t_in, MOMENT_W["s_in"]),
                                 ("s_mid", t_peak, MOMENT_W["s_mid"] if depth > 0.0 else 0.6),
                                 ("s_out", t_out, MOMENT_W["s_out"])],
                        lead_speed=lead_speed, slide_speed=slide_speed, score=sc,
                        cam=tuple(float(x) for x in cam), aim=tuple(float(x) for x in pr),
                        pose_args=("occult", tuple(float(x) for x in cam), recv, 0.0))
                    if on_db:
                        best["downbeat"] = True
        if best is not None:
            out.append(best)
    return out


def _moments(t0, t1, t_mid, s_min, s_inner, rate, lens, central, arc=False):
    """the sharp moments of a pass (name, t_world, weight), increasing: c1 = first contact (t0), c2 / c3 = the inner
    contacts (|rhoA - rhoB|, only when the closest approach s_min gets inside them), mid / ring = closest approach, c4 =
    last contact (t1). Separation s(tau)^2 = s_min^2 + (rate tau)^2."""
    out = [("c1", float(t0), MOMENT_W["c1"])]
    tau_in = None
    if not lens and s_inner > s_min and rate > 1e-9:
        tau_in = math.sqrt(max(s_inner * s_inner - s_min * s_min, 0.0)) / rate
        if t0 < t_mid - tau_in:
            out.append(("c2", float(t_mid - tau_in), MOMENT_W["c2"]))
    if t0 < t_mid < t1:
        if arc:
            out.append(("arc", float(t_mid), MOMENT_W["arc"]))
        else:
            out.append(("ring" if lens else "mid", float(t_mid), MOMENT_W["ring"] if (lens and central) else MOMENT_W["mid"]))
    if tau_in is not None and t_mid + tau_in < t1:
        out.append(("c3", float(t_mid + tau_in), MOMENT_W["c3"]))
    out.append(("c4", float(t1), MOMENT_W["c4"]))
    return out


_HB = [None, None, False]


def _anchor(cand, song, beat_s, tu_s):
    """anchor the candidate's INTERIOR moments to the song's hits inside the slide: greedy by hit weight x moment weight,
    each hit / moment once, order-preserving, within ANCHOR_TOL of where the constant slide would put the moment; the
    anchors become warp knots (build_warp drops what the rate bounds cannot take). Adds ANCHOR_W x anchored weight to
    the score and cand["warp"] / cand["anchors"]; a candidate without a legal anchor is left untouched."""
    if not song or not song.get("hits"):
        return
    t0, t1, b0, b1 = cand["t0"], cand["t1"], cand["b_entry"], cand["b_exit"]
    if t1 <= t0 or b1 <= b0:
        return
    # EDGE HITS (Fable P7, 2026-11-15): the first / last contact sit exactly on b_entry / b_exit; reward a real drum there
    # (before, only DOWNBEAT_BONUS knew about the slide's edges)
    H = song["hits"]
    if _HB[0] is not H:                                              # 2026-11-16: the hits' beats once per song snapshot, so each
        hb = [h[0] for h in H]                                        # candidate only looks at the hits near it (same result)
        _HB[0], _HB[1], _HB[2] = H, hb, all(hb[k] <= hb[k + 1] for k in range(len(hb) - 1))
    hb, srt = _HB[1], _HB[2]

    def w_hit(bb):
        seg = H[bisect.bisect_left(hb, bb - EDGE_TOL - 1e-6):bisect.bisect_right(hb, bb + EDGE_TOL + 1e-6)] if srt else H
        return max((w for b, _, w in seg if abs(b - bb) <= EDGE_TOL), default=0.0)
    eh = w_hit(b0) * MOMENT_W["c1"] + w_hit(b1) * MOMENT_W["c4"]
    if eh > 0.0:
        cand["score"] += ANCHOR_W * eh
        cand["edge_hits"] = round(eh, 3)
    inner = [(n, t, w) for n, t, w in cand.get("moments", ()) if t0 < t < t1]
    hits = [(b, d, w) for b, d, w in (H[bisect.bisect_left(hb, b0 - 1e-6):bisect.bisect_right(hb, b1 + 1e-6)] if srt else H) if b0 < b < b1]
    if not inner or not hits:
        return
    prov = [b0 + (t - t0) / (t1 - t0) * (b1 - b0) for _, t, _ in inner]
    pairs = sorted(((wh * wm, i, j) for i, (_, _, wm) in enumerate(inner) for j, (bh, _, wh) in enumerate(hits)
                    if abs(bh - prov[i]) <= ANCHOR_TOL), reverse=True)
    chosen = {}
    used = set()
    for _, i, j in pairs:
        if i in chosen or j in used:
            continue
        bj = hits[j][0]
        if any((i2 < i and hits[j2][0] >= bj) or (i2 > i and hits[j2][0] <= bj) for i2, j2 in chosen.items()):
            continue
        chosen[i] = j
        used.add(j)
    if not chosen:
        return
    anchors = [(hits[j][0], inner[i][1], inner[i][2] * hits[j][2]) for i, j in sorted(chosen.items())]
    knots = build_warp((b0, t0), (b1, t1), anchors, beat_s, tu_s)
    if knots is None or len(knots) <= 2:
        return
    kept = {(b, t) for b, t in knots[1:-1]}
    gain, names = 0.0, []
    for i, j in sorted(chosen.items()):
        if (hits[j][0], inner[i][1]) in kept:
            gain += inner[i][2] * hits[j][2]
            names.append((inner[i][0], hits[j][1], hits[j][0]))
    lo, hi = Warp(knots).rate_bounds(beat_s, tu_s)
    net = ANCHOR_W * gain - SMOOTH_W * math.log(max(hi, 1e-9) / max(lo, 1e-9))   # RHYTHM B: a lurching warp costs
    if net <= 0.0:
        return                                                            # not worth the lurch: keep the constant slide
    cand["score"] += net
    cand["warp"] = knots
    cand["anchors"] = names


def _unit(v):
    nv = np.linalg.norm(v)
    return v / nv if nv > 1e-12 else v


def pose_of(E, plan):
    """the shot's pose(t) from the plan's picklable pose_args (plans may cross a process boundary)."""
    a = plan["pose_args"]
    if a[0] == "occult":
        return _follow_pose(E, a[1], a[2], a[3])
    if a[0] == "chase":
        return _chase_pose(E, a[1], a[2], a[3])
    if a[0] == "path":                                               # a path-model plan (director/pathplan.py, 2026-11-16)
        from . import pathplan
        return pathplan.path_pose(E, a[1], a[2], a[3], a[4])
    return _row_pose(E, a[1], list(a[2]), a[3], a[4])


def _chase_pose(E, X, offset, B):
    """the camera rides body X (world offset kept) and looks at B."""
    def pose(t):
        px = E.bodyCalc(X, t)[:3]
        cam = (px[0] + offset[0], px[1] + offset[1], px[2] + offset[2])
        return P.pose_look(cam, tuple(E.bodyCalc(B, t)[:3]), 0.0)
    return pose


def _follow_pose(E, cam, B, roll=0.0):
    def pose(t):
        return P.pose_look(cam, tuple(E.bodyCalc(B, t)[:3]), roll)
    return pose


def _rows(E, bodies, Pc, V, R, t_now, b_now, c, last_subject, drop_beat, history=()):
    TU_S_OF[0] = E.TU_S
    out = []
    order = sorted(range(len(bodies)), key=lambda k: -R[k])[:ROW_K]
    tan_h = math.tan(math.radians(ROW_HALF_DEG))
    for ia in range(len(order)):
        for ib in range(ia + 1, len(order)):
            for ic in range(ib + 1, len(order)):
                idx = [order[ia], order[ib], order[ic]]
                pts = Pc[idx]
                # ends = the farthest pair, mid = the third
                dd = [(np.linalg.norm(pts[1] - pts[2]), 0), (np.linalg.norm(pts[0] - pts[2]), 1), (np.linalg.norm(pts[0] - pts[1]), 2)]
                mid_i = max(dd)[1]
                ends = [k for k in range(3) if k != mid_i]
                A, Cc, M = pts[ends[0]], pts[ends[1]], pts[mid_i]
                axis = Cc - A
                span = np.linalg.norm(axis)
                if span < 1e-6:
                    continue
                axis /= span
                nrm = np.cross(axis, M - A)
                if np.linalg.norm(nrm) < 1e-9:
                    nrm = np.cross(axis, np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0]))
                nrm /= np.linalg.norm(nrm)
                side = np.cross(nrm, axis)                              # in-plane, perpendicular to the row
                G = (A + Cc + M) / 3.0
                d = (0.5 * span) / tan_h
                for sgn in (1.0, -1.0):
                    cam = G + side * (sgn * d)
                    # the mid body must sit between the ends on screen; its deviation rate from the A-C line
                    def dev(Pa, Pm, Pcc):
                        na = np.cross(_unit(Pa - cam), _unit(Pcc - cam))
                        na = _unit(na)
                        return abs(float(np.dot(_unit(Pm - cam), na)))
                    vidx = [idx[ends[0]], idx[mid_i], idx[ends[1]]]
                    Pm_, Pp_ = Pc - V * E_DT, Pc + V * E_DT
                    # dev is V-shaped at t_c (the camera is IN the plane there): one-sided rate, the larger side
                    dev_rate = max(dev(Pp_[vidx[0]], Pp_[vidx[1]], Pp_[vidx[2]]), dev(Pm_[vidx[0]], Pm_[vidx[1]], Pm_[vidx[2]])) / E_DT
                    if dev_rate < 1e-6:
                        continue
                    rho_mid = math.atan2(R[vidx[1]], np.linalg.norm(M - cam))
                    half = 1.5 * rho_mid / dev_rate
                    sp = _speeds_ok(c["t_c"] - half, c["t_c"] + half, t_now, b_now, c)
                    if sp is None:
                        continue
                    slide_speed, lead_speed = sp
                    # inside a body?
                    hole = _hole(E)
                    if any(np.linalg.norm(Pc[k] - cam) < (E.HOLE_CAM_MIN if bodies[k] == hole else R[k] * _ko(E, bodies[k]))
                           for k in range(len(bodies))):
                        continue
                    sA = float(np.dot(A - cam, axis)); sM = float(np.dot(M - cam, axis)); sC = float(np.dot(Cc - cam, axis))
                    even = 1.0 - abs((sM - sA) - (sC - sM)) / max(abs(sC - sA), 1e-9)
                    sizes = sum(math.degrees(math.atan2(R[k], np.linalg.norm(Pc[k] - cam))) for k in idx)
                    sc = 1.1 + 0.8 * min(sizes, 12.0) / 12.0 + 0.6 * even      # rows: the user asked for them
                    sc += _common_score(slide_speed, lead_speed, c["N"], drop_beat, c["b_center"], *_walls(c, b_now))
                    names = [bodies[k] for k in vidx]
                    sc += HOLE_ROW if hole in names else 0.0
                    sc += _variety(history, "row", names[1], names[1])
                    camT = tuple(float(x) for x in cam)
                    endC = names[2]
                    out.append(dict(
                        kind="row", name="row:" + "+".join(E.NAMES[k] for k in names) + f"/N{c['N']:g}",
                        subject=names[1], back=names[1],
                        N=c["N"], b_entry=c["b_entry"], b_center=c["b_center"], b_exit=c["b_exit"],
                        t0=c["t_c"] - half, t1=c["t_c"] + half,
                        lead_speed=lead_speed, slide_speed=slide_speed, score=sc, aim=tuple(float(x) for x in G),
                        pose_args=("row", camT, tuple(names), endC, c["t_c"])))
    return out


def _row_pose(E, cam, names, end_body, t_c):
    """look at the row's centroid (live), rolled so the row lies on the frame's vertical axis (roll fixed at t_c)."""
    def centroid(t):
        ps = [E.bodyCalc(k, t)[:3] for k in names]
        return (sum(p[0] for p in ps) / 3.0, sum(p[1] for p in ps) / 3.0, sum(p[2] for p in ps) / 3.0)
    g0 = centroid(t_c)
    view0 = P.unit(P.sub(g0, cam))
    roll = P.roll_to_vertical(view0, cam, tuple(E.bodyCalc(end_body, t_c)[:3]), 1.0)

    def pose(t):
        return P.pose_look(cam, centroid(t), roll)
    return pose
