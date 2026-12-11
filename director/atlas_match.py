"""LIVE MATCHER for the OCCASION ATLAS v3 (director/atlas.py; scope.md 2026-11-12 ~16:30 / ~18:00; Fable 5.2 + Gemini
review fixes the same day). Drop-in solver for director.engine (plan_shot / pose_of like director/align.py).

For atlas events peaking within reach of the warp: the PEAK goes on a centre beat (2-beat grid in the look-ahead, or
the drop) and the shot lasts N beats at a slide rate near 1x -- the shot is NOT welded to the event window (a 2 mTU
contact is still a 2-beat shot: converge, hit on the beat, separate). Timing = lead and slide rates inside the warp
limits; best (centre, N) fit PER EVENT first, then travel / re-aim / variety on the top events. Atlas vs classic:
an atlas event at or above the TAKE percentile wins outright; below it, scores compare with ATLAS_BONUS.
Every plan logs its funnel (events in window -> timing ok -> scored -> winner).
"""
import math
import os

import numpy as np

from . import align as A
from . import pose as P

LOOK_BEATS = 16.0
GRID = 2.0
N_OPT = (1.0, 2.0, 4.0)
SLIDE_MIN, SLIDE_MAX = 0.5, 2.0       # the shot's world rate around the peak
EVENT_MIN = 1.5                       # atlas events below this are ignored at load
TAKE_PCT = 80.0                       # an event at or above this percentile of the loaded atlas wins outright
ATLAS_BONUS = 0.3
TOP_K = 24
KIND_NAMES = ("line", "pass", "shadow", "ringshad", "plunge")
_ATLAS = {}
LAST_FUNNEL = [""]


def _atlas_path(E):
    p = os.environ.get("DIRECTOR_ATLAS")
    if p:
        return p
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "atlas_out")
    if not os.path.isdir(d):
        return None
    pre = E.__name__.replace("_ephemeris", "") + "_v3"
    cand = [os.path.join(d, f) for f in os.listdir(d) if f.startswith(pre) and f.endswith(".npz")]
    cyc = [c for c in cand if "cycle" in os.path.basename(c)]          # a full-cycle atlas wins (2026-11-12)
    cand = cyc or cand
    return max(cand, key=os.path.getsize) if cand else None


def load(E):
    key = E.__name__
    if key not in _ATLAS:
        p = _atlas_path(E)
        at = None
        if p and os.path.exists(p):
            z = np.load(p, mmap_mode="r")
            keep = np.nonzero(np.asarray(z["score"]) >= EVENT_MIN)[0]
            at = {k: np.asarray(z[k])[keep] for k in z.files if z[k].ndim and z[k].shape[0] == len(z["score"])}
            order = np.argsort(at["t_peak"])
            at = {k: v[order] for k, v in at.items()}
            cyc = getattr(E, "CYCLE_TU", None)
            if cyc and abs(float(z["t1"]) - float(z["t0"]) - cyc) < 1e-6:  # one full cycle: wrap the start onto the end
                head = at["t_peak"] < float(z["t0"]) + 60.0                  # so look-ahead across the seam finds events
                for k in list(at):
                    v = at[k][head].copy()
                    if k in ("t_in", "t_peak", "t_out"):
                        v = v + cyc
                    at[k] = np.concatenate([at[k], v])
            at["take"] = float(np.percentile(at["score"], TAKE_PCT)) if len(keep) else 1e9
            at["path"] = p
        _ATLAS[key] = at
    return _ATLAS[key]


def plan_shot(E, t_now, b_now, bpm, base_speed=1.0, last_subject=None, drop_beat=None, history=(),
              cam=None, view=None, d_now=None, travel_relax=1.0, local_only=False, chase=None):
    classic = A.plan_shot(E, t_now, b_now, bpm, base_speed=base_speed, last_subject=last_subject, drop_beat=drop_beat,
                          history=history, cam=cam, view=view, d_now=d_now, travel_relax=travel_relax,
                          local_only=local_only, chase=chase)
    at = load(E)
    if local_only or at is None:
        return classic
    A.TU_S_OF[0] = E.TU_S
    beat_s = 60.0 / max(bpm, 40.0)
    lead_beats = max(4.0, A.LEAD_S / beat_s)
    first = math.ceil((b_now + lead_beats) / GRID) * GRID
    centers = list(np.arange(first, first + LOOK_BEATS + 1e-6, GRID))
    if drop_beat is not None and drop_beat > b_now + lead_beats:
        centers.append(float(drop_beat))
    centers = np.array(centers)
    t_far = t_now + (centers.max() - b_now) * beat_s * A.SPEED_CEIL / E.TU_S
    lo, hi = np.searchsorted(at["t_peak"], [t_now, t_far])
    sel = np.arange(lo, hi)
    fun = f"atlas {len(sel)} in window"
    if len(sel) == 0:
        LAST_FUNNEL[0] = fun
        return classic
    # timing (events x centres x N): peak on the centre beat, shot of N beats at the slide rate
    tp = at["t_peak"][sel][:, None, None]
    win = np.maximum(at["t_out"][sel] - at["t_in"][sel], 1e-3)[:, None, None]
    bc = centers[None, :, None]
    N = np.array(N_OPT)[None, None, :]
    slide = np.clip(win * E.TU_S / (N * beat_s), SLIDE_MIN * base_speed, SLIDE_MAX * base_speed)
    half = 0.5 * slide * N * beat_s / E.TU_S
    t0 = tp - half
    b_entry = bc - 0.5 * N
    lead = (t0 - t_now) * E.TU_S / np.maximum((b_entry - b_now) * beat_s, 1e-6)
    ok = (lead >= A.SPEED_FLOOR) & (lead <= A.SPEED_CEIL) & (b_entry >= b_now + lead_beats - 1e-6) & (t0 > t_now)
    with np.errstate(invalid="ignore", divide="ignore"):
        pen = 0.35 * np.abs(np.log(lead / base_speed)) + 0.3 * np.abs(np.log(slide / np.maximum(lead, 1e-9)))
    fit = at["score"][sel][:, None, None] - pen + np.where(N == 2.0, 0.3, np.where(N == 1.0, 0.25, 0.15))
    if drop_beat is not None:
        fit = fit + np.where(np.abs(bc - drop_beat) < 1.5, 0.6, 0.0)
    fit = np.where(ok, fit, -1e9)
    flat = fit.reshape(len(sel), -1)
    bi = np.argmax(flat, axis=1)                                    # best (centre, N) per event
    bv = flat[np.arange(len(sel)), bi]
    n_ok = int((bv > -1e8).sum())
    fun += f" -> {n_ok} timing ok"
    if n_ok == 0:
        LAST_FUNNEL[0] = fun + " -> classic"
        return classic
    trav = (np.array(cam, dtype=float), np.array(view, dtype=float), float(d_now), 1.0 - float(travel_relax)) \
        if cam is not None and view is not None and d_now else None
    best = None
    for ie in np.argsort(-bv)[:TOP_K]:
        if bv[ie] < -1e8:
            break
        j = sel[ie]
        ic, iN = np.unravel_index(bi[ie], (len(centers), len(N_OPT)))
        kind = KIND_NAMES[int(at["kind"][j])]
        bodies = [int(i) for i in at["bodies"][j] if i >= 0]
        anchor = int(at["anchor"][j])
        Nv, b_c = float(N_OPT[iN]), float(centers[ic])
        sl, ld, h = float(slide[ie, 0, iN]), float(lead[ie, ic, iN]), float(half[ie, 0, iN])
        ev_score = float(at["score"][j])
        cand = dict(kind="atlas_" + kind, subject=anchor, back=bodies[-1],
                    name=f"atlas:{kind}:{'/'.join(E.NAMES[i] for i in bodies)}/N{Nv:g}",
                    N=Nv, b_entry=b_c - 0.5 * Nv, b_center=b_c, b_exit=b_c + 0.5 * Nv,
                    t0=float(at["t_peak"][j]) - h, t1=float(at["t_peak"][j]) + h,
                    lead_speed=ld, slide_speed=sl, event_score=ev_score,
                    score=float(bv[ie]) + ATLAS_BONUS + A._variety(history, "atlas_" + kind, anchor, bodies[-1]),
                    cam=tuple(float(x) for x in at["cam"][j]), aim=tuple(float(x) for x in at["aim"][j]),
                    pose_args=("atlas", kind, tuple(bodies), anchor, tuple(float(x) for x in at["cam_off"][j])))
        if trav is not None:
            cand["score"] += A._travel_cost(trav, cand)
        if best is None or cand["score"] > best["score"]:
            best = cand
    take = best is not None and best["event_score"] >= at["take"]
    fun += f" -> best {best['name'] if best else '-'} {best['score'] if best else 0:.2f} (event {best['event_score'] if best else 0:.2f}" \
           f"{', TAKE' if take else ''}) vs classic {classic['score'] if classic else float('nan'):.2f}"
    if classic is not None and not take and classic["score"] >= best["score"]:
        LAST_FUNNEL[0] = fun + " -> classic"
        classic["funnel"] = LAST_FUNNEL[0]
        return classic
    LAST_FUNNEL[0] = fun + " -> ATLAS"
    best["funnel"] = LAST_FUNNEL[0]
    return best


def _atlas_pose(E, kind, bodies, anchor, off):
    def pose(t):
        if kind == "line":                                          # ride the line's live axis beyond the front body
            pf = np.array(E.bodyCalc(bodies[0], t)[:3])
            back = np.mean([E.bodyCalc(i, t)[:3] for i in bodies[1:]], axis=0)
            u = pf - back
            u /= max(np.linalg.norm(u), 1e-12)
            camp = pf + u * float(np.linalg.norm(off))
            return P.pose_look(tuple(camp), tuple(back), 0.0)
        pa = E.bodyCalc(anchor, t)[:3]
        camp = (pa[0] + off[0], pa[1] + off[1], pa[2] + off[2])
        if kind == "pass":
            pb = E.bodyCalc(bodies[1], t)[:3]
            tgt = tuple(0.5 * (pa[k] + pb[k]) for k in range(3))
        else:
            tgt = tuple(pa)
        return P.pose_look(camp, tgt, 0.0)
    return pose


def pose_of(E, plan):
    a = plan["pose_args"]
    if a[0] == "atlas":
        return _atlas_pose(E, a[1], list(a[2]), a[3], a[4])
    return A.pose_of(E, plan)
