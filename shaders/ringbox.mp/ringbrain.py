"""RL BRAIN for ctrl_ringbox_v2 (scope.md 2026-10-24 "RL BRAIN (PPO) + BAKE-OFF").

Once per EVERY sim units the brain reads the world + the GOAL SHEET, picks a team job (RULES / HOLD / FIX k / TRIM k)
and the 10 rule knobs (sim.KNOBS ranges). sim.ships_step consumes w["brain_job"]; the knobs are set as globals.
Everything here is formation-agnostic: a mode only has to describe its goal in goal_sheet().

Active only when (a) RINGBOX_BRAIN_POLICY names a policy .npz (farm training: actions are SAMPLED and every decision
is recorded with its reward), or (b) live, while ~/.cache/shader-backdrop/brain_on exists (greedy actions).
S = the sim module's namespace (sim.py passes a view of its globals).
"""
import math
import os
import sys

import numpy as np

N_SLOT = 6
SLOT_F = 14
GLOB_F = 24
OBS_N = N_SLOT * SLOT_F + GLOB_F
N_DISC = 2 + 2 * N_SLOT
N_CONT = 20
EVERY = 1.0
GAMMA = 0.999
W_ORB, W_MASS, W_RING = 0.1, 0.05, 0.03
TOL_ORB, TOL_PHASE, TOL_MASS, TOL_RING = 0.05, 0.5, 0.15, 0.2
GAP_CAP = 3.0
P_WRECK = 1.0
B_LIFT, B_FEED, B_TRIM, B_RECOVER, B_FORM = 5.0, 3.0, 0.5, 2.0, 3.0
RECOVER_MIN_OUT = 5.0
TRIM_PAY_MARGIN = 0.03
STIR_FEED = 0.5
OVT_LATE = 90.0
STAR_PHASES = ("brake", "plunge", "catch", "hold")
EXTRA_SLOTS = ("D", "E", "F")
POLICY_ENV = os.environ.get("RINGBOX_BRAIN_POLICY")
GREEDY_ENV = os.environ.get("RINGBOX_BRAIN_GREEDY")
W_STIR, TOL_STIR, STIR_TAIL = 2.0, 0.05, 20.0
BRAIN_ON = os.path.expanduser("~/.cache/shader-backdrop/brain_on")
BRAIN_FILE = os.path.expanduser("~/.cache/shader-backdrop/brain.npz")
MODES = ("normal", "slingshot", "recover", "star_sling", "star_farm", "rosette",
         "star_pingpong", "eccentric", "shepherd", "resonance", "weave")

_B = dict(net=None, mtime=None, poll=-1e9, t=-1e9, greedy=True, rec=None, prev=None, rng=np.random.default_rng(),
          ledger=None, ledger_err=-1e9)

def move_busy(S, w):
    """Is the team on a move right now? (a job target, a ring feed or a herd)"""
    tm = w.get("team") or {}
    return bool(tm.get("target")) or bool(w.get("feed"))

def stir_charge(S, w, now, st):
    """One decision's disturbance charge in tolerance units (0..GAP_CAP). st = dict(stir=None, busy_t=-1e9), updated."""
    stir = float(w.get("ring_stir", 0.0))
    if move_busy(S, w):
        st["busy_t"] = now
    prev, st["stir"] = st["stir"], stir
    if prev is None or now - st["busy_t"] > STIR_TAIL:
        return 0.0
    return min(max(0.0, stir - prev) / TOL_STIR, GAP_CAP)

class Ledger:
    """ONE reward definition (scope.md 2026-10-25 ~23:25): the brain's rollout (tick) and the farm Score both use it.
    step() once per decision (~1 su) -> (reward, gap parts); comps = the running sum per component."""

    def __init__(self):
        self.t = None
        self.stir = dict(stir=None, busy_t=-1e9)
        self.present = None
        self.over = {}
        self.out_since = {}
        self.mode, self.formed = None, True
        self.ring_prev = None
        self.wreck_prev = None
        self.comps = dict(orb=0.0, mass=0.0, ring=0.0, stir=0.0, wreck=0.0, lift=0.0, feed=0.0, trim=0.0,
                          recover=0.0, form=0.0)

    def step(self, S, w, now):
        dt = 0.0 if self.t is None else max(0.0, now - self.t)
        self.t = now
        g = goal_sheet(S, w)
        gp, parts = gap(S, w, g)
        c_orb, c_mass, c_ring = W_ORB * parts["orb"] * dt, W_MASS * parts["mass"] * dt, W_RING * parts["ring"] * dt
        c_stir = W_STIR * stir_charge(S, w, now, self.stir) * (STIR_FEED if w.get("feed") else 1.0)
        nw = int(w.get("n_wreck", 0))
        dw = 0 if self.wreck_prev is None else max(0, nw - self.wreck_prev)
        self.wreck_prev = nw
        c_wreck = P_WRECK * dw
        ev = dict(lift=0.0, feed=0.0, trim=0.0, recover=0.0, form=0.0)
        rf = float(w.get("ring_frac", 1.0))
        lo, hi = g["ring"]
        moons = {nm for nm in w["ids"] if S.kind(nm) == "moon"}
        if self.present is not None:
            for nm in moons - self.present:
                if nm == S.FEED_SLOT:
                    if self.ring_prev is not None and self.ring_prev < lo:
                        ev["lift"] += B_LIFT
                elif nm in g["slots"] and g["slots"][nm]["keep"]:
                    ev["lift"] += B_LIFT
        self.present = moons
        if self.ring_prev is not None:
            ev["feed"] += B_FEED * max(0.0, min(rf, lo) - min(self.ring_prev, lo)) / 0.10
        self.ring_prev = rf
        for nm, e in g["slots"].items():
            if e["mass"] is None or nm not in w["ids"]:
                self.out_since.pop(nm, None)
                continue
            ratio = S._pp(w, nm).m / e["mass"]
            if ratio > S.TRIM_HI:
                self.over[nm] = max(self.over.get(nm, 0.0), ratio)
            elif nm in self.over and ratio <= S.TRIM_LO + TRIM_PAY_MARGIN:
                peak = self.over.pop(nm)
                ev["trim"] += B_TRIM * max(0.0, peak - max(ratio, 1.0)) / 0.10
            if not e["keep"]:
                self.out_since.pop(nm, None)
                continue
            og = slot_err(S, w, nm, e) / TOL_ORB
            if og > 1.0:
                self.out_since.setdefault(nm, now)
            elif og < 0.5 and nm in self.out_since:
                if now - self.out_since.pop(nm) >= RECOVER_MIN_OUT:
                    ev["recover"] += B_RECOVER
        mode = g["mode"]
        if mode != self.mode:
            self.mode, self.formed = mode, self.mode is None
        if (not self.formed and parts["orb"] < 1.0 and parts["mass"] < 1.0
                and all(nm in w["ids"] for nm, e in g["slots"].items() if e["keep"])):
            self.formed = True
            ev["form"] += B_FORM
        r = -(c_orb + c_mass + c_ring + c_stir + c_wreck) + sum(ev.values())
        for k, v in (("orb", c_orb), ("mass", c_mass), ("ring", c_ring), ("stir", c_stir), ("wreck", c_wreck)):
            self.comps[k] -= v
        for k, v in ev.items():
            self.comps[k] += v
        return r, parts

def slot_names(S):
    return ([m[0] for m in S.MOONS] + list(EXTRA_SLOTS))[:N_SLOT]

def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi

def goal_sheet(S, w):
    mode = w.get("mode", S.MODE_NORMAL)
    fd = w.get("feed") or {}
    tm = w["team"]
    ros = mode == S.MODE_ROSETTE and w.get("rosette") is not None
    pair = all(n in w["ids"] for n in S.PAIR)
    ovt = mode == S.MODE_SLING and w.get("overtake") is not None and pair
    lanes = S._ovt_lanes(w, base=True) if ovt else {}
    late = 0.0
    if ovt:
        late = max(0.0, w["sim"].t - w["overtake"]["t_pass"] - OVT_LATE) / OVT_LATE
    star = (w.get("star") or {}) if mode in S.STAR_KINDS else {}
    form = mode in S.TRACK_MODES and w.get("form") is not None
    g = {}
    for nm in slot_names(S):
        mt = S.mass_target(nm)
        e = dict(keep=mt is not None, a=None, phase=None, mass=mt, verr=None, late=0.0, ph_err=None, goaled=False)
        if mt is None:
            g[nm] = e
            continue
        fg = S._form_goal(w, nm)[0] if form else None
        if fg is not None:
            err, ph = S._form_need(w, nm, base=True)
            e.update(a=fg[0], verr=float(np.linalg.norm(err)), ph_err=ph, goaled=True)
        elif ros:
            e["a"] = S.ROSETTE_A
            if nm in ("B", "C"):
                e["phase"] = S.ROSETTE_ANG * (1.0 if nm == "B" else 2.0)
        elif ovt and nm in lanes:
            e["a"], e["late"] = lanes[nm], late
        else:
            e["a"] = S.target_a(w, nm) if nm in w["ids"] else w["home"].get(nm)
        if star and nm == "C" and nm in w["ids"]:
            ph = star.get("phase", "brake")
            e["verr"] = 0.0 if ph == "plunge" else float(np.linalg.norm(S._star_need(w, base=True)[0]))
        if nm == fd.get("imp") or (tm.get("mode") == "demolish" and tm.get("target") == nm):
            e["keep"] = False
        g[nm] = e
    return dict(slots=g, ring=(0.6, 1.2), mode=mode)

def slot_err(S, w, nm, e):
    """The slot's orbit gap in SPEED units (farm Score) -- orbit error vs its target a (or the mode's verr), + its
    phase error and overtake lateness converted at TOL_ORB per tolerance."""
    p = S._pp(w, nm)
    o = e["verr"] if e.get("verr") is not None else S.orbit_err(w, *S._xv(p), p.m, e["a"])
    ph = e.get("ph_err")
    ph = abs(ph) if ph is not None else abs(_phase_err(S, w, nm, e["phase"]))
    return o + TOL_ORB * (ph / TOL_PHASE + e.get("late", 0.0))

def _elements(S, w, nm):
    st = w["sim"].particles[0]
    p = S._pp(w, nm)
    r = np.array(p.xyz) - np.array(st.xyz)
    u = np.array(p.vxyz) - np.array(st.vxyz)
    mu = st.m + p.m
    rn = max(float(np.linalg.norm(r)), 1e-9)
    inv_a = 2.0 / rn - float(u @ u) / mu
    h = S._cross(r, u)
    hn = max(float(np.linalg.norm(h)), 1e-12)
    ev = S._cross(u, h) / mu - r / rn
    return p, r, inv_a, float(np.linalg.norm(ev)), math.acos(max(-1.0, min(1.0, h[2] / hn)))

def _phase_err(S, w, nm, ph):
    if ph is None or "A" not in w["ids"] or nm not in w["ids"]:
        return 0.0
    st = np.array(w["sim"].particles[0].xyz)
    ra, rn = np.array(S._pp(w, "A").xyz) - st, np.array(S._pp(w, nm).xyz) - st
    return _wrap(math.atan2(rn[1], rn[0]) - (math.atan2(ra[1], ra[0]) + ph))

def gap(S, w, g):
    """-> (weighted gap, parts) in tolerances, each capped at GAP_CAP. 0 = the goal sheet is met."""
    orb, mass = [], []
    for nm, e in g["slots"].items():
        if not e["keep"]:
            continue
        if nm not in w["ids"]:
            mass.append(GAP_CAP)
            continue
        p = S._pp(w, nm)
        orb.append(min(slot_err(S, w, nm, e) / TOL_ORB, GAP_CAP))
        mass.append(min(abs(p.m / e["mass"] - 1.0) / TOL_MASS, GAP_CAP))
    rf = float(w.get("ring_frac", 1.0))
    lo, hi = g["ring"]
    ring = min((max(0.0, lo - rf) + max(0.0, rf - hi)) / TOL_RING, GAP_CAP)
    po = float(np.mean(orb)) if orb else 0.0
    pm = float(np.mean(mass)) if mass else 0.0
    return W_ORB * po + W_MASS * pm + W_RING * ring, dict(orb=po, mass=pm, ring=ring)

def observe(S, w, g):
    sim = w["sim"]
    tm = w["team"]
    o = np.zeros(OBS_N)
    mask = np.zeros(N_DISC, dtype=bool)
    mask[0] = mask[1] = True
    for k, nm in enumerate(slot_names(S)):
        e = g["slots"][nm]
        b = k * SLOT_F
        if nm not in w["ids"] or e["mass"] is None:
            o[b + 1] = 1.0 if e["keep"] else 0.0
            continue
        p, r, inv_a, ecc, inc = _elements(S, w, nm)
        a = 1.0 / inv_a if inv_a > 1e-9 else 1e3
        o[b + 0] = 1.0
        o[b + 1] = 1.0 if e["keep"] else 0.0
        o[b + 2] = min(max(p.m / e["mass"] - 1.0, -1.0), 3.0)
        o[b + 3] = math.log1p(slot_err(S, w, nm, e) / S.D_SHAPE)
        o[b + 4] = math.log1p(S.size_err(w, nm) / S.SIZE_TOL)
        o[b + 5] = min(max(a / e["a"] - 1.0, -1.0), 2.0)
        o[b + 6] = min(ecc, 2.0)
        o[b + 7] = min(inc / 0.3, 4.0)
        o[b + 8] = min(max(S.peri(w, nm) - S.DANGER_Q, -1.0), 2.0)
        ph = e["ph_err"] if e.get("ph_err") is not None else _phase_err(S, w, nm, e["phase"])
        o[b + 9] = ph / math.pi
        o[b + 10] = 1.0 if (e["phase"] is not None or e.get("ph_err") is not None) else 0.0
        o[b + 11] = 1.0 if tm.get("target") == nm else 0.0
        o[b + 12] = 1.0 if tm.get("target") == nm and tm.get("mode") == "trim" else 0.0
        o[b + 13] = min(w["heat"].get(nm, 0.0), 3.0)
        if e["keep"] and g.get("mode", S.MODE_NORMAL) == S.MODE_NORMAL:
            mask[2 + k] = mask[2 + N_SLOT + k] = True
        elif e.get("goaled"):
            mask[2 + k] = True
    b = N_SLOT * SLOT_F
    o[b] = 1.0
    o[b + 1] = float(w.get("ring_frac", 1.0))
    mode = w.get("mode", S.MODE_NORMAL)
    if mode in MODES:
        mi = MODES.index(mode)
        o[b + 2 + mi if mi < 6 else b + 19 + mi - 6] = 1.0
    fd = w.get("feed") or {}
    o[b + 8] = 1.0 if fd else 0.0
    o[b + 9] = 1.0 if fd.get("phase") == "flip" else 0.0
    o[b + 10] = 1.0 if tm.get("reload", 0.0) <= sim.t else 0.0
    o[b + 11] = 1.0 if w.get("herd") else 0.0
    o[b + 12] = sum(sn in w["ids"] for sn in S.SHIPS) / len(S.SHIPS)
    st = sim.particles[0]
    o[b + 13] = min(math.sqrt(st.x ** 2 + st.y ** 2 + st.z ** 2) / 0.4, 4.0)
    o[b + 14] = min(max(w.get("feed_cool", -1e9) - sim.t, 0.0) / S.FEED_COOL, 2.0)
    o[b + 15] = 1.0 if sim.t >= w.get("demo_ok_t", S.DEMO_COOL) else 0.0
    ov = w.get("overtake")
    o[b + 16] = min(max(0.0, sim.t - ov["t_pass"]) / OVT_LATE, 3.0) if mode == S.MODE_SLING and ov else 0.0
    sp = (w.get("star") or {}).get("phase")
    o[b + 17] = (STAR_PHASES.index(sp) + 1) / len(STAR_PHASES) if mode in S.STAR_KINDS and sp in STAR_PHASES else 0.0
    o[b + 18] = min(float(w.get("ring_stir", 0.0)) / 0.2, 3.0)
    if mode != S.MODE_NORMAL and mode not in S.FORM_MODES:
        mask[1] = False
    return o, mask

def load(path):
    z = np.load(path)
    net = {k: z[k] for k in z.files}
    if net["W1"].shape[0] != OBS_N:
        raise ValueError(f"policy has {net['W1'].shape[0]} inputs, this sim observes {OBS_N}")
    return net

def forward(net, obs):
    x = (obs - net["obs_mu"]) / net["obs_sd"]
    h = np.tanh(x @ net["W1"] + net["b1"])
    h = np.tanh(h @ net["W2"] + net["b2"])
    return h @ net["Wd"] + net["bd"], h @ net["Wc"] + net["bc"]

def act(net, obs, mask, greedy, rng):
    logits, mu = forward(net, obs)
    logits = np.where(mask, logits, -1e9)
    lp = logits - logits.max()
    lp = lp - math.log(float(np.exp(lp).sum()))
    std = np.exp(net["log_std"])
    if greedy:
        d, c = int(np.argmax(lp)), mu.copy()
    else:
        d = int(rng.choice(N_DISC, p=np.exp(lp)))
        c = mu + std * rng.standard_normal(N_CONT)
    logp = float(lp[d]) + float(np.sum(-0.5 * ((c - mu) / std) ** 2 - net["log_std"] - 0.5 * math.log(2 * math.pi)))
    return d, c, logp

def job_of(S, d):
    names = slot_names(S)
    if d == 0:
        return None
    if d == 1:
        return ("hold", None)
    k = d - 2
    return ("fix", names[k]) if k < N_SLOT else ("trim", names[k - N_SLOT])

def _poll(now):
    if now - _B["poll"] < 2.0:
        return
    _B["poll"] = now
    try:
        if POLICY_ENV:
            if _B["net"] is None:
                _B["net"], _B["greedy"] = load(POLICY_ENV), bool(GREEDY_ENV)
                _B["rec"] = None if GREEDY_ENV else dict(obs=[], mask=[], d=[], c=[], logp=[], r=[], t=[])
            return
        if not os.path.exists(BRAIN_ON):
            _B["net"] = None
            return
        mt = os.path.getmtime(BRAIN_FILE)
        if mt != _B["mtime"]:
            _B["net"], _B["mtime"], _B["greedy"] = load(BRAIN_FILE), mt, True
            print(f"ringbox: BRAIN v{int(_B['net'].get('version', -1))} live (greedy)", file=sys.stderr, flush=True)
    except Exception as e:
        _B["net"] = None
        try:
            _B["mtime"] = os.path.getmtime(BRAIN_FILE)
        except OSError:
            _B["mtime"] = None
        print(f"ringbox: BRAIN load failed: {e}", file=sys.stderr, flush=True)

def active():
    return _B["net"] is not None

def tick(S, w, now):
    _poll(now)
    if _B["net"] is None:
        if w.get("brain_job") is not None:
            w["brain_job"] = None
        return
    sim = w["sim"]
    if sim is None or sim.t - _B["t"] < EVERY:
        return
    dt = sim.t - _B["t"] if _B["t"] > -1e8 else 0.0
    _B["t"] = sim.t
    g = goal_sheet(S, w)
    rec = _B["rec"]
    if _B["ledger"] is None:
        _B["ledger"] = Ledger()
    try:
        r, parts = _B["ledger"].step(S, w, sim.t)
    except Exception as e:
        if sim.t - _B["ledger_err"] > 60.0:
            _B["ledger_err"] = sim.t
            print(f"ringbox: BRAIN ledger error: {e!r}", file=sys.stderr, flush=True)
        r, parts = 0.0, gap(S, w, g)[1]
    if _B["prev"] is not None and rec is not None:
        rec["r"].append(r)
    _B["prev"] = True
    obs, mask = observe(S, w, g)
    d, c, logp = act(_B["net"], obs, mask, _B["greedy"], _B["rng"])
    if rec is not None:
        for k, v in (("obs", obs), ("mask", mask), ("d", d), ("c", c), ("logp", logp), ("t", sim.t)):
            rec[k].append(v)
    vals = S.knob_values(np.tanh(c))
    S.knob_globals(vals)
    job = job_of(S, d)
    if job != w.get("brain_job"):
        w["log"].append(f"BRAIN: {'rules pick' if job is None else job[0] + (' ' + job[1] if job[1] else '')}")
    w["brain_job"] = job
    w["brain_gap"] = parts

def finish(S, w, cap, broken, path):
    """Farm: close the record (the reward after the last action; no terminal penalty, 2026-10-25) and save it."""
    rec = _B["rec"]
    if rec is None or not rec["d"]:
        return None
    sim = w["sim"]
    try:
        last = _B["ledger"].step(S, w, sim.t)[0] if _B["ledger"] is not None else 0.0
    except Exception:
        last = 0.0
    rec["r"].append(last)
    n = len(rec["d"])
    np.savez(path, obs=np.array(rec["obs"], dtype=np.float32), mask=np.array(rec["mask"]),
             d=np.array(rec["d"], dtype=np.int64), c=np.array(rec["c"], dtype=np.float32),
             logp=np.array(rec["logp"], dtype=np.float32), r=np.array(rec["r"][:n], dtype=np.float32),
             t=np.array(rec["t"], dtype=np.float32), terminal=np.array(bool(broken)),
             version=np.array(int(_B["net"].get("version", 0))))
    return n
