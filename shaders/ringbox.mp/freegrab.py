"""FREE GRAB (2026-11-21, scope.md "FREE GRAB"): the desktop MOUSE edits FREE MODE's goal orbits on the big map.

An INPUT LAYER around sim.step -- like the phone brain's touch layer, it only calls the SHARED editor functions
(free_apply / free_chip): in the Python world sim.py's own, with RINGBOX_RUST=1 the core's (ringbox_rs.Core.free_apply /
free_chip / free_view: binding methods over the same ringbox-core functions the phone brain calls). No sim / core logic
changes, so the phone is untouched by construction.

Captured ONLY while FREE is on AND its map is open (big) AND the press lands on the backdrop (the renderer's
inputs["ptr"]: over_backdrop = no real window under the pointer) on the big map block or its chip row. Otherwise the mouse
is left alone. While a gesture runs, the hand's mouse modes (inputs["mouse"] held / inputs["boop"]) are masked so the
same press does not also grab / boop a moon.

Binds (map open):
  left press ON / NEAR a goal orbit (top or side map) = select that moon (the shared A+B orbit while paired = A+B)
  left drag      = SIZE (up / down) / STRETCH (right / left) -- the phone's size gesture: axis lock, released after a
                   size change -> snaps onto a whole period ratio within 2.5 % (free_apply snap_near)
  right drag, or Shift + left drag = TILT (up / down) / NODE (right / left) -- the phone's tilt gesture, axis lock
  press on empty map = keeps the current selection (a click changes nothing; a drag edits the selected moon)
  chip row (A B C A+B ROUND RES MENU) = a click there = the phone's chip tap (MENU = the MAP MENU, below)

2026-11-21 MAP MENU (scope.md "MINIMAP REAL RING + MAP MENU"): in EVERY mode a left CLICK on the minimap (press + release
within MENU_CLICK_PX, over the backdrop) opens the shared menu (core: hud_menu_tap -- sim.py's, or ringbox_rs.Core's);
while it is open every backdrop press is a menu tap (a row, or outside = close) and is masked from the hand. In FREE with
its big map open the map + chips stay FREE GRAB's: the MENU chip opens / closes it; a click anywhere else on the backdrop
shrinks it to the small map, goals held (2026-11-22 FREE MAP BACK: core ("shrink", ""), masked from the hand); a click on
the small map in FREE = the menu + the big map again. The hand's MOUSE GRAB drag of the
small HUD (hud_drag) still works: a press that moves is a drag, not a click. This layer does the host's part of the
actions: SAVE / LOAD = a request file for the renderer (the same as ~/bin/backdrop-savestate), the slot list for the
SAVE / LOAD pages; MODE / CAMERA / HUD OFF are done by the core.
"""
import json
import math
import os
import sys
import time

import numpy as np

HIT_FRAC, HIT_MIN_PX = 0.05, 10.0
LOCK_FRAC = 0.012
GAIN_A = 1.0
GAIN_E = 1.2
GAIN_I, GAIN_N = 180.0, 360.0
_NE = 192
MENU_CLICK_PX = 8.0
SHADER = os.path.basename(os.path.dirname(os.path.abspath(__file__)))
STATE_DIR = os.environ.get("RINGBOX_MENU_STATE_DIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "shader_state")
SLOT_RE_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")

def menu_slots(shader=SHADER):
    """This shader's save slots, newest first (renderer.py _savestate_slots)."""
    d = os.path.join(STATE_DIR, "savestates", shader)
    out = []
    for nm in os.listdir(d) if os.path.isdir(d) else []:
        try:
            if nm and set(nm) <= SLOT_RE_OK:
                with open(os.path.join(d, nm, "meta.json")) as fh:
                    out.append((nm, json.load(fh).get("saved", "")))
        except (OSError, ValueError):
            pass
    return [n for n, _ in sorted(out, key=lambda x: x[1], reverse=True)]

def menu_request(op, slot, shader=SHADER):
    """A SAVE / LOAD for the renderer (its SAVESTATE_REQ poll; ~/bin/backdrop-savestate's request): slot "" = a new
    MMDD-HHMM slot. Returns the slot name."""
    if op == "save" and not slot:
        base = time.strftime("%m%d-%H%M")
        slot, n = base, 2
        while os.path.exists(os.path.join(STATE_DIR, "savestates", shader, slot)):
            slot, n = f"{base}-{n}", n + 1
        force = False
    else:
        force = op == "save"
    req = {"id": f"menu-{op}-{slot}-{time.time():.3f}", "op": op, "shader": shader, "slot": slot, "force": force,
           "t": time.time()}
    os.makedirs(STATE_DIR, exist_ok=True)
    p = os.path.join(STATE_DIR, "savestate_request.json")
    with open(p + ".tmp", "w") as fh:
        json.dump(req, fh)
    os.replace(p + ".tmp", p)
    return slot

def _proj(v3, view):
    return (float(v3[0]), float(v3[1])) if view == 0 else (float(v3[0]), float(v3[2]))

def orbit_dist(sim, g, view, p):
    """World distance from map point p (star-centred, the view's plane) to goal g's ellipse as minimap_hud.glsl draws it:
    c + aP cos E + bQ sin E with c = -e aP, projected to x-y (view 0, TOP) or x-z (view 1, SIDE)."""
    a, e = float(g[0]), float(g[1])
    P, Q, _ = sim._form_frame(tuple(g))
    aP = np.asarray(P, dtype=float) * a
    bQ = np.asarray(Q, dtype=float) * a * math.sqrt(max(1.0 - e * e, 0.0))
    E = np.linspace(0.0, 2.0 * math.pi, _NE + 1)
    pts3 = -e * aP[None, :] + np.cos(E)[:, None] * aP[None, :] + np.sin(E)[:, None] * bQ[None, :]
    pts = pts3[:, [0, 1]] if view == 0 else pts3[:, [0, 2]]
    A, B = pts[:-1], pts[1:]
    ab = B - A
    q = np.asarray(p, dtype=float)[None, :] - A
    t = np.clip((q * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
    d = q - ab * t[:, None]
    return float(np.sqrt((d * d).sum(1)).min())

def map_point(rect, R, xy):
    """Canvas px (y up) -> (view, world point) on the big map block, or (None, None) outside both maps (the same layout
    maths as minimap_hud.glsl: S = the map side, gap 0.04 S, text strip 28 units of W / 120 below the maps)."""
    x0, y0, W, H = (float(v) for v in rect)
    S = W / 2.04
    gap = 0.04 * S
    tH = 28.0 * W / 120.0
    lx, ly = xy[0] - x0, xy[1] - y0
    if ly < tH + gap or ly > H or lx < 0.0 or lx > W:
        return None, None
    view = 0 if lx < S else (1 if lx > S + gap else None)
    if view is None:
        return None, None
    qx, qy = (lx - view * (S + gap)) / S, (ly - tH - gap) / S
    return view, ((qx * 2.0 - 1.0) * R, (qy * 2.0 - 1.0) * R)

def in_block(rect, xy, chips=True):
    """Inside the big block, or (chips) its chip row above it (FREE_CHIP_H text units + one unit gap)."""
    x0, y0, W, H = (float(v) for v in rect)
    top = y0 + H + (17.0 * W / 120.0 if chips else 0.0)
    return x0 <= xy[0] <= x0 + W and y0 <= xy[1] <= top

def chip_at(rect, xy, chips):
    """The chip under xy in the row above the big block `rect` (sim.free_chip_rect's maths on the CORE's rect -- in the
    Rust world the Python module's own _hud_rect does not know the core's MAP MENU state, which moves the block)."""
    x0, y0, W, H = (float(v) for v in rect)
    un = W / 120.0
    cw = W / len(chips)
    yb = y0 + H + un
    for i, nm in enumerate(chips):
        if x0 + i * cw + 0.6 * un <= xy[0] <= x0 + (i + 1) * cw - 0.6 * un and yb <= xy[1] <= yb + 16.0 * un:
            return nm
    return None

def hit_moon(sim, view_st, view, p, S, R):
    """The selection a press at map point p asks for: 'A' / 'B' / 'C' / 'AB' (the shared paired orbit), or None."""
    fg = view_st.get("free_goals") or {}
    px_per_w = S / (2.0 * R)
    tol = max(HIT_FRAC * S, HIT_MIN_PX)
    best, dists, key = None, {}, None
    rp = math.hypot(p[0], p[1])
    for nm in ("A", "B", "C"):
        g = fg.get(nm)
        if g is None:
            continue
        d = orbit_dist(sim, g, view, p) * px_per_w
        dists[nm] = d
        k = d + 0.5 * abs(rp - float(g[0])) * px_per_w
        if d <= tol and (best is None or k < key):
            best, key = nm, k
    if best in ("A", "B") and view_st.get("paired"):
        return "AB", dists
    return best, dists

class FreeGrab:
    def __init__(self, sim, core_fn):
        self.sim, self.core_fn = sim, core_fn
        self.g = None
        self.btn_was = 0
        self.boop_hold = None
        self.warned = False
        self.log = []
        self.mc = None
        self.hud_msg = None
        self.menu_ok = None

    def _core(self):
        c = self.core_fn() if self.core_fn else None
        if c is not None and not hasattr(c, "free_view"):
            if not self.warned:
                print("ringbox FREE GRAB: ringbox_rs has no free_view (old module) -- mouse grab off", file=sys.stderr)
                self.warned = True
            return False
        return c

    def view(self, api, canvas):
        c = self._core()
        if c is False:
            return None
        if c is not None:
            return c.free_view((float(canvas[0]), float(canvas[1])))
        w = api.state.get("w")
        if not w:
            return None
        fgl = w.get("free_goals")
        return dict(mode=w.get("mode"), free_map=w.get("free_map", True), free_sel=w.get("free_sel", "AB"),
                    free_goals=fgl, paired=bool(fgl) and self.sim._free_paired(w),
                    rect=self.sim._hud_rect(canvas, True))

    def apply(self, api, **kw):
        c = self._core()
        if c:
            c.free_apply(**kw)
        elif c is None and api.state.get("w"):
            self.sim.free_apply(api.state["w"], **kw)

    def chip(self, api, nm):
        c = self._core()
        if c:
            c.free_chip(nm)
        elif c is None and api.state.get("w"):
            self.sim.free_chip(api.state["w"], nm)

    def menu_tap(self, api, canvas, xy, dry=False):
        c = self.core_fn() if self.core_fn else None
        cv, p = (float(canvas[0]), float(canvas[1])), (float(xy[0]), float(xy[1]))
        if c is not None:
            if not hasattr(c, "hud_menu_tap"):
                if self.menu_ok is None:
                    print("ringbox MAP MENU: ringbox_rs has no hud_menu_tap (old module) -- menu off", file=sys.stderr)
                self.menu_ok = False
                return False, None
            if not dry:
                c.hud_menu_lists(menu_slots())
            taken, act = c.hud_menu_tap(cv, p, dry)
        else:
            w = api.state.get("w")
            if not w:
                return False, None
            if not dry:
                self.sim.hud_menu_lists(menu_slots())
            taken, act = self.sim.hud_menu_tap(w, cv, p, dry)
        self.menu_ok = True
        return bool(taken), (tuple(act) if act is not None else None)

    def menu_act(self, act):
        """The host's part of a menu action (SAVE / LOAD); the rest the core did."""
        if not act:
            return
        self.log.append(("menu",) + tuple(act))
        if act[0] in ("save", "load"):
            try:
                slot = menu_request(act[0], act[1])
                txt = f"{'SAVE' if act[0] == 'save' else 'LOAD'} {slot}"
                print(f"ringbox MAP MENU: {txt} requested", file=sys.stderr)
            except OSError as e:
                txt = f"{act[0].upper()} FAILED"
                print(f"ringbox MAP MENU: {act[0]} request failed: {e}", file=sys.stderr)
            self.hud_msg = (txt[:20], time.monotonic() + 6.0)

    def menu_pre(self, api, inp, ptr, btn, press, xy, canvas):
        """True = this press is the menu's (masked from the hand and FREE GRAB)."""
        mc = self.mc
        if press:
            self.mc = None
            if ptr[4] < 0.5 or self.menu_ok is False:
                return False
            taken, act = self.menu_tap(api, canvas, xy, dry=True)
            if not taken:
                return False
            if act and act[0] == "open":
                grab_mode = int((tuple(inp.get("mouse") or ()) + (0.0,))[0]) == 2
                self.mc = dict(xy=xy, small=True, mask=not grab_mode, moved=False)
                return self.mc["mask"]
            taken, act = self.menu_tap(api, canvas, xy)
            self.menu_act(act)
            self.mc = dict(xy=xy, small=False, mask=True, moved=False)
            return True
        if mc is None:
            return False
        if btn:
            if math.hypot(xy[0] - mc["xy"][0], xy[1] - mc["xy"][1]) > MENU_CLICK_PX:
                mc["moved"] = True
            return mc["mask"]
        self.mc = None
        if mc["small"] and not mc["moved"]:
            taken, act = self.menu_tap(api, canvas, mc["xy"])
            self.log.append(("menu", "click") + (tuple(act) if act else ()))
        return mc["mask"]

    def pre(self, api):
        inp = getattr(api, "inputs", None)
        if not isinstance(inp, dict):
            return
        ptr = tuple(inp.get("ptr") or ()) + (0.0,) * 6
        btn = int(ptr[2]) if ptr[5] > 0.5 else 0
        xy = (float(ptr[0]), float(ptr[1]))
        press = btn and not self.btn_was
        self.btn_was = btn
        if self.hud_msg is not None:
            if time.monotonic() < self.hud_msg[1]:
                if not inp.get("savestate_hud"):
                    inp["savestate_hud"] = self.hud_msg[0]
            else:
                self.hud_msg = None
        canvas = tuple(inp.get("canvas", (2410.0, 2410.0)))
        if self.g is None and (press or self.mc is not None) and (btn & 1 or self.mc is not None):
            if self.menu_pre(api, inp, ptr, btn & 1, press, xy, canvas):
                m = list(tuple(inp.get("mouse") or ()) + (0.0,) * 7)
                m[3] = 0.0
                inp["mouse"] = tuple(m[:7])
                if self.boop_hold is not None:
                    inp["boop"] = self.boop_hold
                return
        if self.g is None and not press:
            self.boop_hold = inp.get("boop", 0)
            return
        v = self.view(api, canvas)
        live = bool(v) and v.get("mode") == self.sim.MODE_FREE and bool(v.get("free_map", True)) and bool(v.get("free_goals"))
        if not live:
            self._end(api, snap=False)
            self.boop_hold = inp.get("boop", 0)
            return
        rect = v["rect"]
        if press:
            if ptr[4] < 0.5 or not in_block(rect, xy):
                self.boop_hold = inp.get("boop", 0)
                return
            self._start(api, v, rect, xy, btn, ptr[3] > 0.5)
        elif not btn:
            self._end(api, snap=True)
        else:
            self._drag(api, v, rect, xy, btn, ptr[3] > 0.5, canvas)
        if self.g is not None or press:
            m = list(tuple(inp.get("mouse") or ()) + (0.0,) * 7)
            m[3] = 0.0
            inp["mouse"] = tuple(m[:7])
            if self.boop_hold is not None:
                inp["boop"] = self.boop_hold

    def _kind(self, btn, shift):
        return "tilt" if (btn & 4) or (btn & 1 and shift) else ("size" if btn & 1 else None)

    def _start(self, api, v, rect, xy, btn, shift):
        R = float(self.sim.HUD_EXTENT)
        S = float(rect[2]) / 2.04
        nm = chip_at(rect, xy, self.sim.FREE_CHIPS)
        if nm is not None:
            self.chip(api, nm)
            self.log.append(("chip", nm))
            self.g = dict(kind=None, chip=True)
            return
        view, p = map_point(rect, R, xy)
        if view is not None:
            sel, d = hit_moon(self.sim, v, view, p, S, R)
            if sel is not None:
                if sel != v.get("free_sel"):
                    self.chip(api, sel)
                self.log.append(("select", sel, {k: round(x, 1) for k, x in d.items()}))
                print(f"ringbox FREE GRAB: {'A+B' if sel == 'AB' else sel} grabbed on the "
                      f"{'TOP' if view == 0 else 'SIDE'} map ({min(d.values()):.0f} px)", file=sys.stderr)
        self.g = dict(kind=self._kind(btn, shift), x=xy[0], y=xy[1], x0=xy[0], y0=xy[1], ax=None, sized=False,
                      S=S, chip=False)

    def _end(self, api, snap):
        g = self.g
        self.g = None
        if g and snap and g.get("sized"):
            self.apply(api, snap_near=True)
            self.log.append(("snap",))

    def _drag(self, api, v, rect, xy, btn, shift, canvas):
        g = self.g
        if g is None or g.get("chip"):
            return
        k = self._kind(btn, shift)
        if k != g["kind"]:
            if g["sized"]:
                self.apply(api, snap_near=True)
                self.log.append(("snap",))
            g.update(kind=k, x=xy[0], y=xy[1], x0=xy[0], y0=xy[1], ax=None, sized=False)
            return
        if k is None:
            return
        if g["ax"] is None:
            ddx, ddy = xy[0] - g["x0"], xy[1] - g["y0"]
            if math.hypot(ddx, ddy) < LOCK_FRAC * min(canvas):
                return
            g["ax"] = "y" if abs(ddy) >= abs(ddx) else "x"
            g["x"], g["y"] = g["x0"], g["y0"]
        dx, dy = xy[0] - g["x"], xy[1] - g["y"]
        g["x"], g["y"] = xy
        S, R = g["S"], float(self.sim.HUD_EXTENT)
        fx = dx / S if g["ax"] == "x" else 0.0
        fy = dy / S if g["ax"] == "y" else 0.0
        if not (fx or fy):
            return
        if k == "tilt":
            self.apply(api, di=GAIN_I * fy, dn=GAIN_N * fx)
            self.log.append(("tilt", GAIN_I * fy, GAIN_N * fx))
        else:
            self.apply(api, da=GAIN_A * 2.0 * R * fy, de=GAIN_E * fx)
            self.log.append(("size", GAIN_A * 2.0 * R * fy, GAIN_E * fx))
            if fy:
                g["sized"] = True

def install(g):
    """g = sim.py's globals(), AFTER the RINGBOX_RUST install: wraps step with the mouse layer (both worlds)."""
    inner = g["step"]
    fgr = FreeGrab(_G(g), g.get("_rust_core"))

    def step(api, dt):
        try:
            fgr.pre(api)
        except Exception as e:
            print(f"ringbox FREE GRAB: {type(e).__name__}: {e}", file=sys.stderr)
            fgr.g = None
        return inner(api, dt)

    g["step"] = step
    g["_FREE_GRAB"] = fgr

class _G:
    """sim.py's globals as attributes (live: the module's own dict)."""
    def __init__(self, g):
        self.__dict__ = g
