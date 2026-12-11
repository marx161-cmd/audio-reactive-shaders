"""2026-11-21 SHIP P AUTOPILOT, step 1 = the OPTIMIZER PILOT (scope.md, same date): the desktop input layer.

Wrapped round step() at the end of sim.py (after the RINGBOX_RUST install and FREE GRAB), like freegrab.py: before each
step it asks the shared Rust pilot (ringbox_rs.Autopilot = shader-rust crate ringbox-pilot, the SAME code the Pixel's
ringbox brain flies) for this frame's virtual Xbox pad and hands it to the world as inputs["xb_auto"]; the world
(sim.py autopilot_step / ringbox-core) flies shipP with it in every view except the MANUAL cockpit. After the step it
publishes the show lighting (u_apLight, u_apStarCol, u_apShipCol, u_apShipP).
World: the Rust core (RINGBOX_RUST=1: Autopilot.tick_core reads it) or the Python world (a snapshot dict from here).
Rhythm: PILOT_RHYTHM=accents's order -- inputs["song"]'s pack accents, else the live accents on /dev/shm/shader_bands,
else (no music for 5 s, or the synthetic clock = speech / silence) a silent REPLAY of a random features_v2 pack.
Labels (stage-2 training rows): RINGBOX_PILOT_LABELS (a directory; default off).
RINGBOX_AUTOPILOT=0 = not installed (shipP coasts as before)."""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def _cfg():
    lab = os.environ.get("RINGBOX_PILOT_LABELS", "")
    return dict(drums_dir=os.path.join(ROOT, "director/scout/data/drums_v1/songs"),
                derived_dir=os.path.expanduser(os.environ.get("PILOT_DERIVED_DIR", "~/.local/share/shader-backdrop/derived")),
                labels_dir=lab or None,
                live_path=os.environ.get("PILOT_LIVE_BANDS", "/dev/shm/shader_bands") or None,
                config_path=os.environ.get("SHADER_BACKDROP_CONFIG", os.path.join(ROOT, "config.toml")),
                threaded=os.environ.get("RINGBOX_PILOT_SYNC") != "1",
                replan_s=float(os.environ.get("RINGBOX_PILOT_REPLAN_S", "0.5")),
                keep_labels=os.environ.get("RINGBOX_PILOT_KEEP") == "1")

class AutoLayer:
    def __init__(self, g, core_fn, ap):
        self.g, self.core_fn, self.ap = g, core_fn, ap
        self.uniforms = []
        self.said = None
        self.out = None

    def snap_py(self, api, now):
        """the Python world's snapshot (the same fields ringbox_pilot::snap::from_rb reads from the Rust world)"""
        g = self.g
        w = api.state.get("w") or {}
        sim = w.get("sim")
        d = dict(t=now, su_per_s=g["SIM_RATE"] * g["SIM_SPEED"], manual=g["CAM_MODE"] == "cockpit",
                 star_mode=int(w.get("star_mode", 0) or 0), bodies=[], ship=None)
        if sim is None:
            return d
        for nm, xyz, r, m, _, k in g["bodies"](w):
            p = sim.particles[k]
            d["bodies"].append((nm, nm == "star", [float(x) for x in xyz], [float(x) for x in p.vxyz], float(m), float(r)))
        d["team"] = self.team_py(w)
        if g["PLAYER"] in w["ids"]:
            p = g["_pp"](w, g["PLAYER"])
            P = g["_PLAYER"]
            d["ship"] = dict(x=list(p.xyz), v=list(p.vxyz), fw=[float(x) for x in P["fw"]], rt=[float(x) for x in P["rt"]],
                             up=[float(x) for x in P["up"]], om=[float(x) for x in P["om"]], boost_t=float(P["boost_t"]),
                             boost_until=float(P["boost_until"]), now=float(api.state.get("itime", 0.0)))
        return d

    def team_py(self, w):
        """2026-11-21 TWO JOBS (look interest rank 1 = the farming team at work, not racing): the team's job state, the
        same fields ringbox_pilot::snap::team_rb reads from the Rust world (read only)"""
        g = self.g
        ids = w["ids"]
        tm = w.get("team") or {}
        tgt = tm.get("target")
        ships = []
        for sn in g["SHIPS"]:
            if sn not in ids:
                continue
            p = g["_pp"](w, sn)
            s = (w.get("ships") or {}).get(sn) or {}
            bm = s.get("beam")
            ships.append((sn, [float(x) for x in p.xyz], [float(x) for x in p.vxyz], bool(s.get("laser")),
                          None if bm is None else [float(x) for x in bm]))
        nukes = []
        now = float(w["sim"].t)
        for nm, nk in (w.get("nukes") or {}).items():
            if nm not in ids:
                continue
            p = g["_pp"](w, nm)
            nukes.append(([float(x) for x in p.xyz], [float(x) for x in p.vxyz], str(nk.get("target")),
                          now - float(nk.get("t0", now))))
        return dict(racing=bool(w.get("race")), target=tgt if tgt is not None and tgt in ids else None,
                    mode=tm.get("mode"), feed=bool(w.get("feed")), farm=bool(w.get("farm")), herd=bool(w.get("herd")),
                    ships=ships, nukes=nukes)

    def pre(self, api):
        inp = api.inputs
        now = time.monotonic()
        song = inp.get("song")
        song = (str(song[0]), float(song[1])) if song and float(song[1]) >= 0.0 else None
        bpm = float((inp.get("audio") or {}).get("u_beat_bpm", 0.0) or 0.0)
        if hasattr(self.ap, "music_hint"):
            aud = inp.get("audio") or {}
            self.ap.music_hint(False if song is None and float(aud.get("u_ms_source", 0.0) or 0.0) >= 0.5 else None)
        core = self.core_fn() if self.core_fn is not None else None
        out = self.ap.tick_core(core, now, song, bpm) if core is not None else self.ap.tick(self.snap_py(api, now), song, bpm)
        self.out = out
        if out["pad"] is not None:
            inp["xb_auto"] = out["pad"]
        else:
            inp.pop("xb_auto", None)
        self.uniforms = out["uniforms"]
        if out["src"] != self.said:
            self.said = out["src"]
            print(f"ringbox: autopilot rhythm source: {out['src']}", file=sys.stderr)

    def post(self, api):
        for name, v in self.uniforms:
            api.render_uniform(name, v)

def install(g):
    """g = sim.py's globals(), AFTER RINGBOX_RUST and FREE GRAB: wraps step with the pilot (both worlds)."""
    if os.environ.get("RINGBOX_AUTOPILOT", "1") == "0":
        return
    try:
        lib = os.path.expanduser(os.environ.get("RINGBOX_RS_LIB", "~/.local/lib/shader-rust/python"))
        if lib not in sys.path:
            sys.path.insert(0, lib)
        import ringbox_rs
        old = g.get("_AUTOPILOT")
        if old is not None and hasattr(old.ap, "close"):
            old.ap.close()
        ap = ringbox_rs.Autopilot(_cfg())
    except Exception as e:
        print(f"ringbox: AUTOPILOT unavailable ({type(e).__name__}: {e}) -- shipP coasts", file=sys.stderr)
        return
    inner = g["step"]
    lay = AutoLayer(g, g.get("_rust_core"), ap)

    def step(api, dt):
        try:
            lay.pre(api)
        except Exception as e:
            print(f"ringbox AUTOPILOT: {type(e).__name__}: {e}", file=sys.stderr)
            api.inputs.pop("xb_auto", None)
            lay.uniforms = []
        r = inner(api, dt)
        try:
            lay.post(api)
        except Exception as e:
            print(f"ringbox AUTOPILOT uniforms: {type(e).__name__}: {e}", file=sys.stderr)
        return r

    g["step"] = step
    g["_AUTOPILOT"] = lay
    print("ringbox: AUTOPILOT on (shipP flown by the optimizer pilot outside the manual cockpit; view RIDE = sit in it)",
          file=sys.stderr)
