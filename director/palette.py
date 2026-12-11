"""director/palette.py -- per-song colour palettes for the binary orrery / hole music shaders (2026-11-13, shared
2026-11-14).

The two star colours (white dwarf, red dwarf) the shader's skin replaces the plain look with are published per frame
as u_pal_on / u_pal_w / u_pal_r; the shader keeps its own SKIN_TEAL / SKIN_RED defaults for the phone's 4-finger
skin, and only follows these while u_pal_on = 1.

The rotation (user, 2026-11-13: "colour variants ... less aggressive on the eye than white ... alternate per song"):
one step per song change -- the director's beat jump -- at most once per PAL_MIN_S, crossfaded over PAL_FADE_S with a
smoothstep. The index lives in <shader dir>/palette_now.txt so it survives a reload and can be pinned by hand (edit
the first number, then reload).

Manual control (2026-11-14): the d-pad's RIGHT skips to the next palette at once (Palette.advance with auto=False).
The plain white / red look is not in the rotation; PALETTE_OFF = True is how it comes back.
"""
import os

PALETTES = (
    ("teal_magenta", (0.16, 1.0, 0.70), (1.0, 0.0, 0.20)),
    ("violet_green", (0.10, 0.0, 0.55), (0.12, 1.0, 0.70)),
)
PALETTE_OFF = False
PAL_FADE_S = 3.0
PAL_MIN_S = 30.0


def _lerp3(a, b, u):
    return tuple(a[k] + (b[k] - a[k]) * u for k in range(3))


class Palette:
    """One shader's palette rotation; state lives in api.state (reset by setup(), index re-read from the file)."""

    def __init__(self, folder, tag, palettes=PALETTES):
        self.palettes = palettes
        self.tag = tag
        self.file = os.path.join(folder, "palette_now.txt")

    def _load(self):
        try:
            with open(self.file) as f:
                return int(f.read().split()[0]) % len(self.palettes)
        except (OSError, ValueError, IndexError):
            return 0

    def _save(self, i):
        try:
            with open(self.file, "w") as f:
                f.write(f"{i} {self.palettes[i][0]}\n")
        except OSError:
            pass

    def setup(self, api):
        i = self._load()
        api.state.update(pal_i=i, pal_from=i, pal_u=1.0, pal_jumps=0, pal_since=PAL_MIN_S)

    def advance(self, api, auto=True):
        """Step to the next palette, fading from the current one. auto=True = a song change (the PAL_MIN_S gate is the
        caller's); auto=False = the d-pad, which is never refused and resets the gate so a song change in the next
        moments does not step again on top of it."""
        s = api.state
        s["pal_from"], s["pal_i"] = s["pal_i"], (s["pal_i"] + 1) % len(self.palettes)
        s["pal_u"], s["pal_since"] = 0.0, 0.0
        self._save(s["pal_i"])
        print(f"{self.tag}: palette -> {self.palettes[s['pal_i']][0]}" + ("" if auto else " (d-pad)"), flush=True)

    def step(self, api, dt):
        s = api.state
        if PALETTE_OFF:
            api.render_uniform("u_pal_on", 0.0)
            return
        s["pal_since"] += dt
        jumps = s.get("jumps", 0)
        if jumps != s["pal_jumps"]:
            s["pal_jumps"] = jumps
            if s["pal_since"] >= PAL_MIN_S:
                self.advance(api, auto=True)
        s["pal_u"] = min(s["pal_u"] + dt / PAL_FADE_S, 1.0)
        u = s["pal_u"] * s["pal_u"] * (3.0 - 2.0 * s["pal_u"])
        a, b = self.palettes[s["pal_from"]], self.palettes[s["pal_i"]]
        api.render_uniform("u_pal_on", 1.0)
        api.render_uniform("u_pal_w", _lerp3(a[1], b[1], u))
        api.render_uniform("u_pal_r", _lerp3(a[2], b[2], u))
