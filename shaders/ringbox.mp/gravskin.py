"""2026-11-05 GRAVITY SKIN (scope.md "SCOOPING RETRO FEED + GRAVITY SKIN"): the Python side of skin 6 "gravity".

Drawing only, nothing feeds back into the physics. ring.comp (u_starMode == MODE) packs, per visible grain, which moon
slot tugs it hardest + how strongly vs the star + whether the moons' pulls add or cancel into accTagImg (an atomic max
instead of the DEBRIS ORIGIN add: same image, same binding 7, same per-frame clear -- no new image). image.glsl draws
the grains from that, plus lines between body pairs and Hill circles; for those it needs the masses, which the image
pass otherwise never gets: render_uniforms() below sets them.

sim.py calls (see the wiring in the hand-off):
    gravskin.render_uniforms(api, B)          # once per frame, after the u_starMode render uniform; B = bodies(w)
and passes "u_starMode" to the grain kernel too (the grain uniforms dict gu).
"""

MODE = 6
NAME = "gravity"
_NAME_ID = {"A": 0.0, "B": 1.0, "C": 2.0}

def render_uniforms(api, B):
    """B = sim.bodies(w): [(name, xyz, radius, mass, heat, index)], the star first, then the moons (slots 0..3 =
    B[1:5], the same order as u_m0..u_m3). G = 1, so mass = GM. Cheap: three uniforms."""
    star_gm = float(B[0][3]) if B else 0.0
    gm, ids = [0.0] * 4, [-1.0] * 4
    for j, b in enumerate(B[1:5]):
        gm[j] = float(b[3])
        ids[j] = _NAME_ID.get(b[0], 3.0)
    api.render_uniform("u_gStarGM", star_gm)
    api.render_uniform("u_gGM", tuple(gm))
    api.render_uniform("u_gId", tuple(ids))
