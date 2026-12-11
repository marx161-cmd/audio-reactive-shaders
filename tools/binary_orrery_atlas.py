#!/usr/bin/env python3
# USAGE: python3 tools/binary_orrery_atlas.py [desktop|phone|all]   (default all)
# Packs the binary_orrery body maps (real NASA/USGS maps + user-generated ones, textures/binary_orrery_maps/) into
# TWO atlas textures so every body costs no extra sampler (PowerVR allows 16 per stage):
#   albedo atlas  RGB : ground colour
#   aux atlas     RGBA: R emit mask (night-side glow, tinted per type in the shader), GB tangent-space normal xy
#                       (0..1 encoded, east/north), A clouds (0..1). Height is only used here, to bake the normals.
# Layout: 4 x ROWS tiles, each an equirectangular 2:1 map (slot s -> column s % 4, row s // 4, row 0 at the TOP of the
# image), content inset by PAD px on every side, the border filled with wrapped/clamped content so mipmaps do not
# bleed between tiles down to LOD log2(PAD). Slot numbers are the contract with common.glsl (ATLAS_SLOT_*).
# Desktop: textures/binary_orrery/atlas_{albedo,aux}.npy (uint8, GL row order = flipped, 4096x2048 tiles, 16384x8192).
# Phone:   textures/binary_orrery_phone/bo_atlas_{a,x}.png (1024x512 tiles, 4096x2048; ShaderEditor decodes PNG).
# Sources (textures/binary_orrery_maps/nasa/, see README there): Solar System Scope 8K maps (CC-BY 4.0, NASA data),
# NASA SVS CGI Moon Kit height (ldem_16_uint.tif), USGS Io false-colour 1 km mosaic, USGS Europa mosaic (Wikimedia copy).
import os, sys, numpy as np
from PIL import Image, ImageFilter
Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "textures", "binary_orrery_maps")
NASA = os.path.join(SRC, "nasa")
PAD = 16
ROWS = 5          # 20 slots (2026-11-01: 4 rows were full after the first generated batch)

# slot, name, albedo file, height file (None = derive from albedo luminance), clouds file, options
# options: polefill = rows of missing data at the poles to repair (fraction of height), relief = normal strength,
#          emit = night-side glow mask file, emit_auto = "lava" | "cyan" (mask derived from the albedo), seam = cross-fade the wrap edge
SLOTS = [
    (0,  "jove",          "nasa/8k_jupiter.jpg",       None,                        None,                     dict(relief=0.0)),
    (1,  "saturn",        "nasa/8k_saturn.jpg",        None,                        None,                     dict(relief=0.0)),
    (2,  "glacier",       "nasa/2k_uranus.jpg",        None,                        None,                     dict(relief=0.0)),
    (3,  "rust",          "nasa/8k_mars.jpg",          None,                        None,                     dict(relief=1.2)),
    (4,  "tide",          "nasa/8k_earth_daymap.jpg",  None,                        "nasa/8k_earth_clouds.jpg", dict(relief=0.8)),
    (5,  "pollux",        "pollux_albedo.jpg",         None,                        None,                     dict(relief=1.2, seam=True)),  # 2026-11-01 user-generated magenta world (Mercury was the stand-in)
    (6,  "moon_lunar",    "nasa/8k_moon.jpg",          "nasa/moon_ldem_16_uint.tif", None,                    dict(relief=2.5)),
    (7,  "moon_icy",      "moon_icy_albedo.jpg",       None,                        None,                     dict(relief=0.8, seam=True)),   # 2026-11-01 generated (Europa 1024 was the stand-in)
    (8,  "moon_volcanic", "nasa/io_falsecolor_1km.tif", None,                       None,                     dict(relief=0.6, polefill=0.03)),
    (9,  "cinder",        "cinder_albedo.jpg",         None,                        None,                     dict(relief=1.5, emit_auto="lava", seam=True)),   # 2026-11-01 generated
    (10, "ochre",         "ochre_albedo.jpg",          None,                        None,                     dict(relief=1.0, seam=True)),   # 2026-11-01 generated (Venus was the stand-in)
    (11, "castor",        "castor_albedo.jpg",         None,                        "castor_clouds.jpg",      dict(relief=1.0, emit_auto="cyan", seam=True)),  # 2026-11-01 user-generated (no clouds layer: the storms are baked into the albedo)
    (12, "halo",          "halo_albedo.jpg",           None,                        None,                     dict(relief=0.0, seam=True)),   # 2026-11-01 generated gas giant
    (13, "greyrock",      "nasa/8k_mercury.jpg",       None,                        None,                     dict(relief=1.5)),  # Trojans + any plain grey rock
    (14, "moon_carbon",   "moon_carbon_albedo.jpg",    None,                        None,                     dict(relief=1.5, seam=True)),
    (15, "moon_twotone",  "moon_twotone_albedo.jpg",   None,                        None,                     dict(relief=1.5, seam=True)),
    (16, "moon_lunar2",   "moon_lunar2_albedo.jpg",    None,                        None,                     dict(relief=1.5, seam=True)),
    (17, "moon_volcanic2","moon_volcanic2_albedo.jpg", None,                        None,                     dict(relief=0.8, seam=True)),
]

def load_rgb(path, size):
    im = Image.open(path)
    if im.mode in ("I;16", "I;16B", "I"):
        a = np.asarray(im, dtype=np.float32); a = (a - a.min()) / max(a.max() - a.min(), 1e-6)
        im = Image.fromarray((a * 255).astype(np.uint8)).convert("RGB")
    else:
        im = im.convert("RGB")
    return np.asarray(im.resize(size, Image.LANCZOS), dtype=np.float32) / 255.0

def load_gray01(path, size):
    im = Image.open(path)
    if im.mode in ("I;16", "I;16B", "I"):
        a = np.asarray(im, dtype=np.float32)
        a = (a - np.percentile(a, 0.5)) / max(np.percentile(a, 99.5) - np.percentile(a, 0.5), 1e-6)
        im = Image.fromarray(np.clip(a * 65535, 0, 65535).astype(np.uint16))
        return np.asarray(im.resize(size, Image.LANCZOS), dtype=np.float32) / 65535.0
    return np.asarray(im.convert("L").resize(size, Image.LANCZOS), dtype=np.float32) / 255.0

def emit_auto(rgb, kind):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if kind == "lava":      # incandescent: bright and orange
        return np.clip((r - b * 1.2 - 0.15) / 0.35, 0, 1) * np.clip((r + g) * 0.8, 0, 1)
    if kind == "cyan":      # bioluminescent shores: cyan and bright
        return np.clip(((g + b) * 0.5 - r - 0.15) / 0.20, 0, 1) * np.clip((g + b) * 0.65, 0, 1)
    return np.zeros(r.shape, dtype=np.float32)

def seamblend(a, n):
    # generated maps rarely wrap perfectly: cross-fade the first/last n columns with the opposite edge
    a = a.copy(); w = a.shape[1]
    for i in range(n):
        t = 0.5 * (1.0 - (i + 0.5) / n)        # 0.5 at the very edge -> 0 n px in
        li, ri = i, w - 1 - i
        l, r = a[:, li].copy(), a[:, ri].copy()
        a[:, li] = l * (1 - t) + r * t
        a[:, ri] = r * (1 - t) + l * t
    return a

def polefill(a, frac):
    h = a.shape[0]; n = max(int(h * frac), 1)
    a = a.copy(); a[:n] = a[n:n + 1]; a[h - n:] = a[h - n - 1:h - n]
    return a

def height_from_albedo(rgb, w):
    lum = rgb @ np.array([0.30, 0.55, 0.15], dtype=np.float32)
    im = Image.fromarray((lum * 255).astype(np.uint8))
    low = np.asarray(im.filter(ImageFilter.GaussianBlur(w / 256.0)), dtype=np.float32) / 255.0
    hp = lum - low                               # local relief only, the big albedo gradients are not terrain
    return np.clip(0.5 + hp * 2.0, 0.0, 1.0)

def normals(hgt, relief):
    # tangent-space normal from the height field; x = east (wraps), y = north; strength in "map units per pixel"
    if relief <= 0.0:
        return np.full(hgt.shape + (2,), 0.5, dtype=np.float32)
    h = hgt.astype(np.float32); w = h.shape[1]
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5
    dy = (np.roll(h, 1, axis=0) - np.roll(h, -1, axis=0)) * 0.5
    dy[0] = 0.0; dy[-1] = 0.0
    k = relief * w / 64.0
    n = np.stack([-dx * k, -dy * k, np.ones_like(h)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n[..., :2] * 0.5 + 0.5

def tile_with_border(t):
    # t: (H, W, C) content -> (H + 2 PAD, W + 2 PAD, C): x wraps, y clamps
    H, W = t.shape[:2]
    out = np.empty((H + 2 * PAD, W + 2 * PAD, t.shape[2]), dtype=t.dtype)
    out[PAD:PAD + H, PAD:PAD + W] = t
    out[PAD:PAD + H, :PAD] = t[:, W - PAD:]
    out[PAD:PAD + H, PAD + W:] = t[:, :PAD]
    out[:PAD] = out[PAD:PAD + 1]
    out[PAD + H:] = out[PAD + H - 1:PAD + H]
    return out

def build(tile_w):
    tile_h = tile_w // 2
    cw, ch = tile_w - 2 * PAD, tile_h - 2 * PAD          # content size inside a tile
    A = np.zeros((ROWS * tile_h, 4 * tile_w, 3), dtype=np.uint8)
    X = np.zeros((ROWS * tile_h, 4 * tile_w, 4), dtype=np.uint8)
    X[..., 1:3] = 128
    filled = []
    for slot, name, alb, hgt, cld, opt in SLOTS:
        p = os.path.join(SRC, alb)
        if not os.path.exists(p):
            print(f"  slot {slot:2d} {name:14s} -- no map yet ({alb}), procedural stays"); continue
        rgb = load_rgb(p, (cw, ch))
        if "polefill" in opt: rgb = polefill(rgb, opt["polefill"])
        if opt.get("seam"): rgb = seamblend(rgb, max(cw // 128, 4))
        hp = os.path.join(SRC, hgt) if hgt else None
        h = load_gray01(hp, (cw, ch)) if hp and os.path.exists(hp) else height_from_albedo(rgb, cw)
        if "polefill" in opt: h = polefill(h, opt["polefill"])
        nm = normals(h, opt.get("relief", 1.0))
        cp = os.path.join(SRC, cld) if cld else None
        c = load_gray01(cp, (cw, ch)) if cp and os.path.exists(cp) else np.zeros((ch, cw), dtype=np.float32)
        ep = os.path.join(SRC, opt["emit"]) if "emit" in opt else None
        e = load_gray01(ep, (cw, ch)) if ep and os.path.exists(ep) else emit_auto(rgb, opt.get("emit_auto", ""))
        aux = np.concatenate([e[..., None], nm, c[..., None]], axis=-1)
        r, q = divmod(slot, 4)
        y0, x0 = r * tile_h, q * tile_w
        A[y0:y0 + tile_h, x0:x0 + tile_w] = (tile_with_border(rgb) * 255 + 0.5).astype(np.uint8)
        X[y0:y0 + tile_h, x0:x0 + tile_w] = (tile_with_border(aux) * 255 + 0.5).astype(np.uint8)
        filled.append(name)
        print(f"  slot {slot:2d} {name:14s} <- {alb}" + (f" + {hgt}" if hp and os.path.exists(hp) else " (relief from albedo)") + (f" + {cld}" if cp and os.path.exists(cp) else "") + (f" + emit {opt['emit']}" if ep and os.path.exists(ep) else "") + (f" + emit auto {opt['emit_auto']} ({e.mean():.3f})" if "emit_auto" in opt else ""))
    return A, X, filled

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("desktop", "all"):
        print(f"desktop atlas 16384x{ROWS * 2048} (4096x2048 tiles)")
        A, X, _ = build(4096)
        out = os.path.join(ROOT, "textures", "binary_orrery"); os.makedirs(out, exist_ok=True)
        np.save(os.path.join(out, "atlas_albedo.npy"), np.ascontiguousarray(A[::-1]))   # GL row order (origin bottom-left)
        np.save(os.path.join(out, "atlas_aux.npy"), np.ascontiguousarray(X[::-1]))
        Image.fromarray(A[::4, ::4]).save(os.path.join(out, "atlas_albedo_preview.png"))
        print("  wrote", out)
    if what in ("phone", "all"):
        print(f"phone atlas 4096x{ROWS * 512} (1024x512 tiles)")
        A, X, _ = build(1024)
        out = os.path.join(ROOT, "textures", "binary_orrery_phone")
        Image.fromarray(A).save(os.path.join(out, "bo_atlas_a.png"), optimize=True)
        Image.fromarray(X).save(os.path.join(out, "bo_atlas_x.png"), optimize=True)
        print("  wrote", out)
