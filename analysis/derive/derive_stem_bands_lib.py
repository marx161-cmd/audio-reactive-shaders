"""LIBRARY RUN of the per-stem bands (2026-11-28, after the 4-song eye test in analysis/stem_bands_test/).
The live-chain 120 bands (rework/bands/bands.py, same as the mix bands of the packs) on each of the 6 stems.
-> ~/stems-work/stem_bands/<id>.npz (NVMe): <stem>_rows60 (T,120) u8 for all 6 stems (0..255 = -60..0 dB, 60 frames/s)
   + drums_rows200 (200 frames/s, for hit timing), rate, out_hz, timeline="stems".
NOTE: stored on the STEM timeline; the stems run late by derived/<id>/offset.json stems_late_ms vs the original file
(the pack step shifts them). Order = ~/stems-work/stem_bands/order.txt (favourites first, built by --order).
Several copies may run (mkdir claims in stem_bands/.claims). A worker exits when nothing is left.
    python3 derive_stem_bands_lib.py --order      # (re)build order.txt
    python3 derive_stem_bands_lib.py              # one worker"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "rework", "bands"))
import common as C
OUT = os.path.join(C.WORK, "stem_bands")
CLAIMS = os.path.join(OUT, ".claims")
ORDER = os.path.join(OUT, "order.txt")
os.makedirs(CLAIMS, exist_ok=True)

def u8(a):
    return np.clip(np.asarray(a) * 255.0 + 0.5, 0, 255).astype(np.uint8)

def build_order():
    ready = C.ready_songs()
    rev = {os.path.realpath(p): i for i, p in C.idmap().items()}
    favs, seen = [], set()
    d = os.path.expanduser("~/.local/share/shader-backdrop")
    for f in ("favs.m3u", "fav_artist_srcs.txt"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            for l in open(p, errors="replace"):
                l = l.strip()
                if l and not l.startswith("#"):
                    i = rev.get(os.path.realpath(l))
                    if i and i not in seen:
                        seen.add(i); favs.append(i)
    rs = set(ready)
    favs = [i for i in favs if i in rs]
    rest = [i for i in ready if i not in seen]
    open(ORDER, "w").write("\n".join(favs + rest) + "\n")
    print(f"order: {len(favs)} favourites first, then {len(rest)} more = {len(favs) + len(rest)} songs")

def claim(i):
    c = os.path.join(CLAIMS, i)
    try:
        os.mkdir(c); return True
    except FileExistsError:
        try:
            if time.time() - os.stat(c).st_mtime > 3600:      # its worker died: take it over
                os.utime(c); return True
        except OSError:
            pass
        return False

if "--order" in sys.argv:
    build_order(); sys.exit(0)
import bands as BD
n = 0
# songpack.py (DERIVE_ONLY) or no order file: the ready songs in id order
for i in (C.ready_songs() if C.only_ids() is not None or not os.path.exists(ORDER) else open(ORDER).read().split()):
    dst = os.path.join(OUT, i + ".npz")
    if os.path.exists(dst) or C.seconds(i) > 20 * 60 or not claim(i):
        continue
    t0 = time.time(); out = {}
    for s in C.SOURCES:
        y = C.decode(os.path.join(C.STEMS, i, s + ".opus"), 1)
        if y is None:
            print(f"{time.strftime('%T')} SKIP {i}: {s}.opus did not decode", flush=True); break
        b = BD.bands(y, C.SR)
        out[f"{s}_rows60"] = u8(b["rows60"])
        if s == "drums":
            out["drums_rows200"] = u8(b["rows200"])
        out["rate"], out["out_hz"] = b["rate"], b["out_hz"]
    else:
        tmp = os.path.join(OUT, f".{i}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, timeline="stems", **out)
        os.replace(tmp, dst); n += 1
        print(f"{time.strftime('%T')} stembands {i} {C.seconds(i):.0f} s song in {time.time() - t0:.0f} s", flush=True)
print(f"{time.strftime('%T')} worker done, {n} songs", flush=True)
