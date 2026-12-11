"""L2 notes + bands + loudness for every song with stems (CPU, notes venv; several copies may run, claims keep them apart):
notes of the 5 pitched stems (basic-pitch), the zero-lag 120 bands of the MIX (rows200 + rows60, u8) and the loudness
at three scales. -> derived/<id>/{notes,bands_mix,loud}.npz. (Per-stem bands: a later pass -- ~20 s CPU each.)"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "rework", "notes"))
sys.path.insert(0, os.path.join(HERE, "..", "rework", "bands"))
import common as C
import notes as NT, bands as BD
ids = C.idmap()
def u8(a):
    return np.clip(np.asarray(a) * 255.0 + 0.5, 0, 255).astype(np.uint8)
BANDS_MAX_S = 20 * 60   # ~3.2 GB at 5 min songs -> longer ones OOM the 4 GB cap (2026-11-18)

def legacy_done(i):
    return os.path.exists(os.path.join(C.DERIVED, i, "cpu.done"))      # the first version did both under one claim

def do_notes(i):
    out = {}
    for s in C.PITCHED:
        y = C.decode(os.path.join(C.STEMS, i, s + ".opus"), 1)
        ev = NT.notes(y, C.SR, stem=s) if y is not None else []
        out[s] = np.asarray(ev, dtype=np.float32).reshape(-1, 4)
    np.savez_compressed(os.path.join(C.DERIVED, i, "notes.npz"), **out)
    return out

def do_bands(i):
    src = ids.get(i) or ids.setdefault(i, C.idmap().get(i))
    mix = C.decode(src, 2) if src else None
    if mix is None:
        return False
    b = BD.bands(mix, C.SR)
    np.savez_compressed(os.path.join(C.DERIVED, i, "bands_mix.npz"), rows200=u8(b["rows200"]), rows60=u8(b["rows60"]),
                        rate=b["rate"], out_hz=b["out_hz"])
    L = BD.loudness_scales(mix, C.SR)
    np.savez_compressed(os.path.join(C.DERIVED, i, "loud.npz"),
                        **{f"{hz}_{k}": np.asarray(v, dtype=np.float32) for hz, d in L.items() if isinstance(d, dict)
                           for k, v in d.items()})
    return True

# fix (2026-11-18): bands (needs the ORIGINAL mix -> comrade only) and notes (stems only -> also the Dell) are separate
# claims; bands first (the Dell cannot do them), notes when this worker gets to them
while True:
    n = 0
    for i in C.ready_songs():
        if legacy_done(i):
            continue
        t0 = time.time()
        if C.seconds(i) > BANDS_MAX_S:
            if not os.path.exists(os.path.join(C.DERIVED, i, "bands.long")):
                os.makedirs(os.path.join(C.DERIVED, i), exist_ok=True)
                open(os.path.join(C.DERIVED, i, "bands.long"), "w").close()      # later pass, bigger memory cap
        elif C.claim(i, "bands"):
            if do_bands(i):
                C.done(i, "bands"); n += 1
                print(f"{time.strftime('%T')} bands {i} ({time.time() - t0:.0f} s)", flush=True)
        t0 = time.time()
        if os.environ.get("DERIVE_NOTES", "1") != "0" and C.claim(i, "notes"):     # 0 = notes run on Modal (2026-11-18)
            out = do_notes(i)
            C.done(i, "notes"); n += 1
            print(f"{time.strftime('%T')} notes {i} " + " ".join(f"{k}:{len(v)}" for k, v in out.items())
                  + f" ({time.time() - t0:.0f} s)", flush=True)
    if n == 0:
        if C.ONCE:
            break
        time.sleep(60)
