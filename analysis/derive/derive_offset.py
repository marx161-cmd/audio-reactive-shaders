"""Per-song timeline offset of the stems vs the ORIGINAL file (2026-11-18). The H100 separated from .mka stream copies;
for some files (MP3 encoder delay / gapless info, some MP4 edit lists) that copy starts later, so the stems (and anything
computed from them, or from the .mka on Modal) run late. lag = argmax xcorr(sum of stems, original mix) on 3 windows.
-> derived/<id>/offset.json {"stems_late_samples": L, "stems_late_ms": ..., "agree": bool}; tag 'offset'.
Export rule: time_original = time_stem_based - stems_late_ms/1000 (for drum_hits, notes, beat_act dr_*, and modal mix_*)."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
MAXLAG = 4410            # +-100 ms
ids = C.idmap()

def lag(a, b):
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    cc = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    cc = np.concatenate([cc[-MAXLAG:], cc[:MAXLAG + 1]])
    return int(np.argmax(cc)) - MAXLAG

def measure(i):
    src = ids.get(i) or C.idmap().get(i)
    mix = C.decode(src, 1) if src else None
    if mix is None:
        return None
    st = None
    for s in C.SOURCES:
        y = C.decode(os.path.join(C.STEMS, i, s + ".opus"), 1)
        if y is None:
            return None
        st = y if st is None else st[:len(y)] + y[:len(st)]
    n = min(len(mix), len(st))
    w = int(10 * C.SR)
    lags = []
    for c in (0.25, 0.5, 0.75):
        a0 = max(0, int(n * c) - w // 2)
        if a0 + w <= n:
            lags.append(lag(st[a0:a0 + w], mix[a0:a0 + w]))
    if not lags:
        lags = [lag(st[:n], mix[:n])]
    L = int(np.median(lags))
    return dict(stems_late_samples=L, stems_late_ms=round(L / C.SR * 1000, 2), windows=lags,
                agree=bool(max(lags) - min(lags) <= 2), source=src)

if __name__ == "__main__":
    only = sys.argv[1:]
    while True:
        n = 0
        for i in (only or C.ready_songs()):
            if os.path.exists(os.path.join(C.DERIVED, i, "offset.done")) or not C.claim(i, "offset"):
                continue
            r = measure(i)
            if r is not None:
                json.dump(r, open(os.path.join(C.DERIVED, i, "offset.json"), "w"))
                C.done(i, "offset"); n += 1
                print(f"{time.strftime('%T')} offset {i} {r['stems_late_samples']:+d} ({r['stems_late_ms']:+.1f} ms) {r['windows']}", flush=True)
        if only:
            break
        if n == 0:
            if C.ONCE:
                break
            time.sleep(60)
