"""l4/curves.py -- REWORK_TODO item 10: the six song curves at 60 fps, ORIGINAL timeline -> derived/<id>/curves.npz.

Same meanings and key names as v1 (analyze.py cpu_stage), new inputs (operator decision 2026-11-18):
  energy     loud.npz 60_momentary (400 ms K-weighted, LUFS), smoothed 0.25 s zero-phase      (v1: same maths)
  weight     (bass + drums stem K-power) / (sum of the six stem K-powers), 0.5 s                 (v1: 0-400 Hz bands)
  density    note starts (bass / vocals / other+guitar+piano) + ADTOF drum hits per s, 2 s window (v1: onset detector)
  brightness spectral centroid (Hz) of the mix's 120 live bands, v1/librosa weighting (magnitude per Hz), 0.5 s
  pulse      grid.npz beat_strength at the beats, joined between beats, 1.0 s       (needs grid.npz; else NaN, pulse_ok=0)
  voice      vocals stem K-power / sum of the six stem K-powers, 0.5 s
Frame count = v1's: n = int(duration * 60), duration = decoded samples / 44100 = len(loud.npz 60_t) - 1 (checked == v1
on 160/160 songs). Readers index by int(t * 60). Keys + choices: l4/curves.md. Checks: l4/curves_RESULTS.md.

CLI (CONTRACT rule 3): python l4/curves.py --all | --ids FILE | <id>... [--workers N] [--force]
A song whose curves.npz is current but has pulse_ok=0 (or an older grid ver) and now HAS grid.npz is recomputed
automatically after the normal pass (no flag needed); `--pulse-only` runs only that refresh.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

VER = 1
NAME = "curves.npz"
FPS = 60
SOURCES = ("drums", "bass", "other", "vocals", "guitar", "piano")
# density streams = v1's four htdemucs stems (other = other + guitar + piano of the 6-stem model)
STREAMS = {"drums": ("drums",), "bass": ("bass",), "vocals": ("vocals",), "other": ("other", "guitar", "piano")}
DRUMS = ("kick", "snare", "toms", "hh", "cymbals")
MERGE_S = 0.05          # starts closer than this inside ONE stream = one event (chord / strum / kick+hat)
GATE_SHARE = 0.01       # a start counts only if its stem holds >= 1 % (-20 dB) of the stem power then (bleed cut)
SILENT_LUFS = -70.0     # mix momentary below this: shares (weight, voice) = 0 (v1 gave ~0 at digital silence)
V1_FLOOR_LUFS = -100.691  # v1 loudness_curve floor (log10(1e-10)); loud.npz floors at -120.691
N_BANDS_USED = 117      # bands 117-119 have no filter design (>= 22.4 kHz) and are always 0

# ---- verbatim from analyze.py (v1), so the maths is identical; checked equal in the RESULTS run ----------------
MIN_RANGE = {"energy": 6.0, "weight": 0.10, "density": 1.0, "brightness": 400.0,
             "pulse": 0.15, "voice": 0.20, "tension": 1.0, "impact": 3.0}


def zero_phase(x, seconds, rate):
    """Forward-backward one-pole smoothing: no lag, edges centred."""
    from scipy.signal import filtfilt
    if seconds <= 0:
        return x
    a = np.exp(-1.0 / (seconds * rate))
    padlen = min(len(x) - 1, int(3 * seconds * rate))
    return filtfilt([1 - a], [1, -a], x, padlen=max(padlen, 0))


def rel(x, axis, lo=None, hi=None):
    """Song-relative 0..1 with the MIN_RANGE floor."""
    lo = np.nanpercentile(x, 5) if lo is None else lo
    hi = np.nanpercentile(x, 95) if hi is None else hi
    span = max(hi - lo, MIN_RANGE[axis])
    mid = 0.5 * (hi + lo)
    return np.clip((x - (mid - 0.5 * span)) / span, 0.0, 1.0)


def rate_curve(times, n_frames, window_s=2.0):
    """Onsets per second, zero-phase smoothed, on the FPS grid."""
    hist = np.zeros(n_frames)
    idx = np.clip((np.asarray(times) * FPS).astype(int), 0, n_frames - 1)
    np.add.at(hist, idx, FPS)          # each onset = an impulse of area 1 s^-1 * s
    return zero_phase(hist, window_s / 2, FPS)
# ------------------------------------------------------------------------------------------------------------------


def power(lufs):
    return 10.0 ** ((np.asarray(lufs, np.float64) + 0.691) / 10.0)


def fit(x, n):
    x = np.asarray(x, np.float64)[:n]
    return np.pad(x, (0, n - len(x)), mode="edge") if len(x) < n else x


def frames(i):
    L = np.load(C.p(i, "loud.npz"))
    return len(L["60_t"]) - 1, L


def energy(L, n):
    """v1 curve_loudness_lufs: 400 ms momentary LUFS, smoothed again 0.25 s."""
    m = np.maximum(fit(L["60_momentary"], n), V1_FLOOR_LUFS)
    return zero_phase(m, 0.25, FPS)


def stem_powers(i, n, late):
    """six stem K-powers on the ORIGINAL 60 fps grid (stem 200 Hz momentary, read at t + late)."""
    S = np.load(C.p(i, "loud_stems.npz"))
    t = np.arange(n) / FPS + late
    return {s: np.interp(t, S[s + "_200_t"].astype(np.float64), power(S[s + "_200_momentary"])) for s in SOURCES}, S


def shares(P, mix_lufs):
    tot = sum(P.values()) + 1e-30
    quiet = mix_lufs < SILENT_LUFS
    w = np.where(quiet, 0.0, (P["bass"] + P["drums"]) / tot)
    v = np.where(quiet, 0.0, P["vocals"] / tot)
    return np.clip(zero_phase(w, 0.5, FPS), 0, 1), np.clip(zero_phase(v, 0.5, FPS), 0, 1)


def merge(t, w=MERGE_S):
    t = np.sort(np.asarray(t, np.float64))
    if len(t) < 2:
        return t
    keep = [t[0]]
    for x in t[1:]:
        if x - keep[-1] > w:
            keep.append(x)
    return np.asarray(keep)


def density_events(i, late, S=None):
    """per stream: event start times on the ORIGINAL timeline (merged, audibility-gated when S is given)."""
    N = np.load(C.p(i, "notes.npz")); H = np.load(C.p(i, "drum_hits.npz"))
    if S is not None:
        tg = S["drums_60_t"].astype(np.float64)
        P = {s: power(S[s + "_60_momentary"]) for s in SOURCES}
        tot = sum(P.values()) + 1e-30
    out = {}
    for st, members in STREAMS.items():
        ts = []
        for s in members:
            t = (np.concatenate([H[k][:, 0] for k in DRUMS if k in H.files and len(H[k])] or [np.zeros(0)])
                 if s == "drums" else (N[s][:, 1] if s in N.files else np.zeros(0))).astype(np.float64)
            if S is not None and len(t):           # gate on the STEM timeline (both inputs are stem time)
                k = np.clip(np.round(t * FPS).astype(int), 0, len(tg) - 1)
                t = t[P[s][k] / tot[k] >= GATE_SHARE]
            ts.append(t)
        e = merge(np.concatenate(ts)) - late          # stem -> original
        out[st] = e[e >= 0]
    return out


def band_centres():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    import band_filters
    return np.array([band_filters.centre_hz(b) for b in range(N_BANDS_USED)])


_FC = _BW = None


def brightness(i, n):
    """spectral centroid (Hz) of the 120 bands with v1's (librosa's) weighting: MAGNITUDE per Hz, i.e. each band
    counts as its bandwidth worth of linear-FFT bins at magnitude sqrt(power / bandwidth) -> weight sqrt(p_b * bw_b).
    (A plain power centroid over the semitone bands lands at ~600 Hz and correlates 0.63 with v1; this one ~3 kHz like
    v1 and 0.96 -- see curves_RESULTS.md.) u8 = norm_db (-60..0 dB -> 0..1) of the band rms; 0 = below -60 dB = no
    power. Frames > 60 dB (power) below the song's loudest frame -> song median (v1 rule). Smoothed 0.5 s."""
    global _FC, _BW
    if _FC is None:
        _FC = band_centres(); _BW = _FC * (2 ** (1 / 24) - 2 ** (-1 / 24))
    B = np.load(C.p(i, "bands_mix.npz"))["rows60"][:, :N_BANDS_USED]
    u = B.astype(np.float64)
    p = np.where(B > 0, 10.0 ** ((u / 255.0 * 60.0 - 60.0) / 10.0), 0.0)
    w = np.sqrt(p * _BW)
    ptot = p.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (w * _FC).sum(1) / w.sum(1)
    c = np.where(ptot > 1e-6 * ptot.max(), c, np.nan)
    c = np.nan_to_num(c, nan=np.nanmedian(c) if np.isfinite(c).any() else 0.0)
    return zero_phase(fit(c, n), 0.5, FPS)


def pulse(i, n):
    """beat_strength at each beat, linear between neighbouring beats (grid gap_after [fallback: gap > 2.5 median IBI] and outside first/last
    beat = 0), smoothed 1.0 s like v1. -> (curve, ok, grid_ver)."""
    if not C.has(i, "grid.npz"):
        return np.full(n, np.nan), 0, -1
    with np.load(C.p(i, "grid.npz"), allow_pickle=True) as g:
        b = np.asarray(g["beats"], np.float64); s = np.asarray(g["beat_strength"], np.float64); gv = int(g["ver"])
        ga = np.asarray(g["gap_after"], bool) if "gap_after" in g.files else None   # grid.py ver >= 2
    if len(b) < 2:
        return np.zeros(n), 1, gv
    t = np.arange(n) / FPS
    x = np.interp(t, b, s)
    k = np.clip(np.searchsorted(b, t) - 1, 0, len(b) - 2)
    gap = ga[k] if ga is not None and len(ga) == len(b) else (b[k + 1] - b[k]) > 2.5 * np.median(np.diff(b))
    x[(t < b[0]) | (t > b[-1]) | gap] = 0.0
    return np.clip(zero_phase(x, 1.0, FPS), 0, 1), 1, gv


def compute(i):
    late = C.late_s(i)
    if late is None:
        return "skip: no offset"
    for f in ("loud.npz", "loud_stems.npz", "bands_mix.npz", "notes.npz", "drum_hits.npz"):
        if not C.has(i, f):
            return "skip: no " + f
    n, L = frames(i)
    mix = fit(L["60_momentary"], n)
    loud_s = energy(L, n)
    P, S = stem_powers(i, n, late)
    weight, voice = shares(P, mix)
    ev = density_events(i, late, S)
    dens = sum(rate_curve(e, n) for e in ev.values())
    bright = brightness(i, n)
    pul, pulse_ok, grid_ver = pulse(i, n)
    g = mix > -40
    ssm = float(np.median(sum(P.values())[g] / power(mix[g]))) if g.any() else float("nan")
    curves = {"loudness_lufs": loud_s, "weight": weight, "density_per_s": dens,
              "brightness_hz": bright, "pulse": pul, "voice": voice}
    rels = {"energy": rel(loud_s, "energy"), "weight": rel(weight, "weight"), "density": rel(dens, "density"),
            "brightness": rel(bright, "brightness"), "voice": rel(voice, "voice"),
            "pulse": rel(pul, "pulse") if pulse_ok else np.full(n, np.nan)}
    out = {"curve_" + k: v.astype(np.float32) for k, v in curves.items()}
    out.update({"rel_" + k: v.astype(np.float16) for k, v in rels.items()})
    out.update(fps=np.int32(FPS), n=np.int64(n), late_s=np.float64(late), pulse_ok=np.uint8(pulse_ok),
               grid_ver=np.int32(grid_ver), stem_sum_over_mix=np.float32(ssm),
               density_events=np.array([len(ev[k]) for k in STREAMS], np.int32),
               density_streams=np.array(list(STREAMS)),
               method=np.array("curves.py v%d: energy=loud 60_momentary+0.25s; weight/voice=stem K-power share of "
                               "6-stem sum (loud_stems 200_momentary @ t+late)+0.5s; density=notes+ADTOF hits, 4 v1 "
                               "streams, merge %.0f ms, gate %.0f %% share, 2 s; brightness=v1-weighted (magnitude/Hz) centroid "
                               "of bands_mix rows60 (117 bands)+0.5s; pulse=grid beat_strength+1.0s" % (VER, MERGE_S * 1e3,
                                                                                         GATE_SHARE * 100)))
    return out


def stale_pulse(i):
    """curves current, but pulse missing/old while grid.npz now exists."""
    if not C.has(i, "grid.npz") or not C.current(i, NAME, VER):
        return False
    try:
        with np.load(C.p(i, NAME)) as z:
            ok, gv = int(z["pulse_ok"]), int(z["grid_ver"])
        with np.load(C.p(i, "grid.npz"), allow_pickle=True) as g:
            return ok == 0 or gv != int(g["ver"])
    except Exception:
        return False


def main(argv):
    pulse_only = "--pulse-only" in argv
    argv = [a for a in argv if a != "--pulse-only"]
    if not pulse_only:
        C.run_cli(NAME, VER, compute, argv)
    if "--force" in argv:
        return
    ids = C.all_ids() if "--all" in argv else (
        [l.split()[0] for l in open(argv[argv.index("--ids") + 1]) if l.strip()] if "--ids" in argv else
        [a for k, a in enumerate(argv) if not a.startswith("--") and (k == 0 or argv[k - 1] != "--workers")])
    redo = [i for i in ids if stale_pulse(i)]
    if redo:
        w = [a for k, a in enumerate(argv) if a == "--workers" or (k and argv[k - 1] == "--workers")]
        print("pulse refresh: %d songs now have grid.npz" % len(redo), flush=True)
        C.run_cli(NAME, VER, compute, redo + ["--force"] + w)


if __name__ == "__main__":
    main(sys.argv[1:])
