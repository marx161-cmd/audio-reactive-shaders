#!/usr/bin/env python3
"""l4/structure.py -- REWORK_TODO items 7 + 8: sections + repeats, drops / builds / tension, silences.
-> derived/<id>/structure.npz   (keys + definitions: l4/structure.md, checks: l4/structure_RESULTS.md)

A. SECTIONS = v1's algorithm (analyze.py cpu_stage) re-run on the v2 grid:
   beat-synchronous features (13 timbre coefficients + 12 chroma + 5 song-relative curves sampled at the beat), z-scored,
   cosine self-similarity, Hann-weighted checkerboard novelty with 4 BARS on each side, peaks >= 0.15 of the song's max,
   >= 4 bars apart, boundaries on downbeats; per-section raw + 0..1 scores on the 8 axes; repeat ids by the same greedy
   clustering (cosine > 0.90). Differences from v1, all forced by the new inputs:
   - bars are the grid's REAL bars (bar_idx / bar_len, length may change every bar): the kernel is evaluated at every
     downbeat with exactly 4 bars left and 4 bars right (v1: 4 x one song-wide bpb beats, then snapped);
   - timbre = DCT-II of the 120 live-chain bands (bands_mix rows60, already log/norm_db) per beat, coefficients 0-12
     (v1: 13 MFCC of the mix mel spectrogram; same idea -- a cepstrum of a log spectrum -- different filterbank);
   - chroma_beats from harmony.npz (notes of the pitched stems), curves from curves.npz.
B. EVENTS with v1's field names and meanings (song_features.Song / songclock / beatmaps-sync read type/t/until):
   drop    the downbeat where the full rhythm + bass slams back in after a thinned-out (kick void / bass out) passage
           or at the end of a build; measured on drum hits (drum_hits.npz) + drum/bass stem loudness (loud_stems.npz)
   entry   NEW type (no v1 reader sees it): the same slam as the band's FIRST groove, with nothing to come back from
   build   the rising passage ending at a drop or a section boundary: loudness rise, hit roll accelerating, brightness
           rise, bass/kick stripped (4 indicators, absolute ramps, 0..1 each)
   silence mix momentary loudness < -50 LUFS for >= 0.3 s (v1 unchanged)
   Section `tension` = the same 4-indicator sum over the section's last half; `impact` = loudness first bar vs the bar
   before (v1 formula on real bars).
INPUTS: grid, harmony, curves (the other l4 scripts) + drum_hits, loud, loud_stems, bands_mix, offset.json.
TIME: every value written is original-file seconds. drum_hits + loud_stems are stem time: t_orig = t_stem - late_s.

    python l4/structure.py --all | --ids FILE | <id>...  [--workers N] [--force]
    import structure; d = structure.compute(id)     # dict of arrays, or a str = skip reason
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C          # noqa: E402

NAME, VER = "structure.npz", 1
FPS = 60
AXES = ("energy", "weight", "density", "brightness", "pulse", "voice", "tension", "impact")
CURVE_OF = {"energy": "curve_loudness_lufs", "weight": "curve_weight", "density": "curve_density_per_s",
            "brightness": "curve_brightness_hz", "pulse": "curve_pulse", "voice": "curve_voice"}
REL_FEAT = ("energy", "weight", "density", "pulse", "voice")       # v1's beat_sync rows of the section features
# v1 analyze.MIN_RANGE (same numbers; tension's unit changed: indicator sum 0..4 instead of LU/bar)
MIN_RANGE = {"energy": 6.0, "weight": 0.10, "density": 1.0, "brightness": 400.0,
             "pulse": 0.15, "voice": 0.20, "tension": 1.0, "impact": 3.0}

# --- sections (v1 constants, in bars instead of beats)
KERNEL_BARS = 4          # checkerboard half-width (v1: 4 * bpb beats)
PEAK_HEIGHT = 0.15       # of the song's max novelty (v1)
PEAK_DIST_BARS = 4       # v1: distance = 4 * bpb beats
REPEAT_SIM = 0.90        # v1 greedy repeat clustering threshold
N_TIMBRE = 13

# --- events (tuned 2026-11-18 on the sample in structure_RESULTS.md)
STRONG_ACT = 0.5         # a drum hit counts when its ADTOF activation >= this (floor of the file ~0.3)
DROP_WIN_BARS = 2        # bars after (and before) a candidate downbeat that are compared
DROP_LOW_JUMP_DB = 6.0   # drums+bass stem loudness, 2 bars after vs 2 bars before (power mean), dB
DROP_KICKS_AFTER = 3     # strong kicks in the 2 bars after (the groove is really back)
DROP_THIN_RATIO = 0.25   # "thinned": strong kicks before <= this x kicks after ...
DROP_BASS_OUT_DB = 6.0   # ... or the bass stem rises >= this much across the downbeat
DROP_FULL_PCT = 50.0     # the 2 bars after reach the song's median bar of drums+bass loudness ...
DROP_FULL_TOL_DB = 3.0   # ... minus this tolerance
DROP_ON_HIT_S = 0.10     # a strong kick / snare / tom / cymbal from this before the downbeat to half a beat after
DROP_DRUM_JUMP_DB = 9.0  # or: the drum stem comes back >= this much with a kick void before (breakbeats: bass stays)
DROP_GROOVE_BARS = 4     # "back in": >= this many groove bars (strong kick + drums+bass >= full - tol) earlier;
                         # without them the slam is the band's first ENTRY (event type "entry"), see ENTRY_DROP_RANK
DROP_BUILD_JUMP_DB = 4.0 # after a build (tension >= BUILD_MIN) a smaller slam counts too
DROP_BASS_SLAM_DB = 9.0  # or: the bass stem comes back >= this much (EDM: the roll keeps the drum stem loud)
DROP_BASS_LOW_DB = 3.0   # ... and with it drums+bass rise >= this, or a half kick void, or a build leads in
                         # (a bass line re-entering over a steady beat is an arrangement change, not a slam)
STEM_FLOOR_DB = -70.0    # stem loudness is clamped here before averaging (a silent stem reads -100: no fake jumps)
DROP_GAP_BARS = 8        # two drops closer than this: keep the bigger jump
ENTRY_DROP_RANK = 10.0   # a first-groove slam >= DROP_GAP_BARS into the song is a drop when its rank reaches this
                         # (EDM: long kick-less intro, then the first drop) or a build >= BUILD_MIN leads in
BUILD_BARS = (2, 4, 8, 16)
BRIGHT_OCT = 1.0         # brightness indicator ramp: a rise of this many octaves across the passage = 1
BUILD_MIN = 2.0          # indicator sum (0..4) for a build event into a drop
BUILD_MIN_SECTION = 2.5  # ... into a section boundary that is not a drop (and the next section must be louder)
BUILD_IMPACT_LU = 2.0    # "louder": section impact >= this
BUILD_RISE_MIN = 0.75    # ... of which loudness rise + roll must give at least this (brightness alone is no build)
SILENCE_LUFS, SILENCE_S = -50.0, 0.3


# ------------------------------------------------------------------------------------------------ helpers
def rel(x, axis, lo=None, hi=None):
    """v1 analyze.rel: song-relative 0..1 with the MIN_RANGE floor."""
    lo = np.nanpercentile(x, 5) if lo is None else lo
    hi = np.nanpercentile(x, 95) if hi is None else hi
    span = max(hi - lo, MIN_RANGE[axis])
    mid = 0.5 * (hi + lo)
    return np.clip((x - (mid - 0.5 * span)) / span, 0.0, 1.0)


def per_beat_mean(x, beats, rate):
    """(d, n_frames) -> (d, n_beats): mean of the frames from each beat to the next (last: +1 median beat)."""
    n = x.shape[1]
    ib = np.clip(np.round(beats * rate).astype(int), 0, n - 1)
    ie = np.r_[ib[1:], min(n, ib[-1] + max(1, int(np.median(np.diff(ib))) if len(ib) > 1 else 1))]
    ie = np.maximum(ie, ib + 1)
    cs = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
    return (cs[:, np.minimum(ie, n)] - cs[:, ib]) / (np.minimum(ie, n) - ib)[None, :]


def timbre_beats(rows60, beats):
    """13 cepstral coefficients per beat: DCT-II (ortho) over the 120 log bands, per-beat mean."""
    from scipy.fft import dct
    x = rows60.astype(np.float32).T / 255.0                    # (120, frames), norm_db 0..1 (log magnitude)
    xb = per_beat_mean(x, beats, FPS)
    return dct(xb, type=2, norm="ortho", axis=0)[:N_TIMBRE]


def frame_mean(curve, a, b):
    a = int(max(0, min(a, len(curve) - 1))); b = int(max(a + 1, min(b, len(curve))))
    return float(np.mean(curve[a:b]))


def power_mean_db(x_db):
    x_db = np.asarray(x_db, np.float64)
    return float(10 * np.log10(np.mean(10 ** (x_db / 10)) + 1e-12)) if len(x_db) else -120.0


def bar_time(downbeats, j, beats, dur):
    """start time of bar j (may be past the end: extrapolated with the last bar's length)."""
    m = len(downbeats)
    if j < 0:
        return 0.0
    if j < m:
        return float(downbeats[j])
    last = float(downbeats[-1]) if m else 0.0
    bl = float(downbeats[-1] - downbeats[-2]) if m > 1 else 2.0
    return min(dur, last + (j - m + 1) * bl)


def stem_curve_orig(t_orig, t_stem, x, late):
    """value of a stem-timeline curve at original times: x(t_orig + late)."""
    return np.interp(np.asarray(t_orig) + late, t_stem, x)


# ------------------------------------------------------------------------------------------------ inputs
def load_inputs(i):
    """dict of everything compute_from needs, or a str = skip reason. Reads only files."""
    need = ("grid.npz", "harmony.npz", "curves.npz", "drum_hits.npz", "loud.npz", "loud_stems.npz", "bands_mix.npz")
    for f in need:
        if not C.has(i, f):
            return "skip: no %s" % f
    late = C.late_s(i)
    if late is None:
        return "skip: no offset.json"
    def npz(name):
        with np.load(C.p(i, name), allow_pickle=True) as z:
            return {k: z[k] for k in z.files}
    return dict(grid=npz("grid.npz"), harmony=npz("harmony.npz"), curves=npz("curves.npz"), late=late,
                **raw_inputs(i))


def raw_inputs(i):
    """the L2/L3 files (not written by the other l4 agents)."""
    def npz(name, keys=None):
        with np.load(C.p(i, name), allow_pickle=True) as z:
            return {k: z[k] for k in (keys or z.files)}
    ls = npz("loud_stems.npz", ["drums_60_t", "drums_60_momentary", "bass_60_momentary"])
    return dict(hits=npz("drum_hits.npz", ["kick", "snare", "toms", "hh", "cymbals"]),
                loud=npz("loud.npz", ["60_t", "60_momentary", "60_shortterm"]),
                loud_stems=ls, bands60=npz("bands_mix.npz", ["rows60"])["rows60"])


def compute(i):
    inp = load_inputs(i)
    if isinstance(inp, str):
        return inp
    return compute_from(inp)


# ------------------------------------------------------------------------------------------------ main maths
def compute_from(inp, debug=None):
    """debug: a list -> gets the per-downbeat drop candidates appended (tuning harness only)."""
    g, h, cv, late = inp["grid"], inp["harmony"], inp["curves"], float(inp["late"])
    beats = np.asarray(g["beats"], np.float64)
    downbeats = np.asarray(g["downbeats"], np.float64)
    bar_idx = np.asarray(g["bar_idx"], np.int64)
    nb, m = len(beats), len(downbeats)
    if nb < 8 or m < 2 * KERNEL_BARS + 1:
        return "skip: too few bars (%d beats, %d bars)" % (nb, m)
    chroma = np.asarray(h["chroma_beats"], np.float32)
    if chroma.shape[1] != nb:
        return "skip: harmony beats %d != grid beats %d" % (chroma.shape[1], nb)
    loud_t = np.asarray(inp["loud"]["60_t"], np.float64)
    mom = np.asarray(inp["loud"]["60_momentary"], np.float64)
    n_frames = len(np.asarray(cv[CURVE_OF["energy"]]))
    dur = n_frames / FPS
    curves = {}
    for ax, k in CURVE_OF.items():
        curves[ax] = np.nan_to_num(np.asarray(cv[k], np.float64)) if k in cv else np.zeros(n_frames)
    # rel_pulse is NaN when curves.npz was built without a grid (pulse_ok=0): such a row is 0 -> drops out of the SSM
    rel_c = {ax: np.nan_to_num(np.asarray(cv["rel_" + ax], np.float64) if ("rel_" + ax) in cv
                               else rel(curves[ax], ax)) for ax in REL_FEAT}

    # ---------------- A. sections
    timbre = timbre_beats(inp["bands60"], beats)
    bf = np.clip(np.round(beats * FPS).astype(int), 0, n_frames - 1)          # v1 beat_sync: value AT the beat
    feat = np.vstack([timbre, chroma, np.vstack([rel_c[k][bf] for k in REL_FEAT])]).astype(np.float64)
    feat = (feat - feat.mean(axis=1, keepdims=True)) / (feat.std(axis=1, keepdims=True) + 1e-6)
    fn = feat / (np.linalg.norm(feat, axis=0, keepdims=True) + 1e-9)
    nov = np.zeros(m)
    for j in range(KERNEL_BARS, m - KERNEL_BARS + 1):
        a, c = bar_idx[j - KERNEL_BARS], bar_idx[j]
        e = bar_idx[j + KERNEL_BARS] if j + KERNEL_BARS < m else nb
        L, R = c - a, e - c
        if L < 2 or R < 2 or j + KERNEL_BARS >= m:          # v1: the last kernel-width sees only padding -> 0
            continue
        w = np.r_[np.hanning(2 * L)[:L], np.hanning(2 * R)[R:]]
        s = np.r_[-np.ones(L), np.ones(R)]
        G = np.outer(s * w, s * w)
        blk = fn[:, a:e].T @ fn[:, a:e]
        nov[j] = (blk * G).sum() / (np.abs(G).sum() + 1e-12)
    nov = np.maximum(nov, 0)
    nov /= max(nov.max(), 1e-9)
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(np.r_[0, nov, 0], height=PEAK_HEIGHT, distance=PEAK_DIST_BARS)
    peaks = peaks - 1
    bounds = sorted(int(bar_idx[j]) for j in peaks if 0 < bar_idx[j] < nb)
    starts, ends = [0] + bounds, bounds + [nb]

    hits = {k: np.asarray(v, np.float64).reshape(-1, 3) for k, v in inp["hits"].items()}
    for k in hits:
        hits[k] = hits[k].copy(); hits[k][:, 0] -= late                      # stem -> original time
    strong = {k: np.sort(v[v[:, 1] >= STRONG_ACT, 0]) for k, v in hits.items()}
    roll_hits = np.sort(np.r_[strong["snare"], strong["toms"], strong["kick"]])
    # the song's typical roll-hit rate per beat (median over beats with any hit): a roll must beat the groove
    _hb = np.diff(np.searchsorted(roll_hits, beats))
    typ_rate = float(np.median(_hb[_hb > 0])) if np.any(_hb > 0) else 0.5

    ls = inp["loud_stems"]
    tt = np.arange(n_frames) / FPS
    dr = np.maximum(stem_curve_orig(tt, ls["drums_60_t"], ls["drums_60_momentary"], late), STEM_FLOOR_DB)
    ba = np.maximum(stem_curve_orig(tt, ls["drums_60_t"], ls["bass_60_momentary"], late), STEM_FLOOR_DB)
    low = 10 * np.log10(10 ** (dr / 10) + 10 ** (ba / 10))                  # drums + bass, momentary, dB
    mom60 = np.interp(tt, loud_t, mom)
    loud_c = curves["energy"]
    log_bright = np.log2(np.maximum(curves["brightness"], 20.0))

    def count(arr, a, b):
        return int(np.searchsorted(arr, b) - np.searchsorted(arr, a))

    def bt(j):
        return bar_time(downbeats, j, beats, dur)

    def indicators(t0, t1):
        """the 4 build indicators of the passage [t0, t1) (each 0..1) + raw numbers."""
        fa, fb = int(t0 * FPS), int(t1 * FPS)
        if fb - fa < 8:
            return np.zeros(4), {}
        x = np.arange(fa, fb) / FPS
        rise = np.polyfit(x, loud_c[fa:fb], 1)[0] * (t1 - t0)                  # LU across the passage
        brise = np.polyfit(x, log_bright[fa:fb], 1)[0] * (t1 - t0)            # octaves across the passage
        q = (t1 - t0) / 4
        nbeats = max(1, np.searchsorted(beats, t1) - np.searchsorted(beats, t1 - q))
        nbeats0 = max(1, np.searchsorted(beats, t0 + 2 * q) - np.searchsorted(beats, t0))
        r_last = count(roll_hits, t1 - q, t1) / nbeats                          # hits per beat, last quarter
        r_first = count(roll_hits, t0, t0 + 2 * q) / nbeats0                    # ... first half
        roll = np.log2(max(r_last, 1e-3) / max(r_first, typ_rate, 0.25)) if r_last >= 1.0 else 0.0
        half = (fa + fb) // 2
        after_b = power_mean_db(ba[fb:fb + max(8, fb - half)])
        strip = after_b - power_mean_db(ba[half:fb])                           # bass stripped vs what comes after
        I = np.array([np.clip(rise / 6.0, 0, 1), np.clip(roll, 0, 1), np.clip(brise / BRIGHT_OCT, 0, 1),
                      np.clip(strip / 9.0, 0, 1)])
        return I, {"rise_lu": round(float(rise), 2), "roll_x": round(float(2 ** roll), 2) if r_last >= 1 else 0.0,
                   "bright_oct": round(float(brise), 2), "bass_out_db": round(float(strip), 1)}

    def is_build(I, info, need):
        """a rising passage: indicator sum >= need, loudness rise + roll >= BUILD_RISE_MIN, loudness not falling."""
        return bool(I.sum() >= need and I[0] + I[1] >= BUILD_RISE_MIN and info.get("rise_lu", -1.0) >= 0.0)

    sections = []
    for si, (s, e) in enumerate(zip(starts, ends)):
        ts = 0.0 if si == 0 else float(beats[s])
        te = dur if e >= nb else float(beats[e])
        fa, fb = int(ts * FPS), max(int(te * FPS), int(ts * FPS) + 1)
        jb = np.searchsorted(bar_idx, [s, e])
        nbars = float(jb[1] - jb[0])
        if si == 0 and m and bar_idx[0] > 0:                                    # pickup beats before the first bar
            nbars += bar_idx[0] / max(float(g["bar_len"][0]), 1.0)
        sec = {"start_s": ts, "end_s": te, "start_beat": int(s), "end_beat": int(e), "bars": nbars,
               "start_bar": int(jb[0])}
        raw = {ax: frame_mean(curves[ax], fa, fb) for ax in CURVE_OF}
        # tension: indicators over the section's last half (>= 1 bar, <= 16 bars)
        jl = max(int(jb[0]), int(np.searchsorted(downbeats, 0.5 * (ts + te))))
        jl = min(jl, max(int(jb[1]) - 1, 0)); jl = max(jl, int(jb[1]) - 16)
        t0 = bt(jl) if jl < int(jb[1]) else ts
        I, info = indicators(max(t0, ts), te)
        raw["tension"] = float(I.sum())
        a2 = bt(int(jb[1]) - 2); a4 = bt(int(jb[1]) - 4)
        last2 = count(strong["snare"], a2, te) + count(strong["toms"], a2, te)
        prev2 = count(strong["snare"], a4, a2) + count(strong["toms"], a4, a2)
        sec["snare_accel"] = float(last2 / max(prev2, 1)) if last2 >= 4 else 1.0
        sec["tension_parts"] = {"loud": round(float(I[0]), 3), "roll": round(float(I[1]), 3),
                                "bright": round(float(I[2]), 3), "bass_out": round(float(I[3]), 3), **info}
        sec["raw"] = raw
        sec["_mean"] = (feat[:N_TIMBRE, s:e].mean(axis=1) if e > s else np.zeros(N_TIMBRE),
                        chroma[:, s:e].mean(axis=1) if e > s else np.zeros(12))
        sections.append(sec)

    for si, sec in enumerate(sections):                                        # impact: first bar vs the bar before
        if si == 0:
            sec["raw"]["impact"] = 0.0
            continue
        j = sec["start_bar"]
        a = int(sec["start_s"] * FPS)
        pb, nbt = int(bt(j - 1) * FPS), int(bt(j + 1) * FPS)
        if a - pb < 2 or nbt - a < 2:
            sec["raw"]["impact"] = 0.0
        else:
            sec["raw"]["impact"] = float(max(np.mean(loud_c[a:nbt]) - np.mean(loud_c[pb:a]), 0.0))

    for ax in AXES:
        vals = np.array([s["raw"][ax] for s in sections])
        if ax in ("tension", "impact"):
            sc = np.clip(vals / max(vals.max(), MIN_RANGE[ax]), 0.0, 1.0)
        else:
            sc = rel(vals, ax, vals.min(), vals.max())
        for s, v in zip(sections, sc):
            s.setdefault("score", {})[ax] = float(v)

    protos, occ = [], {}
    for s in sections:
        tz, cm = s.pop("_mean")
        v = np.r_[tz, 2 * cm / (np.linalg.norm(cm) + 1e-9)]
        v = v / (np.linalg.norm(v) + 1e-9)
        sims = [float(v @ p) for p in protos]
        if sims and max(sims) > REPEAT_SIM:
            rid = int(np.argmax(sims))
        else:
            rid = len(protos); protos.append(v)
        s["repeat_id"] = rid
        s["occurrence"] = occ.get(rid, 0); occ[rid] = s["occurrence"] + 1

    # ---------------- B. events
    # per-bar drums+bass loudness (power mean) -> the song's "full" level
    bar_low = np.array([power_mean_db(low[int(bt(j) * FPS):max(int(bt(j + 1) * FPS), int(bt(j) * FPS) + 1)])
                        for j in range(m)])
    full_lvl = float(np.percentile(bar_low, DROP_FULL_PCT)) if m else -120.0
    bar_bass = np.array([power_mean_db(ba[int(bt(j) * FPS):max(int(bt(j + 1) * FPS), int(bt(j) * FPS) + 1)])
                         for j in range(m)])
    bass_lvl = float(np.percentile(bar_bass, DROP_FULL_PCT)) if m else -120.0
    hit_any = np.sort(np.r_[strong["kick"], strong["snare"], strong["toms"], strong["cymbals"]])
    bar_kick = np.array([count(strong["kick"], bt(j), bt(j + 1)) for j in range(m)])
    groove = np.cumsum((bar_kick > 0) & (bar_low >= full_lvl - DROP_FULL_TOL_DB))     # groove bars up to and incl. j
    cands = []
    bar_tension = np.zeros(m)
    for j in range(1, m):
        t = float(downbeats[j])
        tA = bt(j + DROP_WIN_BARS); tB = bt(j - DROP_WIN_BARS)
        if tA - t < 0.5 or t - tB < 0.5:
            continue
        fa, fA, fB = int(t * FPS), int(tA * FPS), int(tB * FPS)
        g0 = int(0.1 * FPS)
        low_after = power_mean_db(low[fa + g0:fA]); low_before = power_mean_db(low[fB:fa - g0])
        bass_jump = power_mean_db(ba[fa + g0:fA]) - power_mean_db(ba[fB:fa - g0])
        k_after = count(strong["kick"], t - 0.05, tA)
        k_before = count(strong["kick"], tB, t - 0.1)
        ibi = float(np.median(np.diff(beats[max(0, bar_idx[j] - 4):bar_idx[j] + 5]))) if nb > 1 else 0.5
        on = count(hit_any, t - DROP_ON_HIT_S, t + 0.5 * ibi) > 0
        drum_jump = power_mean_db(dr[fa + g0:fA]) - power_mean_db(dr[fB:fa - g0])
        back = j - DROP_WIN_BARS - 1 >= 0 and groove[j - DROP_WIN_BARS - 1] >= DROP_GROOVE_BARS
        # build ending here: best window by indicator sum
        best, bL, binfo = np.zeros(4), 0, {}
        for L in BUILD_BARS:
            if j - L < 0:
                break
            I, info = indicators(bt(j - L), t)
            if I.sum() > best.sum() + 0.25 or (I.sum() >= BUILD_MIN and L > bL and I.sum() >= best.sum()):
                best, bL, binfo = I, L, info
        bar_tension[j] = best.sum()
        thin = (k_before <= DROP_THIN_RATIO * k_after) or (bass_jump >= DROP_BASS_OUT_DB)
        built = is_build(best, binfo, BUILD_MIN)
        jump = low_after - low_before
        bass_after = power_mean_db(ba[fa + g0:fA])
        kick_void = k_before <= DROP_THIN_RATIO * k_after
        why = ("bass" if bass_jump >= DROP_BASS_SLAM_DB and bass_after >= bass_lvl - DROP_FULL_TOL_DB and
                         (jump >= DROP_BASS_LOW_DB or k_before <= 0.5 * k_after or built) else
               "thinned" if thin and jump >= DROP_LOW_JUMP_DB else
               "drums" if kick_void and drum_jump >= DROP_DRUM_JUMP_DB else
               "build" if built and jump >= DROP_BUILD_JUMP_DB and k_before <= 0.5 * k_after else "")
        ok = bool(on and k_after >= DROP_KICKS_AFTER and low_after >= full_lvl - DROP_FULL_TOL_DB and why)
        rank = max(jump, 0.0) + 0.5 * min(max(bass_jump, 0.0), 24.0) + 0.25 * min(max(drum_jump, 0.0), 24.0)
        cands.append(dict(j=j, t=t, ok=bool(ok), why=why, rank=float(rank), jump=float(jump), bass_jump=float(bass_jump),
                          on=bool(on), back=bool(back), drum_jump=float(drum_jump), low_after=float(low_after), bass_after=float(bass_after), k_before=k_before,
                          k_after=k_after, thin=bool(thin), built=bool(built), I=best, L=bL, info=binfo,
                          mix_jump=frame_mean(mom60, fa + g0, fA) - frame_mean(mom60, fB, fa - g0)))
    if debug is not None:
        debug.extend(cands); debug.append({"full_lvl": full_lvl, "bass_lvl": bass_lvl, "typ_rate": typ_rate})
    drops = []
    for c in sorted([c for c in cands if c["ok"]], key=lambda c: -c["rank"]):
        if all(abs(c["j"] - d["j"]) >= DROP_GAP_BARS for d in drops):
            drops.append(c)
    drops.sort(key=lambda c: c["t"])
    promoted = lambda c: c["j"] >= DROP_GAP_BARS and (is_build(c["I"], c["info"], BUILD_MIN) or c["rank"] >= ENTRY_DROP_RANK)
    entries = [c for c in drops if not c["back"] and not promoted(c)]
    drops = [c for c in drops if c["back"] or promoted(c)]

    events = []
    for c in entries:
        events.append({"type": "entry", "t": c["t"], "strength_lu": round(c["mix_jump"], 2),
                       "low_jump_db": round(c["jump"], 2), "bass_jump_db": round(c["bass_jump"], 2),
                       "drum_jump_db": round(c["drum_jump"], 2), "kicks_after": c["k_after"], "why": c["why"]})
    for c in drops:
        prior = strong["kick"][(strong["kick"] < c["t"] - 0.1) & (strong["kick"] >= c["t"] - 16.0)]
        void = c["t"] - prior.max() if len(prior) else 16.0
        events.append({"type": "drop", "t": c["t"], "strength_lu": round(c["mix_jump"], 2),
                       "void_s": round(float(void), 2), "low_jump_db": round(c["jump"], 2),
                       "bass_jump_db": round(c["bass_jump"], 2), "drum_jump_db": round(c["drum_jump"], 2),
                       "kicks_before": c["k_before"],
                       "kicks_after": c["k_after"], "why": c["why"]})
    # builds: the best rising window ending at each drop first, then at louder section boundaries; no overlaps
    drop_j = {c["j"] for c in drops}
    by_j = {c["j"]: c for c in cands}
    want = [(by_j[j], True) for j in sorted(drop_j)]
    for s_ in sections[1:]:
        c = by_j.get(s_["start_bar"])
        if c is not None and c["j"] not in drop_j and s_["raw"]["impact"] >= BUILD_IMPACT_LU:
            want.append((c, False))
    kept = []
    for c, into in want:
        I = c["I"]
        if not c["L"] or not is_build(I, c["info"], BUILD_MIN if into else BUILD_MIN_SECTION):
            continue
        t0 = bt(c["j"] - c["L"])
        prev = [d["t"] for d in drops if d["t"] < c["t"] - 1e-6]
        if prev:
            t0 = max(t0, prev[-1])
        if t0 > bt(c["j"] - 2) + 1e-6:                   # clipped by the previous drop to < 2 bars: no build
            continue
        if any(t0 < k["until"] - 1e-6 and k["t"] < c["t"] - 1e-6 for k in kept):
            continue
        kept.append({"type": "build", "t": round(t0, 3), "until": c["t"], "score": round(float(I.sum() / 4), 3),
                     "bars": c["L"], "into_drop": into,
                     "parts": {"loud": round(float(I[0]), 2), "roll": round(float(I[1]), 2),
                               "bright": round(float(I[2]), 2), "bass_out": round(float(I[3]), 2), **c["info"]}})
    events.extend(kept)
    quiet = mom60 < SILENCE_LUFS
    k = 0
    while k < n_frames:
        if quiet[k]:
            q = k
            while q < n_frames and quiet[q]:
                q += 1
            if (q - k) / FPS >= SILENCE_S:
                events.append({"type": "silence", "t": k / FPS, "until": q / FPS})
            k = q
        else:
            k += 1
    events.sort(key=lambda e: e["t"])

    for s in sections:
        s.pop("start_bar", None)
    sec_bounds = np.array([[s["start_s"], s["end_s"]] for s in sections], np.float64)
    return dict(
        sections_json=np.array(json.dumps(sections)), events_json=np.array(json.dumps(events)),
        section_t=sec_bounds, section_beat=np.array([[s["start_beat"], s["end_beat"]] for s in sections], np.int32),
        section_repeat=np.array([s["repeat_id"] for s in sections], np.int16),
        novelty_bars=nov.astype(np.float32),
        drop_t=np.array([e["t"] for e in events if e["type"] == "drop"], np.float64),
        drop_jump_db=np.array([e["low_jump_db"] for e in events if e["type"] == "drop"], np.float32),
        build_t=np.array([[e["t"], e["until"]] for e in events if e["type"] == "build"], np.float64).reshape(-1, 2),
        bar_low_db=bar_low.astype(np.float32), bar_tension=bar_tension.astype(np.float32),
        dur_s=np.float64(dur), late_s=np.float64(late), n_beats=np.int32(nb),
        grid_ver=np.int32(int(g.get("ver", -1))), harmony_ver=np.int32(int(h.get("ver", -1))),
        curves_ver=np.int32(int(cv.get("ver", -1))),
    )


UPSTREAM = ("grid.npz", "harmony.npz", "curves.npz")


def _inputs_older(i):
    """structure.npz only counts as done when no upstream l4 file is newer (curves.py refreshes pulse in place at
    the same ver once grid.npz exists; harmony follows grid)."""
    try:
        t = os.path.getmtime(C.p(i, NAME))
        return all(os.path.getmtime(C.p(i, u)) <= t for u in UPSTREAM if os.path.exists(C.p(i, u)))
    except OSError:
        return False


if __name__ == "__main__":
    _cur = C.current
    C.current = lambda i, name, ver: _cur(i, name, ver) and (name != NAME or _inputs_older(i))
    C.run_cli(NAME, VER, compute)
