"""L4 beats / downbeats / tempo curve / meter per bar (analysis/REWORK_SPEC.md, layer L4; R2).

No constant-tempo and no constant-bar assumption anywhere:
  - beat_this (final0) frame logits, 50 fps, from the MIX and (when present) from the DRUM stem;
  - drums and mix are fused per frame: where the drum stem carries the music (drum presence), its beat logit is
    averaged in; downbeats always lean on the mix (harmony changes mark the bar, drums alone often do not);
  - peak picking = beat_this's "minimal" postprocessor (local maxima within +-70 ms with p > 0.5), NO DBN,
    NO regularize_beats: the tempo may drift and the bar length may change from bar to bar;
  - bars = downbeats_vmeter: Viterbi over the beats, bar length 2..9 free to change at every bar, priors tuned on
    27 hand-timed charts (RESULTS.md);
  - tempo curve = 60 / inter-beat interval, median over 5 beats (robust to one misplaced beat, follows ramps);
  - meter per bar = number of beats from one downbeat to the next; meter segments = runs of equal bar length.

    from beats import BeatModel, beats
    m = BeatModel("cpu")                       # or "cuda" (wrap GPU jobs in flock /run/user/1000/gpu-rework.lock)
    out = beats(mix, drums_or_None, sr, model=m)
    out["beats"], out["downbeats"], out["tempo_curve"] (times, bpm), out["meter_per_bar"] (bar_start, n_beats)

mix / drums: float arrays (N,) or (C, N) or (N, C) at `sr`.
"""
import numpy as np

FPS = 50                 # beat_this frame rate
BT_SR = 22050

# drum presence: drum stem level relative to the mix level (both RMS over 1 s, dB). Below LO the drum stem is
# considered silent / bleed, above HI it carries the beat fully. Measured on GTZAN (see RESULTS.md).
PRES_LO_DB = -24.0
PRES_HI_DB = -14.0
DRUM_WEIGHT = 0.5        # max share of the drum logit in the fused BEAT logit where drums are fully present


def _mono(x):
    x = np.asarray(x, np.float32)
    if x.ndim == 2:
        x = x.mean(axis=0) if x.shape[0] <= 8 else x.mean(axis=1)
    return x


class BeatModel:
    """beat_this final0 -> frame logits (beat, downbeat) at 50 fps."""

    def __init__(self, device="cpu", checkpoint="final0"):
        from beat_this.inference import Audio2Frames
        self.a2f = Audio2Frames(checkpoint_path=checkpoint, device=device)

    def logits(self, x, sr):
        b, d = self.a2f(_mono(x), sr)
        return b.cpu().numpy().astype(np.float32), d.cpu().numpy().astype(np.float32)


# ----------------------------------------------------------------- fusion ---

def frame_rms_db(x, sr, n_frames, win_s=1.0):
    """RMS level in dB on the 50 fps grid, centred window of win_s."""
    x = _mono(x).astype(np.float64)
    hop = sr / FPS
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    half = int(win_s * sr / 2)
    centres = (np.arange(n_frames) * hop).astype(int)
    lo = np.clip(centres - half, 0, len(x))
    hi = np.clip(centres + half, 0, len(x))
    ms = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)
    return 10 * np.log10(ms + 1e-12)


def drum_presence(mix, drums, sr, n_frames):
    """0..1 per frame: how much the drum stem carries the music."""
    rel = frame_rms_db(drums, sr, n_frames) - frame_rms_db(mix, sr, n_frames)
    return np.clip((rel - PRES_LO_DB) / (PRES_HI_DB - PRES_LO_DB), 0.0, 1.0)


def fuse(mix_logits, drum_logits, presence, drum_weight=DRUM_WEIGHT, downbeat_from_drums=False):
    """per-frame fusion in probability space; returns fused (beat, downbeat) logits."""
    mb, md = mix_logits
    db, dd = drum_logits
    n = min(len(mb), len(db), len(presence))
    mb, md, db, dd, w = mb[:n], md[:n], db[:n], dd[:n], presence[:n] * drum_weight
    sig = lambda z: 1 / (1 + np.exp(-z))
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    pb = (1 - w) * sig(mb) + w * sig(db)
    pd = ((1 - w) * sig(md) + w * sig(dd)) if downbeat_from_drums else sig(md)
    return logit(pb).astype(np.float32), logit(pd).astype(np.float32)


# --------------------------------------------------------- peak picking ---

def _dedup(frames, width=1):
    out, p, c = [], None, 0
    for f in map(int, frames):
        if p is not None and f - p <= width:
            c += 1
            p += (f - p) / c
        else:
            if p is not None:
                out.append(p)
            p, c = float(f), 1
    if p is not None:
        out.append(p)
    return np.asarray(out, float)


def _peaks(z):
    from scipy.ndimage import maximum_filter1d
    m = maximum_filter1d(z, 7, mode="constant", cval=-1000.0)
    return np.nonzero((z == m) & (z > 0))[0]


def pick_minimal(beat_logit, downbeat_logit):
    """beat_this's 'minimal' postprocessor (numpy port): +-70 ms local maxima with p > 0.5, adjacent frames merged,
    each downbeat snapped to its nearest beat. No tempo or meter model."""
    bt = _dedup(_peaks(beat_logit)) / FPS
    dt = _dedup(_peaks(downbeat_logit)) / FPS
    if len(bt):
        dt = np.unique(bt[np.abs(bt[None, :] - dt[:, None]).argmin(axis=1)]) if len(dt) else dt
    return bt, dt


def pick_dbn(beat_logit, downbeat_logit, beats_per_bar=(3, 4), min_bpm=55.0, max_bpm=215.0):
    """beat_this's 'dbn' postprocessor (madmom DBNDownBeatTrackingProcessor). ONE bar length per song (the DBN
    has no transitions between bar lengths) -- kept only as a comparison candidate."""
    from madmom.features.downbeats import DBNDownBeatTrackingProcessor
    dbn = DBNDownBeatTrackingProcessor(beats_per_bar=list(beats_per_bar), min_bpm=min_bpm, max_bpm=max_bpm, fps=FPS)
    eps = 1e-5
    pb = 1 / (1 + np.exp(-beat_logit.astype(np.float64)))
    pd = 1 / (1 + np.exp(-downbeat_logit.astype(np.float64)))
    pb = pb * (1 - eps) + eps / 2
    pd = pd * (1 - eps) + eps / 2
    act = np.vstack((np.maximum(pb - pd, eps / 2), pd)).T
    out = dbn(act)
    if len(out) == 0:
        return np.zeros(0), np.zeros(0)
    return out[:, 0], out[out[:, 1] == 1][:, 0]


def dbn_windowed(beat_logit, downbeat_logit, beats_per_bar=(2, 3, 4, 5, 6, 7), win_s=40.0, ovl_s=6.0,
                 min_bpm=55.0, max_bpm=215.0):
    """madmom bar-pointer DBN on beat_this probabilities, run per window of win_s (+ovl_s overlap, cut at the overlap
    middle). Inside a window: one bar length, smooth tempo (no octave flips). Between windows the bar length and the
    tempo are free -> meter can change every ~win_s seconds (R2), at the cost of the DBN's smoothing. Also bounds RAM
    (a whole-song Viterbi of a 7-10 min song needs GBs)."""
    n = len(beat_logit)
    W, O = int(win_s * FPS), int(ovl_s * FPS)
    if W >= n:
        return pick_dbn(beat_logit, downbeat_logit, beats_per_bar, min_bpm, max_bpm)
    bt, dt = [], []
    s0 = 0
    while s0 < n:
        s1 = min(n, s0 + W + O)
        b, d = pick_dbn(beat_logit[s0:s1], downbeat_logit[s0:s1], beats_per_bar, min_bpm, max_bpm)
        lo = (s0 + (O // 2 if s0 > 0 else 0)) / FPS
        hi = (s1 - O // 2) / FPS if s1 < n else 1e9
        b, d = b + s0 / FPS, d + s0 / FPS
        bt.append(b[(b >= lo) & (b < hi)])
        dt.append(d[(d >= lo) & (d < hi)])
        s0 += W
    return np.concatenate(bt), np.concatenate(dt)


def pick_beat_dbn(beat_logit, min_bpm=55.0, max_bpm=215.0, transition_lambda=100):
    """beats only: madmom DBNBeatTrackingProcessor on beat_this's beat probability. Tempo may change (soft penalty,
    transition_lambda), there is NO bar / meter in this model."""
    from madmom.features.beats import DBNBeatTrackingProcessor
    p = 1 / (1 + np.exp(-beat_logit.astype(np.float64)))
    dbn = DBNBeatTrackingProcessor(min_bpm=min_bpm, max_bpm=max_bpm, fps=FPS, transition_lambda=transition_lambda)
    return np.asarray(dbn(p), float)


VMETER_SWITCH, VMETER_GAMMA = 0.1, 2.0
VMETER_PRIOR = {2: -2.0, 3: -0.5}          # tuned on the 27 chart references (tune_vmeter.py, RESULTS.md)


def downbeats_vmeter(beat_times, downbeat_logit, lengths=tuple(range(2, 10)), switch=VMETER_SWITCH, win=2,
                     gamma=VMETER_GAMMA, len_prior=VMETER_PRIOR):
    """Variable-meter bar labelling (Viterbi over the given beats). State = (bar length L, position p). Within a bar
    p -> p+1; after the last beat of a bar the next bar may have ANY length: same length with prob 1-switch, another
    one with switch/(n-1). Emission: the downbeat probability at the beat (max over +-win frames) for p = 1, its
    complement otherwise, ^gamma. len_prior {L: log weight} (optional) is paid at every bar start: it keeps the
    labelling from splitting a 4-beat bar into 2+2 when beat 3 carries a strong secondary accent. So bars can change length whenever the evidence says so (math rock, R2), but one
    stray downbeat peak does not create a 1-beat bar. Returns the downbeat times (a subset of beat_times)."""
    b = np.asarray(beat_times, float)
    if len(b) < 4:
        return b[:1]
    z = np.asarray(downbeat_logit, float)
    fr = np.clip(np.round(b * FPS).astype(int), 0, len(z) - 1)
    lo, hi = np.clip(fr - win, 0, len(z)), np.clip(fr + win + 1, 0, len(z))
    zz = np.array([z[l:h].max() for l, h in zip(lo, hi)])
    p = np.clip(1 / (1 + np.exp(-zz)), 1e-4, 1 - 1e-4)
    e1, e0 = gamma * np.log(p), gamma * np.log(1 - p)
    Ls = list(lengths)
    states = [(L, q) for L in Ls for q in range(1, L + 1)]
    S = len(states)
    first = np.array([q == 1 for L, q in states])
    sid = {s: i for i, s in enumerate(states)}
    nL = len(Ls)
    ls_same, ls_other = np.log(1 - switch), np.log(switch / max(nL - 1, 1))
    end_idx = np.array([sid[(L, L)] for L in Ls])
    start_idx = np.array([sid[(L, 1)] for L in Ls])
    # start anywhere (pickup bars are common)
    delta = np.where(first, e1[0], e0[0]) - np.log(S)
    back = np.zeros((len(b), S), np.int32)
    trans_LL = np.full((nL, nL), ls_other)
    np.fill_diagonal(trans_LL, ls_same)
    if len_prior is not None:                          # log-prior per bar length, paid at every bar start
        trans_LL = trans_LL + np.array([len_prior.get(L, 0.0) for L in Ls])[None, :]
    for i in range(1, len(b)):
        new = np.full(S, -np.inf)
        bp = np.zeros(S, np.int32)
        # within-bar advance
        for L in Ls:
            for q in range(2, L + 1):
                j = sid[(L, q)]
                new[j] = delta[sid[(L, q - 1)]]
                bp[j] = sid[(L, q - 1)]
        # bar end -> new bar start
        cand = delta[end_idx][:, None] + trans_LL           # from L (rows) to L' (cols)
        arg = cand.argmax(axis=0)
        new[start_idx] = cand[arg, np.arange(nL)]
        bp[start_idx] = end_idx[arg]
        delta = new + np.where(first, e1[i], e0[i])
        back[i] = bp
    s = int(delta.argmax())
    path = [s]
    for i in range(len(b) - 1, 0, -1):
        s = int(back[i, s])
        path.append(s)
    path = path[::-1]
    return b[first[np.array(path)]]


# ------------------------------------------------- tempo curve / meter ---

def tempo_curve(beat_times, k=5):
    """(times, bpm): one value per inter-beat interval at its midpoint, running median over k intervals.
    No global tempo: follows ramps and sudden changes (a change shows within ~k/2 beats)."""
    b = np.asarray(beat_times, float)
    if len(b) < 3:
        return np.zeros(0), np.zeros(0)
    ibi = np.diff(b)
    h = k // 2
    pad = np.pad(ibi, h, mode="edge")
    med = np.array([np.median(pad[i:i + k]) for i in range(len(ibi))])
    return (b[:-1] + b[1:]) / 2, 60.0 / med


def meter_per_bar(beat_times, downbeat_times):
    """(bar_start_times, beats_in_bar) for every bar between two downbeats (the last bar runs to the last beat and
    is reported only if it is at least as long as the previous one would predict -- otherwise it is partial)."""
    b = np.asarray(beat_times, float)
    d = np.asarray(downbeat_times, float)
    if len(b) == 0 or len(d) == 0:
        return np.zeros(0), np.zeros(0, int)
    idx = np.searchsorted(b, d - 1e-6)
    idx = np.unique(idx[idx < len(b)])
    starts = b[idx[:-1]]
    counts = np.diff(idx)
    return starts, counts.astype(int)


def meter_segments(bar_starts, counts, min_bars=2):
    """runs of equal bar length: [(t_start, n_bars, beats_per_bar)]. A run shorter than min_bars is still listed (an
    odd bar in math rock is real) but flagged by its n_bars; nothing is merged or overwritten."""
    segs = []
    for t, c in zip(bar_starts, counts):
        if segs and segs[-1][2] == c:
            segs[-1][1] += 1
        else:
            segs.append([float(t), 1, int(c)])
    return [tuple(s) for s in segs]


def meter_changes(bar_starts, counts, min_bars=2):
    """time + (from, to) of every change between two runs that are each >= min_bars long (stable meter changes)."""
    segs = [s for s in meter_segments(bar_starts, counts) if s[1] >= min_bars]
    return [(s2[0], s1[2], s2[2]) for s1, s2 in zip(segs, segs[1:]) if s1[2] != s2[2]]


# ----------------------------------------------------------- top level ---

def beats(mix, drums_or_None, sr, model=None, mix_logits=None, drum_logits=None):
    """L4 for one song. Without a drum stem: the first grid from the mix alone (seconds after download). With one:
    the refined grid (drums fused in where present). Logits may be passed in (cached) to skip the model."""
    if model is None and (mix_logits is None or (drums_or_None is not None and drum_logits is None)):
        model = BeatModel("cpu")
    if mix_logits is None:
        mix_logits = model.logits(mix, sr)
    if drums_or_None is not None:
        if drum_logits is None:
            drum_logits = model.logits(drums_or_None, sr)
        pres = drum_presence(mix, drums_or_None, sr, len(mix_logits[0]))
        bl, dl = fuse(mix_logits, drum_logits, pres)
        source = "mix+drums"
    else:
        bl, dl = mix_logits
        pres = None
        source = "mix"
    bt, _ = pick_minimal(bl, dl)                   # raw beats: no tempo model, no octave correction
    dt = downbeats_vmeter(bt, dl)                  # bars: variable-meter Viterbi (lengths 2..9, may change any bar)
    tc_t, tc_bpm = tempo_curve(bt)
    bar_t, bar_n = meter_per_bar(bt, dt)
    return {
        "beats": bt, "downbeats": dt,
        "tempo_curve": (tc_t, tc_bpm),
        "meter_per_bar": (bar_t, bar_n),
        "meter_segments": meter_segments(bar_t, bar_n),
        "meter_changes": meter_changes(bar_t, bar_n),
        "drum_presence": pres, "source": source,
    }
