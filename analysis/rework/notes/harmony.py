"""Chroma, chords and key DERIVED from L2 notes (one source), plus the same decoder fed by audio chroma (baselines).

    from harmony import chroma_from_notes, beat_chroma, decode_chords, estimate_key
    C   = chroma_from_notes(notes_by_stem, dur, fps=60)          # (12, T) frame chroma, one row per pitch class
    Cb  = beat_chroma(C, beats, fps=60)                          # (12, n_beats-1)
    ch  = decode_chords(Cb, beats, bass=Bb)                      # [(t0, t1, 'C:maj'), ...]  (mir_eval labels)
    key = estimate_key(pc_histogram(notes_by_stem))              # 'A minor'

notes_by_stem: {stem: structured array from notes.notes_array or list of (pitch, t_on, t_off, strength)}.
"""
import numpy as np

PC = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
STEM_W = {"bass": 1.0, "guitar": 1.0, "piano": 1.0, "other": 1.0, "vocals": 0.5}

# ------------------------------------------------------------------------------------------------ chroma


def _rows(ev):
    if isinstance(ev, np.ndarray) and ev.dtype.names:
        return zip(ev["pitch"], ev["t_on"], ev["t_off"], ev["strength"])
    return ((r[0], r[1], r[2], r[3]) for r in ev)


def chroma_from_notes(notes_by_stem, dur, fps=60, stems=None, stem_w=None, decay_s=None):
    """(12, T) chroma: each note adds its strength to its pitch class over [t_on, t_off). decay_s: optional
    exponential decay inside a note (piano/guitar sustain), None = flat."""
    stem_w = stem_w or STEM_W
    T = int(np.ceil(dur * fps)) + 1
    C = np.zeros((12, T), np.float32)
    for st, ev in notes_by_stem.items():
        if stems is not None and st not in stems:
            continue
        w = stem_w.get(st, 1.0)
        for p, on, off, a in _rows(ev):
            i0, i1 = int(on * fps), max(int(off * fps), int(on * fps) + 1)
            i1 = min(i1, T)
            if i0 >= T:
                continue
            v = w * a
            if decay_s:
                v = v * np.exp(-np.arange(i1 - i0) / (decay_s * fps))
            C[int(p) % 12, i0:i1] += v
    return C


def bass_chroma_from_notes(notes_by_stem, dur, fps=60):
    """(12, T): only the LOWEST sounding note per frame (bass stem first, else the lowest of all stems)."""
    T = int(np.ceil(dur * fps)) + 1
    low = np.full(T, 999, np.int32)
    amp = np.zeros(T, np.float32)
    order = ["bass"] + [s for s in notes_by_stem if s != "bass"]
    for st in order:
        if st not in notes_by_stem:
            continue
        for p, on, off, a in _rows(notes_by_stem[st]):
            i0, i1 = int(on * fps), min(max(int(off * fps), int(on * fps) + 1), T)
            seg = slice(i0, i1)
            m = (low[seg] > p) & ((st == "bass") | (low[seg] == 999))
            low[seg] = np.where(m, p, low[seg])
            amp[seg] = np.where(m, a, amp[seg])
    B = np.zeros((12, T), np.float32)
    has = low < 999
    B[low[has] % 12, np.where(has)[0]] = amp[has]
    return B


def beat_chroma(C, beats, fps=60, agg=np.mean):
    """(12, n_beats-1): aggregate frame chroma between consecutive beats."""
    beats = np.asarray(beats)
    out = np.zeros((C.shape[0], max(len(beats) - 1, 0)), np.float32)
    for k in range(len(beats) - 1):
        i0, i1 = int(beats[k] * fps), max(int(beats[k + 1] * fps), int(beats[k] * fps) + 1)
        seg = C[:, i0:min(i1, C.shape[1])]
        if seg.shape[1]:
            out[:, k] = agg(seg, axis=1)
    return out


def pc_histogram(notes_by_stem, stem_w=None, stems=None):
    """12-vector: sum of strength x duration per pitch class (the key's input)."""
    stem_w = stem_w or STEM_W
    h = np.zeros(12)
    for st, ev in notes_by_stem.items():
        if stems is not None and st not in stems:
            continue
        for p, on, off, a in _rows(ev):
            h[int(p) % 12] += stem_w.get(st, 1.0) * a * (off - on)
    return h


def audio_chroma(y, sr, fps=60):
    """baseline: librosa chroma_cqt (as v1), resampled to the fps grid. (12, T)."""
    import librosa
    hop = 512
    C = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    t = np.arange(C.shape[1]) * hop / sr
    T = int(np.ceil(len(y) / sr * fps)) + 1
    tt = np.arange(T) / fps
    return np.stack([np.interp(tt, t, c) for c in C]).astype(np.float32)


# ------------------------------------------------------------------------------------------------ chords

QUALS = {  # intervals, weight of the 7th
    "maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10),
}


def _templates(vocab):
    labels, T = [], []
    for q in vocab:
        for r in range(12):
            t = np.zeros(12)
            for k, iv in enumerate(QUALS[q]):
                t[(r + iv) % 12] = 1.0 if k < 3 else 0.8
            labels.append(f"{PC[r]}:{q}")
            T.append(t / np.linalg.norm(t))
    return labels, np.array(T)


def decode_chords(Cb, beats, bass=None, vocab=("maj", "min"), bass_w=0.3, self_p=0.0, switch_cost=0.5,
                  n_thresh=0.05):
    """beat-level template matching + Viterbi with a constant switch cost.
    Cb: (12, n) beat chroma; bass: (12, n) beat bass chroma or None. Returns [(t0, t1, label)], 'N' for silence."""
    labels, T = _templates(vocab)
    roots = np.array([PC.index(l.split(":")[0]) for l in labels])
    n = Cb.shape[1]
    if n == 0:
        return []
    energy = Cb.sum(0)
    ref = np.percentile(energy[energy > 0], 90) if (energy > 0).any() else 1.0
    Cn = Cb / (np.linalg.norm(Cb, axis=0, keepdims=True) + 1e-9)
    S = T @ Cn                                                   # (K, n) cosine
    if bass is not None:
        Bn = bass / (bass.sum(0, keepdims=True) + 1e-9)
        S = S + bass_w * Bn[roots]
    # N state
    nscore = np.where(energy < n_thresh * ref, 2.0, -1.0)
    S = np.vstack([S, nscore[None]])
    labels = labels + ["N"]
    K = S.shape[0]
    # Viterbi: maximise sum of scores - switch_cost * (#changes)
    dp = S[:, 0].copy()
    bp = np.zeros((K, n), np.int32)
    for i in range(1, n):
        best = dp.argmax()
        stay = dp
        move = dp[best] - switch_cost
        bp[:, i] = np.where(stay >= move, np.arange(K), best)
        dp = np.maximum(stay, move) + S[:, i]
    path = np.zeros(n, np.int32)
    path[-1] = dp.argmax()
    for i in range(n - 1, 0, -1):
        path[i - 1] = bp[path[i], i]
    out = []
    for i in range(n):
        lab = labels[path[i]]
        if out and out[-1][2] == lab:
            out[-1][1] = float(beats[i + 1])
        else:
            out.append([float(beats[i]), float(beats[i + 1]), lab])
    return [tuple(x) for x in out]


# ------------------------------------------------------------------------------------------------ key

# Krumhansl-Kessler and Temperley (Kostka-Payne) major/minor profiles
PROFILES = {
    "kk": ([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
           [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]),
    "temperley": ([0.748, 0.060, 0.488, 0.082, 0.670, 0.460, 0.096, 0.715, 0.104, 0.366, 0.057, 0.400],
                  [0.712, 0.084, 0.474, 0.618, 0.049, 0.460, 0.105, 0.747, 0.404, 0.067, 0.133, 0.330]),
}


def estimate_key(h, profile="kk"):
    """'C major' / 'A minor' (mir_eval format) by Pearson correlation of a 12-vector with rotated profiles."""
    maj, mnr = (np.array(p, float) for p in PROFILES[profile])
    best, lab = -2, "C major"
    if not np.any(h):
        return lab
    for r in range(12):
        for prof, mode in ((maj, "major"), (mnr, "minor")):
            c = np.corrcoef(h, np.roll(prof, r))[0, 1]
            if c > best:
                best, lab = c, f"{PC[r]} {mode}"
    return lab
