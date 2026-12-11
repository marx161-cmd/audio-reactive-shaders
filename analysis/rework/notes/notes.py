"""L2 notes: note transcription per pitched stem (REWORK_SPEC.md, L2 'notes').

    from notes import notes
    ev = notes(stem_mono_float32, sr, stem="bass")      # -> list of (pitch_midi, t_on, t_off, strength)

Model: Spotify basic-pitch (ICASSP 2022, ONNX on CPU, ~17k params). It looks at the stem through a harmonic CQT
(3 bins/semitone, ~0.75 s receptive context in its 2 s windows) and emits three posteriorgrams at 86.13 frames/s
(hop 256 @ 22050 = 11.6 ms): note (pitch present), onset, contour. Here:

  pitch   = the note head's pitch row, decided over the WHOLE note (long look); `cents` = median contour offset
  t_on    = the onset head's peak (11.6 ms grid), then REFINED on a short look: the strongest rise of a 2.9 ms-hop
            log-energy envelope of the stem (band around the note's own fundamental + 2 harmonics, 512-pt STFT) within
            [-40, +25] ms of it (kept unrefined when no clear rise is there: legato / slides)
  t_off   = the frame where the note head falls below frame_thresh (11.6 ms grid)
  strength= mean note-head posterior over the note (0..1, the model's confidence; NOT loudness)
  level_db= stem RMS (dBFS, 46 ms) at the note's first 100 ms, in `notes_array` only -- the loudness of the note

Per-stem pitch ranges cut out-of-range junk (htdemucs bleed): see RANGES.
"""
import numpy as np

SR = 22050
HOP = 256
FPS = SR / HOP                                     # 86.13
RANGES = {"bass": (24, 67), "guitar": (38, 90), "piano": (21, 108), "vocals": (40, 84), "other": (24, 108)}
# per-stem decode thresholds (basic-pitch defaults: onset 0.5, frame 0.3, min 127.7 ms)
THRESH = {"bass": (0.5, 0.3, 0.09), "guitar": (0.5, 0.3, 0.09), "piano": (0.5, 0.3, 0.06),
          "vocals": (0.5, 0.3, 0.09), "other": (0.5, 0.3, 0.09)}

_model = None


def _get_model():
    global _model
    if _model is None:
        import logging
        logging.getLogger().setLevel(logging.ERROR)
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import Model
        import os
        import onnxruntime as ort
        _model = Model(ICASSP_2022_MODEL_PATH)
        so = ort.SessionOptions()                       # bounded threads (shared box): NOTES_THREADS, default 2
        so.intra_op_num_threads = int(os.environ.get("NOTES_THREADS", "2"))
        so.inter_op_num_threads = 1
        onnx_path = str(ICASSP_2022_MODEL_PATH).replace("nmp", "nmp.onnx") if not str(ICASSP_2022_MODEL_PATH).endswith(".onnx") else str(ICASSP_2022_MODEL_PATH)
        _model.model = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    return _model


def posteriorgrams(y, sr=SR):
    """basic-pitch model output for a mono float array: dict note (T, 88), onset (T, 88), contour (T, 264)."""
    from basic_pitch.constants import AUDIO_N_SAMPLES
    from basic_pitch.inference import unwrap_output
    if sr != SR:
        import soxr
        y = soxr.resample(y, sr, SR)
    y = np.asarray(y, dtype=np.float32)
    m = _get_model()
    n_olap = 30
    olap = n_olap * HOP
    hop = AUDIO_N_SAMPLES - olap
    x = np.concatenate([np.zeros(olap // 2, np.float32), y])
    out = {"note": [], "onset": [], "contour": []}
    wins = []
    for i in range(0, len(x), hop):
        w = x[i:i + AUDIO_N_SAMPLES]
        if len(w) < AUDIO_N_SAMPLES:
            w = np.pad(w, (0, AUDIO_N_SAMPLES - len(w)))
        wins.append(w)
    for b in range(0, len(wins), 16):
        batch = np.stack(wins[b:b + 16])[:, :, None]
        for k, v in m.predict(batch).items():
            out[k].append(v)
    return {k: unwrap_output(np.concatenate(v), len(y), n_olap) for k, v in out.items()}


def _short_env(y, midi_lo, midi_hi):
    """2.9 ms-hop log-energy envelope of y restricted to [midi_lo, midi_hi] Hz band (512-pt STFT, hann)."""
    import scipy.signal as ss
    f, t, Z = ss.stft(y, fs=SR, nperseg=512, noverlap=512 - 64, boundary=None, padded=False)
    lo, hi = 440 * 2 ** ((midi_lo - 69) / 12), 440 * 2 ** ((midi_hi - 69) / 12)
    sel = (f >= lo * 0.9) & (f <= hi * 1.1)
    if not sel.any():
        sel = np.abs(f - lo).argmin() == np.arange(len(f))
    e = np.log10((np.abs(Z[sel]) ** 2).sum(0) + 1e-10)
    return t, e


def _refine_onsets(y, ev, win=(-0.040, 0.025), min_rise_db=3.0):
    """move each onset to the steepest rise of a short-look envelope near it (one envelope per octave band)."""
    if not ev:
        return ev
    env_cache = {}
    out = []
    for (p, on, off, a) in ev:
        band = int(p // 12)
        if band not in env_cache:
            lo, hi = band * 12 - 1, band * 12 + 12 + 19          # fundamental octave + 2nd/3rd harmonic
            t, e = _short_env(y, lo, hi)
            # rise over 4 hops (11.6 ms): e[i+4]-e[i] in dB, placed at the midpoint
            r = np.full_like(e, -np.inf)
            r[2:-2] = 10 * (e[4:] - e[:-4])
            env_cache[band] = (t + (512 / 2) / SR, r)          # stft frame centre time
        t, r = env_cache[band]
        i0, i1 = np.searchsorted(t, on + win[0]), np.searchsorted(t, on + win[1])
        if i1 > i0:
            j = i0 + int(np.argmax(r[i0:i1]))
            if r[j] >= min_rise_db:
                on = float(min(t[j], off - 0.02))
        out.append((p, on, off, a))
    return out


def notes_array(y, sr=SR, stem="other", refine=False, post=None):
    """structured array (pitch, t_on, t_off, strength, cents, level_db), sorted by t_on."""
    from basic_pitch.note_creation import model_frames_to_time, output_to_notes_polyphonic
    if sr != SR:
        import soxr
        y = soxr.resample(y, sr, SR)
    y = np.asarray(y, dtype=np.float32)
    post = post if post is not None else posteriorgrams(y, SR)
    lo, hi = RANGES.get(stem, (21, 108))
    o_th, f_th, min_len_s = THRESH.get(stem, (0.5, 0.3, 0.09))
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)                       # noqa: E731
    ev = output_to_notes_polyphonic(post["note"], post["onset"], onset_thresh=o_th, frame_thresh=f_th,
                                    min_note_len=int(round(min_len_s * FPS)), infer_onsets=True,
                                    max_freq=hz(hi + 0.5), min_freq=hz(lo - 0.5), melodia_trick=True)
    times = model_frames_to_time(post["note"].shape[0] + 1)
    ev = [(int(p), float(times[s]), float(times[min(e, len(times) - 1)]), float(a)) for s, e, p, a in ev]
    if refine:
        ev = _refine_onsets(y, ev)
    ev.sort(key=lambda r: (r[1], r[0]))
    # cents from the contour head (3 bins / semitone, bin 0 = midi 21)
    C = post["contour"]
    n = len(ev)
    arr = np.zeros(n, dtype=[("pitch", "i2"), ("t_on", "f4"), ("t_off", "f4"), ("strength", "f4"),
                             ("cents", "f4"), ("level_db", "f4")])
    for k, (p, on, off, a) in enumerate(ev):
        i0, i1 = int(on * FPS), max(int(off * FPS), int(on * FPS) + 1)
        cb = (p - 21) * 3 + 1
        seg = C[i0:i1, max(cb - 1, 0):cb + 2]
        cents = 0.0
        if seg.size and seg.sum() > 0:
            w = seg.sum(0)
            cents = float(((np.arange(seg.shape[1]) - (1 if cb >= 1 else 0)) * w).sum() / w.sum() * 33.3)
        s0, s1 = int(on * SR), int(min(on + 0.1, off) * SR)
        rms = np.sqrt(np.mean(y[s0:max(s1, s0 + 1)] ** 2) + 1e-12)
        arr[k] = (p, on, off, a, cents, 20 * np.log10(rms))
    return arr


def notes(stem_audio, sr, stem="other", refine=False):
    """-> list of (pitch_midi, t_on, t_off, strength). See module doc."""
    a = notes_array(stem_audio, sr, stem=stem, refine=refine)
    return [(int(r["pitch"]), float(r["t_on"]), float(r["t_off"]), float(r["strength"])) for r in a]
