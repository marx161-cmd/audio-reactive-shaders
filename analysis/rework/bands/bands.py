"""bands.py -- L2 'bands' and 'loudness', offline, zero-phase (REWORK_SPEC.md L2; 2026-11-17).

bands(audio, sr) -> dict(rows200=(T200, 120) float32, rows60=(T60, 120) float32, rate=200.0)
    The live chain's 120 bands (band_filters.design, orders from shader_bands.conf, 0 dB at the band centre) with the
    SAME level scale (block rms -> norm_db, -60..0 dB -> 0..1), but:
      * zero-phase: each band's exact live magnitude |H_b(f)| is applied in the frequency domain with NO phase
        (whole-signal FFT), so there is no group delay and no dispersion to compensate;
      * the band level comes from the band's analytic signal (no 2f ripple of block-rms on low bands; a steady
        sine gives the same rms as the live chain);
      * 200 Hz internal rate, frame i = the band power in the 5 ms window centred on t = i / 200 s;
      * envelope: the live attack/release follower is replaced by a SYMMETRIC (forward-backward) one-pole in the
        norm_db domain, ENV_TAU_S each way -- smooths like the live follower, adds no lag;
      * float, no clipping to 8 bit; values clipped to 0..1 like norm_db.
    rows60: frame k = t = k / 60 s; the max of the 200 Hz rows within +-1/120 s (keeps the peaks a 60 Hz drum rule
    triggers on; see RESULTS.md for the comparison with point sampling / polyphase resampling).
    Input: float32 mono (T,) or stereo (T, 2) / (2, T), any sr (44100 / 48000 tested), ALREADY at the song's playback
    level (-18 LUFS: x * 10 ** ((-18 - lufs) / 20)). Stereo is averaged to mono like the live tap / ffmpeg -ac 1.

loudness_scales(audio, sr) -> dict at 200 Hz and 60 Hz:
    punch_db   (~10 ms centred window of K-weighted power, -0.691 + 10 log10; same units as LUFS)
    momentary  (400 ms centred window, BS.1770 momentary loudness, LUFS)
    shortterm  (3 s centred window, EBU short-term, LUFS)
    K-weighting = pyloudnorm's BS.1770 filters, applied as magnitude-only (zero-phase) in the frequency domain;
    channel sum as BS.1770 (all channel gains 1.0 for L/R). Raw values, no song-relative scaling.
"""
import os, sys
import numpy as np
from scipy import fft as sfft

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))   # repo root
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import band_filters  # noqa: E402  (read-only import; the live definition of the bands)

RATE = 200.0          # internal frame rate
OUT_HZ = 60.0
ENV_TAU_S = 0.010     # forward-backward one-pole per direction (live: attack 20 ms / release 25 ms, causal)
H_FLOOR = 1e-7        # |H|^2 below this (-70 dB) is dropped: with signals <= 0 dBFS this is under the -60 dB floor
PAD_S = 2.0           # zero padding against circular wrap of the whole-signal FFT
N_BANDS = band_filters.N_BANDS


def _mono(audio):
    a = np.asarray(audio, dtype=np.float64)
    if a.ndim == 2:
        a = a.mean(axis=0) if a.shape[0] == 2 and a.shape[1] != 2 else a.mean(axis=1)
    return a


def _channels(audio):
    a = np.asarray(audio, dtype=np.float64)
    if a.ndim == 1:
        return a[None, :]
    return a if (a.shape[0] <= 2 and a.shape[1] > 2) else a.T


def _smooth(n, primes=(2, 3, 5, 7)):
    """n has no prime factor above 7 (pocketfft is fast on those; 44.1 kHz frames of 220.5 samples bring in 7^2)."""
    for p in primes:
        while n % p == 0:
            n //= p
    return n == 1


def _grid(n_samples, sr):
    """L frames at RATE covering the signal + pad; N = L * sr / RATE samples (integer: L even for 44.1 kHz)."""
    hop = sr / RATE
    L = int(np.ceil((n_samples + 2 * PAD_S * sr) / hop))
    step = 2 if abs(hop - round(hop)) > 1e-9 else 1
    while True:
        L += (-L) % step
        N = L * hop
        if abs(N - round(N)) < 1e-6 and _smooth(int(round(N))):
            return L, int(round(N))
        L += step


def _bp_mag2(b, order, f, fs=band_filters.FS_DEFAULT):
    """closed form of band_filters.design()'s |H|^2 (bilinear Butterworth bandpass, prewarped edges, 0 dB at centre):
    1 / (1 + x^(2N)), x = (W^2 - w0^2) / (W * bw), W = 2 fs tan(pi f / fs). Checked == response_pow (check_bands.py)."""
    f0 = band_filters.centre_hz(b)
    flo, fhi = f0 / np.sqrt(band_filters.R), f0 * np.sqrt(band_filters.R)
    wlo, whi = 2 * fs * np.tan(np.pi * flo / fs), 2 * fs * np.tan(np.pi * fhi / fs)
    w0s, bw = wlo * whi, whi - wlo
    W = 2 * fs * np.tan(np.pi * np.minimum(np.asarray(f, float), 0.4999 * fs) / fs)
    W = np.maximum(W, 1e-9)
    x = (W * W - w0s) / (W * bw)
    # centre normalisation of design(): |H(f0)| for the real centre f0 (W(f0)^2 != w0s exactly)
    W0 = 2 * fs * np.tan(np.pi * f0 / fs); x0 = (W0 * W0 - w0s) / (W0 * bw)
    return (1.0 + x0 ** (2 * order)) / (1.0 + x ** (2 * order))


def _skirt_hz(b, order, fs=band_filters.FS_DEFAULT):
    """frequencies where _bp_mag2 falls to H_FLOOR (solve x = +-x_max for W, unwarp), with a small margin."""
    f0 = band_filters.centre_hz(b)
    flo, fhi = f0 / np.sqrt(band_filters.R), f0 * np.sqrt(band_filters.R)
    wlo, whi = 2 * fs * np.tan(np.pi * flo / fs), 2 * fs * np.tan(np.pi * fhi / fs)
    w0s, bw = wlo * whi, whi - wlo
    xm = 1.05 * (1.0 / H_FLOOR) ** (1.0 / (2 * order))
    Whi = 0.5 * (xm * bw + np.sqrt((xm * bw) ** 2 + 4 * w0s))
    Wlo = w0s / Whi
    unwarp = lambda W: fs / np.pi * np.arctan(W / (2 * fs))
    return unwarp(Wlo), unwarp(Whi)


def _band_power(X, N, sr, L, n_frames, n_pad, designs):
    """per band: mean power of the zero-phase band signal in 1/RATE windows centred on frame times -> (n_frames, 120)."""
    f = np.arange(len(X)) * sr / N
    out = np.zeros((n_frames, N_BANDS))
    for b, sos in enumerate(designs):
        if sos is None:
            continue
        f0 = band_filters.centre_hz(b)
        # candidate range then exact threshold (cheap: response only on the candidate bins)
        lo_hz, hi_hz = _skirt_hz(b, len(sos))
        hi_hz = min(hi_hz, sr / 2)
        k0, k1 = int(lo_hz * N / sr), min(int(hi_hz * N / sr) + 1, len(X) - 1)
        h2 = _bp_mag2(b, len(sos), f[k0:k1 + 1])
        keep = np.nonzero(h2 > H_FLOOR)[0]
        if len(keep) == 0:
            continue
        a, z = k0 + keep[0], k0 + keep[-1]
        seg = X[a:z + 1] * np.sqrt(h2[keep[0]:keep[-1] + 1])
        q = int(np.ceil(len(seg) / L))                       # decimated samples per frame
        q = max(q, 2)
        while sfft.next_fast_len(q) != q:                     # keep M = L * q 5-smooth (fast ifft)
            q += 1
        M = L * q
        Z = np.zeros(M, dtype=np.complex128)
        idx = (np.arange(a, z + 1)) % M
        Z[idx] = seg
        an = sfft.ifft(Z, workers=1) * (2.0 * M / N)          # analytic band signal at rate RATE*q (|.| exact)
        p = 0.5 * (an.real ** 2 + an.imag ** 2)               # = local mean of y^2 for the real band signal
        # centred 1/RATE window at each frame time i/RATE  (frame i <-> decimated sample i*q + pad offset)
        c = np.concatenate([[0.0], np.cumsum(p)])
        centre = np.arange(n_frames) * q + n_pad * q
        lo = centre - q // 2
        hi = lo + q
        out[:, b] = (c[hi] - c[lo]) / q
    return out


def _fb_onepole(x, tau_s, rate, axis=0):
    """forward-backward one-pole smoother (zero lag), edges initialised to the edge value."""
    from scipy.signal import lfilter
    if tau_s <= 0:
        return x
    al = np.exp(-1.0 / (tau_s * rate))
    b, a = [1 - al], [1, -al]
    zi = lambda v: (al * v)[None, ...] if v.ndim else al * v
    y = lfilter(b, a, x, axis=axis, zi=zi(np.take(x, 0, axis=axis)))[0]
    y = np.flip(y, axis=axis)
    y = lfilter(b, a, y, axis=axis, zi=zi(np.take(y, 0, axis=axis)))[0]
    return np.flip(y, axis=axis)


def to_60(rows200, mode="max"):
    """200 Hz -> 60 Hz, frame k at k/60 s. mode: 'max' (max within +-1/120 s), 'point' (nearest), 'poly' (resample_poly)."""
    n60 = int(np.floor((len(rows200) - 1) / RATE * OUT_HZ)) + 1
    if mode == "poly":
        from scipy.signal import resample_poly
        r = resample_poly(rows200, 3, 10, axis=0, padtype="line")
        return np.clip(r[:n60], 0.0, 1.0) if rows200.ndim == 2 and rows200.max() <= 1.0 else r[:n60]
    t = np.arange(n60) / OUT_HZ
    if mode == "point":
        return rows200[np.clip(np.round(t * RATE).astype(int), 0, len(rows200) - 1)]
    lo = np.clip(np.ceil((t - 0.5 / OUT_HZ) * RATE - 1e-9).astype(int), 0, len(rows200) - 1)
    hi = np.clip(np.floor((t + 0.5 / OUT_HZ) * RATE + 1e-9).astype(int), 0, len(rows200) - 1)
    out = np.empty((n60,) + rows200.shape[1:], dtype=rows200.dtype)
    for k in range(n60):                       # 3-4 rows per frame
        out[k] = rows200[lo[k]:hi[k] + 1].max(axis=0)
    return out


def bands(audio, sr, env_tau_s=ENV_TAU_S, mode60="max", orders=None):
    x = _mono(audio)
    sr = float(sr)
    L, N = _grid(len(x), sr)
    n_pad = int(round(PAD_S * RATE))
    xp = np.zeros(N)
    s0 = int(round(n_pad * sr / RATE))
    xp[s0:s0 + len(x)] = x
    X = sfft.rfft(xp, workers=1)
    n_frames = int(np.floor(len(x) / sr * RATE)) + 1
    designs = band_filters.all_designs(orders)              # designed at 48 kHz exactly as the live plugin
    p = _band_power(X, N, sr, L, n_frames, n_pad, designs)
    nd = np.clip((20.0 * np.log10(np.sqrt(p) + 1e-9) + 60.0) / 60.0, 0.0, 1.0)
    nd[:, [b for b, d in enumerate(designs) if d is None]] = 0.0
    nd = np.clip(_fb_onepole(nd, env_tau_s, RATE), 0.0, 1.0).astype(np.float32)
    return dict(rows200=nd, rows60=to_60(nd, mode60), rate=RATE, out_hz=OUT_HZ)


# ---------------------------------------------------------------------------------------------------- loudness
def _k_weight_mag2(f, sr):
    """|H_K(f)|^2 of pyloudnorm's BS.1770 K-weighting (high shelf * high pass) designed at sr."""
    import pyloudnorm as pyln
    from scipy.signal import freqz
    m = pyln.Meter(int(sr))
    h = np.ones(len(f), dtype=complex)
    for flt in m._filters.values():
        _, hh = freqz(flt.b, flt.a, worN=f, fs=sr)
        h *= hh * flt.passband_gain
    return np.abs(h) ** 2


def k_power(audio, sr):
    """sum over channels of the zero-phase K-weighted signal squared (BS.1770 channel weights 1.0)."""
    ch = _channels(audio)
    n = ch.shape[1]
    N = sfft.next_fast_len(n + int(2 * PAD_S * sr), real=True)
    f = np.arange(N // 2 + 1) * sr / N
    g = np.sqrt(_k_weight_mag2(f, sr))
    s0 = int(PAD_S * sr)
    ms = np.zeros(n)
    for c in ch:
        xp = np.zeros(N); xp[s0:s0 + n] = c
        y = sfft.irfft(sfft.rfft(xp, workers=1) * g, n=N, workers=1)[s0:s0 + n]
        ms += y * y
    return ms


def _centred_mean(ms, sr, win_s, times):
    c = np.concatenate([[0.0], np.cumsum(ms)])
    w = max(int(round(win_s * sr)), 1)
    centre = np.round(times * sr).astype(int)
    lo = np.clip(centre - w // 2, 0, len(ms)); hi = np.clip(lo + w, 0, len(ms))
    lo = np.clip(hi - w, 0, len(ms))
    return (c[hi] - c[lo]) / np.maximum(hi - lo, 1)


def lufs(power):
    return -0.691 + 10.0 * np.log10(np.maximum(power, 1e-12))


def loudness_scales(audio, sr, punch_s=0.010, momentary_s=0.4, short_s=3.0):
    sr = float(sr)
    ms = k_power(audio, sr)
    dur = len(ms) / sr
    out = {}
    for tag, rate in (("200", RATE), ("60", OUT_HZ)):
        t = np.arange(int(np.floor(dur * rate)) + 1) / rate
        d = {"t": t}
        d["momentary"] = lufs(_centred_mean(ms, sr, momentary_s, t)).astype(np.float32)
        d["shortterm"] = lufs(_centred_mean(ms, sr, short_s, t)).astype(np.float32)
        if tag == "200":
            d["punch_db"] = lufs(_centred_mean(ms, sr, punch_s, t)).astype(np.float32)
        out[tag] = d
    # 60 Hz punch: max of the 200 Hz punch within +-1/120 s (a 10 ms punch between two 60 Hz frames is not lost)
    out["60"]["punch_db"] = to_60(out["200"]["punch_db"], "max")[:len(out["60"]["t"])]
    return out


def integrated_from_blocks(audio, sr):
    """BS.1770-4 gated integrated loudness from the zero-phase K-power (sanity check vs pyloudnorm)."""
    ms = k_power(audio, sr)
    step = int(0.1 * sr); w = int(0.4 * sr)
    c = np.concatenate([[0.0], np.cumsum(ms)])
    starts = np.arange(0, len(ms) - w + 1, step)
    z = (c[starts + w] - c[starts]) / w
    lj = lufs(z)
    z1 = z[lj > -70.0]
    if not len(z1):
        return -np.inf
    gr = lufs(z1.mean()) - 10.0
    z2 = z[(lj > -70.0) & (lj > gr)]
    return float(lufs(z2.mean()))
