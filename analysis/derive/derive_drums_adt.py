"""L3 drum hits with ADTOF (2026-11-18, replaces DrumSep: same/better F on MDB-Drums for kick snare hats cymbals, toms
0.38 vs 0.50, ~6 s/song on CPU instead of ~40 s GPU). Input = the htdemucs_6s drums stem (Opus mono).
-> derived/<id>/drum_hits.npz: per drum (kick snare toms hh cymbals) (k,3) = time s, ADTOF activation at the peak,
   peak dBFS of the stem around the hit at the -18 LUFS playback level; + gain_db, lufs, method. Tag 'adt'."""
import os, sys, time, tempfile
import numpy as np, torch, soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "rework")
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(R, "drums")); sys.path.insert(0, os.path.join(R, "adt", "src", "src"))
import common as C
import hits as H
from adtof_pytorch import create_frame_rnn_model, calculate_n_bins, get_default_weights_path, load_pytorch_weights
from adtof_pytorch.model import load_audio_for_model
from adtof_pytorch.post_processing import PeakPicker, FRAME_RNN_THRESHOLDS, LABELS_5
torch.set_num_threads(int(os.environ.get("ADT_THREADS", "4")))
NAMES = {35: "kick", 38: "snare", 47: "toms", 42: "hh", 49: "cymbals"}
FPS = 100
m = create_frame_rnn_model(calculate_n_bins()); m.eval()
m = load_pytorch_weights(m, get_default_weights_path(), strict=False)
pick = PeakPicker(thresholds=FRAME_RNN_THRESHOLDS, fps=FPS)
ids = C.idmap()
tmp = tempfile.mkdtemp(prefix="adt_", dir="/dev/shm")
wav = os.path.join(tmp, "d.wav")

def gain_of(i):
    src = ids.get(i) or ids.setdefault(i, C.idmap().get(i))
    t = os.path.expanduser("~/.cache/shader-music/loudness.tsv")
    if src and os.path.isfile(t):
        for line in open(t, encoding="utf-8", errors="replace"):
            p, _, v = line.rstrip("\n").rpartition("\t")
            if p == src:
                return -18.0 - float(v), float(v), "loudness.tsv"
    mix = C.decode(src, 2) if src else None
    return H.loudness_gain(mix, path=None) if mix is not None else (0.0, float("nan"), "none")

while True:
    n = 0
    for i in C.ready_songs():
        if os.path.exists(os.path.join(C.DERIVED, i, "adt.done")) or C.seconds(i) > 20 * 60:
            continue
        if not C.claim(i, "adt"):
            continue
        t0 = time.time()
        dr = C.decode(os.path.join(C.STEMS, i, "drums.opus"), 1)
        if dr is None:
            continue
        sf.write(wav, dr, C.SR)
        with torch.no_grad():
            act = m(load_audio_for_model(wav)).numpy()          # (1, frames, 5)
        pk = pick.pick(act, labels=LABELS_5, label_offset=0)[0]
        gain, lufs, how = gain_of(i)
        lvl = np.abs(dr) * 10 ** (gain / 20)
        out = {}
        for c, lab in enumerate(LABELS_5):
            ts = np.asarray(sorted(np.ravel(pk.get(lab, []))), dtype=np.float64)
            rows = []
            for t in ts:
                f = min(int(round(t * FPS)), act.shape[1] - 1)
                a, b = max(0, int((t - 0.010) * C.SR)), int((t + 0.030) * C.SR)
                pkv = lvl[a:b].max() if b > a else 0.0
                rows.append((t, float(act[0, max(0, f - 2):f + 3, c].max()), 20 * np.log10(max(pkv, 1e-6))))
            out[NAMES[lab]] = np.asarray(rows, dtype=np.float32).reshape(-1, 3)
        np.savez_compressed(os.path.join(C.DERIVED, i, "drum_hits.npz"), gain_db=gain, lufs=lufs, lufs_from=how,
                            method="ADTOF-pytorch frame_rnn on htdemucs_6s drums stem (opus mono)", **out)
        C.done(i, "adt"); n += 1
        print(f"{time.strftime('%T')} adt {i} " + " ".join(f"{k}:{len(v)}" for k, v in out.items()) + f" ({time.time() - t0:.1f} s)", flush=True)
    if n == 0:
        if C.ONCE:
            break
        time.sleep(60)
