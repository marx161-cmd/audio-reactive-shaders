"""L4 beat activations for every song with stems (GPU, main ROCm venv): beat_this logits of the MIX and of the DRUMS stem
+ 1 s RMS level curves (the L4 harness format, extract_gpu.py). -> derived/<id>/beat_act.npz. Bar labelling = later."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "rework", "beats"))
import common as C
from beats import BeatModel, frame_rms_db
# DERIVE_BEATS_DEVICE (2026-11-18): default "cuda" (dGPU, unchanged). "cpu" = no second dGPU process next to restsep
# (dGPU hang 2026-11-18 13:08); then also DERIVE_BEATS_THREADS (torch threads, default 4) and start it with
# CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= so it never opens the GPU. Same model, same output format.
DEVICE = os.environ.get("DERIVE_BEATS_DEVICE", "cuda")
if DEVICE == "cpu":
    import torch
    torch.set_num_threads(int(os.environ.get("DERIVE_BEATS_THREADS", "4")))
bm = BeatModel(device=DEVICE)
ids = C.idmap()
while True:
    n = 0
    for i in C.ready_songs():
        if C.seconds(i) > 20 * 60:       # long files (mixes, albums) OOM the cap -> later pass (2026-11-18)
            lf = os.path.join(C.DERIVED, i, "beats.long")
            if not os.path.exists(lf):
                os.makedirs(os.path.dirname(lf), exist_ok=True); open(lf, "w").close()
            continue
        if not C.claim(i, "beats"):
            continue
        src = ids.get(i) or ids.setdefault(i, C.idmap().get(i))
        mix = C.decode(src, 2) if src else None
        dr = C.decode(os.path.join(C.STEMS, i, "drums.opus"), 1)
        if mix is None or dr is None:
            continue
        mb, md = bm.logits(mix, C.SR)
        db, dd = bm.logits(np.stack([dr, dr]), C.SR)
        nf = len(mb)
        np.savez_compressed(os.path.join(C.DERIVED, i, "beat_act.npz"), mix_b=mb, mix_d=md,
                            mix_db=frame_rms_db(mix, C.SR, nf).astype(np.float32), dr_b=db, dr_d=dd,
                            dr_db=frame_rms_db(np.stack([dr, dr]), C.SR, len(db)).astype(np.float32), fps=50)
        C.done(i, "beats"); n += 1
        print(f"{time.strftime('%T')} beats {i} {nf} frames", flush=True)
    if n == 0:
        if C.ONCE:
            break
        time.sleep(60)
