"""L1 separation, batched across chunks AND songs (analysis/REWORK_SPEC.md, 2026-11-17).

Same math as demucs' official path (demucs.api.Separator.separate_tensor -> apply_model(split=True, overlap=0.25,
transition_power=1)), with shifts=0 (deterministic; the official default 1 is ONE random offset, no averaging):
  - the whole track normalised: ref = mean over channels; (wav - ref.mean()) / (ref.std() + 1e-8); undone at the end
  - chunks of segment_length = int(segment * sr) at stride int((1 - overlap) * segment_length)
  - each chunk = TensorChunk.padded(valid_length): real neighbour audio, zeros only past the track ends
  - model forward, center_trim to the chunk's length, triangle weight, overlap-add, / sum of weights
The only change: chunks from several songs are stacked into ONE forward call of `batch` chunks (HTDemucs normalises
each batch element on its own, so batching does not change any chunk's output).

    sep = BatchSeparator(load("htdemucs_6s", "cuda"), batch=16)
    for song_id, stems, sources in sep.run(iter_of((song_id, stereo_float32_2xN))):  ...   # stems (S, 2, N) float32
"""
import contextlib

import numpy as np
import torch as th
from demucs.apply import BagOfModels, TensorChunk, center_trim
from demucs.pretrained import get_model


def load(name="htdemucs_6s", device="cuda"):
    """the single HTDemucs inside the pretrained bag (all bag weights 1 -> identical output to the bag)."""
    bag = get_model(name)
    if isinstance(bag, BagOfModels):
        assert len(bag.models) == 1 and all(w == 1.0 for w in bag.weights[0]), "multi-model bag: not supported here"
        m = bag.models[0]
    else:
        m = bag
    return m.to(device).eval()


class _Song:
    def __init__(self, sid, wav, n_src, device="cpu"):
        wav = wav.to(device)
        ref = wav.mean(0)
        self.id = sid
        self.mean, self.std = ref.mean(), ref.std() + 1e-8
        self.wav = (wav - self.mean) / self.std                       # (2, N) cpu float32
        n = wav.shape[-1]
        self.out = th.zeros(n_src, wav.shape[0], n, device=device)
        self.sumw = th.zeros(n, device=device)
        self.left = 0


class BatchSeparator:
    def __init__(self, model, batch=16, overlap=0.25, device="cuda", autocast_dtype=None, gpu_accum=False, mono_out=False):
        # gpu_accum (2026-11-18): chunks, overlap-add and the final normalisation stay on the GPU (the CPU-side blend +
        # an ~800 MB copy per batch left an H100 idle most of the time); mono_out: return (S, N) channel means
        self.m, self.batch, self.device = model, int(batch), device
        self.acc_dev = device if gpu_accum else "cpu"
        self.mono_out = mono_out
        self.sr = model.samplerate
        self.seg_len = int(model.segment * self.sr)
        self.stride = int((1 - overlap) * self.seg_len)
        self.valid = model.valid_length(self.seg_len)
        w = th.cat([th.arange(1, self.seg_len // 2 + 1), th.arange(self.seg_len - self.seg_len // 2, 0, -1)]).float()
        self.weight = (w / w.max()).to(self.acc_dev)
        self.amp = autocast_dtype                                       # None = fp32 (the reference)
        self.sources = list(model.sources)

    def _forward(self, x):
        ctx = th.autocast("cuda", dtype=self.amp) if self.amp is not None else contextlib.nullcontext()
        with th.no_grad(), ctx:
            y = self.m(x.to(self.device)).float()
        return y if self.acc_dev != "cpu" else y.cpu()

    def _flush(self, pending, n):
        items, rest = pending[:n], pending[n:]
        y = self._forward(th.stack([it[3] for it in items]))
        done = []
        for (s, off, length, _), yy in zip(items, y):
            yy = center_trim(yy, length)
            s.out[..., off:off + length] += self.weight[:length] * yy
            s.sumw[off:off + length] += self.weight[:length]
            s.left -= 1
            if s.left == 0:
                assert s.sumw.min() > 0
                stems = (s.out / s.sumw) * s.std + s.mean
                if self.mono_out:
                    stems = stems.mean(dim=1)
                done.append((s.id, stems.cpu().numpy(), self.sources))
                s.out = s.sumw = s.wav = None
        return rest, done

    def run(self, songs):
        """songs: iterable of (id, stereo float32 array (2, N) at the model's rate). Yields (id, stems (S, 2, N), sources)
        as soon as a song's last chunk is back. Keeps at most ~one batch of songs' chunks in flight."""
        pending = []
        for sid, wav in songs:
            s = _Song(sid, th.as_tensor(np.ascontiguousarray(wav), dtype=th.float32), len(self.sources), self.acc_dev)
            offs = list(range(0, s.wav.shape[-1], self.stride))
            s.left = len(offs)
            for off in offs:
                ch = TensorChunk(s.wav, off, self.seg_len)
                pending.append((s, off, ch.length, ch.padded(self.valid)))
                if len(pending) >= self.batch:
                    pending, done = self._flush(pending, self.batch)
                    yield from done
        while pending:
            pending, done = self._flush(pending, self.batch)
            yield from done
