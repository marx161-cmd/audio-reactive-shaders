"""Reader for the Rust live-analysis block (shader-audio, crate audio-core; plan: AUDIO_RUST_HANDOFF.md).

The writer publishes ONE fixed-size block at /dev/shm/shader_analysis, 60 times a second, under a seqlock (the u32
`seq` field: odd = mid-write), and writes the block's layout next to it (shader_analysis.layout.json). This reader
builds its numpy record type FROM that layout file, so there is no hand-copied struct to keep in sync.

Events go the other way as text datagrams (shader-audio's src/main.rs header lists them): AnalysisReader.send().
"""
import json
import mmap
import os
import socket

import numpy as np

PATH = "/dev/shm/shader_analysis"
SOCK = os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "shader-audio.sock")
_NP = {"u32": "<u4", "i64": "<i8", "f64": "<f8", "f32": "<f4"}


class AnalysisReader:
    def __init__(self, path=PATH, sock=SOCK):
        self.path, self.sock_path = path, sock
        self._lay_path = path + ".layout.json"
        self._lay_mtime = None
        self._mm = None
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._open()

    def _open(self):
        self._lay_mtime = os.path.getmtime(self._lay_path)
        with open(self._lay_path) as f:
            lay = json.load(f)
        self.layout = lay
        self.size = lay["size"]
        self._seq_off = lay["seq_offset"]
        self.dtype = np.dtype({"names": [f["name"] for f in lay["fields"]],
                               "formats": [(_NP[f["type"]], (f["count"],)) if f["count"] > 1 else _NP[f["type"]]
                                           for f in lay["fields"]],
                               "offsets": [f["offset"] for f in lay["fields"]], "itemsize": lay["size"]})
        # the uniforms: every f32 field named u_*; single values as floats, vectors as tuples
        self.uniform_names = [f["name"] for f in lay["fields"] if f["name"].startswith("u_") and f["type"] == "f32"]
        self.info_names = [f["name"] for f in lay["fields"] if f["type"] == "f32" and f["count"] == 1
                           and not f["name"].startswith("u_")]
        fd = os.open(self.path, os.O_RDONLY)
        try:
            if os.fstat(fd).st_size < self.size:
                raise OSError(f"{self.path} is shorter than its layout ({self.size} bytes)")
            self._mm = mmap.mmap(fd, self.size, prot=mmap.PROT_READ)
        finally:
            os.close(fd)

    def stale_layout(self):
        """True when the writer was restarted with another layout (check now and then; then build a new reader)."""
        try:
            return os.path.getmtime(self._lay_path) != self._lay_mtime
        except OSError:
            return False

    def read(self):
        """One consistent block as a numpy record (a copy), or None if the writer kept tearing it."""
        mm, off = self._mm, self._seq_off
        for _ in range(8):
            raw = mm[:self.size]
            g = int.from_bytes(raw[off:off + 4], "little")
            if g % 2 == 0 and g == int.from_bytes(mm[off:off + 4], "little"):
                return np.frombuffer(raw, dtype=self.dtype)[0]
        return None

    def uniforms(self, blk):
        """{u_name: float or tuple} from a block."""
        out = {}
        for n in self.uniform_names:
            v = blk[n]
            out[n] = float(v) if v.ndim == 0 else tuple(float(x) for x in v)
        return out

    def info(self, blk):
        """the non-uniform scalars (beat_source, beat_odf, music_score, mode, chord_id, tap_bpm, delay_s ...)."""
        return {n: float(blk[n]) for n in self.info_names}

    def send(self, text):
        """An event line to the writer; silently dropped when it is not running."""
        try:
            self._sock.sendto(text.encode(), self.sock_path)
            return True
        except OSError:
            return False


if __name__ == "__main__":
    import time
    r = AnalysisReader()
    print(f"block {r.size} bytes, {len(r.uniform_names)} uniforms")
    for _ in range(5):
        b = r.read()
        u, i = r.uniforms(b), r.info(b)
        print(f"seq {int(b['seq'])} bpm {u['u_beat_bpm']:.1f} conf {u['u_beat_conf']:.2f} count {float(b['beat_count']):.2f} "
              f"source {i['beat_source']:.0f} mode {i['mode']:.0f} kick {u['u_kick']:.2f} rms {u['u_rms']:.2f} "
              f"bands max {float(b['bands'].max()):.2f} clean lit {int((b['clean'] > 0.05).sum())}")
        time.sleep(1.0)
