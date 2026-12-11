"""pack_codec.py -- the compact band coding of the song packs (pack v2, 2026-12-03).

A pack (or a stem side file) may store a u8 band array X_u8 (bands, frames) as X_d8 instead: int8, the change from the
previous frame along the LAST axis, modulo 256 (frame 0 = the value itself). Exact: decode(encode(a)) == a, bit for bit.
It deflates ~20-25 % smaller than the plain u8 array (band rows change smoothly over time).

Readers never see the coding: open_pack(path)[\"X_u8\"] decodes X_d8 on the fly, `files` lists X_u8 (not X_d8), and
npz_shape(path, \"X_u8\") answers from the X_d8 header. The phone does the same in ShaderEditor's SongPack.java.

pack v2 also drops bands200_u8 (nothing read it; the 200/s bands stay in derived/<id>/bands_mix.npz on comrade).
song_spectrum200 then falls back to the 60/s bands (rate 60).
"""
import zipfile
import numpy as np

SUFFIX_CODED, SUFFIX_PLAIN = "_d8", "_u8"


def encode_d8(u8):
    """(..., frames) u8 -> (..., frames) int8 time-delta (mod 256)."""
    u = np.asarray(u8, np.uint8)
    d = np.empty_like(u)
    d[..., :1] = u[..., :1]
    np.subtract(u[..., 1:], u[..., :-1], out=d[..., 1:])        # uint8 wraps mod 256
    return np.ascontiguousarray(d.view(np.int8))


def decode_d8(d8):
    """inverse of encode_d8 -> u8."""
    return np.cumsum(np.asarray(d8).view(np.uint8), axis=-1, dtype=np.uint8)


def plain_name(k):
    return k[:-len(SUFFIX_CODED)] + SUFFIX_PLAIN if k.endswith(SUFFIX_CODED) else k


def coded_name(k):
    return k[:-len(SUFFIX_PLAIN)] + SUFFIX_CODED if k.endswith(SUFFIX_PLAIN) else None


class PackZ:
    """np.load(pack) with every X_d8 shown as its decoded X_u8. Mapping-like (z[k], k in z, z.files), closeable."""

    def __init__(self, path):
        self.path = path
        self._z = np.load(path)
        raw = list(self._z.files)
        self.files = [plain_name(k) for k in raw]
        self._src = {plain_name(k): k for k in raw}

    def __getitem__(self, k):
        src = self._src.get(k)
        if src is None:
            raise KeyError(k)
        a = self._z[src]
        return decode_d8(a) if src != k else a

    def __contains__(self, k):
        return k in self._src

    def get(self, k, default=None):
        return self[k] if k in self._src else default

    def keys(self):
        return list(self.files)

    def close(self):
        self._z.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def open_pack(path):
    return PackZ(path)


def npz_shape(path, key):
    """Shape of one array (plain or coded) from its .npy header, without inflating the data. KeyError when absent."""
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        name = key + ".npy"
        if name not in names:
            c = coded_name(key)
            if c is None or c + ".npy" not in names:
                raise KeyError(key)
            name = c + ".npy"
        with zf.open(name) as f:
            ver = np.lib.format.read_magic(f)
            if ver == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(f)
            else:
                shape, _, _ = np.lib.format.read_array_header_2_0(f)
    return shape


if __name__ == "__main__":                       # self-test
    rng = np.random.default_rng(1)
    a = rng.integers(0, 256, (120, 5000), dtype=np.uint8)
    a[:, 100:200] = 0
    assert np.array_equal(decode_d8(encode_d8(a)), a)
    assert encode_d8(a).dtype == np.int8
    print("pack_codec ok")
