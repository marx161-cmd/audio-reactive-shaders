#!/usr/bin/env python3
"""Bake the Kerr-Newman shader's accretion-disk DENSITY field to a volume texture.

This is a faithful numpy port of the density half of `DiskColor` in
shaders/Kerr_Newman_Black_Hole.mp/buffer_a.glsl -- PerlinNoise,
GenerateAccretionDiskNoise, Vec2ToTheta, Shape, the spiral term and the
soft vertical taper.  Only the DISK-FRAME density is baked; everything
view-dependent (SS temperature, Doppler/redshift, blackbody colour) is
computed per-sample in the shader, and the whole emission integral is
done at render time, so nothing here is expensive at runtime.

Layout, matching renderer.py's sampler2DArray loader:
    (layers=zeta, h=phi, w=rho, comps=1)   float16
zeta is y / GeometricThin(rho), so the disk occupies a roughly constant
band regardless of radius.
"""
import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

HERE = Path(__file__).resolve().parent

# --- Kerr-Newman shader constants (buffer_a.glsl lines 120-137) -------------
SPIN = 0.997114514      # iSpin
QCHARGE = 0.0           # iQ
INTER = 2.0             # iInterRadiusRs
OUTER = 20.0            # iOuterRadiusRs
THIN = 0.75             # iThinRs
HOPPER = 0.24           # iHopper
EMISSION_TIME = 0.0     # bake at t=0; motion is applied by the shader

KPI = 3.1415926535897932384626433832795
K2PI = 6.283185307179586476925286766559
F32 = np.float32


def _cubic(x):
    return 3.0 * x * x - 2.0 * x * x * x


def _fract(x):
    return x - np.floor(x)


def _hash3(ix, iy, iz):
    d = (ix * F32(12.9898) + iy * F32(78.233) + iz * F32(213.765)).astype(F32)
    return (2.0 * _fract(np.sin(d).astype(F32) * F32(43758.5453)) - 1.0).astype(F32)


def perlin(p):
    """PerlinNoise(vec3 Position) -- p is (N,3) float32."""
    pi = np.floor(p).astype(F32)
    pf = (p - pi).astype(F32)
    sx = _cubic(pf[:, 0])
    sy = _cubic(pf[:, 1])
    sz = _cubic(pf[:, 2])
    x, y, z = pi[:, 0], pi[:, 1], pi[:, 2]

    v000 = _hash3(x, y, z)
    v100 = _hash3(x + 1.0, y, z)
    v010 = _hash3(x, y + 1.0, z)
    v110 = _hash3(x + 1.0, y + 1.0, z)
    v001 = _hash3(x, y, z + 1.0)
    v101 = _hash3(x + 1.0, y, z + 1.0)
    v011 = _hash3(x, y + 1.0, z + 1.0)
    v111 = _hash3(x + 1.0, y + 1.0, z + 1.0)

    a = v000 + (v100 - v000) * sx
    b = v010 + (v110 - v010) * sx
    c = v001 + (v101 - v001) * sx
    d = v011 + (v111 - v011) * sx
    e = a + (b - a) * sy
    f = c + (d - c) * sy
    return (e + (f - e) * sz).astype(F32)


def gen_noise(p, start, end, contrast):
    """GenerateAccretionDiskNoise(vec3 Position, start, end, contrast).

    GLSL's start/end are per-sample scalars; here they are per-point arrays,
    so the octave loop runs over the global span and the per-point weight w
    zeroes out the octaves outside each point's own range."""
    start = np.broadcast_to(np.asarray(start, F32), (p.shape[0],))
    end = np.broadcast_to(np.asarray(end, F32), (p.shape[0],))
    contrast = np.broadcast_to(np.asarray(contrast, F32), (p.shape[0],))
    acc = np.full(p.shape[0], 10.0, F32)
    i0 = int(np.floor(np.min(start)))
    i1 = int(np.ceil(np.max(end)))
    for i in range(i0, i1):
        fi = F32(i)
        w = np.maximum(0.0, np.minimum(end, fi + 1.0) - np.maximum(start, fi)).astype(F32)
        if not np.any(w > 0.0):
            continue
        freq = F32(3.0 ** i)
        n = perlin((p * freq).astype(F32))
        acc = (acc * (1.0 + 0.1 * n * w)).astype(F32)
    return np.log1p(np.power(0.1 * acc.astype(np.float64),
                             contrast.astype(np.float64))).astype(F32)


def vec2theta(v1, v2):
    """Vec2ToTheta(vec2 v1, vec2 v2) -- v1,v2 are (N,2)."""
    vdot = v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]
    vcross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    denom = np.maximum(np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), 1e-12)
    angle = np.arcsin(np.clip(0.999999 * vcross / denom, -1.0, 1.0)).astype(F32)
    dx = (vdot >= 0.0).astype(F32)
    cx = (vcross >= 0.0).astype(F32)
    return (np.where(dx > 0, angle,
                     np.where(cx > 0, KPI - angle, -KPI - angle))).astype(F32)


def shape(x, alpha, beta):
    k = (alpha + beta) ** (alpha + beta) / ((alpha ** alpha) * (beta ** beta))
    return k * np.power(x, alpha) * np.power(1.0 - x, beta)


def soft_saturate(x):
    return 1.0 - 1.0 / (np.maximum(x, 0.0) + 1.0)


def keplerian(rho):
    a, q = SPIN, QCHARGE
    r = np.maximum(rho, 1e-6)
    s = np.sqrt(np.maximum(r - q * q, 0.0))
    return s / (r * r + a * s)


def spiral_theta(rho):
    """SpiralTheta from buffer_a.glsl lines 921-923."""
    u = np.sqrt(np.maximum(rho, 1e-6))
    k_cubed = SPIN * 0.70710678
    small = abs(k_cubed) < 0.001 * u * u * u
    kk = np.sign(k_cubed) * (abs(k_cubed) ** 0.33333333)
    inner = (rho - kk * u + kk * kk) / np.maximum((u + kk) ** 2, 1e-9)
    big = (5.6568542 / np.maximum(np.sign(k_cubed) * (abs(k_cubed) ** 0.33333333), 1e-9)) * (
        0.5 * np.log(np.maximum(inner, 1e-9))
        + 1.7320508 * (np.arctan2(2.0 * u - kk, 1.7320508 * kk) - 1.5707963))
    small_v = -16.9705627 / u * (1.0 - 0.25 * k_cubed * (1.0 / u) ** 3
                                 + 0.142857 * (k_cubed * (1.0 / u) ** 3) ** 2)
    return np.where(small, small_v, big).astype(F32)


def density(rho, phi, y):
    """The disk-frame density, mirroring buffer_a.glsl lines 904-959."""
    rho = rho.astype(F32)
    y = y.astype(F32)
    z = rho * np.sin(phi)          # SamplePos.z
    x = rho * np.cos(phi)          # SamplePos.x

    geo_thin = (THIN + np.maximum(0.0, (rho - 3.0) * HOPPER)).astype(F32)
    inner_bound = (np.maximum(geo_thin, THIN)
                   * np.maximum(0.0, 1.0 - 5.0 * ((rho - INTER)
                                                   / min(OUTER - INTER, 12.0)) ** 2)).astype(F32)

    # line 908: the hard envelope the KN shader itself uses
    outside = ~((np.abs(y) < np.maximum(geo_thin * 1.5, inner_bound))
                & (rho < OUTER) & (rho > INTER))

    noise_level = np.maximum(0.0, 2.0 - 0.6 * geo_thin)
    xx = (rho - INTER) / max(OUTER - INTER, 1e-6)
    a_param = max(1.0, (OUTER - INTER) / 10.0)
    if a_param == 1.0:
        eff_r = xx
    else:
        eff_r = (-1.0 + np.sqrt(np.maximum(0.0, 1.0 + 4.0 * a_param * a_param * xx
                                           - 4.0 * xx * a_param))) / (2.0 * a_param - 2.0)
    eff_r = np.clip(eff_r, 1e-6, 1.0 - 1e-6)
    den_thi = shape(eff_r, 0.9, 1.5).astype(F32)

    log_spiral = vec2theta(np.stack([z, x], axis=-1),
                           np.stack([np.cos(-2.0 * np.log(np.maximum(rho, 1e-6))),
                                     np.sin(-2.0 * np.log(np.maximum(rho, 1e-6)))], axis=-1))
    thick_noise = soft_saturate(gen_noise(
        np.stack([1.5 * log_spiral,
                  rho + 0.25 / 3.0 * EMISSION_TIME,
                  np.zeros_like(rho)], axis=-1),
        -0.7 + noise_level, 1.3 + noise_level, 80.0))
    base = 0.4 + 0.6 * np.clip(geo_thin - 0.5, 0.0, 2.5) / 2.5
    pert_thick = np.maximum(1e-6, geo_thin * den_thi
                            * (base + (1.0 - base) * thick_noise)).astype(F32)

    inside = (np.abs(y) < pert_thick) | (np.abs(y) < inner_bound)

    spir = spiral_theta(rho)
    pos_theta = vec2theta(np.stack([z, x], axis=-1),
                          np.stack([np.cos(-spir), np.sin(-spir)], axis=-1))
    pos_log_theta = log_spiral

    dens = den_thi.copy()
    sample = np.zeros_like(rho)

    lvl = 0.91 * np.log1p((0.06 / 0.91) * np.maximum(0.0, np.minimum(1000.0, rho) - 10.0))
    con = 80.0 * np.log1p(0.1 * 0.06 * np.maximum(0.0, np.minimum(1e6, rho) - 10.0))

    band = np.abs(y) < pert_thick
    coord = np.stack([0.1 * (rho + 0.25 / 3.0 * EMISSION_TIME),
                      0.1 * y,
                      0.02 * (OUTER ** 0.7) * pos_theta], axis=-1)
    s = gen_noise(coord, noise_level + 2.0 - lvl, noise_level + 4.0 - lvl, 80.0 - con)

    # theta wrap correction (line 950): blend in the +2pi copy near the seam
    seam = (pos_theta + KPI) < 0.1 * KPI
    t = np.clip((pos_theta + KPI) / (0.1 * KPI), 0.0, 1.0)
    s2 = gen_noise(np.stack([0.1 * (rho + 0.25 / 3.0 * EMISSION_TIME),
                             0.1 * y,
                             0.02 * (OUTER ** 0.7) * (pos_theta + 2.0 * KPI)], axis=-1),
                   noise_level + 2.0 - lvl, noise_level + 4.0 - lvl, 80.0 - con)
    s = np.where(seam, s * t + (1.0 - t) * s2, s)

    # spiral modulation for rho > max(0.15379*OUTER, 0.15379*64)  (line 951)
    outer_band = rho > max(0.15379 * OUTER, 0.15379 * 64.0)
    tsrc = rho * 4.65114e-6 - 0.1 / 3.0 * EMISSION_TIME
    spir_v = gen_noise(np.stack([0.1 * (tsrc - 0.08 * OUTER * pos_log_theta),
                                 0.1 * y,
                                 0.02 * (OUTER ** 0.7) * pos_log_theta], axis=-1),
                       noise_level + 2.0 - lvl, noise_level + 3.0 - lvl, 80.0 - con)
    seam2 = (pos_log_theta + KPI) < 0.1 * KPI
    t2 = np.clip((pos_log_theta + KPI) / (0.1 * KPI), 0.0, 1.0)
    spir_v2 = gen_noise(np.stack([0.1 * (tsrc - 0.08 * OUTER * (pos_log_theta + 2.0 * KPI)),
                                  0.1 * y,
                                  0.02 * (OUTER ** 0.7) * (pos_log_theta + 2.0 * KPI)], axis=-1),
                        noise_level + 2.0 - lvl, noise_level + 3.0 - lvl, 80.0 - con)
    spir_v = np.where(seam2, spir_v * t2 + (1.0 - t2) * spir_v2, spir_v)
    mixw = 0.5 + 0.5 * np.maximum(-1.0, 1.0 - np.exp(-1.5 * 0.1 * (100.0 * rho / max(OUTER, 64.0) - 20.0)))
    s = np.where(outer_band,
                 s * (1.0 + (np.clip(0.7 * spir_v * 1.5 - 0.5, 0.0, 3.0) - 1.0) * mixw),
                 s)

    dens = np.where(band, dens * 0.7 * np.maximum(0.0, 1.0 - np.abs(y) / pert_thick), dens)
    vprof = 0.2 + 2.0 * np.sqrt(np.clip(np.abs(y) / pert_thick, 0.0, 1.0) ** 2 + 0.001)
    sample = np.where(band, s * dens * 1.4 * np.maximum(0.0, vprof), 0.0)

    sample = np.where(outside | ~inside, 0.0, sample)
    return np.nan_to_num(sample, nan=0.0, posinf=0.0, neginf=0.0).astype(F32)


def _chunk(job, target=700_000):
    """Worker: evaluate one contiguous block of rho values.

    Processed in sub-blocks sized so each worker's temporaries stay small: the
    full (rho,phi,zeta) point list for a supersampled grid is far too big to
    materialise at once (the first attempt at 256x1024x128 ss=2 was OOM-killed
    at 13.8 GB), and the density evaluation is elementwise so any split is
    exact."""
    rho_c, phi, zeta = job
    nphi, nz = phi.size, zeta.size
    rho_block = max(1, int(target // max(nphi * nz, 1)))
    outs = []
    for i0 in range(0, rho_c.size, rho_block):
        rc = rho_c[i0:i0 + rho_block]
        geo_thin = (THIN + np.maximum(0.0, (rc - 3.0) * HOPPER)).astype(F32)
        R, P, Z = np.meshgrid(rc, phi, zeta, indexing="ij")
        rho_f = R.ravel()
        phi_f = P.ravel()
        y_f = (Z.ravel() * np.repeat(geo_thin, nphi * nz)).astype(F32)
        outs.append(density(rho_f, phi_f, y_f).reshape(rc.size, nphi, nz))
    return np.concatenate(outs, axis=0)


def bake(nr, nphi, nz, zmax, out_path, workers=None, ss=1, outer=None):
    global OUTER
    if outer is not None:
        OUTER = float(outer)
    nr_s, nphi_s, nz_s = nr * ss, nphi * ss, nz * ss
    rho = np.exp(np.linspace(np.log(INTER), np.log(OUTER), nr_s)).astype(F32)
    phi = np.linspace(0.0, K2PI, nphi_s, endpoint=False).astype(F32)
    zeta = np.linspace(-zmax, zmax, nz_s).astype(F32)

    workers = workers or (os.cpu_count() or 1)
    chunks = [c.astype(F32) for c in np.array_split(rho, workers) if c.size]

    t0 = time.time()
    if len(chunks) == 1:
        blocks = [_chunk((chunks[0], phi, zeta))]
    else:
        with mp.Pool(len(chunks)) as pool:
            blocks = pool.map(_chunk, [(c, phi, zeta) for c in chunks])
    d = np.concatenate(blocks, axis=0)

    # Box-filter the supersampled field down: the KN noise is near-binary
    # (contrast ~80), so point-sampling it into a texture gives speckle. This
    # turns it into a proper coverage/density value.
    if ss > 1:
        d = d.reshape(nr, ss, nphi, ss, nz, ss).mean(axis=(1, 3, 5))
    d = d.astype(np.float16)

    tex = np.ascontiguousarray(d.transpose(2, 1, 0)[..., None])   # (zeta,phi,rho,1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, d)
    np.save(out_path.with_name(out_path.stem + "_tex.npy"), tex)
    with open(out_path.parent / "disk_vol_kn_info.txt", "w") as f:
        f.write(f"nr={nr} nphi={nphi} nz={nz} zmax={zmax} ss={ss} "
                f"r_in={INTER} r_out={OUTER} thin={THIN} hopper={HOPPER} "
                f"spin={SPIN} q={QCHARGE} layout=(zeta,phi,rho) ch0=density f16 "
                f"zeta=y/GeometricThin(rho)\n")
    print(f"wrote {out_path}  shape={d.shape}  {d.nbytes/1e6:.1f} MB  "
          f"dens min={d.min():.4f} max={d.max():.4f} nonzero={np.mean(d>0):.3f}  "
          f"{time.time()-t0:.1f}s on {len(chunks)} procs (ss={ss})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nr", type=int, default=192)
    ap.add_argument("--nphi", type=int, default=768)
    ap.add_argument("--nz", type=int, default=96)
    ap.add_argument("--zmax", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--ss", type=int, default=1,
                    help="supersample factor; the field is box-filtered back down")
    ap.add_argument("--outer", type=float, default=None, help="outer radius (Rs)")
    ap.add_argument("--out", default=str(HERE / "textures/kerr_v7/kn/disk_vol_kn.npy"))
    a = ap.parse_args()
    bake(a.nr, a.nphi, a.nz, a.zmax, Path(a.out), a.workers, a.ss, a.outer)


if __name__ == "__main__":
    main()
