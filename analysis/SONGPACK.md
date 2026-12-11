# Song packs: building your own

A song pack is everything the song-aware shaders know about one song in advance: beats, bars and meter, sections,
drum hits per drum, notes per instrument, chords, loudness curves, the 120 live-chain bands of the mix and of every
separated instrument. The renderer finds the pack of the song that is playing through `tracks.db` and fills the
shaders' `song_*` inputs from it (`SONG_INPUT_SPEC.md`). Without a pack the shaders run on live audio only.

`analysis/songpack.py` builds packs for the files you name, on your own machine:

```sh
python3 analysis/songpack.py "Artist - Song.flac" [more files...]
```

| step | what | code |
|---|---|---|
| separate | htdemucs_6s splits the song into drums, bass, other, vocals, guitar, piano (GPU, fp16) | `separate_batched.py` |
| offset | how far the stem timeline runs late against the file | `derive/derive_offset.py` |
| beats | beat_this beat + downbeat activations of the mix and the drum stem | `derive/derive_beats.py`, `rework/beats/` |
| bands, loudness, notes | the live-chain 120 bands and loudness of the mix; basic-pitch notes of each pitched stem | `derive/derive_cpu.py`, `rework/bands/`, `rework/notes/` |
| drum hits | ADTOF on the drum stem: kick, snare, toms, hi-hat, cymbals | `derive/derive_drums_adt.py`, `rework/drums/` |
| stem loudness, stem bands | loudness curves and 120 bands per stem | `derive/derive_stem_loud.py`, `derive/derive_stem_bands_lib.py` |
| layers | grid (beats, bars, meter) -> harmony -> curves -> structure (sections) | `l4/` |
| pack | the v2 pack + the per-instrument band side file | `l4/pack.py`, `l4/stem_side.py` |
| index | adds the pack to `tracks.db` | `l4/index_new.py` |

Output:
- `~/.local/share/shader-backdrop/features_v2/<file name>.npz` + `.json`: the pack (about 2 MB for a 3-minute song).
- `~/.local/share/shader-backdrop/stem_bands_v2/<file name>.npz`: the per-instrument bands.
- `~/.local/share/shader-backdrop/tracks.db`: the index row (`--no-index` skips it).
- `~/.local/share/shader-backdrop/songpack-work/` (`--work`): stems and intermediate files. Safe to delete afterwards;
  re-running with it in place skips the finished steps.

The renderer matches the playing song to a pack by an exact key (the file path) or else by its title and artist
(`song_match.py`, SONG_INPUT_SPEC.md A.7).

## Setup

Needs `ffmpeg` with libopus, and Python with:

| step | packages | tested with |
|---|---|---|
| separate, beats | torch (CUDA or ROCm), demucs, beat_this | torch 2.12 ROCm 7.2, demucs 4.1.0, beat_this 1.1.0 |
| bands, notes, stem loudness/bands, layers, pack | numpy, scipy, basic-pitch, onnxruntime, soxr, pyloudnorm | basic-pitch 0.4.0, onnxruntime 1.32 |
| drum hits | torch (CPU is enough), ADTOF-pytorch, soundfile, librosa, pyloudnorm | ADTOF-pytorch 85c192e |

```sh
pip install demucs beat_this basic-pitch onnxruntime soxr pyloudnorm soundfile librosa scipy numpy
pip install git+https://github.com/xavriley/ADTOF-pytorch
```

These pin different versions of their dependencies. If one environment does not resolve, give each step its own
Python: `SONGPACK_PY_SEPARATE`, `SONGPACK_PY_BEATS`, `SONGPACK_PY_NOTES`, `SONGPACK_PY_DRUMS` (default
`SONGPACK_PY`, default the interpreter running `songpack.py`). The tested setup used three environments, one per
row above. The demucs and beat_this weights download on first use.

Time on an RX 9060 XT (16 GB), 3-minute song: about 30 s separation + 2 min for the rest. The very first run
compiles GPU kernels and takes several minutes longer. `--cpu` separates on the CPU (slow).

The packs published with this repo's shaders were made by the same code on a whole library; those separated in fp32.
Packs built here (fp16) differ by about 1 % of beats, hits and notes: the same song, re-built, keeps 479 of 483
beats and 1024 of 1027 kicks at the same time, the same tempo, key and meter. Two runs on the same GPU are not bit-identical
either (fp16): beats move by at most one 20 ms frame.

## Credits

- Demucs / HTDemucs (htdemucs_6s) by Alexandre Défossez et al., Meta AI, MIT.
- beat_this by Francesco Foscarin, Jan Schlüter, Gerhard Widmer (CPJKU), MIT.
- basic-pitch by Spotify, Apache-2.0.
- ADTOF by Mickaël Zehren et al.; PyTorch port ADTOF-pytorch by Xavier Riley. Not included here: install it from its
  repository (it carries no licence file at the time of writing).
- madmom (used by `rework/beats/beats.py` helpers not on this path), pyloudnorm, soxr, NumPy, SciPy.
