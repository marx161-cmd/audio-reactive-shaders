# `// READ`: declare it and you get it

One line in a shader's header asks the song cache for a value; the app / renderer fills a uniform. A new value needs
no rebuild — only a line (and, for a new kind of side file, one entry in `song_read_stores.json`).

Same meaning on both sides:

- **Desktop** `~/builds/amd/shader-backdrop/song_inputs.py` (`ReadLayer`) + 2 lines in `song_runtime.py` + 2 in
  `renderer.py` — `analysis/song_read/song_read.patch`, applied to COPIES by `apply_patch.sh`.
- **Phone** `app/src/main/java/com/termux/shadereditor/beat/SongRead.java` (branch `song-read-generic`, build
  2.36.19) — JVM test `SongReadTest` + the same code run on the phone's ART (see below).

## Syntax

```
// READ <name> [float|vec2|vec3|vec4] : <source> [, <clause>]*
```

`<source>` is one of

| source | meaning |
|---|---|
| `pack.<array>` | any array of the playing song's v2 pack, by its real name (`pack.rel_energy`) |
| `<store>.<array>` | an array of a side-file store from `song_read_stores.json`: `emb.emb`, `emb.emb_mean`, `emb.hop` |
| `genre "<a> \| <b> \| Family---*"` | the tagger's reading: share of the listed styles / families / one style |

clauses (comma separated; commas inside the quotes of a genre list are fine)

| clause | meaning |
|---|---|
| `at t` / `at t+2.5` / `at beat` / `at beat-0.5` | sample at the current song time (default), ± an offset; `beat` for per-beat / per-bar arrays |
| `mean` / `min` / `max` / `pNN` | whole-song statistic of the same series (p10 = 10th percentile) |
| `hop <s>` / `rate <hz>` | step seconds / steps per second (default: the store header, else 60 Hz) |
| `[i]` / `[a..b]` | one row / a small range of the first axis (use with `vec2`..`vec4`) |
| `dot <file>[#key]` | dot with a vector loaded from a file: `~/.shader/read/`, `~/.local/share/shader-backdrop/read/`, an absolute path, `.npz#key`, `.f32`, `.f16` |
| `scale <s>` / `offset <o>` | `v = v*scale + offset` |
| `clamp <lo> <hi>` | |
| `smooth <s>` | one-pole EMA of the sampled value over song time (tau, seconds) |

Every declaration also gets `<name>_known`: **2** = from the cache, **0** = not available (no pack, no side file, no
such array, time outside the song). It never crashes; a wrong name is a teaching line in the log.

A statistic is taken **in the value the shader sees**: the affine (`scale`/`offset`) is applied first, so with a
negative scale (the calm→heavy axis) `p10` is still the low end of the declared value.

## Ten examples

```glsl
// 1  a frame-rate series at the current song time
// READ mix_energy float : pack.rel_energy, at t

// 2  the whole-song mean of a pack array, then mapped to 0..1 which is already the pack's own lufs level
// READ loud_mean float : pack.loud60_momentary, mean, scale 0.025, offset 1.0

// 3  per-beat arrays take `at beat` (linear between beats) -- the beat map comes from the pack
// READ beat_tempo float : pack.grid_tempo_bpm, at beat
// READ chroma3 vec3 : pack.chroma_beats, [0..2], at beat

// 4  a genre READING: the share of three styles and of the whole Rock family (stored triangle, +-1.5 s)
// READ p_heavy float : genre "Rock---Death Metal | Rock---Black Metal | Rock---Post-Punk", smooth 0.35
// READ rock_family float : genre "Rock---*"

// 5  the calm -> heavy scale: per-step embedding at the current time, projected on the anchor axis, rescaled
// READ heavy_now float : emb.emb, at t, dot heavy_axis.npz#axis, scale -0.3328629411, offset 0.0064664538, clamp 0 1, smooth 3.0
// READ heavy_lo  float : emb.emb, p10, dot heavy_axis.npz#axis, scale -0.3328629411, offset 0.0064664538, clamp 0 1
// READ heavy_hi  float : emb.emb, p90, dot heavy_axis.npz#axis, scale -0.3328629411, offset 0.0064664538, clamp 0 1

// 6  look-ahead: the embedding 1.5 s later (a declaration can be ahead of the music)
// READ emb_next vec4 : emb.emb, [0..3], at t+1.5

// 7  an explicit rate for a pack array nobody told the reader about
// READ act_mix float : pack.act_mix_db, at t, hop 0.0166666667
```

(`analysis/song_read/test_reads.glsl` holds all of 1–10; `heavy_scale/DECLARE.md` is the heavy_scale hand-off.)

## Side-file stores (no rebuild to add one)

`~/.shader/song_read_stores.json` (phone) / `~/.local/share/shader-backdrop/song_read_stores.json` (comrade):

```json
{"version": 1, "stores": {
  "emb":   {"dirs": ["~/.shader/emb_v1", "~/.local/share/shader-backdrop/emb_v1"],
            "pattern": "{stem}.emb", "format": "emb1"},
  "genre": {"dirs": ["~/.shader/genre_v1", "~/.local/share/shader-backdrop/genre_v1"],
            "pattern": "{stem}.gnr", "format": "gnr1"}}}
```

`format` is `emb1` (below), `gnr1` (the music hub's genre side file) or `npz` (any `.npz`, declared as
`<store>.<key>`). A new store = a new entry + its files; the reader picks it up next load. The first existing
directory wins, so the same registry text works on both hosts.

**EMB1** (writer `analysis/song_read/export_emb.py`, from `~/stems-work/derived/<song_id>/genre.npz`; little-endian):

```
 0 "EMB1" | 4 u16 version 1 | 6 u16 dtype 0=f16 | 8 u32 n steps | 12 u32 dim (1280)
16 f32 hop_s (between steps = hop_s * emb_step ~ 2.976) | 20 f32 patch_s | 24 f32 offset_s (0)
28 u32 flags (bit 0 = emb_mean appended) | 32 body: n*dim f16, row-major (step, dim)
  + dim f32 emb_mean when flags bit 0
```

Arrays: `emb` (steps × 1280), `emb_mean` (1280), `hop`. Total for the library (19,016 songs):
**3.40 GiB measured** (avg 187 KiB/song — the task's 8–9 GB assumed one row per ~1 s; `emb_f16` is one row per
~3 s). Export: `nice -n 15 python3 analysis/song_read/export_emb.py --all --report`. Push:
`analysis/song_read/emb_sync_pixel.sh [--limit N] [--stems FILE]` (only packs the phone has, never deletes).
20 test songs (3.5 MiB) are already on the phone.

## Discover what exists (no code reading)

```
# desktop
PYTHONPATH=analysis/song_read/work python3 analysis/song_read/work/song_inputs.py --list "Green Day - Westbound Sign"
# phone (no install needed; the dex is the reader itself)
dalvikvm -cp ~/.shader/songread-test/classes.dex com.termux.shadereditor.beat.SongRead \
         ~/.shader/songread-test/song_input_names.json ~/.shader/features_v2 --list "<stem>"
# phone, inside the app (logcat tag SongInput + ~/.shader/song_input.log)
am broadcast -n com.termux.shadereditor/.receiver.SongDebugReceiver \
   -a com.termux.shadereditor.action.SONG_LIST [--es stem "<stem>"]
```

It prints every pack array with shape, default rate and a mid value, plus each store file and its top genre steps.
`--reads <decls.txt> <stem> <times>` runs declarations and prints the values (used for the phone proof below).

## Names file on disk (no build for a new named input)

The app still ships `assets/song_input_names.json`; if `~/.shader/song_input_names.json` exists it is merged in
**append-only**: new `uniforms` / `textures` / `defines` entries and new or overridden `constants`. A name that is
already in the bundled file keeps its type and array size; offsets shift only for the appended names. The log line
says `SongInput names v1 <sha> + overlay ...`. The desktop uses `song_input/song_input_names.json` unchanged (add
the same entries there to keep both sides aligned).

## Cost and memory (measured, this machine)

Song `Green Day - Westbound Sign` (133 s, 45 embedding steps, 10 declarations incl. two 1280-wide dots and the genre
list):

| what | number |
|---|---|
| pack load + prepare (loader thread, sync in the harness) | 31–38 ms |
| per-frame `eval` + uniform push (10 declarations) | **0.14–0.31 ms** median, ≤ 0.72 ms p95 (two runs) |
| arrays held (`rel_energy`, `loud60_momentary`, `stemloud60_drums_momentary`, `chroma_beats`, `grid_tempo_bpm`) | 230 KiB |
| embedding store (`emb`, 45 × 1280 f16 → double) | 450 KiB |
| dot vector (1280 f64) + genre steps | 20 KiB |

(`analysis/song_read/harness_read.py` prints these; the 300-frame bench is inside it.)

Reads happen on the loader thread when a song is loaded; `eval` only walks memory. Only arrays a declaration names
are inflated, and only for the songs in the loader's LRU (2 songs, 64 MB cap). A statistic frees its series after
prepare.

## Not covered (needs real code)

- **Event timing that needs a search through a list** (`song_drop_in`, `song_build_in`, note on/off windows): these
  are named `song_*` inputs already; the reader is arithmetic on one array.
- **Anything per frame from a *new* file** (the point is: side files are read at load, not per frame).
- **Turing-complete transforms**: dot is linear; a second dot or a nonlinear map belongs in the shader.
- **Writing** the cache: the reader is read-only.
- **The live fallback**: a `// READ` value has no live equivalent; `_known` is 0 in live mode (the built-in `song_*`
  live values stay as they are).

## Install / way back

Phone (review first; nothing was installed by this session):

```
cd ~/builds/android/ShaderEditor-read
blazer-sysapp-update install com.termux.shadereditor dist/ShaderEditor-2.36.19-songread.apk
# way back to the ROM copy:
blazer-sysapp-update rollback com.termux.shadereditor
# or reinstall the previous branch build (v143) as before
```

Desktop (the live renderer is untouched):

```
cd ~/builds/amd/shader-backdrop
cp analysis/song_read/work/{song_inputs.py,song_runtime.py,renderer.py} .   # only when you choose to apply
# way back:
git checkout -- song_inputs.py song_runtime.py renderer.py                  # (or the .bak copies)
```

`analysis/song_read/apply_patch.sh` applies `song_read.patch` to `analysis/song_read/work/` (copies) and runs the
unit tests, the offline harness and `--list`.
