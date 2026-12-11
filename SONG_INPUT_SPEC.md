# SONG_INPUT_SPEC.md — how shaders read the song cache (v2 pack), desktop + phone

**Version 2, 2026-11-19 — the version implementers build from.** v1 (same day) was reviewed independently
(`SONG_INPUT_SPEC_REVIEW.md`, verdict "build after the must-fixes"); this version applies all seven must-fixes,
the operator's decisions of 2026-11-19 (no test card; the four open decisions closed with the recommended
defaults), and replaces v1's per-frame look-ahead texture with the reviewer's simpler alternative (section A.2 says
why). What changed vs v1: section I.

Build plan = section F: one shared part (S, done once before anything else) and two work packages that two
implementers build in parallel without talking to each other — **(P)** ShaderEditor on the phone, **(D)** the
desktop renderer. They stay in step through ONE machine-readable file of names/layouts/constants
(`song_input_names.json`) and ONE file of expected values from two real packs (`song_input_vectors.json`).

---------------------------------------------------------------------------------------------------------------
## 0. The answer in one screen

* **One new name family, `song_`**, identical on both machines. A shader gets an input by declaring it, the way
  `bands`, `u_ms_*` and `beatCount` already work. No declaration = nothing new runs, nothing is loaded, no cost.
* **Naming rule:** `song_` + SUBJECT + PROPERTY, lowercase, words joined by `_`. Subjects are a closed list
  (kick snare tom hat cymbal · drums bass guitar piano vocals other · mix · beat bar meter section chord key drop
  build silence); properties are a closed list (section 2). Example: `song_kick_in` → `song_snare_in`,
  `song_kick_since`, `song_bass_in`.
* **Three things a shader can declare:**
  1. ~190 **"now" uniforms** (floats) — where we are, what sounds, what comes next.
  2. **`song_table`** — EVERY list of the pack (each drum hit, note, beat, bar, section, chord, drop, build,
     silence, meter segment, song facts), absolute times, uploaded once per song; plus two small **cursor**
     arrays `song_cursor[18]` / `song_sounding[5]` that say, every frame, where "now" is in each list. Looking ahead
     = reading the next items from the cursor; looking back = the items before it.
  3. Whole-song textures: **`song_curves`** (every per-frame curve), **`song_spectrum`** (120 mix bands over the
     whole song), **`song_bands`** (120 bands now), lazy `song_curves200` / `song_spectrum200`.
* **"Not known" values are safe to compute with:** absent times = +10000 s (never), absent levels/strengths = 0
  (silent), only categories (pitch, chord root, indices) = −1; one flag per subject, `song_<subject>_known`
  (0 absent, 1 live estimate, 2 from the pack), plus `song_cached`.
* **Precision:** song samplers and absolute-valued uniforms must be `highp`; a missing `highp` is a load error.
* **Unknown names** under `song_`/`SONG_` = load error on both machines, with a "did you mean" message.
* **Nothing old changes.** `u_ms_*`, `bands`, the level uniforms, `beatCount`/`u_beat_*` keep name, type, meaning.
  Four beat-clock names get aliases so both spellings work on both machines.
* **Timing:** now = the original-file position of the sound leaving the speaker at the moment the frame is SHOWN;
  one latency offset per audio output, measured automatically by the phone's microphone.
* **Cost:** pack open measured 15–23 ms on comrade for a 5-minute song (200 Hz half lazy); per frame only cursor
  updates and the declared uniforms — no per-frame texture upload in cache mode; ~4.7 MB GPU per 5-minute song.

### 0.1 Words used
- **pack** = one song's `features_v2/<stem>.npz` (+ `.json` sidecar), `analysis/l4/pack.md`.
- **heard time / now** = section C.1. **cache mode** = the playing song has a verified pack loaded; **live mode** =
  it has none.
- **names file** = `song_input_names.json`; **vectors file** = `song_input_vectors.json` (section F.S).
- **item** = one entry of a list (a hit, a note, a beat, a bar, a section, a chord, a drop, a build, a silence).

### 0.2 Binding rules (brief + REWORK_TODO 2026-11-18 23:35–23:55 + operator 2026-11-19)
1. Existing names keep name + behaviour; ~180 shader files need no edit. 2. New = ONE family, one rule, same on both
machines. 3. Names that differ today get aliases. 4. Opt-in by declaration. 5. Pack data first; defined fallback for
live music plus a flag. 6. No per-song charts; no per-stem bands. 7. No operator test card: correctness is proven by
automatic number checks (F.S3).

### 0.3 Decided (were "open" in v1; closed 2026-11-19 with the recommended defaults)
| # | question | decision | cost to change later |
|---|---|---|---|
| 1 | no pack: upcoming drum hits | **empty** — the layer states facts only; the goo tunnel keeps its own live guess | one function per machine, no shader edits |
| 2 | phone `u_ms_*` source | **stay on `beatmaps.json`** as today | Java only, ~½ day |
| 3 | no pack: per-instrument loudness | **absent (0, `_known` = 0) on both machines** | desktop only, ~1 h |
| 4 | AGSL / shaderfx system surfaces | **later**, own step after the wallpaper side works (E.5) | none; classes are reusable |
| 5 | live drum source (review S19) | **each machine's validated live detector fills only the `kick` list** (desktop: the stem-split drums row rule the operator validated, AUDIO_PIPELINE / memory `feedback_rhythm_source_is_live_pulses`; phone: a band-group-0 onset detector, weaker — it also fires on bass); snare/hat/tom/cymbal stay empty live | per machine, no shader edits |

---------------------------------------------------------------------------------------------------------------
## 1. Facts about today's code this design rests on (file:line, re-checked 2026-11-19)

Desktop (`~/builds/amd/shader-backdrop`, HEAD 7f2fea2):
- Uniforms are fed by name to every active program incl. compute kernels; unused names are skipped: `uset()`
  renderer.py:385-391, `set_uniform()` 2620-2625. A name reused with another TYPE raises `struct.error` and
  crash-loops the renderer (memory `reference_backdrop_reserved_uniform_names`).
- Texture units: `bands` 0 and `MP_BANDS_UNIT` 8 (renderer.py:1878, 2627-2634), `stems` 7 (1903), `kickflat` 6
  (1908), iChannel0-3 = 1-4, extra static from 9 upward — **one unit per manifest static texture**
  (`EXTRA_STATIC_TEXTURE_UNIT_START` 1888, loop at 1989-1999), compute expose 24.., scratch 40.. (1926-1927).
  Unit 5 and 18-23 are free only while a manifest has ≤ 9 static textures. Samplers are bound in three places:
  `bind_static_samplers()` 2672-2697, `compile_mp_pass()` 2246-2250, the compute stage 2073.
- Load failure: a failed RELOAD keeps the previous program (renderer.py:2771-2774); the FIRST load at startup
  (`do_load(SHADER_PATH)`, 2606) raises → the process dies → systemd `Restart=always`, `RestartSec=2`
  (shader-backdrop.service) restarts it forever: a shader that fails at startup = dark screens in a loop.
- Speaker delay: `read_audio_delay_seconds()` 150-159 reads `VIDEO_DELAY_MS` from `~/.config/oppo-av-sync.env`
  (config.toml:2-6, "~1.1 s late"); audio snapshots are taken at `monotonic() − delay` in the audio thread
  (renderer.py ~3058-3063) — the calibration therefore covers render-to-display latency as it was when measured.
- `MusicState._track()` returns `pos − delay` (music_state.py:230); `_cached()` 535-579 builds `u_ms_*`; it runs in
  the audio thread at 60 Hz (renderer.py:3126).
- `NowPlaying`: a PAUSED player keeps its session, the position freezes (nowplaying.py:244-252, 338-345); resuming
  emits NO event (nowplaying.py ~262-270: "picks up exactly where it paused, with no seek"); positions of coarse
  players are inexact until `anchored()` (323-326).
- Beat clock names: `u_tbeat, u_beat_phase, u_beat_count, u_beat_conf, u_beat_bpm, u_beat_bar_phase`
  (beat_track.py:265-277); `u_beat_bar_phase` = (count mod `_bar_len`)/`_bar_len` where `_bar_len` is 4 or the cached
  song's constant `bpb` (beat_track.py:166, 252, 269); count wraps at 1024 (107).
- `song_replay.py:60` globs the v1 dir (`song_features.FEATURES_DIR`, song_features.py:28).
- `emberbox_split.mp/sim.py:164-165` (and two siblings) push `beatCount … beatSource` themselves (beatSource 4 while
  a beat runs).
- `~/bin/shader-go-signal`: sends `go <heard_start_phone_ms> <dur> <key>` on start/seek and `stop` when the track
  is gone (lines ~137-157). **Because NowPlaying keeps a paused session and resumes silently, a PAUSE on comrade
  sends nothing**: the phone's go path keeps running the song on its wall clock through the pause and is ahead by
  the pause length afterwards (a bug today, also in the phone's `u_ms_*`). Fixed in package D/P (C.2).

Phone (`~/builds/android/ShaderEditor/app/src/main/java/com/termux/shadereditor`, HEAD fbafef2 = **v135**):
- Opt-in by uniform presence (`hasUniform`): `BuiltinSystemUniforms.configure()` 163-262; `apply()` 287-318 —
  **called once per PROGRAM per frame** (`BuiltinUniforms.beginFrame` loop, BuiltinUniforms.java:203-209).
- Frame instant: uniforms use `now = System.nanoTime()` at frame start (BuiltinUniforms.java:197-209). FPS_CAP
  frames are PRESENTED at `paced vsync + PRESENT_LATENCY_NS` (50 ms) via `eglPresentationTimeANDROID`
  (ShaderRenderer.java:119-122, 316-322); the SIM FEED already samples at that instant
  (`feed.apply(…, presentNs > 0 ? presentNs : frame.now())`, ShaderRenderer.java:427).
- Beat names camelCase `beatCount, beatPhase, beatConf, beatBpm, beatSource(int)` (ShaderRenderer.java:74-78).
- Heard position: `heardPosition()` BeatClock.java:443-452 subtracts ONE `offsetS` (`~/.shader/beat_offset_ms.txt`,
  absent on the phone = 0) from BOTH the local session position and the go path (which already contains comrade's
  VIDEO_DELAY_MS). Session polled every 500 ms (290-293); the GO file is read in the same 500 ms poll (619-621).
- **Pause, local playback:** no PLAYING session → `playback = null; matched = null; sessionKey = null`
  (BeatClock.java:713-721) — the song is dropped; resume = a new song.
- Song matching via `beatmaps.json` (783-848); the export carries no pack name (`beatmaps-sync-pixel` 71-121).
- Directives: line regexes ending `[ \t]*$` (ShaderView.java:23-36, ShaderSourcePreparer.java:32-52); a trailing
  comment makes a directive invisible (memory `reference_shadereditor_parser_gotchas`). Load errors via
  `ShaderError.createGeneral` (ShaderSourcePreparer.java:405-433), **multipass only** (single-pass path 126-159 has no
  error list and calls `scanSamplers(…, null, …)` without an exclude set).
- `uniform sampler2D x;` is discovered as a database texture and silently skipped if none exists
  (ShaderTextureResources.java:91-93); units handed out in order (GlDevice.java:842-854), MAX_TEXTURES 32.
- Data textures R32F via glTexImage/SubImage (GlDevice.java:290-325); state buffers RGBA16F.
- `ProgramBindings` has no float-array setter (setFloat single; vec2-4 with count) — arrays need a small addition.
- Heap: no `largeHeap`; `dalvik.vm.heapgrowthlimit` 256m (review S4); beatmaps.json is a 37 MB string load (v113).
- Packs on the phone (2026-11-19): 4,982 songs, several from BEFORE the 2026-11-18 19:25 re-grid (e.g.
  `Muse - Hexagons.npz` 8,324,478 B 15:26 vs comrade 8,324,979 B 19:24); `06 Decay` missing; `beatmaps.json` 15:59.
  The lead is re-syncing packs + export now (F.S0).

Packs (Hexagons, verified twice): 95 arrays; notes sorted by onset; activations 0.26-0.91; peaks −54..−12 dBFS;
stem LUFS down to −95 (finite); `harm_chord_seg_beat` −1 before the first beat; `repeat_id` is a group label ≥ 0
(never −1); per-beat `grid_tempo_bpm` is jumpy (Hexagons 69.8..600 BPM, 58 of 756 beats > 1.8× median); ZIP64 local
headers, sizes in the central directory, deflate, npy v1.0.

---------------------------------------------------------------------------------------------------------------
## 2. The naming rule

`song_<subject>[_next]_<property>` — lowercase, `_` between words, read as English ("song, bass, level, fast").

**Subjects** (closed list; one word per thing everywhere):

| group | words |
|---|---|
| drum hits | `kick snare tom hat cymbal` (pack `drum_kick drum_snare drum_toms drum_hh drum_cymbals`) |
| instruments (stems: notes + loudness) | `drums bass guitar piano vocals other` (`drums` = the drum STEM's loudness; single drums are the row above) |
| whole mix | `mix` |
| time / structure / harmony | `beat bar meter section chord key drop build silence` |
| the song itself | no subject: `song_time song_duration song_phase song_tempo song_tempo_usual song_cached song_playing song_jumps song_cursor song_sounding` |

**Properties** (closed list; anything else is a load error):

| property | meaning | absent class |
|---|---|---|
| `_in` | seconds until the next one starts | T |
| `_since` | seconds since the latest one started | T |
| `_length` | seconds, length of the current one | T |
| `_beats` (appended to the three above) | the same in beats | T |
| `_phase` | 0..1 progress through the current one | M |
| `_on` | 1 while inside one (build, silence) | M |
| `_level`, `_level_fast`, `_level_slow` | loudness 0..1, `clamp((LUFS + 40)/40)`; normal = 400 ms, fast = punch 10 ms, slow = 3 s | M |
| `_share` | power share among the six stems | M |
| `_strength` | how strong the LATEST one was (activation, score, …) | M |
| `_prob` | the beat model's fused probability now | M |
| `_fit _tension _novelty _low _presence _regular _complete _notes` | see A.1 | M |
| the 8 score axes `_energy _weight _density _brightness _pulse _voice _tension _impact` | section scores 0..1 | M |
| `_pitch _root _quality _kind _repeat _first _occurrence` | categories | C |
| (bare subject) `song_beat song_bar song_section song_meter` | position / index / count | C |
| `_usual` | the song's most common one | C (meter) / M (tempo) |
| `_known` | flag: 0 absent, 1 live estimate, 2 pack | — |
| `_next_` (qualifier before the property) | the following item instead of the current/latest | as the property |

**Absent classes** (review M6; safe inside `exp`, `pow`, `sqrt`, `mix`, and in fp16 state):
- **T (times):** **+10000** s / beats ("never"; `exp(−k·1e4)` = 0; fits fp16, max 65504).
- **M (magnitudes):** **0** (silent / nothing).
- **C (categories, positions, indices):** **−1**.
- Every subject has `song_<subject>_known`; the overall `song_cached` (1 = pack, 0 = not).
Old `u_ms_*` keep their −1 convention (unchanged).

Textures: `song_table`, `song_curves`, `song_spectrum`, `song_bands`, `song_curves200`, `song_spectrum200`.
Macros: only the helper constants `SONG_T_*`, `SONG_C_*` of the snippet (F.S1), validated against the names file.
**Reserved prefixes:** `song_` identifiers and `SONG_` macros (0 uses in any shader under ~/builds today). Helper
functions are camelCase (`songItem`, `songHas`) and not reserved. All `song_*` uniforms are `float` or `float[n]`
(no `int`), so the scalar family also works in strict ES2 / AGSL.
**The names file is append-only** (review S13): a check in both packages fails if a name of the previous version is
missing — a rename would make yesterday's wallpaper fail to load.

---------------------------------------------------------------------------------------------------------------
## A. The complete mapping

### A.1 "Now" values (all `float`; `highp` required for the ones marked ★)

Evaluated at the frame's heard time `t` (C.1). Class = absent value when the subject is not known (T +1e4, M 0,
C −1). "live" = what live mode gives instead (otherwise: absent). Per-frame curves (60 Hz) are interpolated
linearly; per-beat arrays use the beat whose interval contains t; per-bar the bar containing t. `bi(t)` = beat index,
piecewise linear over `beats`, extrapolated with the end intervals (song_features.py:134-142). Bars = consecutive
`downbeats`; outside the analysed span bars continue with `meter_usual` beats (the only constant-bar assumption).

**Song and clock**

| name | class | pack | live |
|---|---|---|---|
| `song_cached` | — | 1 when a VERIFIED pack (A.5) and every declared song texture are ready and the position is anchored (C.2) | 0 |
| `song_playing` | — | 1 playing, 0 paused | 1 while the beat clock runs |
| `song_jumps` | — | +1 on every song change and seek (C.2) | +1 on song change |
| `song_time` ★ | — | heard time t (s) | live clock: seconds since the live session started (resets on song change) — so `item.t − song_time` works in both modes |
| `song_duration` | T | meta `duration_s` | absent |
| `song_phase` | M | t / duration | absent |
| `song_tempo` | M | **smoothed** tempo: 60 / median of the 9 beat intervals around t (robust to beat_this octave jumps; review M5b). The raw per-beat tempo stays in table 10 | beat clock bpm |
| `song_tempo_usual` | M | meta `bpm` (60 / median beat interval of the song) | beat clock bpm |
| `song_beat` ★ | C | bi(t), 0 = first beat, never wraps | beat clock count, unwrapped on the CPU (never wraps either) |
| `song_beat_phase` | M | fract(bi) | fract(count) |
| `song_beat_length` | T | current beat interval (s) | 60 / bpm |
| `song_beat_strength` | M | `grid_beat_strength` of the current beat | beat clock conf |
| `song_beat_prob` | M | `grid_beat_prob` (fused beat probability, 50/s) at t | absent |
| `song_drums_presence` | M | `grid_drum_presence` of the current beat | absent |
| `song_beat_known` | — | 2 | 1 if conf > gate, else 0 |

**Bar and meter** (every value from the actual bar: odd meters work)

| name | class | pack | live |
|---|---|---|---|
| `song_bar` ★ | C | bar index containing t (−1 before the first downbeat) | floor(count / 4) |
| `song_bar_phase` | M | (t − bar start) / bar length | (count mod 4)/4 |
| `song_bar_length`, `song_bar_length_beats` | T | this bar | 4 beats |
| `song_bar_since`, `song_bar_since_beats` | T | since this bar's "1" (since_beats = beat within the bar) | from count mod 4 |
| `song_bar_in`, `song_bar_in_beats` | T | until the next "1" | from count mod 4 |
| `song_bar_regular` | M | `bar_lock` 0/1 (complete AND the song's usual length) | absent |
| `song_bar_complete` | M | `grid_bar_complete` 0/1 | absent |
| `song_bar_strength` | M | `grid_downbeat_strength` | absent |
| `song_bar_prob` | M | `grid_downbeat_prob` at t | absent |
| `song_bar_tension` | M | `struct_bar_tension` / 4 | absent |
| `song_bar_novelty` | M | `struct_novelty_bars` | absent |
| `song_bar_low` | M | level of `struct_bar_low_db` | absent |
| `song_bar_known` | — | 2 | 1 (4-beat guess) if the beat clock runs |
| `song_meter` | C | beats per bar of the meter segment containing t | absent |
| `song_meter_usual` | C | meta `beats_per_bar` | absent |
| `song_meter_next` | C | beats per bar after the next meter change | absent |
| `song_meter_in` | T | until that change | absent |
| `song_meter_known` | — | 2 | 0 |

**Section** (axes = energy weight density brightness pulse voice tension impact; meta `sections[i]`)

| name | class | pack | live |
|---|---|---|---|
| `song_section` ★ | C | section index containing t | live change counter (= `u_ms_change`) |
| `song_section_repeat` | C | `repeat_id` = group label (sections with the same label are the same part; ≥ 0) | absent |
| `song_section_first` | C | **index of the first section with this label = "which earlier section this one repeats"** (= own index for a first occurrence) | absent |
| `song_section_occurrence` | C | 0 = first time, 1 = first repeat … (so "is a repeat" = `occurrence > 0`) | absent |
| `song_section_since`, `_in`, `_length` | T | from start_s / end_s | since = `u_ms_change_age`; in/length absent |
| `song_section_in_beats` | T | next start_beat − bi (= `u_ms_next_in`) | absent |
| `song_section_phase` | M | progress | absent |
| `song_section_<axis>` ×8 | M | this section's score | live section means (= `u_ms_sec_a/b`; tension 0) |
| `song_section_next_<axis>` ×8 | M | next section's score | absent |
| `song_section_next_repeat`, `song_section_next_first` | C | as above for the next section | absent |
| `song_section_<instrument>_share` ×6 | M | mean share of that stem over this section (derived, A.4) | absent |
| `song_section_next_<instrument>_share` ×6 | M | same, next section | absent |
| `song_section_known` | — | 2 | 1 |

**Harmony**

| name | class | pack | live |
|---|---|---|---|
| `song_chord_root` | C | 0..11 (C = 0) of the chord segment containing t; −1 = no chord (N) | absent |
| `song_chord_quality` | C | 0 major, 1 minor; −1 = no chord | absent |
| `song_chord_fit` | M | `harm_chord_fit` of the current beat | absent |
| `song_chord_since`, `song_chord_in` | T | segment start / next segment | absent |
| `song_chord_next_root`, `song_chord_next_quality` | C | the next segment | absent |
| `song_chord_known` | — | 2 | 0 |
| `song_key_root`, `song_key_quality` | C | meta `key` ("E minor" → 4, 1) | absent |
| `song_key_known` | — | 2 | 0 |
| `song_chroma[12]` | M | `chroma_beats[:, current beat]`, index = pitch class, C = 0 | 0 |

**Moments** (`drop` list = meta events `drop` + `entry`)

| name | class | pack |
|---|---|---|
| `song_drop_in`, `song_drop_since` | T | next / latest drop or entry |
| `song_drop_strength`, `song_drop_kind` | M, C | LATEST one: `strength_lu`/12 clamped; 0 drop / 1 entry |
| `song_drop_next_strength`, `song_drop_next_kind` | M, C | NEXT one |
| `song_build_on`, `song_build_phase` | M | 1 / progress while inside a build [t, until), else 0 |
| `song_build_in`, `song_build_since` | T | next build start / latest build start |
| `song_silence_on`, `_phase`, `_in`, `_since` | as build | meta events `silence` |
| `song_drop_known`, `song_build_known`, `song_silence_known` | — | 2 (live 0) |

**Drum hits** — for `d` in `kick snare tom hat cymbal` (5 × 6 = 30 names)

| name | class | pack | live |
|---|---|---|---|
| `song_<d>_in`, `song_<d>_in_beats` | T | until the next hit | absent |
| `song_<d>_since`, `song_<d>_since_beats` | T | since the latest hit | kick only: latest live low-drum hit (0.3, decision 5) |
| `song_<d>_strength` | M | activation of the latest hit | kick only: live hit strength |
| `song_<d>_known` | — | 2 | kick 1, others 0 |

**Instruments** — for `i` in `bass guitar piano vocals other` (notes) and `drums` (loudness only)

| name | class | pack | live |
|---|---|---|---|
| `song_<i>_in`, `song_<i>_since` | T | next / latest NOTE START (same shape as the drums) | absent |
| `song_<i>_strength` | M | strength of the latest started note | absent |
| `song_<i>_pitch` | C | MIDI pitch of the strongest note sounding at t; −1 = silent | absent |
| `song_<i>_notes` | M | number of notes sounding at t | absent |
| `song_<i>_level`, `_level_fast`, `_level_slow` | M | level of `stemloud60_<i>_momentary / punch_db / shortterm` | absent (decision 3) |
| `song_<i>_share` | M | `10^(L/10) / Σ_j 10^(L_j/10)` over the six stems' normal LUFS (LUFS < −95 or non-finite → −95) | absent |
| `song_<i>_known` | — | 2 | 0 |
(`drums` has only `_level*`, `_share`, `_presence`, `_known`.)

**Mix**

| name | class | pack | live |
|---|---|---|---|
| `song_mix_level`, `_level_fast`, `_level_slow` | M | level of `loud60_momentary / punch_db / shortterm` | conditioned live rms (= `u_rms`); fast = raw; slow = 3 s EMA |
| `song_mix_energy _weight _density _brightness _pulse _voice` | M | `rel_*` (0..1, song-relative) | the live music-state values (= `u_ms_cur_a/b`) |
| `song_mix_known` | — | 2 | 1 |
(Raw-unit curves — LUFS, Hz, events/s — are read from `song_curves`, not as now-values.)

**Cursors into `song_table`** (A.2)

| name | class | meaning |
|---|---|---|
| `song_cursor[18]` ★ | C | for table T = 0..17: index of the FIRST item that starts after now (= count when all are past). Latest item = cursor − 1; next = cursor |
| `song_sounding[5]` ★ | C | for note tables 5..9 (bass guitar piano vocals other): the first index whose note may still sound at now (all earlier notes have ended); the sounding notes are among [sounding, cursor) |

**Whole-song texture facts** ★ (constant per song; 0 when absent): `song_curves_rate`, `song_curves_frames`,
`song_spectrum_rate`, `song_spectrum_frames`, `song_curves200_frames`, `song_spectrum200_frames`.

Total ≈ 190 floats + 3 arrays. Each is computed and set only if the shader declares it and the compiler keeps it.

### A.2 Ahead and behind: `song_table` + cursors (replaces v1's per-frame `song_events` window)

**Why this changed (the reviewer's alternative, evaluated for the phone).** v1 rebuilt an 18 × 256 RGBA32F window
on the CPU every frame and uploaded it (10–74 KB per frame, and the review showed it must be done once per frame and
double-buffered on PowerVR, S2); its slots were capped (96 ahead / 32 behind) and the review measured guitar/other
rows overflowing on every test song in 4 bars (129–332 notes), long notes falling out of the BEHIND horizon, bar
horizons of 0.4–30 s that made the half-float argument true only for a minority of songs, and ±1e6 sentinels that
become inf in fp16. The table+cursor design uploads the whole-song lists ONCE per song and sends only ~23 floats per
frame (two cursor arrays): per-frame upload on the phone is zero in cache mode, there are no slot caps, no window
options, no sentinels, no status row, and "the bar already running" is simply item `cursor − 1` of the bar table.

What it costs: the shader computes `dt = item.t − song_time` itself, which needs `highp` — but must-fix M3 makes
`highp` mandatory for song samplers anyway, and in highp the subtraction is exact enough (at 4,040 s, the longest
pack, the fp32 ulp is 0.24 ms; at 300 s 30 µs). Values the shader copies into half-float state are the same small
relative numbers as in v1. Each item read costs two `texelFetch` (directory + item) instead of one. The goo tunnel's
loop has the same shape in both designs (start at the cursor, walk forward while `item.t − song_time` is inside the
horizon; E.4); with cursors it also gets the running bar and arbitrarily many items for free. Live mode needs a small
live table that the CPU rewrites when a live event happens (a few times per second, ≤ 2 KB) instead of every frame.
Both designs make everything readable by declaration and leave old shaders untouched; this one is cheaper on the
phone and has fewer ways to get wrong, so it is adopted.

#### A.2.1 `song_table` layout (RGBA32F, width 2048 texels, NEAREST, `highp sampler2D`)

Row 0 = directory: texel T = `(start_row, count, texels_per_item, items_per_row)` for table T = 0..18.
Item i of table T, texel k: `row = start_row + i / items_per_row`, `col = (i % items_per_row) · texels_per_item + k`,
`items_per_row = floor(2048 / texels_per_item)`. Absolute times in original-file seconds; beat positions = absolute
beat index (fractional). Always use the helpers (F.S1), which are safe for absent tables/items.

| T | table | texels | fields (r,g,b,a per texel) |
|---|---|---|---|
| 0-4 | kick, snare, tom, hat, cymbal hits | 1 | (t, beat_pos, activation 0..1, peak dBFS) |
| 5-9 | bass, guitar, piano, vocals, other notes (sorted by onset) | 2 | (t_on, t_off, beat_on, beat_off) · (pitch MIDI, strength, pitch class, 0) |
| 10 | beats | 6 | (t, strength, tempo_bpm raw per beat, gap_after) · (drum_presence, novelty_beats, chroma_energy, chord_fit) · (chord_root, chord_qual, bar_index, beat_in_bar) · chroma C..Eb · E..G · Ab..B |
| 11 | bars | 3 | (t, first_beat, length_beats, complete) · (regular, downbeat_strength, novelty, tension 0..4) · (low_dB, end_t, end_beat, meter_segment) |
| 12 | sections | 10 | (start_s, end_s, start_beat, end_beat) · (repeat_id, occurrence, first (index of the first section with this repeat_id), bars) · score energy..brightness · score pulse..impact · raw energy..brightness · raw pulse..impact · tension_parts (loud, roll, bright, bass_out) · (rise_lu, roll_x, bright_oct, bass_out_db) · shares (drums, bass, guitar, piano) · (vocals, other, snare_accel, 0) |
| 13 | chords | 2 | (start, end, root, qual) · (start_beat (−1 before the first beat), end_beat, mean fit, 0) |
| 14 | drops + entries | 3 | (t, kind 0 drop / 1 entry, strength_lu, drop_jump_db or −1) · (void_s, low_jump_db, bass_jump_db, drum_jump_db) · (kicks_before, kicks_after, beat_pos, why code) |
| 15 | builds | 2 | (t, until, score, into_drop) · (bars, beat_pos, until_beat, 0) |
| 16 | silences | 1 | (t, until, beat_pos, until_beat) |
| 17 | meter segments | 1 | (t_start, n_bars, beats_per_bar, beat_pos) |
| 18 | song facts (1 item) | 16 | (duration_s, bpm, beats_per_bar, meter_conf) · (key_root, key_quality, loudness_integrated_lufs, late_s) · (bar_lock_frac, pack_ver, n_beats, n_bars) · (grid ver, harmony ver, curves ver, structure ver) · (drum gain_db, drum lufs, stems_late_samples, mix_logits_on_stem_time) · `curves_density_events` (4) · `harm_key_scores` 24 (6 texels, harmony.npz order) · `harm_pc_hist` 12 (3 texels) · (dropped_before_zero total, test_overlay, 0, 0) |

`why` codes: index in the names file's list, generated in F.S0 from a library scan (review sample: `bass`,
`thinned`, `drums`, `build`); any other string → −1. Peaks stay raw dBFS (no mapping in the table).
Sizes: Hexagons ≈ 25,000 texels (13 rows, 0.4 MB); the 67-min concert ≈ 150,000 texels (74 rows, 2.4 MB). Allocated
ONCE at a cap of 2048 × 160 texels (5.2 MB) and filled by sub-rectangle (review S3); a song that needs more rows
loses its longest note lists' tail (logged; none in the library today).

#### A.2.2 Using it
- Next kick: `i = int(song_cursor[SONG_T_KICK])`; `songItem(song_table, SONG_T_KICK, i, 0)` → (t, beat_pos,
  activation, peak); seconds until = `.x − song_time`; beats until = `.y − song_beat`. Next-but-one: `i + 1`, …
- Latest kick: index `cursor − 1`. The bar already running: bar table index `song_cursor[SONG_T_BAR] − 1`.
- Notes sounding now: indices `song_sounding[n] … song_cursor[5+n] − 1` with `t_off > song_time`.
- The index is a stable identity of the item for the whole song (de-duplication of pads, etc.); store it in an
  r32f/rgba32f image (fp16 holds integers exactly only to 2,048 — 06 Decay has 8,238 `other` notes).
- Precision: everything absolute (`song_time`, `song_beat`, items, cursors) is fp32 — `highp` required (B.2).
  Relative results (`dt`) copied into fp16 state keep ≤ 2 ms error up to 8 s and ≤ 8 ms up to 30 s
  (fp16 ulp 2^(e−10)); keep longer-range or index values in 32-bit images.

#### A.2.3 Live mode (no pack): the live table
Same layout, same directory, fixed capacity per live list; the CPU rewrites a list's block only when it changes:
- T0 kick: the latest 64 live low-drum hits (decision 5), times on the live clock (`song_time` axis);
- T10 beats / T11 bars: the 16 past and the next 16 predicted beat lines of the beat clock (bars every 4 beats),
  rewritten once per beat (≤ 4/s) and on a tempo/phase correction > 10 ms;
- T12 sections: the latest 16 live section changes (start = change time, end = +1e4);
- every other table: count 0. Directory `items_per_row ≥ 1` always (review M7). Cursors are computed the same way.
Cost: ≤ 2 KB per update, a few updates per second.

### A.3 Whole-song textures

#### A.3.1 `song_curves` — every per-frame curve (R16F, width 2048, `highp sampler2D`)
Channel c, frame k (k = t · rate): `x = k % 2048`, `y = c · rows + k / 2048`, `rows = ceil(frames / 2048)`
(helper `songCurve`). Values in real units (half keeps LUFS to 0.03 dB, Hz to 8 Hz at 10 kHz). Use the helper
(texelFetch). LINEAR filtering is only valid along x with y on a texel centre, never across a row wrap (review S14).

| c | curve | unit | pack key |
|---|---|---|---|
| 0-5 | energy, weight, density, brightness, pulse, voice (song-relative) | 0..1 | `rel_*` |
| 6-11 | the same six raw | LUFS, share, events/s, Hz, 0..1, share | `curve_*` |
| 12-14 | mix normal, fast, slow | LUFS | `loud60_momentary`, `loud60_punch_db`, `loud60_shortterm` |
| 15-32 | stems drums bass guitar piano vocals other × (normal, fast, slow) | LUFS | `stemloud60_<s>_<scale>` |
| 33-38 | stem shares drums..other | 0..1 | derived (A.4) |
| 39-44 | **beat model confidence curves**: act_mix_b, act_mix_d, act_dr_b, act_dr_d (beat / downbeat logits of the mix and of the drum stem), act_mix_db, act_dr_db (1 s RMS dB) | logits / dB | 50/s arrays, linearly resampled onto the 60/s grid |
| 45-46 | fused beat / downbeat probability (`grid_beat_prob`, `grid_downbeat_prob`) | 0..1 | 50/s, resampled |
| 47 | drum presence dB (act_dr_db − act_mix_db) | dB | derived |

**How the beat confidence curves are read, plainly:** at any time t with `songCurve(song_curves, 39..46, t, …)`;
the fused probabilities at "now" also as `song_beat_prob` / `song_bar_prob`. They exist at 50 values/s in the pack
and are resampled to the 60/s grid by linear interpolation (nothing is lost at their own resolution).
Rate 60/s; songs longer than 20 min (72,000 frames) are decimated by m = ceil(frames / 72,000) (mean of m frames),
`song_curves_rate` = 60/m (the 67-min concert: 15/s). Now-values and cursors are computed from the full arrays.
`song_curves200` (lazy): mix normal/fast/slow LUFS at 200/s, same layout, cap 120,000 frames.
Allocated once at the cap (2048 × 48 × 36 rows R16F = 7 MB) when declared.

#### A.3.2 `song_spectrum` — the 120 mix bands over the whole song (R8 normalized, width 1920, `highp sampler2D`)
Value = `bands_u8 / 255` = the live chain's norm_db (band i centre 27.5 Hz · 2^(i/12), same as the desktop live
`bands`). Frame k, band b: `x = (k % 16) · 120 + b`, `y = k / 16` (helper `songSpectrum`). Hexagons 1920 × 1,225 =
2.35 MB; cap 20 min (4,500 rows), then decimation as above; allocated once at the cap (8.6 MB) when declared.
`song_spectrum200` (lazy): `bands200_u8`, cap 10 min.

#### A.3.3 `song_bands` — the 120 mix bands NOW (R32F 120 × 1)
Pack: the spectrum at t (linear between frames). Live: desktop = its live `bands`; phone = `bands_db` (108 bands,
same centres) with 108-119 = 0. One name, one meaning on both machines (unlike `bands`, E.1).

### A.4 Derived at load (the only values not stored as such in the pack; same code both sides, checked by vectors)
Stem shares per frame (curves 33-38, `song_<i>_share`); section mean shares (table 12, `song_section_*_share`);
section `first` (smallest index with the same repeat_id); smoothed tempo; per-beat bar index / beat-in-bar; chord mean
fit; bar end times; beat positions of every item; note `sounding` prefix-max of t_off; drum-presence dB curve.

### A.5 Pack identity (data freshness, review M4)
The phone opens a pack only after checking it is the one `beatmaps.json` describes: the export (F.S0) writes per
track `pack` (file name), `pack_bytes`, `pack_created` and `pack_song_id` (from the pack's provenance). The loader
compares the file size, then `provenance_json.created` and `.song_id`; any mismatch → live mode, `song_cached` 0, one
`SongInput` log line naming the song. The desktop checks `song_id` against the index row (same rule). Re-packs later
are safe by the same check.

### A.6 Checklist: every item of the cache contents list

| cache item | now | table / texture |
|---|---|---|
| every beat + strength | `song_beat*` | table 10 |
| every bar: start, beats, complete | `song_bar*` (incl. `_complete`, `_regular`) | table 11 |
| tempo at every beat | `song_tempo` (smoothed), `_usual` | table 10 (raw per beat) |
| meter over time + changes | `song_meter*` | tables 17, 18 |
| beat model confidence curves (mix, drums) | `song_beat_prob`, `song_bar_prob` | `song_curves` 39-47 |
| every kick/snare/tom/hat/cymbal hit: time, strength, peak | `song_<d>_*` | tables 0-4 |
| per-instrument loudness × 3 speeds | `song_<i>_level*`, `_share` | `song_curves` 15-38 |
| every note of 5 stems: start, end, pitch, strength | `song_<i>_*` | tables 5-9 |
| mix 120 bands per frame (+200/s) | `song_bands` | `song_spectrum` (+200) |
| mix loudness × 3 (+200/s) | `song_mix_level*` | `song_curves` 12-14 (+200) |
| six song curves, 0-1 and real units | `song_mix_*` | `song_curves` 0-11 |
| key | `song_key_*` | table 18 (+ 24 key scores) |
| chord at every beat + changes | `song_chord_*` | tables 10, 13 |
| chroma per beat | `song_chroma[12]` | table 10 |
| sections: start/end, which earlier section each repeats, 8 scores | `song_section*` incl. `_first`, `_occurrence` | table 12 |
| drops (time, jump) + builds | `song_drop_*`, `song_build_*` | tables 14, 15 |
| per bar: low end, tension, change | `song_bar_low/_tension/_novelty` | table 11 |
| duration, loudness, offsets, versions | `song_duration` | table 18 |

Not exposed (no musical meaning): strings (paths, method descriptions, dates, file mtimes), `beats_raw` (= beats),
`hits_*` (= first column of `drum_*`), build `parts`.

### A.7 Which pack is playing: song recognition (2026-12-04, desktop + phone v147)

ONE rule set, two copies kept in step: `shader-backdrop/song_match.py` (desktop) and ShaderEditor
`beat/SongIndex.java` (phone); the same test cases in `test_song_match.py` and `SongIndexMatchTest.java`.

1. **Exact key** -- `yt:<id>`, `file:<path>`, `meta:...`, or any key of the same track in `track_keys` (its `yt:`
   and `file:` keys). No duration check.
2. **RAW names** -- `norm(title)`, `norm(artist + title)` against each pack's title, artist + title, file-name stem
   and the stem after "Artist - " (the v146 rule).
3. **CLEAN names** -- the same after `clean_title()`: drops "(Official Video)", "(Official Audio)", "(Lyric Video)",
   "[4K Remaster]", "(Remastered 20xx)", "(feat. ...)" / "ft.", "(Single Version)", "(from the series ...)", a
   trailing "[<11-char video id>]", unbracketed "Official Video" tails and an "Artist - " prefix. Never drops a
   recording-changing word: Instrumental, Live, Acoustic, Remix, slowed / reverb / sped up, Rerecorded / Taylor's
   Version, Demo, Cover, Session(s), Extended... ("Oslo (Instrumental)" never meets the vocal "Oslo").

A name candidate must agree on duration, max(2 s, 10 %), when both durations are known (v147: this now applies to
every name match; v146 skipped it for any row with a `file:` key, i.e. always). Among the candidates the ones whose
artist agrees with the reported artist (or the "Artist - " prefix of the title) win.
**Ambiguous** = more than one distinct pack left: still used (phone parity) but never written back.

**Artist disagreement is no match (2026-12-04 audit; phone: SongIndex commit 54eab92 after v149).** When the player
REPORTS an artist and no candidate's artist agrees (normalised; any listed artist overlapping counts, credits split
on feat. / & / , / x / vs ...), only candidates that name no artist stay -- none left: no match in that tier (the
CLEAN tier may still find the right recording). A pack named by its file alone (artist = the file's folder, title =
the file name: `folder_named`) does not name its folder as an artist ("Music", "AI Music Videos", "_duplicates"); an
"Artist - " prefix in its file name still does. With no reported artist the rule is off (a title's "X - " prefix
only ranks). Cases: "Brass Against - Aerials" 239 s no longer meets the System Of A Down pack (was confident),
"Miley Cyrus - Jolene" 180 s no longer the Harley's Studio Band pack (her own Backyard Sessions pack by clean name).

**Closest duration (2026-12-04).** Among the candidates left: the smallest |player - pack| length (both known;
unknown = last), then index order. "Prof - Tarzan" 205 s -> the studio pack, not the 220 s live pack that comes
first in the index.

**Not-music packs (2026-12-04).** A pack whose `<basename(src)>.notmusic` marker exists in
`~/.local/share/shader-backdrop/not_music/` (talk / news videos, the never-asked-for "imes - search" search hit; same
naming as the shuffle's markers) is no song: desktop `resolve()` gives it no exact and no name hit
(`song_features.not_music`, `name_index` skips it) and the phone song index export leaves it out
(`beatmaps-sync-pixel --song-index`, Python + Rust, prints "N not music": 3 on 2026-12-04). The phone needs no rule of
its own: the pack is not in its index. **A thumb-down (`.excluded`) is for the shuffle only** (owner 2026-12-04): a
thumbed-down song still resolves and is still exported.

**Downloads name only their own song (2026-12-04, the root cause of the day's wrong names).** song-fetch-watch and
song-backfill add a downloaded `yt:<id>` to the PLAYED track only when the download is that song
(`beat_cache.attach_download` / `same_recording` on the download's own tags: titles agree by these rules with the
same recording words, both lengths known and within max(2 s, 10 %), artists agree); otherwise the id gets its own
`tracks` row named after the download.

**Plays never undo corrected names (2026-12-04).** `beat_cache.touch_track` (beat_session, song-fetch-watch)
rewrites a `tracks` row's title / artist / album / length only when the player's title confirms the stored one
(same song after cleaning) or the row has none; a title that disagrees writes no name (last_seen / play_count
still move); a `yt:` key flagged stale (`song_features.stale_yt`) writes no name, not even on a new row; a
**locked** row (`tracks.locked = 1`, beat_cache schema 2) is never renamed. The 80 rows the 2026-12-04 name fix
touched are locked (`tools/fix_track_names_20261204.py --lock`; `beat_cache.lock_track` for later fixes).

Desktop (`song_features.resolve(db, key, track)`, used by beat_session, music_state, song_runtime, live_fallback):
a **confident** name hit (one pack, and the duration was checked or the artist agrees) is stored as an alias in
`track_keys` (the key joins the pack's track; a file-only pack gets a track), so the key is exact next time and the
nightly `beatmaps-sync-pixel --song-index` carries it to the phone. Durations live in `tracks.db` table `pack_meta`.
song_runtime logs `SongInput match HIT|MISS <key> via <how>` for every non-exact resolution.

Desktop -> phone (go signal): every hit is published to `/dev/shm/shader-song-resolved.tsv`
(`key \t npz \t src \t how \t time`). `shader-go-signal` (Rust + Python) then sends the resolved pack's own key
(`file:<src>`, in every phone index, also v146) on the go / pause line, and writes `~/.shader/shader_go_song.txt`
before each go: `song \t <go key> \t <pack file> \t <artist> \t <title> \t <duration_s> \t <player key>`. The
phone (v147) resolves a go by: the side file's pack (`SongIndex.byPack`) -> the go key -> the player key -> its own
name match on artist / title / duration. Old phones never read the side file; an old desktop writes none. A
resolution that lands after the go re-sends the same go (same heard start).

**Browser url is not identity (2026-12-04 15:xx, live).** LibreWolf's MPRIS `xesam:url` keeps the FIRST video id of
a YT Music album / playlist while the songs auto-advance (`mpris:trackid` is constant), and a track change can also
publish the url before the title. So: nowplaying counts a new key only once (key, title, artist, length) were stable
1.5 s (6 s when only the url moved); a `yt:` key is bound to the title it started with and the same url with another
title becomes `meta:<artist>|<title>|<length_us>` (Python + the Rust go-signal port, parity-tested). `resolve()`
also treats a `yt:` key as stale when the YT Music history or its own track knows another title for it: no exact
hit, name only, never an alias; an alias also needs the player's length to agree with the pack. Every outcome (misses
too) is published with its title; the go signal uses a resolution only when key AND title match, and otherwise sends
the `meta:` key (go line and side file), never an unconfirmed `yt:` id. song-fetch-watch searches by name for a
stale id. Tests: `nowplaying.py` selftest (both races), `test_song_match.py` (album sequence, no-pack skit).

Phone log (`~/.shader/song_input.log`, one line per track change, misses too):
`SongInput match HIT|MISS <pkg> 'artist - title' dur=... id=... via yt|name|clean -> <pack>` for media sessions,
`SongInput match HIT|MISS go 'artist - title' key=... via pack|key|name|clean -> <pack>` for the desktop's song.

---------------------------------------------------------------------------------------------------------------
## B. Declaring inputs

### B.1 Syntax: declare the uniform. That is all.
```glsl
precision highp float;                                  // or highp on each absolute-valued song uniform
uniform highp float song_cached, song_time, song_jumps; // "now" values: declare, they arrive
uniform highp float song_cursor[18];                    // where now is in each list
uniform highp sampler2D song_table;                     // every list of the song (samplers: highp REQUIRED)
```
There are no options (v1's `SONG_AHEAD_BARS/BEHIND_BARS` are gone with the window: the shader walks the table as far
as it wants). The only `SONG_` macros are the helper constants (F.S1); their values are checked.
What triggers what: any active `song_*` uniform → the song layer runs (phone: BeatClock acquired like `hasMusic`);
pack arrays are inflated only for what is declared (`bands_u8` only for `song_bands`/`song_spectrum`; `act_*`/probs
only for `song_curves` or `_prob`; the 200/s arrays only for `*200`). No `song_*` name → nothing runs.

### B.2 Validation (the SAME rules and messages on both machines; the desktop runs them too even though its GL ignores precision)
All on the comment-stripped source (so a trailing `// comment` can never hide a line, review S12); multipass: every
section's text plus the preamble.
1. **Unknown names:** every identifier `\bsong_\w+` must be in the names file; every `#define SONG_\w+` must be a
   helper constant with the names-file value → else **load error**
   `song input: 'song_kik_in' is not a song input (did you mean 'song_kick_in'?) — SONG_INPUT_SPEC.md`.
2. **Precision (review M3):** every `song_*` sampler must be declared `highp sampler2D`; every ★ uniform of A.1 must be
   `highp` explicitly or under `precision highp float` → else **load error**
   `song input: 'song_table' must be 'uniform highp sampler2D' (half precision would corrupt times and indices)`.
   Helper functions take `highp` parameters (F.S1).
3. **Types** (after compile, active uniforms: phone `glGetActiveUniform`, desktop moderngl members): the GLSL type and
   array size must match the names file → else load error `song input: 'song_kick_in' is float, declared vec4`
   (also closes the desktop `struct.error` crash class for this family).
Where errors land:
- Phone: the `ShaderError` list (ShaderSourcePreparer.java:405-433), extended to the single-pass path (it has none
  today); shown in the editor; the wallpaper refuses the shader like a compile error. Also logcat tag `SongInput`
  and `~/.shader/song_input.log` (the app does not log compile errors otherwise).
- Desktop: raised in `do_load()`. On RELOAD the existing contract keeps the previous program and prints it
  (renderer.py:2771-2774). **At STARTUP** (renderer.py:2606) a load error must NOT kill the process (systemd would
  restart it every 2 s forever = dark screens): the renderer logs the error, then loads the last shader that loaded
  successfully (`~/.cache/shader-backdrop/last_good_shader`, written after every successful load), and if that fails
  too, a built-in minimal shader that shows a dim red screen. It never exits for a shader error.

### B.3 Parser placement
- Phone: `SongInputSpec.parse(source, errors)` from `ShaderSourcePreparer.prepare()` (94-124) for both paths; song
  samplers go into an exclude set in BOTH paths (single-pass gets one; today only multipass has `excludedNames`) so
  they are never looked up as database textures. Binding by uniform location (like `bands`).
- Desktop: `song_inputs.validate(sources)` in `load_program()` / `load_multipass()` over every GLSL source of the
  shader (file; or every pass + common + compute kernels), type check after compiling.

---------------------------------------------------------------------------------------------------------------
## C. Timing

### C.1 ONE definition of "now"
**now = the position, in the original audio file, of the sound leaving the speaker at the moment this frame is
SHOWN.** Pack times are original-file seconds (pack.md). Per machine / time source:

| situation | heard time at instant x | instant x |
|---|---|---|
| phone, song playing on the phone | session position extrapolated to x − `offset[route]` | **`presentNs` when > 0 (FPS_CAP frames: paced vsync + 50 ms), else `frame.now()` + one vsync** — exactly what the SIM FEED does (ShaderRenderer.java:427) (review M1) |
| phone, song playing on comrade (go signal) | `(x_wall − heard_start)/1000 − offset["comrade-go"]`; heard_start already contains comrade's VIDEO_DELAY_MS and the clock offset | same instant |
| desktop, local player | NowPlaying position − VIDEO_DELAY_MS | `monotonic()` at render start — the same instant the audio pipeline aligns to (audio snapshots at `monotonic() − delay`), so the existing VIDEO_DELAY_MS calibration covers the desktop's display latency for both |
| desktop, replay test mode | replay position (no speaker) | same |

The song clock is a snapshot `(t0, wall0, playing, speed)` refreshed by the existing clock thread (phone: BeatClock
loop, ≤ 8 ms; desktop: the render loop reads `NowPlaying.current()` and caches the delay file at 1 Hz). Per frame:
`t = t0 + (x − wall0)·speed` while playing (extrapolation capped at 1 s, then held), else `t0`. Computed ONCE per
frame (phone: in `beginFrame`, not in the per-program `apply`; review S2) and copied to every program.
`song_beat`/`song_bar` are the pack grid evaluated at t (exact); `beatCount`/`u_beat_count` stay the PLL-steered live
clock, which lags re-locks — new shaders should use the `song_` values.

### C.2 Per-output latency offsets (review M2) and the automatic measurement
- **One offset per audio output and per time source**, in `~/.shader/song_offsets.json` on the phone:
  `{"phone:speaker": ms, "phone:bt:<device name>": ms, "phone:wired": ms, "comrade-go": ms, …}`. The route key of
  local playback = the active media output device (`AudioManager.getDevicesForAttributes(USAGE_MEDIA)`: type + product
  name), re-read on `AudioDeviceCallback`; the go path always uses `"comrade-go"` (it is the Oppo speaker's sound,
  heard in the room). Missing key = 0 ms. The old single `beat_offset_ms.txt` is read once as the initial value of
  every missing key, then no longer used; the beat clock (`heardPosition`) uses the same table, so `u_ms_*` and the
  beat clock become correct per route too (allowed: rule 1 keeps names, values may improve).
- **Automatic measurement** (its own step, P5): with a cached song playing on the route to measure, a debug intent
  `com.termux.shadereditor.action.SONG_CALIBRATE` records ~20 s from the phone microphone (`MicInputListener`,
  44.1 kHz), builds an onset envelope (5 ms hops, positive flux), builds the pack's kick+snare impulse train at the
  current heard times (activation-weighted, 20 ms Gaussian), cross-correlates over lags −600..+600 ms, and writes
  the peak lag to the current route's key if peak/median ≥ 4 and two runs agree within 10 ms; else it writes nothing.
  It logs `SongInput calibrate <route> lag=<ms> quality=<x>` and appends to `~/.shader/song_input.log`. It measures
  everything at once: Bluetooth / speaker latency, player position error, the go-signal path. The operator only has
  to start one song once per output (phone speaker, headphones, the Oppo) and keep the room reasonably quiet.
- **Remaining error budget after C.1 + C.2** (phone, local playback; review Q4): calibration residual ±5-10 ms;
  PlaybackState extrapolation jitter ±10-30 ms (player-dependent); frame quantisation at FPS_CAP 40 ±12.5 ms; vsync
  slip ±8 ms; pack hit times ±5-10 ms → **about ±20-35 ms** (root-sum-square ≈ ±25 ms typical), inside the goo
  tunnel's ≈ ±125 ms pad (`PAD_LEN` 0.40 u at ~1.5 u/s). Go path: the same plus the clock-offset measurement
  (typically a few ms, bound ±75 ms; re-measured every 300 s). Without C.1+C.2: 200-300 ms with Bluetooth.

### C.3 Pause, resume, seek, song change, anchoring
- Items and now-values are pure functions of (pack, t): no stale event can survive a seek or a song change.
- `song_jumps` +1 on: song change; seek = `|t_new − (t_old + Δwall·speed·playing)| > 0.3 s` (a resume after a pause is
  NOT a seek). Stateful shaders compare it with a stored copy and clear what they laid.
- **Phone local playback today drops the song on pause** (BeatClock.java:713-721). Change (P): keep the matched track
  while its session is PAUSED (search sessions in any state for the matched key; play state separate) →
  `song_playing` 0, t frozen, `song_cached` stays 1; resume continues with no jump. A `MediaController.Callback`
  (`onPlaybackStateChanged`, `onMetadataChanged`) refreshes the snapshot immediately (seek/pause seen at once instead
  of ≤ 500 ms).
- **Go path today: a pause on comrade sends nothing** (section 1) and the phone runs ahead. Change (shared protocol,
  F.S2): comrade sends `pause <phone_ms> <pos_s> <key>` on pause and a fresh `go` on resume; the phone freezes t on
  `pause`. The GO file is checked every clock loop (8 ms `stat`) instead of every 500 ms.
- Song change: `song_cached` 0 (live values) until the new pack is verified (A.5) and the declared textures are
  uploaded, then 1 — never a mix of two songs.
- Desktop: `song_cached` stays 0 until `NowPlaying.anchored()` (coarse players are ±1 s before; review S15).
- Variable meter: nothing assumes a constant bar inside the analysed span (bars, bar items, beat positions are the
  real grid); live mode assumes 4 beats (`song_bar_known` = 1 says it is a guess).

---------------------------------------------------------------------------------------------------------------
## D. Cost

### D.1 Per song start (measured on comrade, numpy, warm page cache, 2026-11-19; review confirms with OpenJDK ZipFile)

| pack | length | file | light arrays | 200/s + act (lazy) |
|---|---|---|---|---|
| Muse - Hexagons | 5:27 | 8.3 MB | 14.7-23.1 ms (OpenJDK 13-17 ms) | 23.6 ms |
| Slayer - Kill Again | 4:56 | — | 18.6 ms | 17.0 ms |
| 06 Decay | 20:36 | 28 MB | 36.7 ms (OpenJDK 45-52 ms) | 66.2 ms |
| Stromae concert film | 67:20 | 90 MB | 151 ms (OpenJDK 141-156 ms) | 205 ms |
Library: 7,151 packs, median 5.1 MB, p99 11.6 MB. Phone NOT measured: assume ≈ 2× → ~30-50 ms for a 5-min song,
~300 ms for the concert, on a loader thread. Heap (review S4: no largeHeap, growth limit 256 MB; inflated light set
Hexagons 4.3 MB, Decay 16.1 MB, concert 52.2 MB): keep f16 arrays as `short[]`, decode only what declared names
need, pack LRU capped by BYTES (64 MB, at most 2 songs), catch `OutOfMemoryError` in the loader → live mode + log.
GL upload of the whole-song textures in ≤ 1 MB chunks per frame; `song_cached` flips to 1 when complete.

### D.2 Per frame
- Cursors: 23 incremental searches (O(1) while playing forward, binary search after a jump) + the declared now-values;
  computed once per frame. Phone estimate < 0.05 ms; desktop Python (numpy searchsorted) well under v1's measured
  0.19 ms for the full window.
- Uniform set: only the declared names, per program (precomputed at load; the desktop must not try/except ~190 names ×
  N programs per frame).
- Textures: **none uploaded per frame in cache mode**; `song_bands` 480 B per frame if declared; live table ≤ 2 KB a
  few times per second in live mode.
- Shader side: 2 `texelFetch` per item read.

### D.3 Memory (GPU)
Allocated once at cap size when declared (review S3): `song_table` 5.2 MB, `song_curves` 7 MB, `song_spectrum`
8.6 MB, `song_bands` 0.5 KB; lazy `song_curves200` / `song_spectrum200` ≈ 0.7 / 14.4 MB (10-min cap). A shader
declaring only uniforms + `song_table` costs 5.2 MB.

### D.4 What the design avoids on the phone
No run-time source change, no per-song defines, no recompiles (PowerVR re-optimisation storm, memory
`reference_powervr_recompile_storm`); no injected code (compile-time ANR, memory
`reference_shadereditor_compile_time_anr`); texture formats/sizes fixed after first allocation; one texture unit for
all lists.

---------------------------------------------------------------------------------------------------------------
## E. Compatibility

### E.1 Alias table (audio names that differ between the machines today)

| meaning | desktop today | phone today | after the build |
|---|---|---|---|
| beat count (wraps 1024) | `u_beat_count` | `beatCount` | both names on both machines |
| beat phase | `u_beat_phase` | `beatPhase` | both |
| beat confidence | `u_beat_conf` | `beatConf` | both |
| tempo | `u_beat_bpm` | `beatBpm` | both |
| beat length (s) | `u_tbeat` | — | phone adds `u_tbeat` = 60 / bpm |
| clock source (`int`) | — (emberbox sim.py shims: 4 while a beat runs, else 0) | `beatSource` 0 none/1 live/2 map/3 tap/4 desktop | desktop renderer sets `beatSource` = 4 while its clock runs, else 0 (the shims' convention); a sim.py that sets it pushes later and keeps winning |
| mix bands, norm_db | `bands` (120) | `bands_db` (108) | desktop adds `bands_db` (= its `bands`, same object; indices 0-107 = same frequencies) |
| **bar phase of the beat clock** | `u_beat_bar_phase` = count mod a per-song CONSTANT bar length (beat_track.py:166, 252, 269) | — | **NOT aliased** — it would mean two things. The new family has the one unambiguous value: `song_bar_phase` (real bar, odd meters included). The desktop name stays as it is. |
| raw linear bands | — | `bands` (108, LINEAR amplitude) | **not aliasable**: `bands` is norm_db on the desktop and linear on the phone; each machine keeps its meaning. New code uses `song_bands`. |
| `u_rms … u_onset`, `u_onset_smooth`, `u_onset_accum`, `u_bass_accum` | yes | yes | already identical |
| `u_ms_*` (14 names) | yes | yes | unchanged |
| desktop-only (`stems`, `kickflat`, iChannel0 audio, `u_kick`, `u_drum_mid/high`, `u_stem_*`, `u_held*`, `u_rms_accum`…) / phone-only (`knockCount`, `micAmplitude`, `mpvAudioLevel`, `bands_hist`) | | | no counterpart: read 0 on the other machine. Not aliases. |

Checked: no desktop shader declares `u_tbeat`/`u_beat_*`/`bands_db` for another purpose; `emberbox_split.mp`
declares `beatCount … beatSource` and is fed by its own sim.py with the same values.

### E.2 How the old names are fed
Unchanged code paths, v2 values (the index points 7,151 / 7,212 rows into `features_v2`; the phone's
`beatmaps.json` is exported from that index). Decision 0.3/2: the phone keeps computing `u_ms_*` from
`beatmaps.json`. Two improvements reach the old names automatically and are intended: per-route offsets (C.2) and the
go-path pause fix (C.3).

Equivalences for anyone moving a shader to the new family:

| old | new | note |
|---|---|---|
| `u_ms_source` | `song_cached` | |
| `u_ms_cur_a` / `u_ms_cur_b.xy` | `song_mix_energy …_brightness` / `song_mix_pulse, _voice` | phone old = per-beat averages |
| `u_ms_cur_b.z/.w` | `song_section_tension`, `song_section_impact` | |
| `u_ms_sec_a/b`, `u_ms_next_a/b` | `song_section_<axis>`, `song_section_next_<axis>` | absent = 0 + `song_section_known`, not −1 |
| `u_ms_change`, `u_ms_change_age` | `song_section` (index) / `song_jumps`, `song_section_since` | |
| `u_ms_next_in` (beats) | `song_section_in_beats` | absent = 1e4, not −1 |
| `u_ms_drop_in` | `song_drop_in` | also counts `entry` slams; absent 1e4 |
| `u_ms_bar_phase` | `song_bar_phase` | |
| `u_ms_repeat`, `u_ms_song_pos` | `song_section_repeat`, `song_time` | |
| `beatCount`, `beatBpm` | `song_beat` (never wraps), `song_tempo` (smoothed) | |

### E.3 Worked migration 1 — `shaders/mobile/ms_test.glsl` (49 lines; optional, the old file keeps working)
```glsl
// before
uniform float u_ms_source;
uniform vec4 u_ms_cur_a, u_ms_cur_b, u_ms_sec_a, u_ms_sec_b;
uniform float u_ms_change_age, u_ms_next_in, u_ms_drop_in, u_ms_bar_phase;
// tests: sec >= 0.0, cur >= 0.0, u_ms_next_in >= 0.0, u_ms_drop_in >= 0.0

// after
uniform highp float song_cached, song_section_known, song_mix_known, song_drop_known;
uniform highp float song_section_since, song_section_in_beats, song_drop_in, song_bar_phase;
uniform highp float song_mix_energy, song_mix_weight, song_mix_density, song_mix_brightness, song_mix_pulse, song_mix_voice;
uniform highp float song_section_energy, song_section_weight, song_section_density, song_section_brightness,
                    song_section_pulse, song_section_voice, song_section_tension, song_section_impact;
float cur(int i) { return i == 0 ? song_mix_energy : i == 1 ? song_mix_weight : i == 2 ? song_mix_density :
                   i == 3 ? song_mix_brightness : i == 4 ? song_mix_pulse : i == 5 ? song_mix_voice :
                   i == 6 ? song_section_tension : song_section_impact; }
float sec(int i) { return i == 0 ? song_section_energy : i == 1 ? song_section_weight : i == 2 ? song_section_density :
                   i == 3 ? song_section_brightness : i == 4 ? song_section_pulse : i == 5 ? song_section_voice :
                   i == 6 ? song_section_tension : song_section_impact; }
// tint: song_cached; "is there a value" = song_mix_known > 0.0 / song_section_known > 0.0 (not ">= 0")
// red line: song_section_in_beats < 8.0 (absent = 1e4 -> never drawn, no test needed)
// blue line: song_drop_in < 8.0;  flash: exp(-song_section_since * 4.0)  (absent 1e4 -> 0, no test needed)
```
The new absent classes make two of the four old tests unnecessary (an absent time is simply "far away").

### E.4 Worked migration 2 — the goo tunnel's pads (`phone-import/beatgame/goo_tunnel_pixel_fix30.glsl` → fix31)

Today (fix30 lines 593-597, 657-744): live kick/snare onsets on a 16th grid (`IMAGE_pat`), the bar's "1" guessed as
the beat where kicks land most (4/4), the NEXT bar predicted from the last two, pads placed at
`zorg + lead + Z_CAM + vcam · tHit` with `vcam` easing toward a tempo-derived target; ring `N_PADS 32`.

fix31 = cache path below + fix30's live predictor unchanged as the `else` branch. Three rules fix the review's M5:
(a) pads only inside a TIME horizon `PAD_AHEAD_S` with the operator's thinning (kick + snare, ≥ 0.28 s apart, REWORK_TODO
pilot rhythm rule), ring `N_PADS 64` (≤ 22 pads fit in 6 s at 0.28 s spacing; review measured up to 156 raw hits in
3 bars), and a guard that never overwrites a pad still ahead; (b) in cache mode the camera's z is a pure function of
SONG TIME at a per-song constant speed (from `song_tempo_usual`), so a pad's z computed from its hit time is exact
until the hit — no per-beat tempo jump can move it; (c) the bar loop starts at the bar already running
(`cursor − 1`) with its real start and length.

```glsl
#define IMAGE_pads  rgba32f 64x1          // was 32x1: (z, lane, strength, hit song-time) per pad
#define N_PADS      64
#define PAD_AHEAD_S 6.0                   // pads exist this far ahead (s) -- the visible stretch of tunnel
#define PAD_GAP_S   0.28                  // thinning: kick+snare at least this far apart
#define SONG_T_KICK 0
#define SONG_T_SNARE 1
#define SONG_T_BAR 11
uniform highp float song_cached, song_jumps, song_time, song_tempo_usual;
uniform highp float song_cursor[18];
uniform highp sampler2D song_table;
// + the helpers songHas / songItem (F.S1)
...
if (song_cached > 0.5) {
	float vSong = clamp(V_CAM_BASE * pow(song_tempo_usual / 120.0, 0.85), V_CAM_MIN, V_CAM_MAX);
	if (song_jumps != C(C_JUMPS)) {                          // new song or seek: re-anchor, forget the pads
		W(C_JUMPS, song_jumps); W(C_ZANCH, C(C_ZORG)); W(C_TANCH, song_time);
		W(C_NEXTK, 0.0); W(C_NEXTS, 0.0); W(C_LASTPAD_T, -1e4);
		for (int p = 0; p < N_PADS; p++) imageStore(padImg, ivec2(p, 0), vec4(0.0, 0.0, 0.0, -1e4));
	}
	// camera z from song time (constant speed per song): replaces the eased vcam in cache mode
	float zorg = mod(C(C_ZANCH) + vSong * (song_time - C(C_TANCH)), PATH_PERIOD);
	W(C_SHIFT, mod(zorg - C(C_ZORG) + PATH_PERIOD, PATH_PERIOD)); W(C_ZORG, zorg); W(C_VCAM, vSong);
	// lay pads: merge kick + snare in time order from where we stopped last frame
	int ik = max(int(song_cursor[SONG_T_KICK]),  int(C(C_NEXTK)));
	int is = max(int(song_cursor[SONG_T_SNARE]), int(C(C_NEXTS)));
	int head = int(C(C_PADHEAD));
	float lastT = C(C_LASTPAD_T);
	for (int n = 0; n < 16; n++) {                            // at most 16 new pads per frame
		bool hk = songHas(song_table, SONG_T_KICK, ik), hs = songHas(song_table, SONG_T_SNARE, is);
		if (!hk && !hs) break;
		vec4 k = songItem(song_table, SONG_T_KICK, ik, 0);   // (t, beat_pos, activation, peak dBFS)
		vec4 s = songItem(song_table, SONG_T_SNARE, is, 0);  // absent item = all 1e4 -> never the earlier one
		bool takeK = k.x <= s.x;
		vec4 h = takeK ? k : s;
		if (h.x - song_time > PAD_AHEAD_S) break;             // not yet in the visible stretch: next frame
		if (takeK) ik++; else is++;
		if (h.z < KICK_MIN_S || h.x - lastT < PAD_GAP_S) continue;
		// the bar this hit falls in: start at the bar already running (cursor - 1), real starts and lengths
		int b = max(int(song_cursor[SONG_T_BAR]) - 1, 0);
		for (int j = 0; j < 8; j++) {
			if (!songHas(song_table, SONG_T_BAR, b + 1) || songItem(song_table, SONG_T_BAR, b + 1, 0).x > h.x) break;
			b++;
		}
		vec4 bar = songItem(song_table, SONG_T_BAR, b, 0);    // (t, first_beat, length_beats, complete)
		if (h.y - bar.y > bar.z - float(ROW_GAP_Q)) continue; // lane-switch gap at the end of THIS bar
		if (texelFetch(pads, ivec2(head, 0), 0).w > song_time) break;   // ring full of pads still ahead: wait
		float lane = mod(float(b) * GOLDEN, 6.2831853);       // one lane per bar, as today
		float zw = mod(C(C_ZANCH) + vSong * (h.x - C(C_TANCH)) + C(3) + Z_CAM, PATH_PERIOD);  // camera z AT the hit
		imageStore(padImg, ivec2(head, 0), vec4(zw, lane, h.z, h.x));
		head = (head + 1) % N_PADS; lastT = h.x;
	}
	W(C_NEXTK, float(ik)); W(C_NEXTS, float(is)); W(C_PADHEAD, float(head)); W(C_LASTPAD_T, lastT);
} else {
	/* fix30's live predictor and eased vcam, unchanged (lines 593-597, 657-744) */
}
```
Notes: `ctl` is `r32f`, so indices and absolute song times stored in it are exact (fp16 would not be); the pad
image is rgba32f. `C_JUMPS, C_ZANCH, C_TANCH, C_NEXTK, C_NEXTS, C_LASTPAD_T` are free `ctl` slots to assign (fix30
uses up to 221). Loop sizes: ≤ 16 × (2 + 8) item reads per frame in the worm pass — check the compile-time proxy
(< 5 s Mesa, memory compile-time ANR) before it goes to the phone, and swap it into the live wallpaper only with the
operator's OK (memory `reference_powervr_recompile_storm`: only builds that compiled there before).
Pads appear from bar 1 (no two-bar listening phase), on real hits, in odd bars with their real length. The
operator's next step ("pockets pick the playable voice", REWORK_TODO 23:35) reads `song_section_<i>_share` /
`song_section_next_<i>_share` (egg carton like `pickMode`, tools/emberbox_src/part2_ctrl.glsl:99-110, 420-425):
drums → tables 0/1 on the wall, bass → table 5, melody → the strongest of tables 6-9 as the goo path (pitch → height;
pick one note per moment from the sounding/next notes). Figures from `song_drop_*`, `song_build_phase`,
`song_bar_novelty`. No per-song chart.

### E.5 AGSL / shaderfx surfaces (decided: later)
Strict ES2: uniforms only. They can use the whole scalar family (all `float`), e.g. `song_kick_in`, `song_kick_since`,
levels, chord, bar/section, drops — enough for a status-bar cat that hops on real kicks. They cannot sample
`song_table`. Plumbing needs SystemUI-readable packs (or a slim per-song export) under `/data/local/tmp/shaderfx/`
and the same plain-Java `SongPack`/`SongInputs` classes, which package P builds dependency-free for that reason.

---------------------------------------------------------------------------------------------------------------
## F. Implementation plan: one shared part, two parallel packages

Rules for both packages: no operator step is needed to know a step is done (the operator's test card is dropped);
every check below is automatic. Neither implementer retypes a name, layout or constant: both LOAD the names file (or
generate code from it). Both prove correctness against the same vectors file. They never need to talk to each other.

### F.S — Shared part (done ONCE, by the lead, before P and D start; both must follow it exactly)

**S0 Data (lead, in progress 2026-11-19).** Re-sync the phone's packs (REWORK_TODO item 45: post-regrid files, missing
ones like `06 Decay`) and extend `~/bin/beatmaps-sync-pixel` export(): per track `pack` (file name), `pack_bytes`,
`pack_created`, `pack_song_id` (from `provenance_json`) — only for rows whose npz is in `features_v2` (7,151 of 7,212;
review S16). Re-export. Check: for 50 random tracks the phone file's size equals `pack_bytes` (ssh `stat`).

**S1 `song_input_names.json`** (in `~/builds/amd/shader-backdrop/`, copied verbatim into ShaderEditor
`app/src/main/assets/`; both builds fail if their copy's SHA-256 differs from the value in `song_input_vectors.json`).
Written from this spec (sections 2, A, E.1, F.S1) and append-only. Contents:
- `version`; `uniforms[]`: name, GLSL type, array size, absent class (T/M/C/flag), `highp_required`, unit, pack rule
  id, live rule id;
- `aliases[]` (E.1);
- `textures[]`: name, format, width, per-row layout parameters, caps, desktop texture unit, `highp` required;
- `tables[]`: T, name, texels per item, field names in order; `curves[]` channel list; `why_codes[]` (from a library
  scan in S0);
- `constants`: absent values (T 1e4, M 0, C −1), level floor −40 LUFS, LUFS floor −95, drop strength divisor 12,
  tension divisor 4, jump threshold 0.3 s, extrapolation cap 1 s, decimation caps (72,000 / 120,000 frames), live
  table capacities (kick 64, beats 16+16, sections 16), smoothed-tempo window 9 intervals, live beat-table rewrite
  threshold 10 ms;
- `helper_glsl`: the exact text of the helper snippet below, and `selfcheck_body_glsl`: the body of the self-check
  shader (S3).

Helper snippet (exact text; ES 3.00 and desktop GLSL 3.30 accept it; safe with no pack, review M7):
```glsl
#define SONG_T_KICK 0
#define SONG_T_SNARE 1
#define SONG_T_TOM 2
#define SONG_T_HAT 3
#define SONG_T_CYMBAL 4
#define SONG_T_BASS 5
#define SONG_T_GUITAR 6
#define SONG_T_PIANO 7
#define SONG_T_VOCALS 8
#define SONG_T_OTHER 9
#define SONG_T_BEAT 10
#define SONG_T_BAR 11
#define SONG_T_SECTION 12
#define SONG_T_CHORD 13
#define SONG_T_DROP 14
#define SONG_T_BUILD 15
#define SONG_T_SILENCE 16
#define SONG_T_METER 17
#define SONG_T_FACTS 18
// true if table T has item i (false for any absent table / item: live mode, loading, past the end)
bool songHas(highp sampler2D tab, int T, int i) {
	highp vec4 d = texelFetch(tab, ivec2(T, 0), 0);          // (start_row, count, texels_per_item, items_per_row)
	return i >= 0 && float(i) < d.y && d.z >= 1.0 && d.w >= 1.0;
}
// texel k of item i of table T; an absent item reads vec4(1e4) (= "never" for its time fields)
highp vec4 songItem(highp sampler2D tab, int T, int i, int k) {
	highp vec4 d = texelFetch(tab, ivec2(T, 0), 0);
	if (i < 0 || float(i) >= d.y || d.z < 1.0 || d.w < 1.0 || k < 0 || float(k) >= d.z) return vec4(1e4);
	int ipr = int(d.w), tpi = int(d.z);
	return texelFetch(tab, ivec2((i % ipr) * tpi + k, int(d.x) + i / ipr), 0);
}
// curve channel c at song time t; 0.0 when there is no data
highp float songCurve(highp sampler2D cv, int c, highp float t, highp float rate, highp float frames) {
	if (frames < 1.0 || rate <= 0.0) return 0.0;
	int n = int(frames), k = clamp(int(t * rate), 0, n - 1), rows = (n + 2047) / 2048;
	return texelFetch(cv, ivec2(k % 2048, c * rows + k / 2048), 0).r;
}
highp float songSpectrum(highp sampler2D sp, int band, highp float t, highp float rate, highp float frames) {
	if (frames < 1.0 || rate <= 0.0 || band < 0 || band > 119) return 0.0;
	int k = clamp(int(t * rate), 0, int(frames) - 1);
	return texelFetch(sp, ivec2((k % 16) * 120 + band, k / 16), 0).r;
}
```
In live mode and while loading, a REAL table is bound (directory: `items_per_row ≥ 1`, `texels_per_item ≥ 1`,
count 0 for absent lists), and `song_curves`/`song_spectrum` are bound 1-texel textures with frames 0 — never an
unbound sampler. ES 1.00 shaders cannot use the helpers (no `texelFetch`); strict ES2 / AGSL use the uniforms only.

**S2 Protocols** (both read/write them exactly): the `beatmaps.json` fields of S0; go-signal line
`pause <phone_ms> <pos_s> <key>` (comrade sends it on pause; resume = a fresh `go`); `~/.shader/song_offsets.json`
(C.2); log lines `SongInput load <ms> <song>`, `SongInput stale <song>`, `SongInput error <message>`,
`SongInput calibrate <route> lag=<ms> quality=<x>`.

**S3 `song_input_vectors.json`** — the referee. Computed by a small INDEPENDENT script `song_input_vectors.py`
(lead; not P's or D's code) from two real post-regrid packs, with their identity (bytes, created, song_id) recorded:
**Muse - Hexagons** (21 meter changes, usual bar 6) and **tricot - 18, 19** (bars of 2-9 beats). Contents:
- point checks, ~80 times per pack: before the first beat, at item times ±1 ms, on bar / meter / section / chord
  boundaries, inside a build or silence if present, after the end: every A.1 value, both cursor arrays, the
  directory row, items `cursor−1 … cursor+2` of every table, 10 `songCurve` and 10 `songSpectrum` samples;
- table checksums (SHA-256 of the float32 table bytes as the CPU builds them);
- scenarios with a scripted clock (60 frames/s): (a) play 0 → 30 s: cursors move forward, match point checks;
  (b) seek 30 → 200 s: `song_jumps` +1, every value equals a fresh evaluation at 200 s; (c) pause 5 s then resume:
  values frozen, no jump; (d) song change Hexagons → tricot: `song_cached` 0 until ready, then pack-2 values,
  `song_jumps` +1; (e) no pack: every name's live/absent value given scripted live inputs (beat clock at 120 BPM,
  three live kick hits, one live section change);
- validator cases: a typo, a wrong type, a missing `highp` on a sampler and on `song_time`, a stale helper constant,
  a `song_` name in a comment (must pass) → the exact expected message per case;
- tolerances: categories/indices exact; floats ≤ 1e-4 absolute or 1e-5 relative; R16F channels equal after f16
  rounding.
**Self-check shader** (`selfcheck_body_glsl` in S1): copies a fixed list of uniforms and of table/curve/spectrum
reads into a 256×4 r32f output; each package wraps it in its own harness and compares the read-back numbers with
the vectors. This is the automatic "what a shader receives at time t vs the pack at time t" check, incl. the seek
and the song change (scenarios b, d), on both machines.

### F.P — Package P: ShaderEditor on the phone (versions v136 onward; v135 is HEAD)
Works in `~/builds/android/ShaderEditor`; builds on comrade (`./gradlew`), installs own builds (operator rule).

| # | step | check (automatic) |
|---|---|---|
| P1 | `beat/SongPack.java`: `java.util.zip.ZipFile` (central directory; the local headers are ZIP64), `.npy` v1/v2 parser (`<f8 <f4 <f2 <i4 <i2 |i1 |u1 |b1`, little-endian), f16 kept as `short[]`, lazy per entry, identity read from `provenance_json`. `beat/SongInputs.java`: tables, cursors, now-values, live table — plain Java, no Android imports, driven by the names file | JVM unit test (`./gradlew test` on comrade) passes every point check and scenario a-e of the vectors file |
| P2 | on-device load probe: debug intent `com.termux.shadereditor.action.SONG_PROBE` opens Hexagons, tricot 18 19, 06 Decay and the Stromae concert from `~/.shader/features_v2`, logs inflate ms, heap, identity vs `beatmaps.json` | `adb logcat -s SongInput`: 4 × `load` lines, no `stale`, no OOM; the numbers go into D.1 |
| P3 | song clock: instant = `presentNs` else `now` + one vsync, computed once in `beginFrame`; per-route offsets + route detection; matched track kept while PAUSED + `MediaController.Callback`; GO file stat every loop + `pause` message; identity check (A.5); `song_jumps` rule | JVM tests with fake session / route / clock (pause, resume, seek, route change, stale pack); on device: `SongInput clock` log lines during `cmd media_session dispatch pause` / `play` and a seek |
| P4 | `opengl/BuiltinSongUniforms.java` + `SongInputSpec` validation (B.2, both paths), declared set per program, float-array setter in `ProgramBindings`/`GlDevice`, `song_table` allocated once at cap and filled in ≤ 1 MB chunks, the first names: `song_cached, song_playing, song_jumps, song_time, song_tempo, song_tempo_usual, song_beat*, song_bar*, song_cursor, song_sounding, song_table` | **MILESTONE: the goo tunnel can read real upcoming kick/snare hits.** Proven by the self-check shader on the device with a debug fixed clock (intent `SONG_DEBUG_CLOCK <pack> <t>`): its FEED_EXPORT read-back of kick/snare/bar items at the cursors equals the vectors; validator cases give the expected errors |
| P5 | latency calibration intent `SONG_CALIBRATE` (C.2) | JVM test: a synthetic mic signal delayed 180 ms is measured as 180 ± 5 ms, a noise-only signal writes nothing; on device a log line per run |
| P6 | the rest of A.1 (incl. `song_chroma[12]`), `song_curves`, `song_spectrum`, `song_bands`, aliases (E.1), live mode (band-group-0 detector → kick; live table) | full vectors (all point checks + scenario e) pass in the device self-check |
| P7 | lazy `song_curves200` / `song_spectrum200` | vector subset for the 200/s textures passes |
Done (P): P1-P7 checks pass; scope.md has a dated entry per version; nothing old changed (a shader with no `song_`
name: identical uniform set and no BeatClock song work — checked by a JVM test on the configure path).
Then (lead, with the operator's OK): goo tunnel fix31 (E.4) — compile-time proxy on comrade (< 5 s Mesa per pass)
first, and it goes into the live wallpaper only after the operator agrees (new code in the live wallpaper).

### F.D — Package D: the desktop renderer (`~/builds/amd/shader-backdrop`, in a git worktree)
The live renderer imports from the main tree (memory `feedback_live_tree_worktree`): all work in a worktree, tests
run in a user scope with a scratch config, the live service is not touched until the lead merges.

| # | step | check (automatic) |
|---|---|---|
| D1 | `song_inputs.py`: pack reader (`np.load` is lazy per key), identity, tables, cursors, now-values, live table, driven by the names file | `pytest`: every point check and scenario a-e of the vectors file |
| D2 | renderer wiring: validation (B.2, same messages) in `load_program`/`load_multipass`; **startup fallback** (last good shader, then built-in; never exit on a shader error); assertion that static textures ≤ 9 (units 18-23 + 5 free); song textures on units 18-23, bound in the three sampler places (renderer.py:2073, 2246-2250, 2672-2697); declared-set uniform push; song clock (NowPlaying + `anchored()`; replay mode opens the v2 pack of the replay song's basename); the milestone names as in P4 | **MILESTONE: a shader reads real upcoming kick/snare hits** — headless self-check: the self-check shader rendered offscreen with a scripted clock (scenarios a, b, d) reads back numbers equal to the vectors; startup test: a renderer started in a scratch scope with a broken shader keeps running on the fallback |
| D3 | `~/bin/shader-go-signal`: `pause` message on pause, fresh `go` on resume (S2) | unit test with a stubbed NowPlaying (like `_pause_selftest`, nowplaying.py:353): message sequence `go, pause, go`; `--dry-run` prints them |
| D4 | the rest of A.1, `song_curves`, `song_spectrum`, `song_bands`, aliases (`beatCount… beatSource`, `bands_db`), live mode (stem-split drum-row hits → kick; live table) | full vectors incl. scenario e in pytest and in the headless self-check |
| D5 | lazy 200/s textures | vector subset passes |
| D6 | frame-time check: GPU freed first (stop renderer load, planners, music farm, pilot drums — memory `feedback_free_the_gpu_for_measurements`), render-loop time with the self-check shader declaring everything vs a shader with no `song_` names | ≤ +0.5 ms per frame; the no-`song_` shader within noise of before |
Done (D): D1-D6 pass; merged by the lead; `docs-consolidated` owning file updated in the same session (homelab rule).

### F.4 What must be identical on both machines
Everything in the names file (names, types, classes, layouts, constants, helper text), the protocols (S2), the
vectors (S3). The algorithms exist twice (Java, Python); the vectors hold them together. Changing either side means
regenerating the vectors with the independent script and passing both packages' checks again.

---------------------------------------------------------------------------------------------------------------
## G. Deferred (review should-fix items and leftovers not done in this version; one line each)
- Desktop `u_beat_bar_phase` stays the constant-bar value (not aliased, not changed); new shaders use `song_bar_phase`.
- Per-drum live detectors (snare, hat) on both machines — live mode fills only `kick` (decision 5).
- Native-rate (50/s) beat-model curves: resampled to 60/s in `song_curves`; a native texture only if a shader needs it.
- Raw-unit now-values (LUFS, Hz, events/s) — only through `songCurve`.
- AGSL access to the lists (e.g. an RGBA_F16 bitmap child shader) — with E.5, later.
- Desktop per-output offsets: the desktop keeps its single VIDEO_DELAY_MS (one output, the Oppo).
- Phone copies of the desktop-only accumulators (`u_rms_accum`, `u_mid_accum`, `u_presence_accum`, `u_color_phase`).
- Notes polyphony helpers (pick strongest/highest sounding note in GLSL) — left to the first shader that needs it.

---------------------------------------------------------------------------------------------------------------
## H. Risks and what is not verified
- **Biggest risk: heard time on the phone.** C.1 + C.2 bring the budget to ≈ ±25 ms, but only once the automatic
  calibration has run on each output; before that, Bluetooth is 150-250 ms off. Player position accuracy
  (PlaybackState with/without the player's own latency) is unmeasured — the calibration absorbs a constant part of it.
- Not measured on the phone: Android libcore `ZipFile` on ZIP64 local headers (P2 tests it first), inflate time,
  `GL_MAX_TEXTURE_SIZE` (largest need 7,500 rows; ES 3.2 PowerVR D-Series), driver behaviour of non-highp samplers
  (made impossible by the validator).
- The first-user loop adds ≤ 160 texel reads per frame to the goo tunnel's worm pass; compile time must be checked (P,
  after P4).
- Pack coverage on the phone until S0 finishes; songs without a verified pack run in live mode.
- Desktop GIL: per-frame work is small (cursors + declared names), D6 measures it.

---------------------------------------------------------------------------------------------------------------
## I. What changed from v1 (2026-11-19 morning) — and what of the review was not applied
- Look-ahead: the per-frame `song_events` window is REPLACED by `song_table` + `song_cursor[18]` / `song_sounding[5]`
  (A.2 explains why); `SONG_AHEAD_BARS/BEHIND_BARS`, slot caps, status row and ±1e6 sentinels are gone.
- Absent values: T +1e4 / M 0 / C −1, plus `song_<subject>_known` flags (M6).
- `highp` required on song samplers and absolute-valued uniforms; missing = load error (M3).
- "Now" = the frame's presentation instant on the phone (M1); per-output offsets + automatic microphone calibration,
  error budget stated (M2).
- Pack identity check against `beatmaps.json` (M4).
- Goo tunnel example rewritten: time horizon + thinning + 64-pad ring + overwrite guard, camera z from song time at a
  per-song speed, bar loop from the running bar (M5); `song_tempo` is now smoothed, `song_tempo_usual` added.
- Helpers safe with no pack; a valid empty table is always bound (M7).
- Corrected facts: pause drops the song on phone local playback; a pause on comrade sends NOTHING to the phone (the
  review said comrade sends `stop` — NowPlaying keeps paused sessions and resumes silently, nowplaying.py:244-252 and
  ~262-270; the real bug is the phone running ahead), fixed with a `pause` message; repeat id is a label ≥ 0 →
  `song_section_first` / `_occurrence` added; `u_beat_bar_phase` not aliased; desktop startup no longer crash-loops
  on a song-input error; versions v136+.
- Should-fix applied: S1-S7, S10-S18, S20; S8/S9 made moot by the table design; S19 decided (0.3/5).
- Naming: `tom`, `cymbal` singular; notes have the same `_in/_since/_strength` as drums; `_strength` always = latest
  (`_next_strength` for the next); `song_key_quality`; `song_bar_change` → `song_bar_novelty`; closed property list
  published; `song_beat` never wraps; raw-unit now-values dropped (curves only); `song_bar_complete`, `song_beat_prob`,
  `song_bar_prob`, `_on` for builds/silences added.
- Test card removed; replaced by the automatic self-check against the vectors file (F.S3).
- The four open decisions are closed (0.3); the plan is two independent packages + a shared part (F).
- Rejected from the review: nothing in substance. Corrected one premise (comrade pause, above). The review's E.4 fix
  options "recompute every pad's z each frame" and "smoothed vcam" were replaced by the simpler exact one (camera z from
  song time in cache mode).

---------------------------------------------------------------------------------------------------------------
## CLARIFICATIONS (2026-11-19, shared part S1-S3; these win over the text above where they differ)

Decided while writing `song_input/` (names file v1, `names_sha256` 7704498f78d485fb). Each item is also encoded in
`song_input/song_input_names.json` (`algorithms`, `constants`, `validation`) and exercised by the vectors unless
marked *untested*.

1. **Files:** everything shared lives in `song_input/` (not the repo root): `song_input_names.json`,
   `song_input_vectors.json`, the reference generator is `gen_vectors.py` (not `song_input_vectors.py`), plus
   `build_names.py`, `test_reference.py`, `README.md`. The ShaderEditor asset copy is unchanged (verbatim).
2. **Name count:** 210 uniform entries = 207 scalars + `song_chroma[12]`, `song_cursor[18]`, `song_sounding[5]`
   (242 floats); 19 tables; 6 textures; 67 defines.
3. **`SONG_C_*`:** section 2 names them but the F.S1 snippet has none. They are the 48 `song_curves` channel numbers
   (`SONG_C_ENERGY` 0 … `SONG_C_DRUM_PRESENCE_DB` 47), shipped as a separate optional block
   `helper_curve_defines_glsl`; `helper_glsl` stays byte-identical to the F.S1 snippet.
4. **Bars before the first downbeat:** `song_bar` −1; only `song_bar_in`/`_in_beats` are defined, all other bar
   values absent. "Bars continue with `meter_usual` beats" applies only AFTER the last bar's end: virtual bars
   (`song_bar` = n_bars, n_bars+1 …, cursor[11] = n_bars), their per-bar pack values (regular, complete, strength,
   tension, novelty, low) absent.
5. **Meter = `meta.meter.segments`, not `meter.changes`:** `song_meter` = segment with the latest `t_start ≤ t`
   (the last one extends forever; −1 before the first); `song_meter_next`/`_in` = the NEXT SEGMENT, which includes
   1-bar blips that `changes` filters out. Table 11 `meter_segment` uses the same time rule.
6. **Current section / chord:** only while `t < end` of item cursor−1, else absent (C −1, T 1e4, M 0); "next" is
   always item `cursor`. `song_section_in_beats` uses the next section's `start_beat` (in Hexagons section 0
   `start_s` 0.0 but `start_beat` 0 is at 0.24 s — both are used as stored).
7. **Type checks on the source declaration**, not on `glGetActiveUniform` / moderngl members (drivers shrink arrays
   to the used size). Messages for arrays: `'song_cursor' is float[18], declared float[16]`.
8. **Validator details:** comment-strip first; rule 1 over `song_` identifiers then `SONG_` tokens (every `SONG_`
   token must be a names-file define), each name once; then declarations in source order (type first, precision
   only if the type is right). Did-you-mean: smallest Levenshtein distance, ties → names-file order, always given.
   Samplers need `highp` IN the declaration; ★ floats need `highp` or an earlier `precision highp float;` in the
   same compilation unit. New message (spec had none) for a wrong helper constant:
   `song input: 'SONG_T_BAR' is 11 in the names file, defined as 12 — SONG_INPUT_SPEC.md`.
9. **Two uniforms added:** `song_curves200_rate`, `song_spectrum200_rate` (★) — `songCurve`/`songSpectrum` need a
   rate and the spec had none for the 200/s textures. Both 200/s textures decimate like the 60/s ones with cap
   120,000 frames (rate = 200/m). *Decimation untested (both packs are short).*
10. **Frame-curve now-values:** linear interpolation of the stored curve (LUFS / rel / share), THEN `level()`;
    clamped to the last frame up to `duration_s`; absent (0) for t < 0 or t > duration_s. Probabilities: same at
    50/s. `song_bands`: interp of `bands_u8/255`, zeros outside [0, duration].
11. **Per-beat values** (`_beat_strength`, `_drums_presence`, `_chord_fit`, `song_chroma`): beat j = floor(bi(t)),
    only for 0 ≤ j < n_beats, else absent. `song_beat` itself extrapolates everywhere (negative before beat 0).
12. **Smoothed tempo window:** 9 intervals centred on J = clamp(floor(bi), 0, n−2), shifted (not shrunk) at the
    song's ends; median of an even count = mean of the middle two.
13. **`song_phase`** clamped to 0..1. **`song_jumps`** starts at 0 at process start, +1 on the first song too; a
    pack becoming ready is NOT a jump (shaders also watch `song_cached`). Not compared in point checks.
14. **Texture facts** (`song_*_rate/_frames`) are set whenever a pack is loaded, declared texture or not; 0 live.
15. **Table packing:** T order 0..18, each table on a fresh row from row 1; an empty table uses no row (its
    start_row = next free row); unused texels 0. Overflow (> 160 rows): cut the note table with the most items by
    one row at a time, log it. *Untested.* Tables hold float32 of the float64 values.
16. **Missing numeric fields → −1 in tables** (e.g. `entry` has no `void_s`/`kicks_before`; build `into_drop`
    true/false → 1/0). `drop_jump_db` = `struct_drop_jump_db` of the `struct_drop_t` within 0.01 s, else −1.
    Events are sorted by t (stable). *Builds untested: neither pack has one; their table 15 is empty.*
17. **Section mean shares:** frames ceil(start_s·60) … ceil(end_s·60)−1, plain float64 sum in index order; share
    per frame = p_s / (p_drums+p_bass+p_guitar+p_piano+p_vocals+p_other), p = 10^(L/10), L floored at −95.
18. **Notes:** `_pitch` = strongest sounding note (t_on ≤ t < t_off), ties → lowest index; `song_sounding` =
    first index whose running-max t_off > t (always ≤ cursor). Equal times: an item AT t counts as past
    (searchsorted side=right); the vectors avoid exact item times (±1 ms).
19. **Live mode, exactly:** clock not running → beat/bar values absent, `song_playing` 0, `_known` 0; running →
    `song_bar_known` 1, `song_beat_known` = conf > 0.15 (CONF_GATE). `song_section_since` = the live
    `u_ms_change_age` passed through; tension 0, impact = live value. Kick `_since_beats` = count now − count at
    the hit (1e4 if no clock then); `_in` 1e4 (decision 1). `song_mix_level_slow` = EMA, α = 1 − exp(−dt/3), init =
    first sample. Live table: directory start rows T0 1, T10 2, T11 3, T12 4, others 5 (count 0); beats
    k = floor(count)−15 … floor(count)+16 (k ≥ 0); bar items = those k with k mod 4 = 0; peak 0; item indices are
    table positions, not beat numbers. Both packages need a test seam that accepts the vectors' `live_inputs`.
20. **Self-check layout** (spec gave only the size): row 0 = every uniform scalar in names-file order (242), row 1 =
    directory + items cursor−1/cursor (texel 0) of tables 0-17 + note texel 1 + facts texels 0-3, row 2 =
    `songCurve` 48 channels at t, t−1, t+1 + curves200 at t, t+0.5, row 3 = spectrum 120 bands + `song_bands` 120
    + spectrum200 7 bands (`selfcheck_layout`). Compiles as ES 3.00 and GLSL 3.30 (glslangValidator).
21. **Tolerances refined:** R16F texels may differ by 1 f16 ulp (f64→f32→f16 vs direct rounding); table
    checksums are expected equal but fail only if a texel is outside the float tolerance; a self-check texel within
    2e-3 frames of a frame boundary may read the neighbouring frame (listed in `selfcheck_alt`).
22. **Point-check times** are item times ±1 ms (never exactly on an item); 80 per pack (incl. t < 0 for tricot,
    whose first downbeat is at 0.0, and t = duration + 30 s).
