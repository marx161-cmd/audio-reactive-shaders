# audio-reactive-shaders

Music-reactive GLSL shaders that run as a live desktop background on Linux/X11,
plus an offline pipeline that renders the same shaders into HDR10 music videos.

Proof of concept, not maintained. It runs every day on one machine
(Fedora, AMD RX 9060 XT, X11/i3); anything beyond that is untested.

## Shaders

**Kerr-Black-Hole-Visualizer** (`shaders/kerr-black-hole-visualizer.mp`):
a spinning Kerr-Newman black hole (spin a\* = 0.997, charge Q\* = 0.07) with a
pulsar and a red dwarf on beat-locked orbits that dive past it, plus planets.
Light is not approximated: every pixel follows a real null geodesic,
precomputed into a path table and walked as a polyline, so objects behind the
hole show up as true Einstein arcs and counter-images. The sky is real Gaia DR3
stars with a photographed Milky Way and nebulae, lensed the same way.
There is no permanent accretion disk. Each time a star swings close, a
volumetric disk winds out of its side, is full at the closest approach and is
eaten from the outside in as the star leaves; the red dwarf's disk is weaker
and warmer than the pulsar's, and at the horseshoe swap, when both stars dive
past within a few beats, they feed one disk. The disk is the one from the
[NPGS](https://github.com/baopinshui/NPGS) Kerr-Newman renderer, marched along
the precomputed light paths. The pulsar's beams turn twice per beat. The music
drives it: loudness slowly turns the sky, treble splits star light into a
spectrum outside the Einstein ring, and the orbits run on a beat clock that
tracks the song's tempo.

**Nebulabrot-Infinite-Dive** (`shaders/nebulabrot-infinite-dive.mp`): the
Nebulabrot (the Buddhabrot coloured by escape time) from precomputed
high-resolution density bakes, with an endless dive: a path of stops into the
set whose last stop is a copy of the start, so it loops forever. Auto-dive moves
on every 32 beats; see "Controls". Bass makes the dive run faster.

**Illusion-Diamond-Stained-Glass** and **Disnub-Diamond-Stained-Glass**
(`shaders/illusion-diamond-stained-glass.mp`, `shaders/disnub-diamond-stained-glass.mp`):
a ray-traced gem (total internal reflection, Fresnel, dispersion) in front of a
backlit stained-glass window whose light rises with the bass. The second gem is
cut as the great disnub dirhombidodecahedron (Skilling's figure).

**Tonnetz-Hex-Lattice** (`shaders/tonnetz-hex-lattice.mp`): the Tonnetz (the
music-theory lattice of pitch classes) as a polar hex field seen from above. Angle is pitch class, each ring outward is one octave
up, and each hex pin rises with its band's loudness, so a chord shows up as
the same shape repeated across octaves.

**Tonnetz-Hex-Pins** (`shaders/tonnetz-hex-pins.mp`): the same lattice rebuilt
as ruby crystal pins (refraction, total internal reflection, absorption; light
walks from pin to pin), with chord tones outlined in green, an outer ring of
pins for the drums, and two UV fairy lights that fly over it leaving trails.

### More black holes

**Kerr-Orrery** (`shaders/kerr-orrery.mp`): the Kerr-Newman hole with its stars,
planets and moons on plain Kepler orbits timed to the tempo, seen from a camera
that circles the hole on its equator. The camera rests inside a song section
and swings a quarter turn on every section change. Every 16 beats a star is torn
apart: its gas stream and the disk it forms are a flipbook rendered offline by
the original Kerr-Newman renderer, so the gas is lensed exactly. With a song
analysis (see `song_replay.py`) the `director/` plans which bodies pass behind
the hole on which beats; that mode is heavy (about 6 fps live on an RX 9060 XT)
and meant for video renders.

**Kerr-Tidal-Disruption** (`shaders/kerr-tidal-disruption.mp`): the Kerr
visualizer from its fixed pose with the same torn star: a glowing victim swings
in every 16 beats and is pulled into a stream and a disk that forms and drains.

**Binary-Hole** (`shaders/binary-hole.mp`): a charged, spinning black hole in
a star system on Kepler rails, with no precomputed light paths: every pixel
solves its light path in closed form (`shaders/_lib/kn_geodesic.glsl`, the
GLSL translation of Gralla & Lupsasca's solution carried over to
Kerr-Newman; tests and derivation in
[kn-analytic](https://github.com/marx161-cmd/kn-analytic)). A beat-locked
auto camera (`director/`) lines up occultations, rows of bodies and lensing
shots behind the hole on the music. With the shader's remote (or a gamepad's
D-pad), RIGHT switches to the next colour palette and LEFT turns the auto
camera off and on.

**Ringhole** (`shaders/ringhole.mp`): the Ringbox below with a Kerr-Newman
black hole where its star was. Its photon paths are also closed form; each
pixel reads the live ring of 16 M grains where its path crosses the disk
plane, with the redshift taken from the grains' own motion. Moons, jets and
the Gaia sky are lensed. It runs on top of `ringbox.mp`'s simulation, so keep
both folders.

### Physics toys

**Ringbox** (`shaders/ringbox.mp`): a star and three moons (REBOUND N-body)
in a big box with a ring of 16 M massless grains on the GPU. Moons merge and
heat up on contact; the star swallows what hits it. Two ships keep the moons in
their slots as a team: lasers push by light pressure, nukes blast material off
that becomes ring grains, and a moon that has lost most of its mass is
demolished into grains. The sun is drawn from real observed maps (photosphere
and 304 Å chromosphere). The ships, modes and camera are played from a phone
pad (see "Controls"). In FREE mode the mouse drags the moons' goal orbits on
the map (`freegrab.py`). The autopilot ship (`autopilot.py`) needs the Rust
pilot (`ringbox_rs` from [shader-rust](https://github.com/marx161-cmd/shader-rust));
without it that ship coasts.

**Binary-Orrery** (`shaders/binary-orrery.mp`): two stars orbit their
barycentre, each with its own planets, moons and Trojans on honest Kepler
rails (real eccentricities, irrational period ratios, so it never repeats).
Meteors are real test particles that bend, slingshot and hit. Analytic ray
tracing, with eclipses and ring shadows from both suns. No audio: it is a
calm one.

**Brown-Dwarf** (`shaders/brown-dwarf.mp`): a brown dwarf with a fluid ring
and chrome moons. A note fires its moon's lightning into the ring (grown live
by dielectric breakdown), aurora curtains come from a small vorticity fluid,
and meteors make physical flybys timed to the downbeat. Boop anything under the
cursor (see "Controls").

**Brown-Dwarf-Glass-Box** (`shaders/brown-dwarf-glass-box.mp`): the same
system inside a box. This one is a music box: the moon orbits and hit timing
run on rails, while meteor flight and the ring fluid are real. Two ships shoot
from the star's beams; when the moons and the ring are gone, a hole eats the
rest and the dwarf spits the bodies back out, each with a correction meteor
planned offline in a worker process.

### Swarms and worms


**Ember-Flock-Metal-Pit** (`shaders/ember-flock-metal-pit.mp`, portrait
canvas): two flocks of burning embers chasing hunter heads in a pit seen from
above. The walls are black liquid metal that wrinkles where embers hit and
reflects the flocks, and dense self-shadowed smoke rises toward you. The
movement (pockets, figures, eye-catchers) is the phone version's choreography;
its 18 steering knobs ship at the setting a live parameter search picked
(`tune.py`, off by default). A phone pad can steer it (see "Controls"). With a
song pack (see "Song packs") the flocks hit on the song's exact drum hits and
drops instead of the live guess.

**Lagoon-Worms** and **Lagoon-Worms-Pad** (`shaders/lagoon-worms.mp`,
`shaders/lagoon-worms-pad.mp`): two glowing worms in a compute fluid, mirrored
through the centre, shedding goo that keeps the colour it was born with. On
live audio they dance to the bands and beats. With a song pack (see "Song
packs") they move on its exact drum hits, drops and sections, and the lead
instrument's melody line swings their orbit. The colour pair follows how heavy
the song is (a `// READ` value from a per-song genre embedding; without one,
the passage's heat stands in). The pad version is the older one, steered from
a phone pad.

### Gems

**Armillary-Gem-Sphere** (`shaders/armillary-gem-sphere.mp`): a beat-locked
gimbal of hexagonal ruby and diamond rings on pentagonal rods around a
round-brilliant sapphire, the only light, traced per colour channel through
every facet, in volumetric mist in front of a lit image backdrop.

**Disnub-Diamond-Checker-Tunnel** (`shaders/disnub-diamond-checker-tunnel.mp`):
the great disnub diamond in front of a checker tunnel instead of the window.

### Phone wallpapers

`phone/` holds four live wallpapers for the
[ShaderEditor fork](https://github.com/marx161-cmd/ShaderEditor) (multi-pass
and compute shaders, backdrop images; tuned for 120 fps on a Pixel 10 Pro):
**emberbox** (the ember flocks in a glass tank; tap, swipe, hold, tilt, back
tap), **worms-glass** (the lagoon worms in a 64³ fluid; tap knocks a jet, swipe
slices, hold calls the pair, two fingers make a ring, three fingers cycle
colours), **dwarf-diorama** (a brown dwarf with its ring and moons in a glass
box) and **dwarf-ships** (the diorama with two ships that shoot from the star's
beams, rescue loose moons and farm the ring). Copy them to Termux's
`~/shaders/` and the wall images (`python3 download_data.py phone`) to
`~/shaders/backdrops/`.

## How it fits together

```
audio ──> EasyEffects + shader_bands patch ──(shared memory: 120 bands)──> renderer.py ──> backdrop windows
                                                                              │
track file ──> video/render_video.py (same band analysis, offline) ───────────┴──> HDR10 AV1 video
```

- **[easyeffects-shader-bands](https://github.com/marx161-cmd/easyeffects-shader-bands)**:
  EasyEffects with a native band analyser: 120 semitone-spaced band-pass
  filters (27.5 Hz to 28 kHz), published to `/dev/shm/shader_bands` for
  any program to read. The renderer reads it via `shared_bands.py`.
- **`renderer.py`**: draws the active shader into one canvas (square
  2410×2410 unless the shader's `manifest.json` asks for another) and shows
  each connected monitor its crop of it, as an
  override-redirect window below everything else (a wallpaper). Shaders
  hot-reload on save; `active_shader.txt` picks the shader (the patched
  EasyEffects has a picker for it).
- **`video/`**: the offline renderer. It runs the same shader code with
  higher sample counts (`#define OFFLINE 1`) and the same band analysis on
  the track file, and writes 10-bit HDR10 AV1 (VAAPI).

## Song packs (optional)

A shader can declare `song_*` inputs (drum hits, notes, beats, bars,
sections, chords, drops, per-instrument bands, and what comes next).
`song_inputs.py` fills them per frame from a pack: one analysis file per
song in `~/.local/share/shader-backdrop/features_v2/`. Without a pack every
`song_*` value says "not known" and the shaders run on live audio as before.
`SONG_INPUT_SPEC.md` is the full contract (names, layouts, "not known"
values, timing); `analysis/song_read/SONG_READ.md` covers the `// READ` lines
a shader uses to read single values from side files.

To build packs for your own music: `python3 analysis/songpack.py song.flac`
(stem separation with Demucs, beats with beat_this, notes with basic-pitch,
drum hits with ADTOF, then bars, chords and sections; about 2.5 minutes per
song on a 16 GB GPU). Setup, outputs and credits: `analysis/SONGPACK.md`.

## Requirements

- Linux, X11 (the backdrop uses X11 override-redirect windows; Wayland is not supported)
- The patched EasyEffects from [easyeffects-shader-bands](https://github.com/marx161-cmd/easyeffects-shader-bands)
- An OpenGL 3.3 GPU. VRAM: the Kerr shader keeps about 6.6 GB of tables on
  the GPU (plan for 8 GB free; the orrery and tidal-disruption versions about
  7 GB), the Nebulabrot about 9 GB (realistically a 16 GB card), the brown dwarfs
  about 3.5 GB (the sky). Ringhole loads the same sky (3.2 GB of textures) plus
  its 16 M grains; Binary-Hole and Binary-Orrery load 1.2 GB of planet maps.
- Python 3.11+, `playerctl` (optional: per-song beat maps), ffmpeg with
  `av1_vaapi` for the video pipeline

## Setup

```sh
git clone https://github.com/marx161-cmd/audio-reactive-shaders ~/audio-reactive-shaders
cd ~/audio-reactive-shaders
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
python3 download_data.py            # all data, ~18.5 GB; or pick groups, see --help
cp config.example.toml config.toml  # optional: audio delay, which monitors
echo kerr-black-hole-visualizer.mp > active_shader.txt
.venv/bin/python3 renderer.py
```

To run it as a service, see `contrib/audio-reactive-shaders.service`.
Frame times are printed as `perf:` lines.

In the patched EasyEffects, set the renderer location in
`~/.config/easyeffects/shader_bands.conf`:

```ini
[backdrop]
dir=~/audio-reactive-shaders
```

### Controls

The backdrop never takes keyboard focus. Bind `contrib/orrery-cam`
(`up|down|left|right|in|out|reset`) to window-manager keys to move the camera.

The physics shaders take **the hand**: hold the steer key (Super) and tap
Alt to boop whatever is under the cursor; steer key + Ctrl + Shift resets.

Ringbox, Lagoon-Worms-Pad, Ember-Flock-Metal-Pit and Brown-Dwarf-Glass-Box read a phone pad: the
[DroidPad](https://github.com/umer0586/DroidPad) app sends its widgets over
MQTT, `contrib/droidpad-shader-bridge` (needs `paho-mqtt` and a broker such as
mosquitto) writes them to `pad.json`, and the renderer reads that. Import the
matching profile from `contrib/pads/` (`mycontrolpad-2.json` for the worms,
`ember.json` for the embers, `ringbox.json`, `brown_dwarf_diorama.json` for the glass
box) into DroidPad and set your broker's address (the
files say `YOUR_BROKER_IP`).

For the Nebulabrot, bind `tools/dive.py next`, `tools/dive.py prev` and
`tools/dive.py auto toggle`. `tools/dive.py add` saves the current view as a
new stop (the default path ships with the shader; `tools/dive.py reset`
restores it), `list` shows the path.

## Music videos

```sh
video/render.sh song.flac                                  # full track, HDR10 AV1
EXTRA_ARGS="--start 45 --frames 300" video/render.sh song.flac preview.mp4
SHADER=tonnetz-hex-lattice.mp MODE=sdr video/render.sh song.flac
```

The renderer loads its own copy of the shader's data, so on a 16 GB card stop
the live backdrop while rendering the Kerr or Nebulabrot shaders (both copies
do not fit).

The camera and sky position are taken from the live renderer's state files, so
the video frames the scene the way your backdrop does (a fresh install starts
on a framing with a nebula in view). The HDR10 metadata
defaults (MaxCLL 2163, MaxFALL 96) were measured for the Kerr shader at the
default grade. If you change the grade, measure again.

## Rebuilding the data

Everything `download_data.py` fetches can be rebuilt:

| data | script | source |
|---|---|---|
| `textures/kerr_v7/kn/paths32.npy`, `sky.npy` | `kn_bake_modal.py` (runs on a [Modal](https://modal.com) cloud H100) | Kerr-Newman geodesic integration |
| `textures/kerr_v7/kn_disk_table_r2_20.npy` | `kn_disk.py --rin 2 --rout 20` | disk emission model |
| `textures/starfield/gaia_cube_g117_max/` | `tools/gaia_fetch.py` (ESA Gaia archive, ~104 M stars), then `GAIA_G_MAX=11.7 GAIA_MIP_MAX=1 GAIA_OUT=textures/starfield/gaia_cube_g117_max gaia_cube_bake.py` | Gaia DR3 |
| `textures/starfield/nebula_photo4.npy` | not rebuildable from this repo: hand-edited photos (see credits) | ESO, see credits |
| `textures/pulsar_orrery/*.npy` | `pulsar_orrery_prep.py` | see credits |
| `textures/nebulabrot/*.npy` | `nebula_bake_modal.py` (Modal H100; uniform, window and Metropolis modes), then `nebula_prep.py`, `nebula_window_prep.py`, `nebula_eq_prep.py` | the Mandelbrot iteration |
| `textures/illusion_diamond/backdrops/*_glass_data.png` | `stained_glass_prep.py` | the stained-glass image |
| `textures/kerr_v7/kn/lens_inv.npy`, `lens_inv_count.npy` | `lens_inv_bake.py` (from `paths32.npy`) | the Kerr-Newman bake |
| `textures/slurp/gasbake_flip.npy` | not rebuildable from this repo: rendered offline with the original Kerr-Newman renderer | |
| `textures/kerr_v7/kn_disk_table_isco_20.npy` | `kn_disk.py` with the inner edge at the ISCO | disk emission model |
| `textures/kerr_v7/kn/disk_vol_kn_tex.npy` | `disk_vol_bake_kn.py` | the NPGS disk's density, baked to a volume |
| `textures/binary_orrery/atlas_*.npy` | `tools/binary_orrery_atlas.py` (needs the source maps in `textures/binary_orrery_maps/`, see credits) | planet maps |
| `textures/fbm_drop_v6/backdrop_*` | the image, plus depth and normals from [Marigold](https://github.com/prs-eth/Marigold) | the author's image |

The older NASA SVS star map (`textures/starfield/sky64k/`, `skycube_unpack.py` +
`skycube_bake.py`) is still in the dataset for the previous Kerr version but no
longer used.

`skycube_bake.py` encodes BC6H with the
[Intel ISPC Texture Compressor](https://github.com/GameTechDev/ISPCTextureCompressor),
built into `tools/ispc_texcomp/` (see `tools/bc6h_ispc.py`).

The published `paths32.npy` has one bake defect repaired: 57 rows where
sample #9 came out zero, which showed up as a streak of stars. Check a fresh
bake for zeroed samples before using it.

## Credits

- Accretion disk: the volumetric disk of [NPGS](https://github.com/baopinshui/NPGS)
  by baopinshui (GPL-3.0), ported onto this shader's precomputed light paths.
- Stars: ESA/Gaia/DPAC, Gaia DR3 (CC BY-SA 3.0 IGO).
- Milky Way: ESO/S. Brunier, eso0932a (CC BY 4.0), edited (stars removed, recoloured).
- Southern Ring Nebula (NGC 3132) and Helix Nebula (NGC 7293): ESA (CC BY 4.0),
  edited (stars removed), placed on the sky map.
- Stained-glass windows (including the ember pit and the phone glass boxes),
  the diamond's portal picture and the checker tunnel: the author's own images.
- Older star map (still in the dataset): NASA/Goddard Space Flight Center
  Scientific Visualization Studio, *Deep Star Maps 2020*.
- Sun and Saturn textures (and the ring alpha): [Solar System Scope](https://www.solarsystemscope.com/textures/), CC BY 4.0.
- Chromosphere: NASA STEREO/EUVI + SDO/AIA 304 Å Carrington map.
- Moon surface: NASA LRO / LROC.
- Binary-Orrery / Binary-Hole planet maps: Solar System Scope 8K maps (CC BY 4.0,
  NASA data), NASA SVS CGI Moon Kit height map, USGS Io and Europa mosaics (public
  domain), and ten maps the author generated with an image model (prompts in
  `textures/binary_orrery_maps/PROMPTS.txt` in the dataset). Sky: the NASA SVS
  Hipparcos/Tycho star map.
- Closed-form Kerr light paths: S. E. Gralla and A. Lupsasca, *Null geodesics
  of the Kerr exterior*, Phys. Rev. D 101, 044032 (2020); elliptic integrals by
  Carlson's method; see [kn-analytic](https://github.com/marx161-cmd/kn-analytic).
- Liquid-metal walls of the ember pit and the gem sphere's backdrop metal: after mrange's *Liquid Metal*
  (Shadertoy 3t2czh, CC0).
- Ringbox: [REBOUND](https://github.com/hannorein/rebound) N-body code (GPL-3.0).
- Fluid surfaces (dwarfs, the Kerr red dwarf, the ringbox star, the gem rings): `flowfluid`, written for this repo
  (`shaders/_lib/flowfluid.glsl`; its integer hash folds through Chris Wellons' *lowbias32*, public domain).
- Small helpers: *Hash without Sine* by Dave Hoskins (MIT); the gem sphere's value-noise hash and its hexagon /
  round-cone distance functions after Inigo Quilez (MIT).

## License

GPL-3.0-or-later. See `LICENSE`.

## Related projects

- [easyeffects-shader-bands](https://github.com/marx161-cmd/easyeffects-shader-bands) — patched EasyEffects that produces the 120-band `/dev/shm/shader_bands` feed these shaders read.
- [ring-newman](https://github.com/marx161-cmd/ring-newman) — the Ringbox world (moons, grain ring, piloted ships) around a lensed Kerr-Newman black hole; a separate shader for this renderer.
- [monsoon-raven](https://github.com/marx161-cmd/monsoon-raven) — a raven hunting down the real Grand Canyon under a satellite monsoon afternoon (6-DOF Rust flight model, F-16 and kayak modes); a separate shader for this renderer.
- [shader-rust](https://github.com/marx161-cmd/shader-rust) — the optional Rust parts: the live music analysis process (`SHADER_AUDIO_RUST=1`) and the Ringbox world + autopilot.
- [kn-analytic](https://github.com/marx161-cmd/kn-analytic) — the closed-form Kerr-Newman light paths used by Binary-Hole and Ringhole, with tests and a free-camera demo.

## Demo

<!-- Upload a shader music video and paste the link here, e.g. (replace VIDEOID):
[![Watch the shader music video](https://img.youtube.com/vi/VIDEOID/maxresdefault.jpg)](https://youtu.be/VIDEOID)
-->
