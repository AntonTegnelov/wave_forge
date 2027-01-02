# Measuring

One script takes the project's measurements: `tools/measure.ps1`. It runs on the development machine
([environment.md](environment.md#the-development-machines-gpu)), whose GTX 1080 draws through
NVIDIA's own Vulkan driver, and that is where performance is measured and the stories' bars are
judged. A run needs nobody's help. This page is how to run it, what it measures and how to read a
number from a machine that others share. The numbers go into
[measurements.md](../research/measurements.md) with the machine and driver they came from.

The owner's Windows desktop is measured once, as a step of the
[release checklist](contributing.md#release-checklist), and otherwise at most every few months when
he offers. [On the owner's desktop](#on-the-owners-desktop) says what only that run can tell. No
task, issue or story waits for it: work that would is finished on what the development machine shows.

## Running it

From the checkout, on the development machine:

```bash
mise run measure                                    # everything, one to two hours
mise run measure -- -Only godot,preset -SkipBuild   # some parts, with what the last run built
```

It runs under `tools/heavy.sh`, so it waits for other heavy runs and they for it, and builds on the
build disk ([environment.md](environment.md#build-output)). What it bakes and downloads goes to
`~/.cache/wave_forge` (`-BuildDir` moves it), and the results to a folder
`measurements/<date-time>/`, which Git ignores: `summary.txt` has the machine and one line per
measured phase, `load.txt` what else used the machine around each run, `logs/` each run's full
output. The script ends with `every run passed`, or lists the runs that failed and exits with a
non-zero code; the others still ran. Run nothing heavy in the container meanwhile: the script counts
everything it did not start as someone else's load.

| Option | Default | Use |
|---|---|---|
| `-Only baker,bevy,godot,ground,history,m1,m2,preset,stages,volume` | all but `p5` | run only some parts |
| `-SkipBuild` | | use what the last run built |
| `-Seconds 20` | 20 | how long each measured phase lasts |
| `-WaitMinutes 10` | 10 | how long a run waits for others to leave the GPU, on Linux |
| `-Apis vulkan` or `-Apis d3d12` | every API the system has | Linux has Vulkan only |
| `-Only p5 -IntegratedGpu 1` | | P5 on an integrated GPU: the index Godot lists it under when started with `--verbose` |
| `-BuildDir`, `-Godot` | | where bakes and downloads go, and which Godot to use (`mise run measure` gives it) |

## Reading a number from a shared machine

Other projects' containers use the same GPU, CPU and disk, so one run can be slow for reasons that
have nothing to do with Wave Forge.

- **The script waits for the GPU.** Before each run it samples the whole card's utilisation, and waits
  until the others use at most 5 % or `-WaitMinutes` have passed.
- **`load.txt` says what a run was up against:** the others' share of the GPU and of the CPU just
  before and just after it, and how much of that time something waited for the disk. A run marked `busy` is not evidence of a slowdown; run it again. A
  program that came and went during a run does not show, which is why one run is never enough.
- **A conclusion takes three runs.** Record the range over the runs, not the best. Load from others
  only ever adds time, so a bar that holds in every run holds; a bar missed in one run and held in
  the others is a question about that run first.
- **The median and the 99th percentile are steadier than the slowest frame,** which one stall of the
  host decides. Judge a slowest frame by whether it comes back, and by the node's own time in it.
- **The disk is the least steady part.** The host's containers share one, and at worst it has given a run
  half a megabyte a second. The first run after a build, and anything that reads files no longer in
  memory, times the disk: run it again before believing it.
- **Compare within the machine.** For a before and after, alternate the two builds in the same hour. A
  GTX 1080 is well below the owner's RTX 3070, so a frame-time bar that holds on it is met with room
  to spare there, but the ratio between the two is not a constant to multiply by.

## What it measures

| Run | Tool | For |
|---|---|---|
| A city streamed around a moving focus in Bevy and drawn at 1080p: on Bevy's device and on one of the solver's own, at 4.2 m/s and 30 m/s, and at 30 m/s with batches of at most 16 and 4 regions. An idle phase first, the cost of drawing alone | `wave_forge_bevy/examples/frame_times.rs` | where the solver runs in both engines, and whether a smaller batch buys smoother frames ([#39](https://github.com/AntonTegnelov/wave_forge/issues/39)) |
| The same 1080p target drawn by wgpu alone, with no Bevy: 20 000 instanced cubes a frame, one frame in flight as Bevy's pipelined rendering keeps, in the same `frame_times` line format with phase `bare` | `wave_forge_bevy/examples/wgpu_frame_times.rs` | whether Bevy's slow frames on Direct3D 12 come from the API's own frame pacing (the probe shows them too) or from Bevy's use of it (it does not) ([#318](https://github.com/AntonTegnelov/wave_forge/issues/318)) |
| The city walked in Godot with its module models drawn, on Forward+, at 4.2 m/s and 30 m/s, with the node's own time and what drawing a chunk costs Godot's thread | `wave_forge_godot/godot/measure_city.gd` | the solver on a device of its own in Godot ([#39](https://github.com/AntonTegnelov/wave_forge/issues/39)) and P1's frame rate |
| Grass on 25 chunks with and without it, the ground's levels of detail, and the far ground beyond the near ground, each with a check for gaps, on Forward+; and grass at eye level on the hills preset, at a radius of 2 with every blade and at radii of 3 and 4 thinning with distance, and the hills preset seen oblique and from the top, where its far ground fills the picture, each in a window of 1920 by 1080 | `render_ground.gd`, `render_lods.gd`, `render_far.gd`, `measure_grass.gd`, `measure_far.gd` | E45, E47 and E52 ([#166](https://github.com/AntonTegnelov/wave_forge/issues/166), P2), E65's frame time, whether thinning lets `grass_radius` grow at the same cost, and E67's, what drawing the far ground with the ground material costs |
| The maximal preset's continent played from the directory its world run baked, in a window of 1920 by 1080 on Forward+, its far ground out to about 2 km: walking at 4.2 m/s, then flying at 30 m/s, with the node's own time over each phase and in its slowest frame, the most memory the process held and a check that no stage ran | `wave_forge_godot/godot/measure_playback.gd` | M1's frame rate and bounded memory ([#197](https://github.com/AntonTegnelov/wave_forge/issues/197), [#247](https://github.com/AntonTegnelov/wave_forge/issues/247)) |
| The small city preset walked by a camera at 4.2 m/s from the world's origin into the city, its town, grass, bodies and navigation built around it, in a window of 1920 by 1080 on Forward+, with the node's own time | `wave_forge_godot/godot/measure_city_preset.gd` | P1's bars on a stage world with a town drawn ([#307](https://github.com/AntonTegnelov/wave_forge/issues/307)) |
| Only with `-Only p5 -IntegratedGpu <index>`: the small city preset reduced, a view of 3 chunks with navigation 2 and grass 1 out and no far ground, walked as above on the integrated GPU (`--gpu-index`) | `wave_forge_godot/godot/measure_city_preset.gd --reduced` | P5: 30 frames a second and P1's hitch bars on an integrated GPU |
| The hills preset generated live with its far ground out to 2 km, a camera flying 60 m over it at 30 m/s, in a window of 1920 by 1080 on Forward+, with the node's own time and the chunks per second its near and far levels generate | `wave_forge_godot/godot/measure_view.gd` | P2's view distance |
| The islands preset's preview at a view of one chunk showing each of its parameters changed five times, its near stages alone and with its far ground, on Forward+ | `wave_forge_godot/godot/measure_preview.gd` | P6's 200 ms, as the editor's preview shows it |
| The addon's demo scene exported twice with `export_presets.cfg`, once with Godot's shader baker and once without, and each export's first 15 seconds run cold three times, alternating, in a window of 1920 by 1080: the first frame, the slowest frame and when it came, frames over 33 ms, the first 120 frames' total and when the ground arrived. Downloads Godot's export templates (1.2 GB) into the build directory once; on Windows the export carries Direct3D 12's shaders, its default driver | `wave_forge_godot/godot/first_frames.gd` | what the baker saves on an export's first frames, where shaders compile ([#277](https://github.com/AntonTegnelov/wave_forge/issues/277)) |

Once, headless, before the runs above: the whole continent baked from `continent.tscn` through the
node's world run, as the editor dock's World run bakes it, from an empty directory, with the time it
took and the most memory it held (`measure_world_run.gd`), for M1's ten minutes; the playback above
plays what it wrote. Also once and headless, a new world made from nothing as a game makes one,
the game's history and then the whole continent until it plays (`examples/new_world/measure.gd`),
for M2's ten minutes. Then, also once and headless: the history example's first towns, on the first run after building and on a second
one, and the small city preset's time to a playable area around the player and to its first town,
with no kernels cached and then with what that run cached (`measure_first_play.gd`), for P3's time
into a new world; `tests/golden_stages.rs`, which checks that the stages come
out on Windows bit for bit as recorded on Linux ([engine-integration.md](../architecture/engine-integration.md#noise-that-means-the-same-in-both-engines));
`tests/interactive_edit.rs`, how long a changed parameter takes to regenerate a 3×3-chunk preview,
for P6 ([measurements.md](../research/measurements.md) L33); `wfc-devtools/tests/continent.rs`, what part of
the maximal preset's continent costs, for M1 (L34); and, three times, `measure_volume.gd`, what a cave volume costs per chunk while a player walks
through it at 4.2 m/s, for P1 ([#71](https://github.com/AntonTegnelov/wave_forge/issues/71),
[measurements.md](../research/measurements.md) E53).

"Cold" in the baker's runs and the first of the small city preset's two starts means that Godot's caches
and the kernels are gone and NVIDIA's driver on Linux is told not to use its own
(`__GL_SHADER_DISK_CACHE=0`), which otherwise makes every run after the first a warm one.

## On the owner's desktop

What only the owner's Windows desktop (NVIDIA RTX 3070) can tell is Direct3D 12: Bevy's frame pacing
on it ([#318](https://github.com/AntonTegnelov/wave_forge/issues/318)), the playback's slowest frames
and the shader baker on it, and that the golden stages come out the same on Windows. The run also
checks the development machine's conclusions on a second, quiet one. A second GPU vendor and an
integrated GPU take hardware neither machine has.

The whole run takes about 90 minutes, most of it the first build and the continent's two whole runs.
Once, before the first run:

1. **Git** ([git-scm.com](https://git-scm.com/download/win)).
2. **Rust** through [rustup](https://rustup.rs), with the Visual Studio C++ build tools ("Desktop
   development with C++") it asks for. Open a new terminal afterwards so `cargo` is on the path.
3. **The latest driver** for the GPU, from its vendor.
4. About **17 GB free** on the drive that holds `%LOCALAPPDATA%`, where the builds go, or
   `-BuildDir` on another drive. The script downloads Godot 4.8 itself.

Then, in PowerShell, with games, browsers and anything else that uses the GPU closed:

```powershell
git clone https://github.com/AntonTegnelov/wave_forge.git C:\wave_forge-measure
cd C:\wave_forge-measure
git switch develop
powershell -ExecutionPolicy Bypass -File tools\measure.ps1
```

Later runs `git pull` in that folder instead of cloning. Windows open and close by themselves while
it runs. It ends by printing where the zip of the results is; attach the zip to the issue that asked
for the run.

- **`cargo` is not recognised:** open a new terminal after installing Rust.
- **A build fails with a linker error:** the Visual Studio C++ build tools are missing.
- **Godot fails on `vulkan` or `d3d12`:** update the GPU driver, or measure the other API with `-Apis`.
- **One run failed:** its log is in `logs\`, named after the run. Rerun only that part, for example
  `-Only godot -SkipBuild`, and send both zips.
