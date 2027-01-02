# Environment

What a machine needs to build and test Wave Forge, what the development machine's GPU and drivers
do, and what CI runs. This is the one place for GPU and driver notes.

## Toolchain

- **Rust 1.98.1**, edition 2024, pinned in [`rust-toolchain.toml`](../../rust-toolchain.toml) with
  Clippy, rustfmt and rust-analyzer.
- **[`mise.toml`](../../mise.toml)** installs that toolchain, the GitHub CLI and PowerShell (which
  runs [the measurements](measuring.md)) and sets the
  environment the GPU tests and the Godot checks need on the development machine. With mise,
  `mise exec -- cargo test --workspace` runs any command with them; its tasks (`mise run test`,
  `test:godot`, `test:bevy`) are the commands below, and `mise run measure` takes the measurements. Without mise, rustup reads
  `rust-toolchain.toml` by itself.
- **A GPU is required.** The solver has no CPU fallback by design ([vision.md](../product/vision.md)).
  The CPU reference solver (`wfc-core`, feature `reference`) exists for tests and benchmarks and is
  never compiled into a shipped build. A Vulkan, Metal or DirectX 12 device is enough; a software
  Vulkan device works for correctness if it is a recent Mesa (see [Software Vulkan](#software-vulkan-lavapipe)).

## Three workspaces

The library and the two engine integrations are separate Cargo workspaces with their own lock files,
so `cargo test --workspace` never compiles an engine.

| Workspace | Crates | Build and test |
|---|---|---|
| Root | `wave_forge` (the library), `wfc-core`, `wfc-rules`, `wfc-gpu`, `wfc-devtools`, `examples/screensaver` | `cargo test --workspace` |
| `wave_forge_bevy` | the Bevy plugin | `cargo test --manifest-path wave_forge_bevy/Cargo.toml` |
| `wave_forge_godot` | the GDExtension | `cargo test --manifest-path wave_forge_godot/Cargo.toml`, then [`verify.sh`](#godot) |

[testing.md](testing.md) lists what each workspace's tests cover and the per-crate feature checks.

### Build output

`cargo` builds each workspace into its own `target/`, which Git ignores. On the development machine
every build, test run and measurement goes through [`tools/heavy.sh`](../../tools/heavy.sh) instead,
which builds on the SSD at `/root/.cache/build`; the mise tasks use it:

```bash
tools/heavy.sh cargo test --workspace
tools/heavy.sh cargo test --manifest-path wave_forge_bevy/Cargo.toml
tools/heavy.sh cargo test --manifest-path wave_forge_godot/Cargo.toml
```

- **Each worktree builds into `target-<worktree>` there**, one folder for its three workspaces, which
  then share the dependencies they have in common. The main checkout uses `cargo-target`,
  `cargo-target-bevy` and `cargo-target-godot`. Worktrees never share a folder: Cargo tells a
  changed source file by its time, and would take another worktree's build of it for its own.
- **The host deletes what was used longest ago when the disk gets full.** Anything there can be gone
  at the next build. Keep nothing there that cannot be rebuilt, and delete nothing there to make
  room.
- **Full debug info is most of a debug build's size.** `profile.dev.debug = "line-tables-only"` in
  the machine's own `~/.cargo/config.toml` keeps file and line numbers in backtraces and took the
  root workspace's test build from 23 GB to 9 GB.

### Memory

The development container has 8 GB of memory for every session in it, and `/tmp` and `/dev/shm` are
part of it. When it is full, it reads its own program files from the disk over and over, which slows
every project on the host. Programs, `/tmp` and `/dev/shm` together stay under 5.5 GB:

- **Three jobs at once.** [`.cargo/config.toml`](../../.cargo/config.toml) sets it for the three
  workspaces; Cargo would start one per core, 28 here. `mise.toml` runs two tests at a time
  (`RUST_TEST_THREADS`, [below](#the-development-machines-gpu)).
- **One heavy run at a time.** `tools/heavy.sh` holds the lock `/var/lock/heavy-build` while its
  command runs, and a second one waits for it. Run nothing heavy without it, a release binary or a
  Godot check included.
- **No build output and no large files in `/tmp`**, a session's scratch folder there included. Give
  a throwaway crate a target directory under `/root/.cache/build` too. `tools/heavy.sh` points
  `TMPDIR` at the build disk and empties that folder first.
- **The largest crates are kept small in memory.** `godot-core` and `godot-ffi`, compiled side by
  side, are the peak of every build here. `wave_forge_godot/Cargo.toml` optimises each in one unit.
- **No dependency is compiled twice because of a profile.** In a debug build Cargo shares a crate
  between programs and build scripts unless their features differ, which is so for a few small crates.
  Settings for all dependencies at once (`profile.dev.package."*"`) would end that sharing.

The peaks on 2027-01-02, builds from nothing, sampled each second on this machine (the 4.27 GB run
rebuilt only the extension and `godot-*`):

| Run | Jobs | Peak |
|---|---|---|
| Godot extension, release, and `verify.sh` | 4, `godot-*` in 16 units | 5.66 GB |
| Godot extension, release | 3, `godot-*` in 16 units | 5.38 GB |
| Godot extension, release | 2, `godot-*` in 16 units | 4.04 GB |
| Godot extension, release, twice | 3, as now | 3.41 and 4.27 GB |
| Godot extension, debug tests | 4 | 3.32 GB |
| Bevy plugin, release tests | 3 | 2.46 GB |
| Bevy plugin, debug tests | 4 | 2.39 GB |
| Root workspace, release tests | 3 | 2.16 GB |
| Root workspace, debug tests | 4 | 1.60 GB |
| Largest test run, `verify.sh`'s checks without the build | | 2.05 GB |

On 2026-12-27 the container filled up when three of these ran at once in two sessions: a release
build, a Bevy test build, and a throwaway crate with Bevy whose `target/` lay in `/tmp`.

This prints what counts towards the limit, during any run:

```bash
while sleep 5; do awk '/^(anon|shmem) /{s+=$2} END {printf "%.1f GB\n", s/1e9}' /sys/fs/cgroup/memory.stat; done
```

A linker killed by signal 9 is memory, not a test failure.

## The development machine's GPU

Development runs in a Linux container (Debian 13) with an NVIDIA GeForce GTX 1080 on NVIDIA's own
Vulkan driver (580.196.07), and an Intel Xeon E5-2680 v4. `vulkaninfo --summary` lists two devices:

| Device name | Driver | What it is |
|---|---|---|
| `NVIDIA GeForce GTX 1080` | NVIDIA 580.196.07 | The GPU, native Vulkan |
| `llvmpipe (LLVM 19.1.7, 256 bits)` | llvmpipe, Mesa 25.0.7 | Debian 13's lavapipe, a software device, the kind CI runs on |

Until 2026-11-01 development ran in a Docker container under WSL2 with an NVIDIA RTX 3070 reached
through Mesa's dozen driver (Vulkan on Direct3D 12). Most rows of
[measurements.md](../research/measurements.md) are from that machine and say so; its setup can be
read in this file and `.devcontainer/` at commit `55e78d4`.

**Every wave_forge instance is built from the environment**, with
`wgpu::InstanceDescriptor::new_without_display_handle_from_env()`. `wgpu::Instance::default()` and
a hand-built `InstanceDescriptor` ignore the environment; keep new instances built from it, so the
variables below work everywhere.

- **`WGPU_ADAPTER_NAME` picks an adapter.** `WgpuBackend::from_env` takes the first adapter whose
  name contains the value, ignoring case (`1080`, `llvmpipe`), and fails with the list of adapters
  when none does. `WgpuBackend::describe` says which adapter and driver a run used.
- **`WGPU_BACKEND=vulkan`**, set in `mise.toml`: NVIDIA's EGL in the container makes wgpu's probe
  of the GL backend panic (`BadAccess`), and only Vulkan is probed. Do not hide the EGL vendors
  (`__EGL_VENDOR_LIBRARY_DIRS=/nonexistent`) instead: NVIDIA's Vulkan driver then fails to load
  and every run falls back to llvmpipe.
- **`WGPU_ADAPTER_NAME=1080`**, set in `mise.toml`: the development machine's runs demand the GPU,
  so a lost GPU fails with the list of adapters instead of passing on llvmpipe. CI sets
  `llvmpipe`; `WGPU_ADAPTER_NAME=llvmpipe` runs a check on the software device here.
- **`WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER=1`**, set in `mise.toml`: wgpu hides an adapter its
  driver marks non-conformant, as some Mesa drivers are, unless this is set.

- **`RUST_TEST_THREADS=2`**, set in `mise.toml`: tests that create and drop devices in parallel
  deadlock inside NVIDIA's driver (the stacks show `vkDestroyDevice` waiting on a lock while other
  threads sit in `vkFreeMemory`), as `wfc-gpu`'s `block_solver` does at the default thread count
  (3 hangs in 5 runs, none in 20 at 2). The root workspace's suites pass on the GTX 1080 at 2.
- **Bevy's rendering tests take `--test-threads=1`.** Each app creates its own Vulkan instance, and two
  created at once can crash in the system's Vulkan loader, inside
  `vkEnumerateInstanceExtensionProperties`: `ground_material_render` crashed in 1 of 6 runs on two
  threads and in none of 6 on one.

What the machine changes about measurements and tests:

- **A timing describes one machine.** [measurements.md](../research/measurements.md) records the
  stack of every number; compare within a machine. How to measure on this one, which other projects
  share, is in [measuring.md](measuring.md).
- **Keep GPU work bounded.** A shader that does not terminate hangs the GPU. The kernel caps how
  many steps a region may take, and tests keep their regions and batches small.
- **Godot prints a warning when it runs as root**, as it does in the container, and the checks that
  fail on any printed warning (`verify_presets.gd` among them) then fail. `mise.toml` sets
  `GODOT_SILENCE_ROOT_WARNING=1`.
- `XDG_RUNTIME_DIR` warnings in test output come from the windowing libraries and are harmless.

Pictures and frame times come from a headless display on the GPU, a sway compositor the container
starts (`gpu-display.service`). `. /run/gpu-display/env` in the shell that starts Godot points it
there; without it Godot finds no display, or draws through Mesa on the CPU. The first start after a
while can take a minute on a busy disk, since Xwayland and the driver load first. Its windows are
tiled, so two at once are each half as wide.

When the GPU is missing:

- **wgpu finds no adapter, or the run fails with "matches none of the adapters":** check that
  `mise exec -- vulkaninfo --summary` (the environment the tests run in) lists the GTX 1080 and
  that `/dev/nvidia-modeset`, `/dev/nvidia0`, `/dev/nvidiactl`, `/dev/nvidia-uvm` and
  `/dev/dri/renderD128` exist; the container's device list is the owner's Proxmox configuration.
- **wgpu picks llvmpipe although the GPU is listed:** the instance was not built from the
  environment, or `WGPU_ADAPTER_NAME` names it.
- **After a driver update, a world fails with "the driver failed on the pipeline cache":** a kernel
  cache an older driver wrote was loaded and failed. The error deletes the file and the next run
  compiles afresh.

## Software Vulkan (lavapipe)

Mesa's lavapipe is a CPU implementation of Vulkan. It is good enough to check correctness, never
performance, and it is what CI runs the GPU tests on.

**An old lavapipe is not usable for the GPU tests.** The lavapipe of Mesa 22.3.6 (Debian 12)
silently ends a workgroup once a solve reaches its first backtrack or runs a few hundred steps: the
dispatch completes, no error is raised, and the kernel's writes never happen. It was found because
`the_result_does_not_depend_on_invocations_per_workgroup` returned an empty chunk. A trace of the
kernel's state machine showed lane 0 stopping at the same step every run, and the lavapipe of Mesa
25.0.7 runs the same kernel to the end and passes the whole suite. The solver clears each region's
statistics record before a dispatch and fails with `SolverError::NoReport` when a record stays
empty, so a dropped dispatch never passes as solved chunks; `wfc-gpu/tests/dropped_dispatch.rs`
pins that.

The development machine's lavapipe is Mesa 25.0.7, so `WGPU_ADAPTER_NAME=llvmpipe` runs a test or a
Godot check on the software device as CI does.

CI installs Ubuntu 24.04's `mesa-vulkan-drivers`, which is Mesa 25.2.8, and prints the version in the
Library job so a failure can be read against it.

## CI

[`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) runs on free GitHub-hosted runners
(`ubuntu-24.04`) for every pull request into `develop` or `main` and every push to `develop`. The
runners have no GPU, so `WGPU_ADAPTER_NAME=llvmpipe` selects lavapipe, and `WgpuBackend::from_env`
fails the job if it is not there.

A change to nothing but Markdown files, `docs/` or `LICENSE` does not trigger CI (`paths-ignore`), so
a docs-only pull request gets no checks.

| Job | What it runs |
|---|---|
| Library | `cargo fmt --all --check`; `cargo clippy --workspace --all-targets -- -D warnings`; `cargo test --workspace`, GPU tests included, on lavapipe; each crate on its own feature set ([testing.md](testing.md)) |
| Godot extension | Clippy with `-D warnings` and the unit tests of `wave_forge_godot`; then `verify.sh release` in Godot 4.8, downloaded from the Godot release and checked against a pinned SHA-512. Its frame-time bars gate CI too; why that holds on lavapipe is in [measurements.md](../research/measurements.md#the-engines) |
| Bevy plugin | the system libraries Bevy links against on Linux; Clippy with `-D warnings` and the tests of `wave_forge_bevy` that need no device |

[`.github/workflows/platforms.yml`](../../.github/workflows/platforms.yml) builds the Godot extension
in release on each push to `develop`: on Windows, and on macOS for Apple Silicon and Intel joined
into one universal `.dylib` with `lipo`, which is what Godot loads there. Those runners have no
Vulkan device, so it tests only `wfc-core` and `wfc-rules`, which need no GPU. It uploads nothing.
It does not run on pull requests, except one that changes the workflow itself, so a platform break
shows up on the merge into `develop` that caused it rather than on its pull request. A change to
nothing but Markdown, `docs/` or `LICENSE` does not run it, as for CI.

[`.github/workflows/release-candidate.yml`](../../.github/workflows/release-candidate.yml) runs by
hand, and on a pull request that changes it or its scripts. On Linux, Windows and macOS it
builds the extension in release and assembles the addon with that library
(`tools/package_addon.sh`), and it packages the library crates with `cargo package`, each built
from its package. It uploads nothing; the release checklist is in
[contributing.md](contributing.md#release-checklist).

CI does not run the `#[ignore]`d suites (benchmarks, streaming, hole census, the game session, and
the two Bevy tests on a device) or `render_city.sh`. Run those by hand when a change can affect them.

## Godot

The Godot checks need a Godot 4 binary; the one CI gates on is 4.8 for Linux x86_64 from the
Godot releases on GitHub. Pre-releases of the next Godot come from `godotengine/godot-builds`
instead, with tags like `4.9-beta1`. Unpack it outside the checkout and check it against the
SHA-512 the workflow pins:

```bash
mkdir -p ~/.local/share/godot-bin && cd ~/.local/share/godot-bin
curl -fsSLO https://github.com/godotengine/godot/releases/download/4.8-stable/Godot_v4.8-stable_linux.x86_64.zip
unzip -q Godot_v4.8-stable_linux.x86_64.zip
```

Then, from the repository root:

```bash
GODOT="$HOME/.local/share/godot-bin/Godot_v4.8-stable_linux.x86_64" \
  tools/heavy.sh bash wave_forge_godot/verify.sh release
```

- `prepare.sh` builds the extension in the profile given (`debug` by default), copies it into
  `wave_forge_godot/godot/bin`, copies `examples/city.ron` and `examples/valley.world.ron` next to it,
  exports the city's module models with `wfc-export-models`, and writes the extension list that
  Godot otherwise writes only from the editor.
- `verify.sh` runs `prepare.sh`, then every check its header lists, headless, then the editor and
  the examples' own checks. Use `release`: the scripts' frame-time bars describe the extension a game
  would ship.
- `render_city.sh` renders a city through the Compatibility renderer and needs a display; run it
  under `xvfb-run -a`.

What each script checks is in [testing.md](testing.md).
