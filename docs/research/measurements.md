# Measurements

Every number the project has measured, each with the protocol that produced it. Design docs link
here instead of copying numbers, and [status.md](../plan/status.md) quotes the headline figures.
The solver's design is in [solver.md](../architecture/solver.md), the world's schedule and repairs
in [world.md](../architecture/world.md), and how to measure in
[performance.md](../guides/performance.md). Numbers others measured, read at their sources, are in
[literature.md](literature.md); this page holds only the project's own.

A number describes one build on one machine and driver stack. It becomes a design conclusion only
after it has been repeated with a warm-up and medians over interleaved samples. The most expensive
mistake so far came from skipping that: a cold first measurement said a dispatch costs about 2.5 ms,
and it steered the redesign in the wrong direction for a day (P14 to P21).

## How to read a row

Each era starts with its standing protocol, and a row names only what differs from it. The fields:

- **Device.** "dozen" is the NVIDIA GeForce RTX 3070 of the dev container used until 2026-11-01,
  reached through Mesa's dozen driver (Vulkan on Direct3D 12, under WSL). Translation distorts
  dispatch and submission costs, so a dozen timing is a property of that stack until it is repeated
  on native Vulkan. "lavapipe" is Mesa's CPU implementation of Vulkan, the device CI runs on; its
  timings are not performance data. CPU timings of that container were taken on an AMD Ryzen 9
  5900X (12 cores, 24 threads). "The Proxmox container" is the development machine since: an
  NVIDIA GeForce GTX 1080 on NVIDIA's own Vulkan driver (580.196.07) and an Intel Xeon E5-2680 v4
  ([environment.md](../guides/environment.md)); L65 and E82 are its first rows, and its timings do
  not compare with the dozen rows.
- **Build.** Release unless a row says otherwise. The profiles are in
  [performance.md](../guides/performance.md).
- **Rule set.** "The city" is the 81-variant marian42-style module set, three possibility words per
  cell: code in `wfc_devtools::city` until [#52], `examples/city.ron` since. Other rule sets are
  named where they are used.
- **Chunk and halo.** A chunk is 8×8×8 cells of 2 m unless stated. The halo is in cells.
- **Memory.** A MB is 10^6 bytes. The peak resident memory the Godot measuring scripts print
  (`peak_mb`, from `peak_memory.gd`) was in mebibytes of 2^20 bytes until [#473], so every peak a
  Godot row recorded before it is 4.9 % below the same peak in MB; the resident memory of
  `measure_memory.gd` (L58) was always in MB.
- **Seeds.** The world seed, or the seeds of the solves compared.
- **Source.** The test or bench and its command. Where the code no longer exists, the commit or
  pull request where it can be read.
- **Struck rows** (~~like this~~) were superseded by a later measurement of the same thing, or were
  void. They stay, with a pointer to what replaced them, because the change between two rows is
  evidence too.

Rows carry an ID (P, K, L, E or D, by era) so that other rows and docs can point at them.

## Eras

| Era | Dates (2026) | What it measured | Code |
|---|---|---|---|
| [The per-collapse solver](#the-per-collapse-solver-deleted) | 09-15 to 09-17 | The first GPU solver: throughput, where its time went, search and thrashing, rule kinds | Deleted in [#25]; read at `746eef2` |
| [The block kernel](#the-block-kernel) | 09-16 to 09-17 | One workgroup solving one chunk per dispatch, against the CPU reference; stitching chunks into a world | `wfc-gpu/tests/block_solver_bench.rs`, `wfc-devtools/tests/cpu_reference.rs` |
| [The streaming library](#the-streaming-library) | 09-17 to 09-23 | Whole worlds through `wave_forge`: streaming, repairs, holes, order independence, determinism across devices | `wfc-devtools/tests/` |
| [The engines](#the-engines) | 09-18 on | Godot and Bevy: frame costs, multimesh, colliders, navigation, stages, and the [development machine's full pass](#the-development-machines-full-pass-39-2026-12-28) | `wave_forge_godot/`, `wave_forge_bevy/tests/` |
| [The desktop](#the-desktop) | 10-03 on | The owner's runs of `tools/measure.ps1` on native drivers | `tools/measure.ps1` |

Questions still open against the current code are [at the end](#open-questions).

## The per-collapse solver (deleted)

The first GPU solver collapsed one cell at a time: an entropy pass and cell selection on the device,
the collapse, propagation in passes, and the whole grid downloaded again, with backtracking on the
host. It was deleted in [#25]. Its story and what it taught are in
[per-collapse-solver.md](per-collapse-solver.md). Its harnesses went with it; they can be read at
`746eef2`, the last `develop` commit before the deletion.

**Standing protocol.** dozen, release, the city of that time with its boundary conditions from
`constrain_city`. The stress suite is `wfc-devtools/tests/stress.rs`, one attempt per run. The
864-cell city is the 12×12×6 end-to-end test (`e2e_3d_city.rs`, `small_city`), steered by three
environment switches: `WFC_SEED` fixes the choice, `WFC_SWEEP` drops the harness to one attempt with
a tight iteration budget, and `WFC_REPORT_SEARCH` prints the search line (collapses, iterations,
backtracks, failing cells, undo depth). The rule-set zoo is `wfc-devtools/tests/ruleset_zoo.rs`.
Traces are Chrome traces from `--trace-chrome` ([#11]).

Two caveats apply to the whole era:

1. Every row before the packed-key fix (P28) was taken while cell selection was nondeterministic.
   The entropy shader stored the winning entropy and its index as two separate operations, so the
   pair could tear, and which cell won depended on which workgroup reached the atomic first. This
   affects the connectivity rows (P5) and the batch rows (P27) most. The qualitative comparisons
   stand; the spreads are not repeatable measurements.
2. The redo factor (P13) is a lower bound. Its counter was updated by
   `collapsed_cells.saturating_sub(undone)`, and undoing N choices restores more than N cells because
   propagation had collapsed others for free.

### Baseline ([#18], 2026-09-16)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| P1 | City 24×24×8 (4 608 cells) | 45.3 s, 102 cells/s | stress suite |
| P2 | City 48×48×10 (23 040 cells) | 403.8 s, 57 cells/s | stress suite; an earlier run exhausted the iteration budget after about 11 000 undos |
| P3 | Permissive 2-tile grid, 24³ (13 824 cells) | 96.0 s, 144 cells/s | stress suite |
| P4 | P1 again, unchanged code | 45.3 s and 48.7 s | backtrack counts differ between runs, so a change on this workload needs repeated runs |
| P5 | Connectivity-constrained 8×8×5 city | 5 s to 136 s across runs; restart-only recovery: 0 of 20 attempts succeed; conflict-directed backjumping: 3 of 3 | end-to-end test; caveat 1 applies |
| P6 | Walkable cells in the largest connected network | 0.3 to 0.85 per run, against 0.6 to 0.8 for marian42's own rules re-simulated (0.14 to 0.32 with his interiors removed) | `disconnected_walkable_cells`, without the connectivity constraint |

### Profile of the loop and the fixes it led to ([#17], [#18], 2026-09-16)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| P7 | Propagation's share of a city run | 76%: 36.9 s of 48.7 s, over 15 284 passes (2.36 ms each) | trace of one P1 run |
| P8 | The other spans of that run | grid transfers 6.7 s; entropy and selection 3.1 s together | same trace |
| P9 | Propagation passes per collapse | 2.17 | same trace |
| P10 | Full-grid sweeps among the passes | 7 048 of 15 284, the confirmation sweeps the non-atomic shader needed for its fixpoint | same trace, span argument `input_count` |
| P11 | Passes carrying 8 cells or fewer | 70% | same |
| P12 | GPU round-trips per collapse | 5.7 | same trace |
| P13 | Collapses redone by backtracking | 1.53× the minimum (a lower bound, caveat 2) | `select_cell` count against cells |
| ~~P14~~ | ~~Propagation pass, 1-cell worklist, one submit per pass, no readbacks~~ | ~~2.69 ms~~ | `wfc-gpu/tests/propagation_bench.rs`, first variant timed cold; void, the GPU had not raised its clocks. Superseded by P19 |
| ~~P15~~ | ~~Same, all 200 passes in one submit~~ | ~~3.81 ms~~ | same, cold. Superseded by P18 |
| ~~P16~~ | ~~Propagation pass, 4 608-cell worklist, no readbacks~~ | ~~3.13 ms~~ | same, cold. Superseded by P20 |
| P17 | Trivial dispatch (one workgroup, no work) | 0.099 ms | `wfc-gpu/tests/dispatch_cost_bench.rs`, warm-up, interleaved variants, medians |
| P18 | 256 dependent steps as 256 dispatches, against one dispatch that loops | one dispatch is 18× cheaper; 13× with storage reads in every step | same |
| P19 | Propagation pass, 1-cell worklist | 2.271 ms | `propagation_bench.rs`, warm, medians |
| P20 | Propagation pass, 4 608-cell worklist, freshly constrained grid | 3.094 ms | same |
| P21 | Same, every cell collapsed | 0.605 ms | same |
| P22 | Dispatch cost of a whole city solve | 22 332 dispatches, about 2 s of the 48 s run | P17 times the trace's dispatch count |
| P23 | Sweep the whole grid whenever the worklist is under a quarter of it | city 53.0 s (87 cells/s), permissive 81.3 s (170 cells/s), against P1 and P3 | stress suite; reverted |
| P24 | Sweep under a tile-visit budget (about 400 cells at 81 variants) | city 57.6 s (80 cells/s), permissive 76.9 s (180 cells/s) | stress suite; reverted |
| P25 | Rule rows stored word-aligned and unioned per possible tile | city 45.3 s → 37.0 s, 124 cells/s | stress suite |
| P26 | Atomic restriction (`atomicAnd`), confirmation sweeps dropped | city 37.0 s → 25.9 s, 178 cells/s; 0 adjacency violations | stress suite and the end-to-end test |

What P19 to P24 say together: a pass costs what its cells cost, not what its dispatch costs. The same
full-grid pass is 5× cheaper when every cell is collapsed (P20 against P21), and a 1-cell pass costs
nearly as much as a full-grid one because one thread does the work the grid otherwise spreads over
thousands. Enlarging passes to amortise the dispatch helped the 2-tile grid by 15 to 20% and slowed
the 81-variant city by 17 to 27% (P23, P24), because a swept cell unions the rows of every tile still
possible in it.

### Search: determinism, thrashing and the escalation fix ([#17], 2026-09-16)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| ~~P27~~ | ~~Batch size against thrashing, city 24×24×8, five samples per batch size, 180 s cap~~ | ~~batch 1: 23.1, 26.7, 30.2 s, backtracks 22, 361, 514, 2 of 5 timed out; batch 2: 13.6, 25.8 s, backtracks 0, 751, 3 of 5 timed out; batch 4: 8.1 to 69.3 s, backtracks 15 to 4 801, none timed out; batch 8: 5.8 to 27.1 s, backtracks 33 to 1 322, 1 of 5 timed out~~ | stress suite, one attempt; void: taken through torn selection (caveat 1) and a backjump that never escalated. Superseded by P30 and P37 |
| P28 | The same seed three times, 864-cell city | identical: 638 collapses, 638 iterations, 1 backtrack | seed 12345, after the packed-key fix (entropy and cell index in one key, one `atomicMin`) |
| P29 | A different seed | 621 collapses; the run genuinely diverges | seed 999 |
| P30 | 48 seeds, batch 1 | 47 seeds at 0 to 4 backtracks, 4.4 to 5.7 s; seed 8: 197 backtracks, 7.5 s, 98 failures at one cell | 864-cell city, `WFC_SWEEP`, `WFC_REPORT_SEARCH` |
| P31 | Seed 8 replayed three times | the same search line every time | same |
| P32 | Deepest undo across the 48 seeds | at most 2, seed 8 included | same |
| P33 | Seed 8's plateau | collapsed cells pinned at 529 to 534 for 190 backtracks over 184 iterations | progress series |
| P34 | Seed 8's contradictions by cell | 195 of 197 at one cell, (10, 6, 4); 97 of 197 raised while recovering | conflict diagnostics, `by_source` |
| P35 | Seed 8 after the escalation fix (the real conflict cell drives an escalation that accumulates across progress) | 197 → 8 backtracks; deepest undo 2 → 8 | the 48-seed corpus |
| P36 | The corpus after the fix | worst of 48 seeds: 197 → 11 backtracks; wall time 4.4 to 5.7 s → 4.2 to 5.4 s | same |
| P37 | City 24×24×8 after the fix, 8 seeds | 8 of 8 finish (before: 3 of 5); backtracks 5 to 79 (before: 22, 361, 514 and 2 timeouts); deepest undo 2 to 12 against a cap of 64; 20.2 to 23.5 s, 196 to 229 cells/s; failures at 3 to 20 distinct cells, at most 18 repeats each | stress suite, batch 1, seeded; P26's 178 cells/s used several unseeded attempts, so the throughput comparison is indicative |

### Rule kinds: the zoo ([#17], 2026-09-16)

The zoo holds the 864-cell city's grid, rules, weights and seed fixed and varies only the kind of
rule added. The control (adjacency only) reproduces the end-to-end `small_city` search line exactly.

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| P38 | Seed 8, control and range exclusion ("no Z within 2 cells directly above") | control: 8 backtracks, 2.88 s; range exclusion: 80 backtracks, 6.07 s, 10 distinct failure cells, all 80 through the constraint path with no conflict cell recorded | zoo |
| P39 | Range exclusion with its failing cell fed into the escalation | no longer finishes (iteration budget exhausted); reverting restores exactly 80 backtracks and 808 iterations | zoo; reverted, escalation stays off for constraint failures |
| ~~P40~~ | ~~Counting rule, first configurations (a road within 2 cells of a door; within 3 of a building)~~ | ~~search line byte-identical to the control, 0 prunes~~ | zoo; void: the rule never fired, because it prunes only when the candidates in its ball exactly equal the count. Superseded by P41 |
| P41 | Seed 8 with a prune counter: control, range exclusion, counting (three roads within one cell of a door) | control: 8 backtracks, 2.92 s; range exclusion: 29 prunes, 80 constraint failures, 80 backtracks, 5.39 s; counting: 13 prunes, 0 failures, 1 backtrack, 2.72 s | zoo. An impossible counting configuration (three roads within one cell of every building) ground through 1 911 backtracks and stopped at 174 of 864 cells |
| P42 | 8 seeds per kind | control: 0 to 8 backtracks, 2.56 to 3.04 s. Range exclusion: 6 of 8 never finish; the two that do take 80 and 494. Counting: 1 to 48, worse than the control on 6 of 8. Surrounding: 7 of 8 finish, 3 to 40 backtracks, 2.7 to 5.9 s. Statistical (roads likelier near roads): 7 seeds at 0 and one at 7, 15 → 7 in total, 2.7 to 3.3 s | zoo, `WFC_SWEEP`; the statistical result is weak because every control run is easy |
| P43 | Harness change (`solve_rules` delegating to `solve_rules_with`), control seed 8 | unchanged: 595 collapses, 624 iterations, 8 backtracks | zoo |
| P44 | Backtracks against constraint failures | range exclusion: exactly equal (80/80, 494/494); surrounding: near identity (40/40, 3/3, 6/6, 7/7, 6/6, 5/4, 11/6), with prunes of 9 to 301 unrelated to cost; counting: monotone, backtracks 2 to 4× the failures | P42's runs |
| P45 | Range exclusion at 12.5× the iteration budget, seed 5 | finishes: 98.8 s, 4 962 backtracks, 4 927 constraint failures; worst cell 3 160 failures, of 37 distinct cells; deepest undo 99, above `MAX_UNDO_STEPS` (64) | zoo without `WFC_SWEEP` |
| P46 | Same, seed 1 | still fails at 43 200 iterations, 11 145 backtracks | same |
| P47 | Bans revived by backtracking | control seed 8: 7 of 8 backtracks revive a ban, 26 revivals over 8 bans; range exclusion seed 5: 4 955 of 4 962, 226 314 revivals over 417 bans | `WFC_CHECK_TERMINATION` |
| P48 | Ceiling probe: re-apply every ban forever (unsound) | range exclusion seed 5: 4 962 → 15 backtracks, 96.9 → 3.79 s, failures 4 927 → 15; control seed 8: 8 → 7 backtracks, 2.86 → 3.14 s; range exclusion over 8 seeds: 8 of 8 finish (before: 2 of 8), 15 to 437 backtracks, 4.0 to 23.2 s; seed 7: 494 → 200, seed 8: 80 → 97 | `WFC_PERSIST_BANS` |

### Against a CPU thread ([#21], at `e28ab9d`, 2026-09-16)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| P49 | GPU loop, city 24×24×8 | 25.8 s: propagation 16.2 s, downloads 4.3 s, entropy and selection 3.0 s; about 7.4 ms per collapse | seed 1, one traced run, cold device, so indicative |
| P50 | Blocking drains per collapse | 2 + 2P, where P is about 1.8 propagation passes, plus 3 full grid clones | read from `wfc-gpu/src/gpu/accelerator.rs` at `e28ab9d` |
| P51 | The same grid on one CPU thread | 0.14 to 0.16 s (K3): the GPU loop was about 150× slower | CPU reference |

## The block kernel

One workgroup solves one chunk inside a single dispatch, with the chunk's domains in workgroup
memory: sweep propagation with change epochs, every local minimum within a radius collapsing per
round, and checkpoint undo. The design is in [solver.md](../architecture/solver.md). It was built as
a benchmark in [#21], and moved into `wfc-gpu` as the library's solver in [#23].

**Standing protocol.** dozen, release, the city, one 8×8×8 chunk with a halo of 1, seed 7, 3
warm-up dispatches and the median of 5, kernels compiled before timing. CPU rows are the CPU
reference on a Ryzen 9 5900X, one thread unless stated, in the same run as the GPU rows they are
compared with. Commands:

```text
cargo test -p wfc-gpu --release --test block_solver_bench -- --ignored --nocapture --test-threads=1
cargo test -p wfc-devtools --release --test cpu_reference -- --ignored --nocapture
```

The bench's stitching and streaming tests moved to `wfc-devtools/tests/streaming.rs` in [#24] and
[#25]; rows that name them refer to the bench at the commit given.

### The CPU reference, first taken (at `e28ab9d`, 2026-09-16)

A deliberately plain single-threaded solver on the same rules: a stack for propagation, a full scan
for selection, marian42's undo doubling. It held two `u64` words per cell here.

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| K1 | 8×8×8, 8 seeds | 2.8 to 4.6 ms per chunk, 0 to 179 backtracks | `cpu_reference.rs`, one run per seed |
| K2 | 12×12×6, 8 seeds | 8.3 to 9.6 ms | same |
| K3 | 24×24×8 | 0.14 to 0.16 s on the 6 seeds that finish; 2 thrash under its naive undo | same |
| K4 | 48×48×10 | 1.65 to 1.79 s on 4 seeds; 4 thrash | same; full-scan selection is quadratic in cells |

### The prototype ([#21], 2026-09-17)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| K5 | Propagation only, one chunk | the same fixpoint as the CPU reference (412 of 512 cells narrowed), 8 sweeps, 0 readbacks | dozen granted 32 KiB of workgroup storage |
| K6 | Full solve of one chunk, restart on contradiction | valid (0 violations) and bit-identical for the same seed; seed 1: 1 127 collapses, 2 restarts, 3 555 sweeps; seed 2: 372 collapses, 0 restarts | pcg3d hash for the choice |
| K7 | Sweep counts across builds | vary by one or two for the same seed (3 555 against 3 554); collapses and restarts identical | epochs are read while other lanes write them, so how many sweeps a change takes to be noticed depends on scheduling; the fixpoint does not |
| K8 | 1 chunk per dispatch | 29.7 ms, 41 µs per collapse, 3.2 sweeps per collapse; one CPU thread does the chunk in 2.7 ms | at `a22601b` with the bench of `e035586`, restart-only, one cell per round; CPU median of 16 seeds |
| K9 | 16, 64 and 256 chunks per dispatch | 108, 109 and 232 ms: 1.7 ms per chunk at 64 and 0.91 ms at 256 (564k cells/s, 3.0× one CPU thread); every chunk valid, restarts median 1, max 8 | same |
| K10 | 1 chunk at 1, 4, 16, 64 and 256 invocations per workgroup | 875, 294, 106, 49 and 29 ms: 445, 146, 52, 24 and 12.7 µs per step | after `e035586` |
| K11 | µs per step of the slowest chunk, 1 → 64 chunks | flat: 51.7 → 51.5 at 16 invocations, 23.8 → 23.4 at 64, 12.6 → 11.9 at 256; 23.6 at 256 chunks of 256 invocations | same |
| K12 | Slowest chunk against the mean, 256 chunks | 9 902 against 2 619 steps (3.8×); restarts max 8, median 1 | same |
| K13 | 256 chunks at 1 invocation | the device was removed by the Windows timeout (about 2 s) | since then the bench grows a chunk count only while 4× the last dispatch stays under 600 ms |
| K14 | Every local minimum within radius r collapses per round, 256 chunks, restart-only recovery | r=0: 0.93 ms per chunk, median 1 restart; r=1: 0.50 ms but 73 of 256 chunks fail (median 35 restarts); r=2: 0.79 ms, median 10 restarts, 2 fail; r=3 (64 chunks): 2.4 ms, median 16. radius 1 is 1.86× faster than radius 0 but fails 73 of 256 | cap of 64 attempts |
| K15 | Sweeps per collapse, same runs | 3.25 at r=0; 0.63, 1.21 and 1.73 at r=1, 2 and 3 | same |
| K16 | Undo: restore the checkpoint from before the failing round, doubling on repeated failure, 256 chunks | r=0: 0.27 ms per chunk (restart-only 0.92); r=1: 0.17 ms, 15.5× one CPU thread, 0 of 256 fail; r=2: 0.21 ms; r=3: 0.26 ms | 32 checkpoints per chunk in a storage buffer; CPU 2.64 ms per chunk |
| K17 | Slowest against mean steps, r=1 with undo | 1 915 against 456 (restart-only at r=0: 9 917 against 2 620) | same |
| K18 | Noise in K14 to K17 | single rows at 2 to 9 times the typical µs per step (112 and 39 µs against 12 to 15) despite medians of 5 | treat one row as indicative |
| K19 | A chunk reported as solved with 2 empty cells | undo restored checkpoint slot k after a deeper stretch of the same attempt had overwritten it at round k + 32 | found by `every_reported_success_is_a_valid_chunk` (64 chunks); fixed by undoing only to rounds nothing can have overwritten, and a restored empty cell now fails the chunk loudly |
| K20 | The CPU reference on all 24 threads, 256 chunks | 150 ms, 0.59 ms per chunk; 3 of 256 seeds thrash to the 20 000-backtrack cap (their time included); the kernel took 45 ms for the same 256 at r=1 with undo | median of 3 |
| K21 | 1 to 4 chunks per dispatch | µs per step bimodal across runs: r=2 without undo took 9.4 ms, then 29.7 ms, for the same 625 steps; r=1 with undo ran at 100 µs per step twice, against 12 µs at 16 chunks | small dispatches are not a stable measurement on this stack |

Stitching an 8×8-chunk world (64×64×8 cells), r=1 with undo. Every border contradiction the kernel
reported was checked by the CPU reference propagating the same domains, which empties a cell too.

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| K22 | Chunks that fail against fixed neighbours, halo 0 | checkerboard: 29 of 32 second-pass chunks; diagonal waves (N-WFC's order): 28 of 63 | bench schedule tests |
| K23 | Where they empty | at street level (z 0 or 1) on the chunk's face, across from a fixed road, door or building tile | first contradiction of each pass, printed with its fixed neighbours |
| K24 | A halo solved and then discarded, 1 cell and 2 cells | checkerboard: 10 and 11 of 32 fail; diagonal: 3 and 3 of 63 | halo cells inside solved chunks pinned to their tiles |
| K25 | Seam violations between decided cells | 0 in every schedule | same |
| K26 | Each failed chunk repaired alone with its halo released (rewriting the neighbours' cells it covers), halo 1 then wider | the world completes with 0 seam violations: checkerboard 10 of 10 repaired (one needed halo 2), diagonal 4 of 4 at halo 1 | `*_with_repair_completes_the_world`; the isometric render shows no chunk grid |
| ~~K27~~ | ~~Live streaming, a 24×8-chunk world (192×64×8 cells), view radius 4 chunks, walking 1.4 m/s, 0.5 s ticks~~ | ~~192 chunks (98 304 cells) in 1.78 s of dispatches; median tick 43 ms, p90 141 ms, busiest 854 ms (the initial 40-chunk view fill); 10 chunks repaired; 0 seam violations; world complete~~ | bench `live_streaming_keeps_ahead_of_a_walking_player` at [#21]. Superseded by K34 |

### The model move ([#22], 2026-09-17)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| K28 | The CPU reference on `u32` words, pcg3d choice and integer weights | 8×8×8: 128k to 164k cells/s (before: 120k to 190k on `[u64; 2]`); 24×24×8: 23k to 29k (before: 29k to 35k); its naive undo now thrashes on 1 of 8 seeds at 8×8×8 and 2 of 8 at 24×24×8 | `cpu_reference.rs` at [#22], one run per seed; the choice rule changed, so trajectories and tails are not comparable with K1 to K4 |
| K29 | The block kernel on the new model types | unchanged: the fixpoint narrows the same 412 of 512 cells, the same seeds give the same collapses and restarts | bench correctness tests |

### The kernel as a library ([#23], 2026-09-17)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| K30 | 256 chunks per dispatch, r=1 with undo | 0.183 ms per chunk (46.8 ms), 21 µs per step of the slowest chunk, none failing; r=2: 0.19 ms; r=0: 0.34 ms. The CPU reference: 3.9 ms per chunk on one thread, 0.79 ms on 24 | bench at [#23] |
| K31 | The same kernel with the mask words in a loop instead of written out | 0.453 ms per chunk, 51 µs per step: 2.5× slower | same build and seeds; a mask indexed by a loop variable lands in scratch memory. The generated mask type restored K30 exactly |
| K32 | Compiling one kernel specialisation | about 4 s; ten took 43 s | `warm`; a dispatch that compiles first looked like a 4.8 s solve |
| K33 | Workgroup memory for a halo of 3 at 81 tiles | 38 288 B needed against dozen's 32 768 B, so the repair ladder stops at halo 2 | the bench's repair ladder at [#23] |
| ~~K34~~ | ~~Live streaming, the walk of K27~~ | ~~192 chunks (98 304 cells) in 1.11 s of dispatches: median tick 32 ms, p90 66 ms, busiest 443 ms (the initial 40-chunk fill), 88k cells/s while generating; 3 of 192 chunks (1.6%) could not be placed after repairs at halo 1 and 2; 14 repaired; 0 seam violations~~ | bench at [#23]. Superseded by L1, the same walk through the library's scheduler |
| K35 | Stitching an 8×8-chunk world on the library solver | a checkerboard without a halo leaves 30 of 64 chunks unsolved; with halo 1 and repair, both the checkerboard (14 repairs) and the diagonal order (2 repairs) complete it, 0 violations | bench schedule tests at [#23] |

### Rule tables read from storage ([#247], 2026-09-29)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| K36 | Workgroup memory for a culture of the maximal preset, 61 modules and 135 tiles (5 words a cell) | a 12×12×6 region needs 41 488 B, 16 200 of them the rule table's copy, against dozen's 32 768 B; without the copy an 8×8×6 chunk with a halo of 1 needs about 28 KB and solves | `wfc-devtools/tests/cultures.rs`, at [#247] |
| K37 | One chunk of the city (81 tiles, 8×8×8) with the rule table copied into workgroup memory against read from storage, 256 invocations, radius 1, three runs | copied: 1.37 to 1.40 ms a chunk at 16 chunks, 0.42 at 64; read from storage: 1.74 to 1.94 and 0.54, about a quarter slower. So a kernel copies the table whenever it fits and reads it from storage only when it does not | `wfc-gpu/tests/block_solver_bench.rs` (`the_rule_table_read_from_storage_against_workgroup_memory`), release, dozen on the RTX 3070, at [#247] |

## The streaming library

`wave_forge::WorldGenerator` solves chunks around focus points in parity batches, with a halo
discarded after the first parity and repairs for chunks that fixed borders left unsolvable. The
design is in [world.md](../architecture/world.md).

**Standing protocol.** dozen, release, the city, 8×8×8 chunks of 2 m cells, halo 1, radius 1 with
undo, kernels compiled before timing. The tests, all in `wfc-devtools/tests/`:

- `streaming.rs::live_streaming_keeps_ahead_of_a_walking_player` ("live streaming"): a 24×8-chunk
  world (192×64×8 cells), world seed 11, a focus walking 1.4 m/s with a view radius of 4 chunks,
  0.5 s ticks inside a 500 ms budget.
- `streaming.rs::a_world_asked_for_at_once_comes_out_seamless` ("stitching"): an 8×8-chunk world,
  asked for all at once.
- `game_session.rs` ("the game session"): an unbounded city, world seed 11, played in wall-clock
  time through a `Worker` by a 60 Hz frame loop; a 776 m route in about 230 s, walking 1.4 m/s and
  running 4.2 m/s, generating 3 chunks out, a view of 30 m, an eviction margin of 1.
- `hole_census.rs` ("the census"): unbounded worlds with one focus of radius 8, world seeds 11, 23,
  47, 101 and 977; every chunk given up on is solved again with its neighbours' cells in a halo of 1
  released, many seeds in one dispatch, at four budgets.
- `order_diff.rs`: a 4×4-chunk city, world seeds 8 and 11, generated all at once, chunk by chunk in
  raster order, and in reverse raster order.

```text
cargo test -p wfc-devtools --release --test streaming -- --ignored --nocapture --test-threads=1
cargo test -p wfc-devtools --release --test game_session -- --ignored --nocapture --test-threads=1
cargo test -p wfc-devtools --release --test hole_census -- --ignored --nocapture --test-threads=1
cargo test -p wfc-devtools --release --test order_diff
```

### The facade ([#24] and [#25], 2026-09-17 to 09-18)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| ~~L1~~ | ~~Live streaming~~ | ~~186 chunks (95 232 cells) in 1.05 s of dispatches: median tick 47 ms, p90 61 ms, busiest 322 ms (the initial 44-chunk fill), 86k cells/s while generating; 19 chunks repaired, 107 rewritten by repairs, 0 seam violations; 6 of 186 (3.2%) no repair could place~~ | at [#24]. The wanted set is closed over face neighbours, so every second-parity chunk has four fixed faces where the bench's frontier often left one or two free: that is the price of tiles that do not depend on where the player came from, against K34's 1.6%. Superseded by L4 |
| L2 | A repair given a stream of its own (the batch seed keyed by the repair's halo) | unplaceable 8 of 184 → 6 of 186; repairs 17 → 19 | live streaming, two runs either side of the change |
| ~~L3~~ | ~~Stitching~~ | ~~61 of 64 chunks in 0.31 s of dispatches over 14 batches; 5 repaired, 30 rewritten by repairs, 3 unplaceable, 0 seam violations~~ | at [#24]. Superseded by L17 |
| ~~L4~~ | ~~Live streaming, after the per-collapse solver was deleted~~ | ~~median tick 50 ms~~ | at [#25]. Superseded by L15 |

### The game session ([#37], 2026-09-22)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| ~~L5~~ | ~~Generation against the player~~ | ~~0 chunk-frames late within 30 m of the player at 1.4 and 4.2 m/s; main thread per frame p50 0.001 ms, p99 0.006 ms, max 0.18 ms; 432 chunks solved in 167 batches, 6.2 s in the solver; at most 70 chunks held at once~~ | 14 kernels compiled in 60 s before play. Superseded by L16 |
| ~~L6~~ | ~~What the player saw~~ | ~~13 holes in view, two of them within 30 m of the start; 18 of 432 chunks unplaceable (4.2%); 33 repaired, 181 rewritten by repairs; 0 rule violations inside chunks and across 1 197 seam checks; 23 chunks walked back to, all identical, 44 not comparable because a repair or a failed neighbour touched them~~ | same session. Superseded by L16 |
| L7 | Walkability of the generated city | walkable faces continued: 0.810 inside chunks, 0.794 across seams; the largest network held 0.40 of the walkable cells at the end | same session |
| L8 | Kernels warmed only for capacity 1 and one parity at one halo | other batch sizes and repair halos compiled in the middle of the walk, about 4 s each, longer than a running player's lead | same session; every batch shape is warmed since [#54] |

### Devices and CI ([#50], [#51], 2026-09-22)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| L9 | The kernel on lavapipe from Mesa 22.3.6 (Debian 12) | the driver drops long dispatches: the workgroup stops at the first backtrack or a few hundred steps in, the dispatch completes without an error, and the host decoded the zeroed status as solved. Mesa 25.0.7's lavapipe runs the same kernel to the end | `the_result_does_not_depend_on_invocations_per_workgroup`, found by tracing each lane's phase and step; now a `NoReport` error (`wfc-gpu/tests/dropped_dispatch.rs`) |
| L10 | Time of the GPU tests by device | `block_solver` tests: 13 s on dozen, most of it compiling kernels; 0.7 s on Mesa 25's lavapipe with 4 cores | `wfc-gpu/tests/block_solver.rs`; build profile not recorded |

### No chunk left unplaced ([#54], 2026-09-23)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| L11 | Chunks a streamed city gave up on, each solved again from its neighbours' final tiles | 20 of 301 given up on, all exhausted. With the halo released and a first attempt's budget (64 attempts, 50 000 steps), 20 of 20 solve with some of 16 seeds. With the neighbours fixed, 11 of 20 solve at halo 0 and 6 of 20 at halo 1, where 9 and 14 contradict before any choice, mostly in a corner column or a diagonal halo cell | the census, world seed 11 only, 16 seeds per problem |
| L12 | Those 20 as a repair of 32 seeds side by side, per budget (attempts / steps) | 8 / 5 000: 19 of 20, at most 15 seeds needed; 16 / 10 000: 20 of 20, dispatch median 21 ms, max 37 ms; 32 / 20 000: 20 of 20, median 29 ms, max 50 ms; 64 / 50 000: 20 of 20, median 42 ms, max 79 ms | same run; every seed of a dispatch runs to its own end, so the slowest sets the time |
| ~~L13~~ | ~~Repairs of 32 seeds at 32 / 20 000, five worlds~~ | ~~0 of 1 605 chunks given up on; 280 repairs, 1 874 chunks rewritten by them, 10.0 s in the solver~~ | the census, the generator's own repairs. Superseded by L14 |
| ~~L14~~ | ~~Same, the second parity solved without a halo~~ | ~~176 repairs (−37%), 1 265 rewritten, 6.5 s in the solver (−35%), 0 given up on. The first parity without a halo instead: about 690 repairs and 2 chunks given up on; the first parity at halo 2: 175 repairs, 6.8 s~~ | same. Superseded by L20 |
| ~~L15~~ | ~~Live streaming with both~~ | ~~0 of 192 could not be placed, 20 repaired; median tick 56 ms, p90 141 ms, busiest 216 to 451 ms~~ | three runs; the p90 rose from 61 ms because a repair dispatch waits for its slowest seed. Superseded by L19 |
| ~~L16~~ | ~~The game session with both~~ | ~~0 holes in view, 0 of 455 chunks given up on, 45 repaired, 266 rewritten; 0 chunk-frames late; main thread p99 0.004 ms; 10.8 s in the solver over the 230 s walk; 27 chunks walked back to, all identical; 0 violations across 1 592 seam checks~~ | Superseded by L21 |
| L17 | Stitching with both | 0 of 64 given up on, 5 repaired, 0.37 s of dispatches | the test asserts 0 given up on since this change |

### Repairs stop early ([#55], 2026-09-23)

A seed of a repair stops once a lower seed has solved, so the winner is the one every seed running
to its end would give.

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| L18 | Repair time in the live walk (20 repairs) | 600 ms → 255 ms (30 → 12.8 ms each); repairs had been 43% of the walk's solver time (600 of 1 390 ms) | live streaming, `GeneratorStats::repair_ms` and `repair_batches` |
| ~~L19~~ | ~~Live streaming~~ | ~~median tick 40 ms, p90 69 ms, busiest 167 to 433 ms; 0 of 192 could not be placed~~ | three runs. Superseded by L29 |
| ~~L20~~ | ~~Five census worlds~~ | ~~the same repairs (30, 35, 31, 36 and 44), rewriting the same chunks as without stopping, in 3.6 s of solver time instead of 6.5 s; 0 of 1 605 given up on~~ | Superseded by L27 |
| ~~L21~~ | ~~The game session~~ | ~~0 holes in view, 0 of 455 given up on, 45 repairs in 1.75 s of 9.97 s in the solver, 0 chunk-frames late, main thread p99 0.004 ms~~ | Superseded by L28 |

### The same world on two vendors ([#57], 2026-09-23)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| L22 | A 4×4-chunk city whose three portfolio repairs rewrite all 16 chunks, compared tile for tile with a recorded fixture | identical on the RTX 3070 through dozen (Mesa 26.2.2), twice, and on lavapipe (Mesa 25.0.7, LLVM 15); CI runs it on lavapipe (Mesa 25.2.8) with every pull request | `wfc-devtools/tests/golden_world.rs`, world seed 8, fixture `wfc-devtools/tests/fixtures/golden_city.txt`; re-recorded in [#78], where one cell changed because repairs run in class order |

### Order independence ([#77] and [#78], 2026-09-23)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| L23 | `order_diff` with repairs off | all three orders give the same world for seeds 8 and 11 | asserted since [#77] |
| ~~L24~~ | ~~`order_diff` with repairs on~~ | ~~12 of 16 chunks differ between orders for seed 8, 6 of 16 for seed 11~~ | opt-in measurement at [#77] (`-- --ignored --nocapture`). Superseded by L26 |
| L25 | Cost of `order_diff` | 72 s on dozen; the golden world takes 3.5 s on CI's lavapipe | at [#77] |
| L26 | `order_diff` with repair classes: a repair waits until every chunk it can see has had its first attempt, lowest class first | the city is tile for tile the same all at once, in raster order and in reverse raster order, for seeds 8 and 11, repairs included | asserted since [#78] |
| L27 | Five census worlds | 0 of 1 772 given up on (more chunks than before, because repairs have neighbours generated that no focus asked for); 181 repairs (was 176); 4.0 s in the solver (was 3.6 s) | the census at [#78] |
| L28 | The game session | 0 holes in view, 0 given up on, 58 repairs, 0 chunk-frames late, main thread p99 0.005 ms, 9.1 s in the solver; at most 94 chunks held; 42 chunks walked back to, all identical; 0 violations across 2 454 seam checks | at [#78] |
| L29 | Live streaming | 0 of 192 could not be placed, 24 repairs in 347 ms; median tick 53 to 54 ms (was 40), p90 128 to 130 ms (was 69); every tick of play inside the 500 ms budget; the initial 44-chunk fill 493 ms | three runs at [#78]. Repairs now wait for their neighbourhoods, so more of the work lands in fewer ticks: the price of order independence |

### Towns on the stage runtime ([#82], 2026-09-23)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| L30 | Four city towns of 6 to 9 chunks, each a bounded world solved whole on its site | 0 adjacency violations across their seams; identical generated all at once and one chunk at a time | `wfc-devtools/tests/towns.rs` on dozen, and on lavapipe in CI |

### Regenerating exactly ([#188], 2026-09-25)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| L31 | An 8×4-chunk city (32 chunks) generated whole, then for each cut evicted beyond it from its corner and asked for whole again, seeds 8 and 11; what generating it again cost against the first generation | tile for tile the city generated once at every cut, for both seeds. The whole city at once: 5 and 6 batches, 91 and 78 ms in the solver. Again after evicting 31 chunks: 5 and 6 batches, 79 and 118 ms; 23 chunks: 5 and 6 batches, 117 and 156 ms, one repair replayed; 16 chunks: 3 and 4 batches, 30 and 49 ms, one replayed; 4 chunks: 2 batches, 18 and 24 ms. So a part generated again costs about what it cost the first time | `partial_eviction.rs` with `--nocapture`, release, RTX 3070 through dozen, at [#188] |
| L32 | The same cuts with replays turned off, and the walk along a 16×4 city and back | 2 to 10 chunks differ at the cuts that evict a repaired chunk's neighbours (cuts 3 to 5), and the walk's settled chunks differ: the views alone do not suffice, the replays are needed | a local mutation of `replay_around`, not committed, at [#188] |

### Interactive editing ([#48], 2026-09-29)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| L33 | A parameter of the islands preset changed on a 3×3-chunk preview of 16×16-column chunks, five changes each, three runs: from the change until the preview is generated again, and what each stage regenerated per change | the first preview 1.9 to 2.1 ms. `trees`: median 0.08 to 0.09 ms, only `trees` regenerated (9 chunks, 0.07 ms). `roughness` and `land`: median 1.85 to 1.93 ms, max 1.87 to 2.03 ms, regenerating `height` and `surface` (25 chunks each, the preview and what the trees read around it; 1.35 to 1.41 and 0.37 to 0.41 ms) and `trees` (9 chunks, 0.08 to 0.10 ms). So the stage runtime is two orders under P6's 200 ms; what an engine takes to draw the preview again is its own | `tests/interactive_edit.rs`, release, the dev container's CPU, at [#48]; `tools/measure.ps1` runs it on a desktop |

### The maximal preset ([#247], 2026-09-29)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| L34 | The continent's terrain (`examples/continent/continent.world.ron`, 22 stages, seed 11, 16×16-column chunks): `ground` and `biome` asked for over 4×4 chunks at its centre, three runs | 25.8 to 25.9 s, since rivers and lakes are region jobs of 32 chunks a side whose reach pulls in the terrain over 132×132 chunks (17 424): `terrain`, a Match of 16 cases blended over 4 cells, 0.800 ms a chunk, `biome`, 50 rules, 0.37 ms, `height` 0.105 ms, every other stage under 0.06 ms. So the terrain costs about 1.5 ms a chunk, some 25 s over the continent's 16 384 chunks | `tests/continent.rs` (in chunks of 16 columns; since moved to `wfc-devtools/tests/continent.rs`) (`a_part_of_the_continent_generates_with_rivers_and_lakes`), release, the dev container's CPU; `tools/measure.ps1` runs it on a desktop |
| L35 | The same, and one chunk of a Volume stage with materials by rules that read `Is`, 104 levels, before and after a runtime lists each stage's category names once rather than for every column and voxel | `biome` 0.373 to 0.208 ms a chunk, `terrain` 0.800 to 0.607 ms, the volume 26.6 to 5.4 ms, of which 4.1 ms is its density; products unchanged (`tests/golden_stages.rs`) | `tests/continent.rs` (in chunks of 16 columns; since moved to `wfc-devtools/tests/continent.rs`), release, the dev container's CPU, at [#247] |
| L36 | The continent's rock, a Volume of 104 levels (-40 to 64 cells) with cheese caves 8 to 40 cells down and overhangs on cliffs, and four ores embedded in it, over 3×3 chunks on a plateau's rim | 19.4 to 19.5 s with the river and lake regions around them; 9 658 cave voxels, 349 overhanging, ores 100, 49, 23 and 9. The rock costs 9.5 ms a chunk there, and a chunk holds 311 KB of it as the RON text a whole-world run stores | `tests/continent.rs` (in chunks of 16 columns; since moved to `wfc-devtools/tests/continent.rs`) (`the_rock_under_cliffs_holds_caves_overhangs_and_ore`), release, the dev container's CPU, at [#247] |
| L37 | One chunk of the continent's `ground` asked for, with 33 location kinds placed in regions of 32 chunks and roads joining them, before and after a stage that computes a whole region (Sites, Locations, Lakes, Rivers, Network, Region, Deposit) has its inputs generated over its own region rather than `region - 1` chunks around the chunk | 134.8 s to 35.1 s, the terrain behind it from 66 049 chunks to 25 600, the same places placed; a whole region of 32×32 chunks with its places and roads then takes 39.6 s (26 places of 17 kinds, joined by 25 roads) | `tests/continent.rs` (in chunks of 16 columns; since moved to `wfc-devtools/tests/continent.rs`), release, the dev container's CPU, at [#247] |
| L38 | One chunk of the continent's `ground` in chunks of 8 by 8 columns, whose inputs reach 1 035 138 chunks, peak resident memory before and after the runtime gathers the boxes a stage's chunks read before listing the chunks in them | 6.75 GB to 486 MB; asking alone went from 6.75 GB to 42 MB. Every chunk of a region reads the same box, and listing each box once per chunk built a list of 419 million chunks for the lakes' terrain before it was sorted | a probe of `Runtime::step` reading `VmHWM`, release, the dev container, at [#247] |
| L39 | The continent in chunks of 8 by 8 columns, its regions 64 chunks, each measured once: 8×8 chunks of `ground` at its centre; a whole region of 64×64 chunks with its places, roads and settlements; 5×5 chunks of rock under a plateau's rim; and the first settlement of each of the eight cultures with its town | 48.7 s (`terrain` 0.155 ms a chunk, `height` 0.028, `biome` 0.026); 110.6 s, 25 places of 17 kinds joined by 24 roads, 6 settlements; 31.4 s, rock 2.0 ms a chunk, 6 141 cave voxels and 283 overhanging; 151.6 s for the eight towns with the terrain behind them and each culture's kernels compiled | `wfc-devtools/tests/continent.rs`, release, the dev container's CPU and dozen on the RTX 3070, at [#247] |
| L40 | The continent's eleven Assemble stages, 209 pieces, grown on the larger places of four regions of 64×64 chunks | 184.2 s with the terrain behind them; 36 places of nine of the eleven kinds each grew at least its six pieces, 888 pieces in all (crypts 12 places and 319 pieces, mines 7 and 187, monasteries 4 and 81); no harbour town or desert ruin lies in those regions | `wfc-devtools/tests/continent.rs` (`every_larger_place_of_four_regions_grows_its_pieces`), release, the dev container's CPU, at [#247] |
| L41 | The continent's 59 vegetation and clutter stages over a region of 64×64 chunks | 257.2 s with the terrain behind them, 89 144 points from the 29 stages whose biomes the region holds, the most from reeds (48 413); every Scatter stage cost at most 0.011 ms a chunk, so the time is the terrain's and the regions' | `wfc-devtools/tests/continent.rs` (`a_region_grows_its_vegetation_and_clutter`), release, the dev container's CPU, at [#247] |
| L42 | A bounded world of 12×12 chunks of 8 columns with rivers in regions of 4 chunks, run whole into a store, against asked for whole at once: the chunks of its height field generated | at once 400. Run a chunk at a time row by row, 1 440, since each row asked again for the regions the last row had dropped (on the continent the second of two rows of ten chunks generated 480 174 products again). A block of a region at a time, 656; and not asking again for a computed region's inputs, 540, the rest a block's edges reading its neighbours | `tests/world_run.rs` (`a_run_generates_a_regions_inputs_about_once`), at [#247] |
| ~~L43~~ | ~~The whole continent run ahead of time: 65 536 chunks of 8 columns, 81 targets (the ground, its biomes, the rock, the lakes, the towns, the places and settlements, and every Scatter, Embed and Assemble stage), into a store that counts bytes, towns solved on the GPU, once~~ | ~~1 025 s. The stages took about 400 s of it: the rock 139 s, the terrain 120 s, the towns 82 s, the roughness 25 s, the height 20 s, each other stage less; the rest is the runtime's bookkeeping and writing products as text. The first block of 64×64 chunks took 270 s, computing its neighbours' regions too, the other fifteen 2 to 80 s. At most 2.6 million products held. The store took 5.7 GB of RON text, 5.36 GB of it the rock's~~ | `wfc-devtools/tests/continent.rs` (`the_whole_continent_runs_ahead_of_time`), release, the dev container's CPU and dozen on the RTX 3070, at [#247]. Superseded by L46 |
| L44 | The first settlement's town of the continent (`continent.tscn`, chunk (83, 116, 0)) in a headless Godot, its node asking for `towns` alone with the history given, before and after a runtime keeps each stage's missing chunks queued nearest first between steps and tells whether it is idle from that queue | over 300 s before, when the check gave up: the node's worker steps 8 products at a time, and each step sorted every needed chunk by distance and then looked up every one of them to tell whether it was idle, about 2.7 ms a product for stages that cost 0.03 to 0.09 ms (after 120 s the stages had spent 7 s of it). Queueing alone left it over 300 s; with both, 30.8 and 24.5 s in two runs | `wave_forge_godot/godot/verify_continent.gd`, Godot 4.7.2 headless, the extension in release, the dev container's CPU and dozen on the RTX 3070, at [#247] |
| L45 | The whole continent baked from `continent.tscn` in a headless Godot through the node's `run_world`, as the dock's World run does: 65 536 chunks of the scene's 81 targets into a directory, towns on the GPU, once before and once after each block's first step sorts its missing chunks by a key computed once per chunk; then the finished directory run again, and a run quit part way | before: 1 628 s, 1.93 GB resident at most, the first chunk written after 322 s, since the first step of each block took up to 216 s sorting 2.6 million chunks by their distance to 4 096 focus points at every comparison; the process then faulted on quit, the town thread tearing its devices down as it exited, and running the finished directory again read its 5.7 GB back and took 898 s. After: 1 290 s, 1.87 GB at most, the first chunk within 120 s, the first step 6.3 s; the two bakes are the same byte for byte, every file of every target; running the finished directory again takes 115 s, asking whether each file exists; quitting part way waits 1.1 to 1.3 s and exits cleanly (140 s while the sort was slow), and quitting after the bake exits cleanly | a script instancing `continent.tscn` with `view_radius` 0, Godot 4.7.2 headless, the extension in release, the dev container's CPU and dozen on the RTX 3070, the directory under `/tmp`, at [#247]; `diff -rq` of the two directories |
| L46 | L43 again after each block's first step sorts its missing chunks by a key computed once per chunk (L45) | 499 s. The stages took about 400 s of it, as before: the rock 137 s, the terrain 119 s, the towns 80 s, the roughness 25 s, the height 21 s, each other stage less. The first block of 64×64 chunks took 93 s, computing its neighbours' regions too, the other fifteen 20 to 41 s. At most 2.6 million products held. The store took 5.7 GB of RON text, 5.36 GB of it the rock's | `wfc-devtools/tests/continent.rs` (`the_whole_continent_runs_ahead_of_time`), release, the dev container's CPU and dozen on the RTX 3070, at [#263] |
| L47 | L46 and L45 again after a store keeps products as postcard compressed with deflate, a volume's values in byte planes, and a world run keeps each chunk's targets in one entry | the library's whole run: 526 s, 65 536 entries, 0.61 GB, against 5.3 million entries and 5.7 GB of RON; the stages took what they did in L46. The Godot bake: 579 s, 1.86 GB resident at most, 65 536 files taking 729 MB on disk (617 MB of bytes), against 1 290 s and 26 GB. A bake stopped after 57 344 chunks and resumed, which finished the rest in 153 s, is the same byte for byte as one made at once. Over 64 chunks of the 81 targets the encodings came to 5.47 MB as RON, 2.22 MB as postcard, 1.13 MB with deflate, 1.40 MB with zstd at level 3 and 0.90 MB at level 19; the rock's values 1.04 MB with deflate and 0.65 MB in byte planes | `wfc-devtools/tests/continent.rs` (`the_whole_continent_runs_ahead_of_time`), release; the bake as in L45; the encodings from a throwaway probe over chunks (80, 112) to (87, 119), at [#265] |
| L48 | The whole continent baked from `continent.tscn` with its far ground's coarse height (104 stages, 82 targets) from an empty directory, then played from it in a window of 1920 by 1080, 20 s walking at 4.2 m/s and 20 s flying at 30 m/s from the first settlement along +x, its far ground out to 32 chunks of the lattice, about 500 m (recorded as 2 km until 2026-10-10, when `target_radii` was found to count chunks of the lattice, not coarse chunks: `Runtime::request_around`) | the bake: 627.9 s, 65 536 chunks, 1 874 MB resident at most, 750 MB on disk. The playback: walking, p50 18.94 ms, p99 25.39 ms, slowest 278.79 ms; flying, p50 7.78 ms, p99 16.86 ms, slowest 36.39 ms; 1 518 MB resident at most; no stage ran. These are the dev container's Compatibility renderer through dozen and Xvfb, which says nothing of a desktop: M1's bars are for `tools/measure.ps1` | `measure_world_run.gd` headless and `measure_playback.gd` on opengl3 under `xvfb-run`, Godot 4.7.2, the extension in release, the dev container's CPU and dozen on the RTX 3070, the directory under `/tmp`, at [#247] |
| L49 | A new world made from nothing as a game makes one (`examples/new_world`): the game's history of the continent in GDScript over `sample`, given to the stages and saved, then the whole continent of `continent.tscn` run into the game's folder, until the game plays it | until the run started, the node's start and the history with it, 0.5 s; 47 settlements; every chunk there after 663.7 s; 1 866 MB resident at most; 65 536 files of 750 MB; played from the folder, no stage ran | the example's flow under a throwaway driver headless, as `examples/new_world/measure.gd` runs it, Godot 4.7.2, the extension in release, the dev container's CPU and dozen on the RTX 3070, at [#247] |
| L50 | L48's bake and playback with `continent.tscn`'s far ground asked for out to 128 chunks of the lattice, about 2 km, its `far_height` and `far_biome` at a scale of 4, so about 4 200 coarse chunks of far ground each drawn as a mesh of its own with a copy of the ground material ([#376]); and, the same directory played, at 32 chunks as in L48 and at 128 with one shared material for the far ground (`far_ground_material_stage` empty) | the bake: 865.6 s, 65 536 chunks, 2 075 MB resident at most, 746 MB on disk, against L48's 627.9 s and 1 874 MB. The playback at 2 km: walking p50 158.61 ms, p99 219.61 ms, slowest 292.36 ms; flying p50 119.65 ms, p99 161.51 ms, slowest 175.38 ms; 1 620 MB at most; no stage ran. The same build at 32 chunks: walking p50 17.81 ms, p99 31.83 ms; flying p50 7.97 ms, p99 20.05 ms, as L48, so the far ground at 2 km costs the frame about 140 ms walking here. At 2 km with one shared material: walking p50 62.11 ms, flying p50 49.92 ms, so the copies of the ground material, which stop the renderer batching the chunks, are about two thirds of that and the number of chunks drawn the rest. The world run's Godot exits with a segfault after printing its result, at either reach ([#393]) | `measure_world_run.gd` headless and `measure_playback.gd` on opengl3 under Xvfb, Godot 4.7.2, the extension in release, the dev container's CPU and dozen on the RTX 3070, the directory under `/tmp`, at [#377] |
| L51 | The far ground drawn as one mesh with one copy of the ground material per group of 4 by 4 coarse chunks instead of per coarse chunk: L50's directory played with `continent.tscn` at 128 chunks of the lattice, about 2 km; and the hills preset seen oblique and from the top (`measure_far.gd`, E67's protocol), one run each | the continent at 2 km: walking p50 21.11 ms, p99 33.51 ms, slowest 88.43 ms; flying p50 13.45 ms, p99 25.93 ms, slowest 61.09 ms; 1 523 MB at most; no stage ran: against L50's 158.61 and 119.65 ms with a mesh and a material per coarse chunk, and 17.81 and 7.97 ms at 32 chunks, so 2 km costs about 3 ms walking and 5 ms flying more than 500 m here. The hills: oblique 13.36 ms a frame, top 13.43 ms, against E67's 19.8 to 22.0 and 13.5 to 13.9 ms, the far ground's luminance at the near ground's edge 0.498 against the near ground's 0.467, as before | `measure_playback.gd` and `measure_far.gd` on opengl3 under Xvfb at 1920 by 1080, Godot 4.7.2, the extension in release, dozen on the RTX 3070, at [#377] |
| L52 | L48's bake with the continent's boulders placed by a Talus stage too (`weathered`, its height weathered over regions of 8 chunks at a slope of 1.4 in 20 passes, and `debris`, how far it stands above the height): `continent.tscn` run whole into an empty directory, then played around the deepest debris the stages sample, (1856, 3178), and the boulders counted in the 9 by 9 chunks about it by their biome | the bake: 817.8 s, 65 536 chunks, 1 973 MB resident at most, 746 MB on disk, against L50's 865.6 s without the Talus stage, so its cost is within the bake's drift. Around the spot: 6 boulders, none in a biome that places them (scree, rock plateau and the like), so every one stands where the debris alone placed it | `measure_world_run.gd` headless and a played count, Godot 4.7.2, the extension in release, the dev container's CPU, the directory under `/tmp`, at [#363] |
| L53 | L48's bake with the continent's coarse droplets giving their flow too (`flow`, a second Droplets stage over the same uplift with `gives: Flow`) and a fine `wet` field from it, the ground's wetness channel and the willows' second condition; the flow sampled over the continent's land first; the world played around the wettest temperate spot the stages sample, (1640, 905), and the willows in the 17 by 17 chunks about it counted by their biome | the flow over land, sampled every 16 units: median 15.4 columns' worth of rain, 90th percentile 63.0, 99th 198.9, most 567.7, so the wet field runs from 60 to 200. The bake: 834.6 s, 65 536 chunks, 1 963 MB resident at most. Around the spot: 15 willows, none in a wetland biome, so every one stands where the flow alone placed it; the played ground there shows the wet line darker across its meadow | `measure_world_run.gd` headless, a played count and a render on opengl3 under Xvfb, Godot 4.7.2, the extension in release, the dev container's CPU and dozen on the RTX 3070, the directory under `/tmp`, at [#362] |
| L54 | The continent's steepest ground: the steps between neighbouring columns of the played `ground` (2 m apart) in the 9 by 9 chunks around (2650, 1558), a ridge above hill pasture, and around (3384, 2376), a prairie under a range, 4 536 steps each, on L52's bake and on one whose ice and snow peaks are raised by how far their coarse height stands above 70 cells (by 0.8 and 0.6 of it) instead of by 1.8 and 1.6 times their own height above it | around the ridge, median 1.20 cells, 99th percentile 10.7, 99.9th 15.5, steepest 20.2 with the peaks multiplied; 1.19, 9.6, 12.5 and 15.1 with them raised. Around the prairie, 0.83, 6.8, 11.1 and 15.6 multiplied; 0.83, 6.7, 10.7 and 13.5 raised. The bake raised: 766.7 s, 1 992 MB resident at most. The range's own height (`height`, before the biomes) already reaches 12 cells around the ridge, whatever its ridged noise's octaves (2, 3 and 4 give a 99th percentile of 5.1, 5.7 and 5.8 in `uplift` over 96 by 96 columns there) | `measure_world_run.gd` headless and a played probe of `field_values("ground")`, the stages' `atlas` for `uplift` and `height`, Godot 4.7.2, the extension in release, the dev container's CPU, the directories under `/tmp`, at [#420] |
| L55 | L46's whole continent run ahead of time (`the_whole_continent_runs_ahead_of_time`, one stage thread, 81 targets), on today's pack, before and after the stages that read a square of an input around each column (a blended `Match`, an Erode stage's slope fit, a Blur, a Delta) read it once per chunk; once each, nothing else running. And the continent's terrain over the 24 by 24 chunks from (100, 100) to (123, 123), a scratch probe of each stage's own time with a checksum of the terrain's bits, two runs each | before: 729 s, 65 536 entries, 0.60 GB; the costliest stages `eroded` 183.5 s, `rock` 157.6 s, `terrain` 95.2 s, `towns` 62.8 s, `uplift` 29.7 s, `roughness` 20.3 s. After: 477 s, 65 536 entries, 0.60 GB; `rock` 161.1 s, `towns` 61.9 s, `uplift` 30.7 s, `eroded` 22.9 s, `terrain` 20.5 s. Over the 24 by 24 chunks, `terrain` 0.145 ms a chunk before and 0.033 to 0.034 after, `eroded` 0.372 and 0.128 to 0.134, the checksum the same. A Match at the continent's blend of 4 read 81 categories a column, each looked up by name and chunk; reading them once for the chunk takes 77 % of the terrain's time away | `wfc-devtools/tests/continent.rs` and a scratch test, release, the dev container's CPU and dozen on the RTX 3070, at [#319] |
| L56 | L55 again after a Volume stage reads each of its inputs once over its chunk's columns, which every voxel of a column reads at every level; once, nothing else running. And the continent's rock over the 16 by 16 chunks from (100, 100) to (115, 115), L55's scratch probe with a checksum of the rock's values and materials, two runs each | 418 s, 65 536 entries, 0.60 GB, against L55's 477 s; `rock` 72.2 s against 161.1 s, then `towns` 63.2 s, `uplift` 30.9 s, `eroded` 24.0 s, `terrain` 20.7 s. Over the 16 by 16 chunks the rock took 2.68 and 2.71 ms a chunk before, 1.27 and 1.27 after, the checksum the same | `wfc-devtools/tests/continent.rs` and a scratch test, release, the dev container's CPU and dozen on the RTX 3070, at [#319] |
| L57 | The continent's ranges on broad ridges (frequency 0.003) with today's narrow ridges (0.006) kept in massifs, where a low-frequency mask is high, against L56's pack, which had narrow ridges everywhere. Over the whole map, the share of the ranges' coarse columns (ranges above 0.5, on land) where the mask is above 0.5. Then the steps between neighbouring columns of `terrain` in 64 by 64 columns at 12 spots deep in massifs (mask above 0.9) and 12 outside them (below 0.05), chosen evenly over the ranges by the new pack and read at the same places on both, through the stages' `atlas`. And L56's whole run on the new pack, once, nothing else running | 19.3 % of the ranges are massif. In the massifs both packs agree, as meant: 99th percentile 6.9 cells, steepest 11.4 to 11.5, 9.6 to 9.9 % of steps over 4 cells (63°). Outside them, against L56's pack: 99th 5.9 cells against 7.7, steepest 11.9 against 15.1, over 4 cells 4.5 % against 11.7, over 8 cells (76°) 0.26 % against 0.80, the highest ground per spot 102 cells at the median against 115. Broad ridges at 0.004 and 0.0025 gave 6.1 and 4.9 % over 4 cells; outside the massifs `uplift` alone has a 99th percentile of 5.0 cells (the hills, the plateaus' rims and the droplets' valleys), which the ridges cannot take lower. The whole run: 453 s against 418 s, `ridges` 18.4 s against 11.3 s (both noises only on the massifs' rims, where they blend) and `rock` 90.2 s against 72.2 s on the new ground; the history settles 38 places against 40 | scratch tests over `wfc_devtools::continent::runtime()`, `wfc-devtools/tests/continent.rs`, `verify.sh`'s continent check, release, the dev container's CPU, at [#427] |
| L58 | Memory over a long walk (`measure_memory.gd`): the small city preset at a view of 6 chunks with navigation 4 out, a camera walked from the origin along a straight line at 4.2 m/s at eye height for 30 minutes, about 7.5 km, on Forward+ through dozen under Xvfb at under two frames a second; every 10 s the process's resident memory (`VmRSS`), Godot's static memory and the video memory in use, with the node's chunks of ground, navigation and far ground. Once before navigation could start a bake on a busy frame, then twice after, nothing else running | before: no navigation bake started in the whole walk, since no frame stayed under the 0.5 ms the start gate asked; resident memory 1.4 %, static 1.9 % and video 2.9 % from their level after the first minute. After: 49 bakes in the first minute and 2 046 and 2 060 in the walks, 14 to 28 chunks around the walker navigable after the first minute; resident memory 1 229.5 and 1 222.9 MB after the first minute, at most 1.5 % higher in either walk; static memory 93.0 MB, 2.2 and 2.1 %; video memory 171.0 and 170.9 MB, 2.9 % in both; the far ground's chunks level off at most 1 252 after ten minutes. A walk run while builds took the container's memory saw resident memory fall 15 % as the kernel reclaimed the process's pages, not grow, so these were run alone | `wave_forge_godot/godot/measure_memory.gd` on vulkan (Forward+) under Xvfb, Godot 4.7.2, the extension in release, dozen on the RTX 3070, the dev container (7 GB), at P4 |
| L59 | L56's whole continent run ahead of time on today's pack, on one stage thread and then on 24 (`Runtime::with_threads`, as many as the container's CPU reports), a step's products of a stage shared out between threads when they come to more than 2 ms by what the stage's products have cost so far, and a step 64 products a thread; once each, nothing else running. Before that gate, each stage's chunks of a step went to the threads however cheap, a step at most 64 products | one thread: 476 s, 65 536 entries, 0.60 GB; `rock` 97.6 s, `towns` 59.2 s, `uplift` 31.1 s, `terrain` 26.7 s, `eroded` 25.5 s. Twenty-four threads: 266 s, the same entries and size. Without the gate, 853 s: starting threads for steps of a few cheap products cost more than they saved. The stage seconds summed over threads (`rock` 198.4 s on 24) are not wall time; region jobs and towns, done one at a time, are now the larger share | `wfc-devtools/tests/continent.rs` (`the_whole_continent_runs_ahead_of_time`), release, the dev container's CPU (12 cores, 24 threads) and dozen on the RTX 3070, at [#319] |
| L60 | L59's run on 24 threads, first with throwaway timers on each part of it, then after a block's due chunks are encoded together on the runtime's threads before the store keeps them in order; once each, nothing else running | with the timers: 286 s in all, of which asking for each block's chunks 20.6 s, steps 136.5 s (getting chunks ready one at a time 26.1 s, generating 60.9 s, inserting 7.3 s), waiting for towns on the GPU thread 62.6 s, and encoding and keeping each chunk's entry one at a time 64.5 s. Encoded together: 222 s against L59's 266 s, the same 65 536 entries and 0.60 GB. What is left one at a time: the towns, the requests and getting chunks ready | `wfc-devtools/tests/continent.rs` (`the_whole_continent_runs_ahead_of_time`), release, the dev container's CPU (12 cores, 24 threads) and dozen on the RTX 3070, at [#319] |
| L61 | L48's bake and playback on develop after a stage's ready chunks generate on several threads and a world run encodes its chunks on them ([#444], [#450]): `continent.tscn` run whole through the node's world run into an empty directory, as D24 does on the desktop, then played from it in a window of 1920 by 1080, 20 s walking at 4.2 m/s and 20 s flying at 30 m/s | the bake: 158.1 s, 65 536 chunks, 2 059 MB resident at most, against L48 to L54's 628 to 866 s on one stage thread. The playback: Godot rendered on llvmpipe, which it picks because dozen has no swapchain, so the frames (p50 about 250 ms) say nothing and the software renderer shares the CPU with the node. The node's own time: walking, p99 40.50 ms and slowest 68.74 ms, in the slowest frame itself; flying, p99 7.66 ms and slowest 14.74 ms, and 1.37 ms in the slowest frame and those either side. So the slowest flying frame's time was not the node's work, which is what [#442] asks of the desktop's slowest frames; but these node times ran on cores llvmpipe also drew on | `measure_world_run.gd` headless and `measure_playback.gd` on Vulkan (llvmpipe) under Xvfb, Godot 4.7.2, the extension in release, the dev container's CPU (12 cores, 24 threads), the directory under `~/.cache`, at develop 9c58b67, for [#319] and [#442] |

### No broken seam while regenerating ([#490], 2026-12-06)

These rows are from the Proxmox container.

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| L65 | The game session on `develop` before the fix | 76 rule violations across 2 407 seam checks, 0 inside chunks, the count L28's machine gave too ([#490]); 0 holes, 0 chunk-frames late, 56 repairs, 2 replayed, 564 regions solved, 29.3 s in the solver, at most 89 chunks held. Every violation was at a chunk generated again beside a chunk that had stayed. Of the six seams, five were clean again a few drains later, when a replay rewrote the chunk; one stayed broken until its chunk was evicted, because the repair that had rewritten it was itself evicted and nothing replayed it | `cargo test -p wfc-devtools --release --test game_session -- --ignored --nocapture --test-threads=1`, one run, at `b786eb8`, with a throwaway probe printing every drain's events and every seam check with its chunks' versions |
| L66 | The same with the update of a chunk awaiting a replay kept back, and a repaired chunk kept while a chunk within its reach is near enough to stay | 6 violations across 2 440 seam checks; 6 replayed, at most 112 chunks held | one run, the fix without its transitive step |
| L67 | The same once a chunk kept so keeps the repair beside it in turn | 0 violations across 2 511 seam checks, 0 inside chunks; 0 holes, 0 chunk-frames late, main thread p99 0.005 ms; 55 repairs, 13 replayed, 622 regions solved, 27.6 s in the solver; at most 123 chunks held (89 before); 55 chunks walked back to, all identical | one run, all seven tests pass |

### Ground worn by ice ([#534], 2026-12-22)

These rows are from the Proxmox container's CPU. The range is `wfc-devtools/tests/glacier_relief.rs`:
one region of 512 by 512 columns of 30 m, a noise rise raised by an Uplift stage of 60 steps, a Blur,
a Glacier stage with its snowline at 540 m, a little noise, a Talus and an Erode stage; its middle
256 by 256 columns, 7.68 km, are measured. The reference is a window of the Copernicus GLO-30 model
over Sarek (67.45° N, 17.55° E) measured by the same code, and the p10 to p90 ranges are #534's, over
1 073 windows of the range.

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| L68 | A region's cost in each stage | Uplift 5.2 to 5.7 s, about 90 ms a step; Glacier 1.1 to 1.2 s, the Blur's columns past the region's border included. Uplift returns a region with nothing to raise as it is: before it did, the eight flat regions around the range, which the Blur's reach asks for, brought the Glacier stage's request to 35.8 s | `cargo test --release -p wfc-devtools --test glacier_relief -- --ignored --nocapture`, three runs, the host's disk saturated by other containers |
| L69 | The range's five measures at three seeds of its noise (5, 7 and 11) against the Sarek window and #534's p10 to p90 | median slope: 19.2, 15.9 and 18.0°, Sarek 17.2°, range 7.2 to 19.5. Under 5°: 0.12, 0.15 and 0.07, 0.15, range 0.09 to 0.36. Over 35°: 0.11, 0.11 and 0.06, 0.14, range 0.01 to 0.16. Local relief: 216, 189 and 193 m, 206 m, range 167 to 449. Hypsometric integral: 0.48, 0.45 and 0.47, 0.38, range 0.27 to 0.50. All five inside the ranges at two seeds, four at the third, which has too little flat floor. By eye: broad troughs that wind and branch, cirques at their heads, ridges between them and side troughs left hanging; what still tells it from Sarek is that its walls are of one steepness and stand in even rims | as L68, `PACK` a copy with another noise seed, `REFERENCE` the window; shaded relief in `target/tmp/glacier_*.png` |
| L71 | L69 again with the rock's softness varying from a third to three times over a noise of about 80 columns, a trough's section rising by the cube of the distance from its middle instead of the fourth power, a shoulder as high as the stage's depth, 120 m, where its side meets the slope above, and troughs 58 cells wide instead of 46 | median slope: 19.5, 15.9 and 16.4°. Under 5°: 0.09, 0.16 and 0.09. Over 35°: 0.20, 0.14 and 0.12. Local relief: 208, 175 and 175 m. Hypsometric integral: 0.33, 0.36 and 0.37, Sarek 0.38. Fourteen of the fifteen inside #534's ranges, as in L69; the first seed has more steep ground than nine windows in ten, and less than another window of Sarek (67.4° N), 0.22. By eye the change is large: walls rise and die out along a valley, troughs widen into one another, cirques open into them and lowland lies beside sharp ridges, where L69's troughs were ribbons between even rims. Uplift 5.3 s and Glacier 1.8 s a region | as L69, the softness's noise seeded 10 above the rise's; the test's own pack, not the mountains preset, whose rock varies from 0.7 to 1.6 times |

### Sampling a height ([#545], 2026-12-23)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| L72 | A sample of three presets' `height` away from any chunk, before and after a sample looks an input up once per neighbourhood, keeps the values it brought from a coarser stage, and keeps both in maps with a hash for small keys: the first in another region of debris, and each of 100 after it at the median | mountains: 223.9 ms to 17.8 for the region, 1.255 ms to 0.109 each. Islands: 23.1 to 18.8 ms, 0.083 to 0.074 ms. Canyon: 2.3 to 2.0 ms, 0.002 to 0.001 ms. The mountains' very first sample, which wears two regions of the world map, takes 1.2 s | `cargo test --release --test sample costs -- --ignored --nocapture`, one run before and three after, the Proxmox container's CPU |

### A wide Max ([#514], 2026-12-20)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| L70 | An atlas of 256 by 256 columns of a Field that is a balanced `Max` of 64 ridges, `Sub(Constant(100.0), Abs(Sub(X, Constant(40 k))))`, before and after a Field skips the terms that cannot win over each chunk and each atlas tile of 16 by 16 columns | before 175.8 ms at the median (175.1 to 176.8), #514's 172 ms; after 4.9 ms (4.9 to 5.0), every value of chunks and atlases bit for bit the same (`tests/max_pruning.rs`) | `cargo test --release --test max_pruning -- --ignored --nocapture`, five atlases each, the Proxmox container's CPU |

### A step budget every device agrees on ([#473], 2026-10-24)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| L62 | Workgroup steps against steps of work (every step but a sweep that leaves propagation moving) per region, in a city of 8 by 8 chunks for world seeds 11, 12 and 13, first attempts and repairs | first attempts: at most 1 920 steps and 763 of work, steps 1.0 to 3.3 times the work (median 2.9); repairs: at most 1 676 steps and 584 of work, 1.6 to 3.9 times (median 2.5 to 2.8); no region came near either cap | a throwaway probe recording each `BatchResult`'s `RegionStats` around the block solver, release, dozen on the RTX 3070 (driver 610.88), at `ac09632` with the kernel counting work |
| L63 | L27's five census worlds with the budget counting work and divided by four (first attempts 12 500, repairs 5 000), against `develop`'s 50 000 and 20 000 steps | the same on both, world by world: 354, 342, 363, 357 and 356 chunks, 0 given up on, 32, 35, 33, 37 and 44 repairs rewriting 237, 264, 249, 273 and 324 chunks; solver 752 to 911 ms a world against 730 to 829 ms, within the run-to-run spread | `cargo test --release -p wfc-devtools --test hole_census -- --ignored --nocapture --test-threads=1`, one run each, same machine |
| L64 | L61 again once the playback starts its walk only when the far ground has stopped growing for two seconds with nothing to build, where L61's started once one far chunk was drawn, and with peak memory in MB ([#473]); one run | the bake: 161.6 s, 65 536 chunks, 2 106 MB resident at most (L61's 2 059 was in MiB, 2 159 MB). The playback, on llvmpipe again, so its frames (p50 about 251 ms) say nothing: the node's own time walking p99 33.98 ms and slowest 62.89 ms, 0.90 ms in the slowest frame and those either side; flying p99 16.98 ms and slowest 17.05 ms, 3.84 ms about the slowest frame; 2 322 MB at most; no stage ran. These node times ran on cores llvmpipe also drew on, as L61's did, so how they differ from L61's says nothing of the gate; the desktop's D25 is the playback's measurement | `measure_world_run.gd` headless and `measure_playback.gd` on Vulkan (llvmpipe) under Xvfb, Godot 4.7.2, the extension in release, the dev container's CPU (12 cores, 24 threads), the directory under `~/.cache` |

## The engines

No frame cost has been measured in Bevy yet; its rows are correctness checks with counts.

**Standing protocol for Godot.** Godot 4.7.2, headless, the extension built in release, the
generator on a wgpu device of its own through dozen. `wave_forge_godot/verify.sh release` runs two
scripts:

- `godot/verify.gd` ("the Godot check"): the band rule set `godot/rules.ron` (water, sand, grass,
  forest), 8×3 chunks of 8×8×8 cells of 2 units, a focus running along the strip and back at 4.2
  units/s without waiting for generation, view radius 2, colliders and navigation within 1 chunk
  (9 chunks, 512 boxes each), Jolt physics, `Engine.max_fps` 60. Its bars: Godot's slowest frame
  under 8 ms, the node's own process under 2 ms at the 99th percentile.
- `godot/verify_stages.gd` ("the stages check"): the valley pack `godot/valley.world.ron` with towns
  from `godot/city.ron`, radius 3. Since [#88] it also builds the ground from `level` and bodies
  within 2 chunks (the ground's height map, a floor slab under every street-level town cell and a
  box for every town cell above), and walks a capsule (radius 0.4, height 1.5, gravity 20) at
  4 units/s from open ground straight through a town. Its bars: the node's own process under 2 ms
  at the 99th percentile and 8 ms at worst; the walker's feet never more than 0.3 below the ground's
  surface, nor above it while standing.

How frame time is read: Godot's `Performance.TIME_PROCESS` is the slowest frame of the last second,
not the last frame's time (`main.cpp` keeps the maximum and publishes it once a second, 4.7.2). A
percentile taken over it once per frame is the slowest frame repeated. Since `1ed29f8` ([#62]) the
node times its own `process` every frame and `stats()` reports its median, 99th percentile and
maximum; "Godot's slowest frame" is the maximum of `TIME_PROCESS`, which that reading leaves valid.

### Godot: the extension ([#27], [#37], [#51], [#58]; 2026-09-18 to 09-23)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| E1 | Main loop during the strip walk | 144 frames per second throughout, including about 4 s of kernel compilation | at [#27], no frame cap, the focus paced by generation |
| ~~E2~~ | ~~Godot's process time~~ | ~~p99 0.22 ms, 0 late frames~~ | the Godot check at [#37]; void: a percentile over `TIME_PROCESS`. Superseded by E15 |
| E3 | The Godot check on lavapipe (Mesa 25, 4 cores) | loads in 1.1 s; runs the strip with 0 late frames | before [#51], the CI runner's software device |
| ~~E4~~ | ~~Same, process time~~ | ~~p99 0.9 ms, max 0.9 ms~~ | void: the equal p99 and maximum are the `TIME_PROCESS` reading. Not measured again on lavapipe |
| E5 | Freeing a node set to start on ready while it is still building | Godot's main thread froze for 40 s (process time max 40 178 ms): `Worker` joined its thread on drop | the Godot check at [#58]; fixed, the drop no longer waits |
| E6 | The Godot check after that fix | loads in 13.7 s, most of it compiling kernels; process time max 0.37 ms; 0 late frames | at [#58]; the first-run figure user story P3 quotes |

### Godot: drawing a chunk ([#59] and `966a9bf`, 2026-09-23)

Protocol: `wave_forge_godot/render_city.sh` under `xvfb`, the Compatibility renderer on Mesa's D3D12
OpenGL driver (Mesa 22.3.6, "D3D12 (NVIDIA GeForce RTX 3070)"), the city with its exported glTF
models, chunks of 8×8×8, time on Godot's thread per chunk.

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| E7 | Server path: `instance_sets` and `RenderingServer`, no nodes | p50 6.9 ms a chunk, of which `instance_sets` 0.09 ms | 13 chunks, `render_city.gd server` |
| E8 | Node path: GDScript placing nodes | p50 7.5 ms a chunk | 13 chunks, `render_city.gd nodes` |
| E9 | Cost per multimesh | `multimesh_allocate_data` about 280 µs; creating one, setting its buffer and creating its instance about 6 µs each | same runs |
| E10 | A pool of 25 multimeshes of 512 instances, refilled per chunk with padded buffers and `multimesh_set_visible_instances` | 13.9 ms a chunk against 7.3 ms for fresh multimeshes; every buffer write costs a few hundred µs, more for one a draw has used | 20 chunks, a pooled variant of `render_city.gd` that is not in the repository, recorded in `966a9bf` |

### Godot: colliders ([#61], 2026-09-23)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| E11 | Building one chunk's colliders | `PhysicsServer3D` with every shape added before `body_set_space`: 0.12 ms on Jolt, 0.16 ms on Godot Physics. The body in the space first: 3.1 ms on Jolt, which rebuilds the compound per shape, 0.08 ms on Godot Physics. `StaticBody3D` and `CollisionShape3D` nodes: 1.0 ms on Jolt, 0.68 ms on Godot Physics | headless, 20 chunks of 200 boxes, a timing script that is not in the repository |
| E12 | The Godot check with colliders | Godot's process time at most 1.4 ms; 0 late frames | at [#61] |

### Godot: navigation ([#62], 2026-09-23)

Protocol: the Godot check, an agent of radius 0.5, height 1.5 and maximum climb 0.25, the map's
default cell of 0.25, one region baked per chunk within 1 chunk of the player.

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| ~~E13~~ | ~~Baking from the node's own source (its shapes and its neighbours' out to two cells, a border of 4 units)~~ | ~~bakes 33 ms median, 49 ms max, off Godot's thread; preparing one costs Godot's thread 0.60 ms median, 2.6 ms max~~ | at `748a34b`. Superseded by E15 |
| E14 | Several bakes prepared in one frame, as the player crosses into a chunk | one frame of 15 ms | at `748a34b`; since then at most one bake is prepared per frame, nearest first |
| E15 | Baking from the library's NavSource, with Recast's tile padding as the border (the agent's radius in whole cells and three more: 1.25 units) | a bake takes 33 ms from asking to its mesh being in place, median and maximum alike; preparing one costs Godot's thread 0.53 ms median, 2.0 ms max; putting a finished mesh in its region 0.002 ms; the 9 chunks around the player hold 8 082 polygons; a path across two seams is 32.0 long for a straight line of 32.0. Godot's slowest frame 3.4 ms, the node's own time 0.56 ms per frame at the 99th percentile | at `a3f11b4` ([#62]) |
| E16 | Handing the source over with `append_arrays` instead of `set_vertices` and `set_indices` | preparing a bake costs 0.78 ms median | at [#62]; `append_arrays` copies the arrays again and rewrites every index |
| E17 | Neighbouring bakes' border vertices, unsnapped | the map merges them at a cell of 0.25 and at 0.2 | at [#62] |

### Godot: frame costs since ([#75], [#78], [#79], [#85]; 2026-09-23)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| E18 | The Godot check | Godot's slowest frame 5.6 ms, the node's p99 0.56 ms; path 32.0 for 32.0 | at [#75] |
| E19 | The Godot check, six runs | 5 runs with the slowest frame at 2.6 to 4.1 ms; one run at 12.2 ms, inside the node's own process, unexplained | at [#78] |
| E20 | The node's slowest frame broken down by `stats()`, four runs | 2.6 to 4.7 ms: bodies for 4 to 9 chunks at about 0.3 ms each (the collider radius of 1 bounds them at 9), one bake prepared at 1.5 to 1.9 ms, signals under 0.2 ms. Both parts are bounded, so a slower frame points outside the node | at [#79] |
| E21 | The stages check | 49 chunks with towns arrived in 16 s; the node's own process p99 0.02 ms, max 4.8 ms | at [#85], the Godot check passing alongside |

### Godot: ground and a walk through a town ([#88], 2026-09-23)

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| E24 | The stages check with ground and bodies, four runs | 49 chunks arrived in 16.7 to 18.4 s; 49 chunks with ground and 25 with bodies; the node's own process p99 0.09 to 0.17 ms, max 3.9 to 5.4 ms | the stages check at [#88]; the Godot check alongside: slowest frame 3.3 ms, node p99 0.61 ms |
| E25 | The walk through the town of region (-2, -2), 56 units | crossed in 14.2 s; the feet at most 0.00 below the ground's surface and at most 0.05 above it while standing | same runs |
| E26 | The same walk with every body removed | the walker sank through the ground in the first frames: feet at 53.39, the surface at 53.75 | a one-off change to the check, to show it detects falling through |
| E27 | The stages check with a Rules stage (`cover`) and the slowest-frame breakdown, three runs | the node's own process p99 0.12 to 0.21 ms, max 4.7 to 5.2 ms; the slowest frame was always the one that emitted 2 745 to 2 841 `stage_ready` signals at once, in 3.3 to 3.8 ms, after the town search over 25×25 chunks; grounds and bodies under 0.01 ms in that frame | the stages check at [#91], radius 12 for the search |
| E28 | The same check once before the breakdown existed | the node's own process max 9.64 ms, over the 8 ms bar; what the frame held was not recorded. Emitting every event of a drain in one frame is unbounded, which is the likeliest cause | at [#91]; the bound on signals per frame is [#108] |
| E29 | Each stage of the valley pack on the stages' thread, three runs | per product: hills 0.023 ms, ground 0.019 ms, towns 0.007 ms, level 0.002 ms, trees 0.005 ms, cover 0.003 ms; city (towns solved with WFC on the GPU) 334 to 338 ms, 16.3 to 16.6 s for 49 products, the slowest 8.5 to 8.8 s. In all, the field, site and scatter stages took 72 ms of the 16.5 s | the stages check at [#87], release, dozen on the RTX 3070; the search and the view together generate 1 684 hills and 49 city products. The slowest city product is the first town, which most likely includes compiling its kernels ([#111]) |
| E30 | The same runs' slowest frame | one of the three runs failed the 8 ms bar: its slowest frame emitted 2 833 signals in 6.65 ms (max 8.03 ms); the others were 4.4 and 4.7 ms | [#108] |
| E31 | The stages check with at most 256 signals per frame, ten runs | every run passed; the node's own process p99 0.23 to 0.28 ms, max 1.77 to 2.92 ms, against 4.4 to 9.6 ms before; the slowest frame emitted 256 signals in 0.24 to 0.42 ms, and in seven runs also built 47 grounds (1.0 to 1.2 ms) and 25 bodies (0.4 to 0.5 ms). In the other three, 2.4 to 2.9 ms of that frame lies outside the breakdown, most likely draining the worker's products, which the breakdown does not time | the stages check at [#108], release, dozen on the RTX 3070 |
| E32 | One region shape at batch capacities 1, 2, 4 and 8 | 4 pipelines in 8 389 ms before pipelines were shared by shape; 1 after | `wfc-gpu/tests/block_solver.rs`, dozen on the RTX 3070, at [#111] |
| E33 | Towns of 2×2, 2×3, 3×2 and 3×3 chunks on one solver, release | the first 8 461 to 8 482 ms, of which 8 228 to 8 298 ms compiling 2 pipelines; the others 29 to 184 ms, compiling nothing; the stages check's 49 chunks arrived in 8.7 to 8.9 s instead of 16.3 to 16.6 s | `wfc-devtools/tests/town_kernels.rs` and the stages check, at [#111] |
| E34 | A first town on a fresh device, cold and then from a pipeline cache file, release | cold 8 556 ms (8 236 compiling), warm 3 815 ms (3 727 compiling); in the stages check, the first town 8.5 to 8.7 s after it was asked for cold and 4.8 s warm. A wgpu pipeline cache on this stack cuts a pipeline from about 5.0 s to 2.1 s; creating the shader module takes 1 ms of that | `town_kernels.rs`, the stages check, and a probe of wgpu's `PipelineCache`, at [#111] |
| E35 | An atlas of 256 by 256 world tiles of a coarse biome (Rules over a two-octave noise, scale 8) | 50 ms in release, 348 ms in debug, on the dev container's CPU | `tests/sample.rs`, at [#100] |
| E36 | The stages check with ground built for at most 8 chunks per frame, five runs | every run passed; the node's own process p99 0.37 to 0.43 ms, max 1.6 to 5.1 ms. Before the bound, one run's slowest frame built 47 grounds in 6.8 ms and went over the 8 ms bar; in the fifth run the slowest frame built 6 bodies in 4.8 ms, which [#118] bounds | the stages check at [#100] |
| E37 | The city check with at most 3 collider bodies per frame, ten runs | the node's own process max 2.4 to 3.7 ms, p99 0.59 to 0.67 ms, where one full run had reached 8.8 ms building 9 chunks' bodies; nine runs passed. The tenth failed on Godot's slowest frame, 8.5 ms, while the node's slowest was 3.1 ms (3 bodies 1.4 ms, navigation 1.7 ms), with one frame period of 24.7 ms: a stall outside the node, of the kind E19 recorded once at 12.2 ms | the city check at [#118] |
| E38 | The stages check with bodies bounded too, ten runs | every run passed; the node's own process p99 0.38 to 0.45 ms, max 1.6 to 2.6 ms | the stages check at [#118] |
| E39 | The history example's first village, from asking to `stage_ready`, three runs | at a view of 5, its ground 1.69 and 1.77 s and its town 5.54 and 5.64 s, with 2 316 and 2 240 products generated by then; at a view of 3, 1.67 s and 5.58 s. The town's first solve dominates, as E34 found | a headless script over `examples/history` (seed 7, kernels cached, targets `level` and `towns`), release, dozen on the RTX 3070 |
| E40 | The same with products ordered nearest first across stages, not stage by stage | the ground 5.47 to 5.62 s and the town at the same moment, with 488 to 944 products by then: the town solve ran in the step that held the ground and held back its report. Stage by stage stayed ([#126]) | the same script on a branch that was not merged |
| E41 | Compiling a town's kernels at once, each pipeline on a thread of its own, release | warming for 2×2 and 1×3 towns, 6 pipelines in 8 450 ms on the clock against 31 217 ms one after another; a first town cold 8 308 ms (8 003 compiling 3 pipelines), from a pipeline cache 3 174 ms (2 909 compiling), against E34's 8 556 and 3 815 ms: compiles contend on this driver | `wfc-devtools/tests/town_kernels.rs`, dozen on the RTX 3070, at [#111] |
| E42 | Towns solved on a thread of their own, each compiling its kernels at once, three runs | the valley's first town 8.0 to 8.2 s after it was asked for cold and 3.9 to 4.0 s with cached kernels (E34: 8.5 to 8.7 and 4.8 s), counting only a chunk that holds a town; the history example's villages 5.0 to 5.2 and 5.8 to 6.1 s (E39: 5.54 to 5.64 s). Warming every size the pack allows from the start instead held the history example's villages to 17.6 and 22.3 s, compiling sizes they did not need ([#146]) | `verify.sh release`, dozen on the RTX 3070, at [#111] |
| E43 | The city check, twenty runs in two sets of ten | all twenty passed; Godot's slowest frame 2.5 to 7.0 ms and the node's own max 2.5 to 7.5 ms, p99 0.62 to 0.76 ms, at most 2 frame periods over 18.7 ms a run. The one frame over 5 ms (7.5 ms) built no bodies but spent 5.1 ms in the collider phase. Freeing a body of 512 shapes takes 0.02 to 0.15 ms, and ten more runs timing each part of the phase found no phase over 1 ms without a body built, so that frame was a stall landing inside the phase, of E37's kind; none reached the 8 ms bar | the city check at [#118], `verify.gd` in release, dozen on the RTX 3070 |
| E44 | Placing a scene's node fresh against reusing a pooled one, 2 000 nodes, three runs | a `Node3D` with a mesh child: instantiating and attaching 6.0 to 12.9 µs, freeing 2.1 to 2.5 µs; a `StaticBody3D` with a mesh and a box collider: 6.9 to 8.6 µs and 5.4 to 5.7 µs; detaching and reattaching either 0.3 to 0.5 µs. Pooling is about 25 times cheaper per node, but a fresh node fits over 140 times in the 2 ms placing budget. Headless, so the dummy renderer: a real renderer's instances cost more to create, unmeasured | a probe script in headless Godot 4.7.2, release, at [#44] |
| E45 | Grass through the reference grass shader: 25 chunks of 8×8 cells, 8 blades a cell (12 800 blades, those without cover collapsed in the vertex shader), frame time with vsync off, 300 frames with grass and 300 without | seen close up, 5.05 to 5.19 ms a frame with grass against 4.51 to 4.93 ms without, so 0.26 to 0.54 ms for grass; seen from 40 units, 5.06 to 8.21 ms against 4.98 to 6.39 ms, noisier. Frame time holds the CPU's part too, and the dev container's display is Xvfb | `render_ground.sh` under `xvfb-run`, Compatibility (OpenGL) over dozen on the RTX 3070, release, at [#46] |
| E46 | The city check, four runs after E43 | three passed at 2.5 to 2.8 ms; one failed the 8 ms bar at 11.8 ms, the node's 11.75 ms of it navigation 9.5 ms, starting a bake 8.9 ms (usually 1.6 to 2.7), with bakes on the navigation server's threads slow too (p99 49 ms against 33): a host stall, as in E37 and E43, but this time over the bar and inside the node's own work ([#157]) | the city check, `verify.gd` in release, dozen on the RTX 3070 |
| E47 | Ground levels of detail: 225 chunks of 8×8 cells (the ground check's pack), seen from 40 units up at 65° over a background any gap would show; primitives drawn and gap pixels per viewport `mesh_lod_threshold` | levels off 10 944 primitives; 1 pixel (Godot's default) 8 472; 4 pixels 1 624; 16 pixels 570, every chunk at its coarsest. No gap at any threshold; with the skirts at zero depth, 121 gap pixels at 1 pixel and 1 600 at 4 | `render_lods.gd` under `xvfb-run`, Compatibility (OpenGL) over dozen on the RTX 3070, release, at [#46] |
| E48 | Starting a navigation bake in the city check, split into its parts: a probe over ten runs (390 bakes), then ten runs with `navigation_source_ms` in `stats()` | the probe: gathering the source triangles 0.38 ms on average and 1.0 at most (13 824 triangles at most), handing them to Godot (the source resource, ~124 000 floats copied) 0.21 and 3.16, the asynchronous bake call 0.03 and 0.1. So a start's variance is in the handover, the allocating and copying a host stall slows, which fits E46's run, whose bakes on the navigation server's threads were slow too. The ten runs all passed: Godot's slowest frame 2.4 to 3.9 ms, the node's navigation in it at most 2.2 ms, a start at most 2.1 ms of which the source 1.55. E46's 8.9 ms start did not recur in these twenty runs ([#157]) | the city check, `verify.gd` in release, dozen on the RTX 3070 |
| E49 | The city check, the first run after the host restarted, then again | the first failed the 8 ms bar at 8.7 ms, of which the node's own work was 3.1 ms (navigation 2.2, colliders 0.8, a start's source within E48's range): 5.6 ms of that frame were Godot's thread outside the node, a host stall of E37's kind rather than the node's. The run straight after passed at 2.5 ms | the city check, `verify.gd` in release, dozen on the RTX 3070, 2026-09-25 |
| E50 | Occluders in the city (`examples/city.ron`, seed 11, chunks of 8³ cells of 2 units, 7 by 7 chunks drawn as one MultiMesh per module and chunk, occluders on the 5 by 5 around the camera), camera still, vsync off, 400 frames a phase, three runs a view: occlusion culling off; on with the occluders standing; on while three chunks' occluders are freed and built again every frame, the node's budget. Godot's CPU time for the viewport (`viewport_get_measured_render_time_cpu`), p50 | from above the roofs: objects drawn 1 319, 1 308 and 1 305, so under 1% culled, a chunk's MultiMesh being culled only whole; viewport CPU off 21.1 to 23.3 ms, on 23.4 to 24.8, churn 22.0 to 27.3, differences within the 2 to 4 ms the runs vary by. From a street at eye height: objects drawn 711, 329 and 346, 54% culled; viewport CPU off 14.4 to 15.5 ms, on 9.4 to 13.4, churn 12.3 to 15.0: culling saves 2 to 6 ms and rebuilding three chunks' occluders a frame costs 1.5 to 3 ms of it back. A runner at 4.2 units/s crosses a chunk every 4 s and rebuilds a ring of 5 over two frames | `render_occlusion.sh` under `xvfb-run`, Compatibility (OpenGL) over dozen on the RTX 3070, release, at [#47] |
| E51 | Placing a village's pieces again with a pooled scene against a fresh one: 46 houses and streets bound to a `Node3D` with a mesh child and a script, the 22 outside a promotion radius freed and placed again in one process call, five cycles a run, three runs; the node's process timed once with nothing to place and once placing them, the difference per node, `instance_spawned` and the check's handler included | pooled (the script defines `_wave_forge_reset`): medians 8.0 to 10.7 µs a node, runs from 7.1 to 12.3; fresh (the same script without it): medians 12.4 to 13.8 µs, from 10.6 to 16.3. Reuse saves 3 to 5 µs a node end to end, far less than E44's 25 times, since moving, attaching, the signal and its handler cost the same either way. Headless, so the dummy renderer | `verify_pooling.gd` in headless Godot 4.7.2, release, at [#44] |
| E52 | Far ground (`render_far.gd`): the far ground check's pack, a field at full detail (`height`, 25 chunks of near ground around the focus) and the same field at a scale of 8 (`far`, asked for 40 chunks out, 81 coarse chunks of far ground, each 8 by 8 chunks), drawn over magenta from above at an angle, across the near and far boundary from 25 units up, and from 250 units up; three runs | 0 magenta pixels in every view of every run (3 196, 1 637 and 3 580 primitives); before the walls reached below the near ground's skirt depth, 11, 10 and 1 gap pixels along the near ground's outer edges. Generation per second of each stage's own time: `height` 42 000 to 42 700 chunks (49 chunks in 1.1 to 1.2 ms), `far` 57 800 to 58 400 coarse chunks (121 in 2.1 ms), each covering 64 chunks of the lattice | `render_far.gd` under `xvfb-run`, Compatibility (OpenGL) over dozen on the RTX 3070, release, at [#183] |
| E53 | A cave volume while a player walks through it (`measure_volume.gd`: `caves.world.ron`, chunks of 16 by 16 columns and 64 levels of one metre, a three-octave 3D SimplexSmooth noise under hills with three materials, 4 chunks seen around the player and colliders on the chunk around it), loaded and then walked for 20 s at 4.2 m/s; three runs | each chunk's volume 3.8 to 4.2 ms on the stages' thread (16 384 voxels, about 0.24 µs a voxel); each surface 1.68 to 1.70 ms on Godot's thread, drawing included, of which meshing 1.05 ms (4 061 triangles, the library's `volume_mesh` alone in release); a chunk's concave collider about 4.1 ms to build. With the first cut, 8 surfaces and 3 bodies a frame, the slowest frame took 15.8 to 17.2 ms (5 surfaces 7.7 to 8.3 ms, 3 bodies 8.1 to 8.9). With 2 ms budgets for each, at least one a frame, the slowest frame took 7.05 to 7.19 ms, and during the walk the node's own time per frame was 0.009 ms at the median, 1.88 to 2.25 ms at the 99th percentile and 3.9 to 4.1 ms at most, a single collider. So P1's 8 ms bar holds and its 2 ms p99 is borderline: meeting it needs meshing and colliders off Godot's thread ([#218]). Headless, so the dummy renderer: frame intervals (6.9 ms) are the headless loop's pacing, not drawing | `measure_volume.gd` in headless Godot 4.7.2, release, the dev container's CPU, at [#71] |
| E54 | E53's walk with each surface meshed on a thread of its own (`SurfaceWorker`) and only drawn on Godot's, within the same 2 ms budget; three runs | each surface 0.26 to 0.30 ms on Godot's thread, against 1.7; during the walk the node's own time per frame 0.010 ms at the median, 0.069 to 0.074 ms at the 99th percentile and 4.1 to 4.2 ms at most, a single collider (4.0 to 4.3 ms); the slowest frame 5.6 to 5.7 ms. P1's bars hold in the container; a desktop's numbers are [#224] | `measure_volume.gd` in headless Godot 4.7.2, release, the dev container's CPU, at [#218] |
| E55 | The sample world (`examples/sample_world`, the small city preset at a view of 6 chunks with navigation 4 out, 16 townsfolk) walked at 4.2 m/s for 20 s from its start into the city, in a window of 1920 by 1080, twice | frames p50 27.21 and 26.66 ms, p99 41.13 and 46.14 ms, slowest 57.58 and 163.59 ms; the node's own time per frame of the walk p50 0.22 and 0.23 ms, p99 9.78 and 10.76 ms, slowest 20.64 and 19.63 ms. The slow frames each build 8 grounds, and a throwaway probe timed a ground's surface with its levels at 1.09 ms on average (2.56 at most, over 236) and its material at 0.41 ms; before the walk, loading spent one frame of 119 ms keeping navigation and one of 76 ms placing. These frame times are the dev container's Compatibility renderer through dozen and Xvfb, which makes a surface's upload dear; the node's own time counts against P1's 2 ms | `examples/sample_world/measure.gd` (removed with the sample world; read at `4783d26`; its walk is now `wave_forge_godot/godot/measure_city_preset.gd`) on opengl3 under `xvfb-run`, Godot 4.7.2, the extension in release, the dev container's CPU and dozen on the RTX 3070, at [#307] |
| E56 | E55 after ground is built within 2 ms a frame after the first, as well as for at most 8 chunks, twice | the node's own time per frame of the walk p50 0.24 and 0.23 ms, p99 8.26 and 7.97 ms (from 9.78 and 10.76), slowest 14.00 and 15.34 ms (from 20.64 and 19.63); frames p99 46.60 and 40.19 ms, slowest 53.56 and 55.84 ms. What is left in the frames over 4 ms, by a throwaway probe of each part: a single ground at up to 4 ms, the first of a frame being built whatever it costs; grass at up to 9 ms within its count of chunks a frame; and placements at about 7 ms in frames that place nothing new. Each is an upload of meshes, textures or buffers, dear through dozen | as E55, at [#307] |
| E57 | Where the stages check reads the node's 99th percentile | Read from `stats()` once the 49 chunks have arrived, as before [#266], the window holds every frame since the start, so its length is how long the town's kernels take to compile. On dozen they compile for about 10 s, the window holds about 1 800 frames, and its p99 was 0.51 to 0.56 ms in four runs. On lavapipe the chunks arrive in 0.3 to 4.3 s here (0.8 to 2.4 s in CI) and the window held 81 to 661 frames, so its p99 is one of the load's few slowest frames: one that emits 256 signals, or one that builds bodies and then starts a navigation bake, which [#315] since bounds. In 153 CI jobs from 2026-09-29 to 10-04 (94 on Godot 4.7.2, 59 on the 4.8 pre-release) it was 0.90 to 2.63 ms, and 12 went over the bar with nothing per frame changed, [#259] among them; their slowest frames were 1.4 to 5.0 ms. Five runs on lavapipe on four logical CPUs here: 1.71 to 5.48 ms, three over the bar. Read over the walk through the town instead (about 2 060 frames, the node's `last_frame_ms` each frame): 0.32 to 0.36 ms on dozen (four runs, `verify.sh` included) and 0.31 to 0.38 ms in the five lavapipe runs. In two of those five the slowest frame since the start went over 8 ms, at 8.6 and 9.2 ms: one spent 4.0 ms building grounds (0.3 to 0.4 ms in the other runs), the other 8.4 ms in navigation. Godot's thread was descheduled on two cores shared with lavapipe's threads; the reading since the start would have failed both runs too, and CI's slowest frames stayed under 5.0 ms | `verify_stages.gd` in headless Godot 4.7.2, release, at [#266] with [#315]: dozen on the RTX 3070; lavapipe as Mesa 25.0.7 under `taskset -c 0-3` (two cores of the Ryzen 9 5900X and their SMT siblings) with `LP_NUM_THREADS=4`; CI: the logs of the Godot extension jobs, Mesa 25.2.8 |
| E58 | The reference ground shader's GPU time (`render_ground.gd` at `--resolution 1920x1080`: the ground check's pack, 25 chunks of sand, grass and rock, seen close up so the ground fills the view; the viewport's measured GPU time over 300 frames, their sum divided by 299, so a third of a percent high, within the drift between runs (divided by 300 since [#473]) with vsync off, grass hidden), the procedural shader of [#322] against the four-corner blend before it, both built from the same tree; three runs each | the procedural shader 0.58 to 0.63 ms a frame, the blend before it 0.31 to 0.33 ms, so about 0.28 ms more at 1080p. On the way: a sin hash, three noise lookups for the detail normal and border noise on every fragment cost 0.99 to 1.04 ms; a hash without trigonometry, border noise only where the four corners' materials differ and the detail normal from the noise's own analytic slope brought it to the figure above. A detail normal from screen derivatives was cheaper still (0.52 to 0.58 ms) but left dark pixels where a 2 by 2 quad straddles a triangle edge. Frame time under Xvfb (5.6 to 7.5 ms either way) hides the difference | `render_ground.gd` on opengl3 under Xvfb, Compatibility (OpenGL) over dozen on the RTX 3070, Godot 4.7.2, the extension in release, at [#322] |
| E59 | An Erode stage's time per chunk (`tests/erode.rs`, `what_erosion_costs_a_chunk`: 16 by 16 chunks of 8 by 8 columns of two-octave hills eroded with gullies 16 cells apart, 2 cells deep, cut fully at a slope of 0.3, the slope fitted over 2 columns), its own time on the stages' thread, against its input's; three runs | 4 octaves 0.190 to 0.232 ms a chunk, 6 octaves 0.257 to 0.283 ms, about 3 µs a column, against 0.006 ms for the hills it reads. In the continent (6 octaves, the slope fitted over 4 columns) 0.29 ms a chunk over 148 996 chunks of `a_part_of_the_continent_generates_with_rivers_and_lakes`, about 19 s of the stages' threads over the whole continent's 65 536 chunks. The stages' threads are not the frame's, so it takes nothing from P1's frame budget; at 4.2 m/s a view of radius 4 asks for nine chunks every 3.8 s, a few milliseconds of it | `cargo test --release --test erode -- --ignored` and the continent test, the dev container's CPU, at [#325] |
| E60 | The continent's coarse stages for a far ground out to 128 chunks, about 2 km (`render_continent_far.gd`: `continent.tscn` with its ground, biomes and far ground asked for, chunks generated per second of each stage's own time); three runs | `coarse_ridges` 53 100 to 53 700 chunks a second, `coarse_uplift` 45 300 to 46 500, `coarse_eroded` (two octaves of gullies) 16 000 to 17 600, `coarse_height` 67 900 to 73 500, `far_height` 91 400 to 97 600, `far_biome` 17 000 to 19 800, each over 2 835 to 3 055 coarse chunks of 8 by 8 columns at scale 4; the whole far stack about 0.5 s of the stages' threads for the 2 km view | `render_continent_far.gd` on opengl3 under Xvfb, Godot 4.7.2, the extension in release, the dev container's CPU, at [#327] |
| E61 | A Droplets stage draining the continent at scale 4 (`a_part_of_the_continent_generates_with_rivers_and_lakes`: the stage's own time on the stages' thread, a region of 64 coarse chunks, 512 by 512 columns, drained by one droplet a column of at most 40 steps, wearing 3 columns around); three runs | `drained` 0.534 to 0.547 ms a coarse chunk over 9 604 coarse chunks, 5.1 to 5.3 s in all for the 3 by 3 regions the part's reads touch, about 0.58 s a region, against 0.018 ms a chunk for the coarse height it reads. The whole continent drains the one region over its bound and the neighbours its edge chunks read across it, at most about 5 s of M1's 10 minutes (under 1 %); a runtime that samples the continent, as a history does, drains the region once and every later sample reads it | `cargo test --release -p wfc-devtools --test continent -- --ignored`, the dev container's CPU, at [#329] |
| E62 | Rivers that follow a priority flood over their region (`a_part_of_the_continent_generates_with_rivers_and_lakes`: the continent's Rivers stage, regions of 64 chunks, 512 by 512 columns flooded each, six sources a region run on through the lakes); two runs | `rivers` 0.024 to 0.025 ms a chunk over 66 564 chunks, about 1.7 s for the 3 by 3 regions the part's reads touch, about 0.18 s a region, where stepping to the lowest neighbour took 0.001 ms a chunk; the whole continent's 16 regions about 3 s of M1's 10 minutes | `cargo test --release -p wfc-devtools --test continent -- --ignored`, the dev container's CPU, at [#347] |
| E63 | A WaveForgeWorld's kernels kept across starts (`wfc-devtools/tests/world_kernels.rs`: the city's world built with `Builder::build_cached` on a fresh device, its kernels warmed for a view of radius 1, cold with an empty cache directory and then warm from the first's); three runs | cold: 11.3 to 11.9 s from building to warm, 10.2 to 10.9 s of it compiling 4 pipelines; warm: 3.9 to 4.4 s, 3.1 to 3.5 s of it compiling the same 4 from the cache. A WaveForgeWorld with `kernel_cache` set pays the cold start once per machine; on Direct3D 12 or Metal wgpu keeps no pipeline cache and every start is cold | `cargo test --release -p wfc-devtools --test world_kernels -- --nocapture`, the dev container's CPU and dozen on the RTX 3070, at [#335] |
| E64 | The stages check's node process per frame (`verify_stages.gd`, the valley pack with towns, bodies within 2 chunks), at a budget for building bodies of 2 ms a frame and of 1 ms; five runs each | dev container: p99 0.57 to 0.68 ms at 2 ms and 0.55 to 0.62 ms at 1 ms, the slowest frame's 3 bodies 0.85 ms, so the budget never binds here. The GitHub runner, from the check's failures on 2026-10-10: p99 2.08 to 2.25 ms against the bar of 2 ms, its slowest frame's 3 bodies 1.56 to 3.13 ms. At 1 ms a frame stops building bodies after the first that passes it, half the bar | `verify_stages.gd` headless, Godot 4.7.2, the extension in release, the dev container's CPU; the runner's from its CI logs, [#375] |
| E65 | Grass at eye level on the hills preset (`measure_grass.gd`: the camera 1.7 m over its meadow, looking along it, 24 blades a column, drawn by the reference grass shader thinning from 4 to 14 units down to 0.12 of the blades, each chunk from the smallest set of blades that holds what it shows while the camera stays within a metre, or with every blade; the primitives the grass adds to a frame, its blades drawn whether shown or collapsed) | radius 2 with every blade 16 896 primitives; radius 3 thinning 12 864 (0.76 of that); radius 4 thinning 14 976 (0.89); for scale, radius 2 with 8 blades a column, the preset's grass before, 5 632. With the sets chosen for a camera anywhere in the followed chunk instead, half a chunk's diagonal of room, radius 3 drew 13 440 thinning from 0 to 10 units, which looked sparse at eye level, and more than radius 2 with every blade thinning from 2 to 16 (19 584) or from 4 to 20 (22 272). The grass's GPU time, with less without over 4 rounds of 200 frames, swung from -3.6 to 9.1 ms here; on a desktop it costs less than its rounds vary at every radius (D17) | `measure_grass.gd` on opengl3 under Xvfb, Godot 4.7.2, the extension in release, 1920 by 1080, dozen on the RTX 3070, [#361] |
| E66 | The reference ground shader with each material's micro-height (`render_ground.gd` at `--resolution 1920x1080`, E58's protocol: the ground check's pack, 25 chunks of sand, grass and rock seen close up, given the reliefs of sand with a few small stones, rock in plates and cracks and grass in tufts; the viewport's measured GPU time over 300 frames divided by 299, as in E58 with vsync off, grass hidden), against the shader before it from the same build, the two alternated; three runs each | with micro-heights 0.716 to 0.986 ms a frame, before them 0.444 to 0.639 ms, so about 0.3 ms more at 1080p, the stones' cells of a grid the dearest of the shapes. Without grass the GPU time here drifts by about 0.2 ms between runs of the same shader | `render_ground.gd` on opengl3 under Xvfb, Godot 4.7.2, the extension in release, dozen on the RTX 3070, [#360] |
| E67 | The far ground drawn with copies of the ground material, the reference ground shader with each far chunk's categories per coarse column, against vertex colours before (`measure_far.gd`: the hills preset at its defaults under the reference look, 1 024 far chunks, the camera where the preset sheets' oblique and top-down views put it; the viewport's GPU time over 300 frames with vsync off; and from the top, the picture's median luminance 3 units inside and outside the near ground's edge all the way round, 800 points each), the two builds alternated, three runs each | GPU time oblique 17.7 to 18.5 ms a frame before, 19.8 to 22.0 ms after, about 2.5 ms more where the far ground fills most of the picture at a slant, of which the micro-heights' detail is 1 to 2 ms (with it off on the far copies, 19.4 and 20.6 ms against 21.8 and 21.6 ms); from the top 13.4 to 15.3 ms before and 13.5 to 13.9 ms after, no more within the drift. At the near ground's edge the far ground's luminance against the near ground's: before, 0.589 against 0.469 on Compatibility (26 % lighter) and 0.413 against 0.370 on Forward+ (12 %); after, 0.497 against 0.468 (6 %) and 0.404 against 0.370 (9 %). With the sun's shadows off, which on the near side fall from its trees, standing only within the view: before 18 % and 5.5 % lighter, after 4.5 % and 4.8 %. The rest is the far ground's coarser squares, whose smoother normals face the sun more: neither the rock by slope nor the ramps account for it | `measure_far.gd` at `--resolution 1920x1080` on opengl3 under Xvfb (GPU time, Compatibility) and on vulkan (luminance, Forward+, llvmpipe), Godot 4.7.2, the extension in release, dozen on the RTX 3070, [#376] |
| E68 | The node's stage signals with slow handlers (`verify_signals.gd`: the ground check's pack's height and surface over a view of radius 6, 338 products in the first frames, each `stage_ready` handler waiting 20 µs with `OS.delay_usec`, which the system's sleep makes 0.1 to 0.4 ms); three runs, and the stages check's job on the GitHub runner | before the signals' time budget: one frame spent 20.7 ms emitting 202 signals, a count of 256 being the only bound; on the runner's Godot 4.8 job (#388) the stages check's slowest frame spent 2.214 ms on 256 signals, its handler reading what arrived, about 8.6 µs a signal, and failed the check's 2 ms bar. With a budget of 0.5 ms after the first signal: the slowest frame 0.503 to 0.571 ms for 4 to 6 signals, the budget and one handler, every product's signal arriving on later frames | `verify_signals.gd` headless, Godot 4.7.2, the extension in release, the dev container's CPU; the runner's from its CI log, [#375] |
| E69 | The reference ground shader with its cracks drawn along the edges of a cellular noise instead of where a value noise crosses its middle, by E66's protocol (`render_ground.gd` at 1920 by 1080, the ground check's pack with its rock in plates and cracks; the viewport's GPU time over 300 frames divided by 299, as in E58 with vsync off, grass hidden), the two shaders alternated, three runs each | with the cellular cracks 0.731 to 1.031 ms a frame, with the value noise's 0.843 to 0.986 ms: no difference within the drift of a few tenths of a millisecond between runs here | `render_ground.gd` on opengl3 under Xvfb, Godot 4.7.2, the extension in release, dozen on the RTX 3070, [#399] |
| E70 | The reference ground shader drawing its materials with the plugin's texture sets against its procedural colours and reliefs, by E66's protocol (`render_ground.gd` at 1920 by 1080, the ground check's pack; with `-- textured` its sand, rock and grass drawn with the sand, rock and grass sets; the viewport's GPU time over 300 frames divided by 299, as in E58 with vsync off, grass hidden), the two alternated, three runs each. Then what the sets add to the node's `start`: a node with the same pack and texture layers started twice in one process, against one without them | textured 1.011 to 1.046 ms a frame, procedural 1.028 to 1.095 ms: no difference within the drift between runs; the texture lookups take the place of the reliefs' noise. `start` took 533 and 662 ms with the sets, 2 and 6 ms without: decoding the sixteen 1024-texel slices, making their mipmaps and their mean colours. Uncompressed with mipmaps the two arrays hold 16 × 1024² × 4 bytes × 4/3, about 89 MB of video memory | `render_ground.gd` and a scratch script on opengl3 under Xvfb, Godot 4.7.2, the extension in release, dozen on the RTX 3070, [#323] |
| E71 | Navigation on Godot's thread in the stages check (`verify_stages.gd`, E64's pack and view) on the GitHub runner, from the check's CI logs: what starting a bake costs, against the gate that lets a frame start one only while the node has spent less than `NAVIGATION_START_MS` of it | at a gate of 1 ms, the slowest frames' navigation took 0.56 to 2.11 ms over the runs of 2026-10-10 to 10-12; in the run that failed the 2 ms bar (p99 2.008 ms) the slowest frame spent 0.80 ms on events, grounds and bodies, under the gate, then 1.17 ms on navigation, with starts at a p99 of 0.84 ms and sources at 0.51 ms. At a gate of 0.5 ms a start lands only on a frame with 1.5 ms left; in the dev container the checks still bake every chunk (`verify.gd` 39 bakes, a path across each; `verify_stages.gd` 45 bakes, every town top reached). Its first CI run on the runner: p99 1.405 ms, max 1.590 ms on Godot 4.7 and 1.019 ms, 1.415 ms on 4.8, the slowest frames' navigation 0.006 and 0.002 ms | `verify_stages.gd` headless, Godot 4.7.2 and 4.8, the extension in release, the GitHub runner's CPU, [#375] |
| E72 | The hills preset's far ground shaded by a Horizon stage over its far height (`far_occlusion`, 8 coarse columns of 8 cells out, 8 directions), handed to the far ground and to the near ground's cavity, against the preset without it (`measure_far.gd -- top noshadow` with its stages' costs printed: the view from above once everything has arrived, no shadows; the median luminance 3 units inside and outside the near ground's edge all the way round, 800 points each) | `far_occlusion` 1156 coarse chunks in 179.7 ms of the stages' threads, 0.155 ms each, against 0.037 ms for `far_height` and 0.010 ms for `far_surface`. At the near ground's edge the near ground's median luminance 0.404 and the far ground's 0.423 with it, 0.408 and 0.426 without: the occlusion darkens both alike and adds no seam | a scratch copy of `measure_far.gd` on opengl3 under Xvfb, Godot 4.7.2, the extension in release, dozen on the RTX 3070, [#367] |
| E73 | The most any frame of the stages check spends keeping navigation regions (`verify_stages.gd`, E64's pack and view, a town crossed by a path; `stats()`'s `slowest_navigation_ms`), each chunk's walkable triangles derived afresh for every bake that reads them against kept per chunk for what it holds and derived one chunk a frame; five runs each | derived for every bake, 0.934 to 1.067 ms; kept and derived one a frame, 0.667 to 0.748 ms, every run's path still reaching all 441 rooftops. A probe of the slowest frames after: settling finished bakes up to 0.27 ms, deriving one chunk up to 0.21 ms, starting a bake from the kept triangles up to 0.47 ms; before, a start that found its nine chunks new derived them all in its frame. On the CI runner a start alone took 2.54 ms (E71's protocol, the run of #413); with the triangles kept, the run of #416 spent at most 0.671 ms a frame on navigation on Godot 4.7 and 0.787 ms on 4.8 | `verify_stages.gd` headless, Godot 4.7.2, the extension in release, the dev container's CPU, [#375] |
| E74 | Time into a new world (`measure_first_play.gd`): the small city preset at its own settings (a view of 4 chunks) with a camera at the origin, from its node entering the tree to ground and a collider on the 3 by 3 chunks around the camera (`playable_s`) and to the first chunk of its town (`town_s`), with an empty kernel directory and then with what that run cached; three such pairs, headless | cold: playable after 1.32 to 1.52 s, the first town after 8.61 to 9.14 s; cached: playable after 1.30 to 1.39 s, the first town after 1.37 to 1.47 s. So kernels cost the cold start over 7 s through dozen, and with them cached the town arrives within a tenth of a second of the playable area, inside P3's 5 s | `measure_first_play.gd` headless, Godot 4.7.2, the extension in release, the dev container's CPU and dozen on the RTX 3070 (NVIDIA 610.88) |
| E75 | P2's flight (`measure_view.gd`): the hills preset generated live with every far level reaching 2 000 m (250 chunks of 8 m), a camera flying 60 m over it along +x at 30 m/s for 8 s once the start has generated, in a window of 1920 by 1080, once | the near level (`height`) generated 319 chunks in the flight, 40 a second, 139 101 a second of its own time; the far level (`far_height`) 198, 25 a second, 155 074 a second of its own. Through Compatibility on dozen and Xvfb the frames ran at p50 21.48, p99 58.91, slowest 66.51 ms and the node's own time at p99 39.33 ms, which says nothing of a desktop: P2's frame rate is for `tools/measure.ps1` | `measure_view.gd -- --seconds 8` on opengl3 under Xvfb, Godot 4.7.2, the extension in release, the dev container's CPU and dozen on the RTX 3070 (NVIDIA 610.88) |
| E76 | Where the stages node's time goes during P2's flight (`measure_view.gd`, the hills preset generated live with its far levels out to 2 km, a camera flying 60 m over it at 30 m/s for 15 s): throwaway probes timing the far ground's update each frame, then the node with groups of far ground drawn again within 1 ms a frame (`FAR_GROUNDS_BUDGET_MS`), nearest first, against the node drawing every group due at once; two runs of each, alternating builds | the far ground's update took over 5 ms in 383 frames of 8 s, with no far chunk due or arrived in most of them: near ground coming and going under the moving camera cut the far chunks around it again, and drawing each one's group of 16 again, about 1.7 ms a group, 2 to 4 groups a frame, was most of it. Drawing every group at once: frames p99 78.43 to 80.21 ms, slowest 107.97 to 156.23 ms, the node's own time p99 16.84 to 22.97 ms, at most 58.75 to 64.75 ms. Within the budget: frames p99 36.58 to 43.52 ms, slowest 38.99 to 142.24 ms, the node p99 12.64 to 16.01 ms, at most 22.49 to 22.76 ms; the same chunks generated, and no gap pixel in `render_far.gd`'s views. Through dozen, so the costs are higher than a desktop's and only the comparison counts | `measure_view.gd -- --seconds 15` on opengl3 under Xvfb, Godot 4.7.2, the extension in release, the dev container's CPU and dozen on the RTX 3070 (NVIDIA 610.88) |
| E77 | The islands preset's preview showing a changed parameter in Godot (`measure_preview.gd`, headless): the preset at a view of one chunk around the origin, its near stages alone (P6's 3 by 3 preview) and, with `--far`, its far ground out to about 1 km too, each parameter changed five times through `update_params` between two values, timed from the change until every chunk it dropped has arrived again and no ground waits, to the frame it is seen in; two runs of each | near stages alone: `land` and `roughness` drop 1 161 chunks a change, since the erosion its height reads spans far beyond the 3 by 3 chunks, and show in 206 to 213 ms at the median, at most 213 ms; `trees` drops 34 and shows in 13.7 ms, the frame it is seen in. With the far ground: `land` and `roughness` drop 5 413 chunks and show in 501 ms at the median, at most 515 ms; `trees` 13.7 ms. Through dozen on the dev container's CPU, where the library alone took L33's 2 ms before the preset gained its erosion, and D22's 67 to 72 ms on the reference desktop after | `measure_preview.gd` and `measure_preview.gd -- --far` headless, Godot 4.7.2, the extension in release, the dev container's CPU and dozen on the RTX 3070 (NVIDIA 610.88) |
| E78 | E34 and E63 again after each kernel keeps a pipeline cache file of its own, named for the adapter and the kernel's source, against `develop`'s one file for the adapter; same machine, a newer driver than E34 and E63 | a file per kernel: a first town cold 7.9 to 8.3 s (7.6 to 7.9 s compiling 4 pipelines), warm 0.56 to 0.70 s (0.48 to 0.59 s compiling); a world cold 8.3 to 8.5 s, warm 0.79 to 0.95 s; `develop`, one run: a town cold 9.0 s and warm 0.66 s, a world cold 9.4 s and warm 0.92 s. A warm start is as fast either way on this driver, so the files cost nothing; they stop several backends sharing a directory from overwriting each other's pipelines, which only the last writer kept | `cargo test --release -p wfc-devtools --test town_kernels --test world_kernels -- --include-ignored --nocapture --test-threads=1`, three runs and one on `develop`, dozen on the RTX 3070 (driver 610.88), at [#473] |
| E79 | E77 again after a change counts as shown only once nothing it changed waits to be drawn: besides every dropped chunk arrived and no ground to build, no volume or far ground to build or redraw and no placement to make, before the first change as after each ([#473]); two runs of each | near stages alone: `land` and `roughness` drop 1 161 chunks a change and show in 193 to 199 ms at the median, at most 234 ms; `trees` drops 34 and shows in 13.6 to 13.7 ms, so E77's near figures stand. With the far ground: `land` and `roughness` drop 5 413 chunks and show in 2 474 to 2 481 ms at the median, at most 2 494 ms, against E77's 501 to 515 ms, which stopped before the far ground was rebuilt; `trees` 13.5 to 13.6 ms. The far ground is rebuilt and redrawn a few coarse chunks a frame (`FAR_GROUNDS_PER_FRAME`, `FAR_GROUNDS_BUDGET_MS`), so the 2 s more are its rebuild, which E77 left out | `measure_preview.gd` and `measure_preview.gd -- --far` headless, Godot 4.7.2, the extension in release, the dev container's CPU and dozen on the RTX 3070 (NVIDIA 610.88) |
| E80 | E50 again after its churn phase builds its copies of the occluders on the node's own chunks, -2 to 2 around the camera's chunk, where E50's stood on -1 to 3 and so culled with a set of their own ([#473]); three runs a view | from above the roofs: objects drawn 1 319, 1 308 and 1 308, so churn now culls what the occluders standing do; viewport CPU off 24.0 to 24.6 ms, on 25.5 to 26.4, churn 29.8 to 30.3, so rebuilding three chunks' occluders a frame costs about 4 ms here, more than E50 could tell from its runs' spread. From a street at eye height: objects drawn 711, 329 and 329; viewport CPU off 15.5 to 17.0 ms, on 9.7 to 15.2 (15.2 in the first run, 9.7 and 10.6 in the others), churn 13.4 to 16.7: culling saves up to 6 ms and the rebuild takes 1.4 to 6 ms of it back | `render_occlusion.gd` on opengl3 under Xvfb, Godot 4.7.2, the extension in release, dozen on the RTX 3070 (NVIDIA 610.88) |
| E81 | E60 again after the picture waits until every target has generated what it will and the far ground has stopped growing, where E60's was taken once 64 far chunks were drawn ([#473]); three runs | 2 623 far chunks drawn, the range 1 to 2 km away in the picture. `coarse_ridges` 36 300 to 38 300 chunks a second and `coarse_uplift` 49 900 to 50 400, each over 24 576 chunks; `coarse_eroded` 26 400 to 34 900 and `coarse_height` 50 800 to 57 700, each over 6 724; `far_height` 96 900 to 98 500 and `far_biome` 18 500 to 19 400, each over 2 835. The whole far stack about 1.7 s of the stages' threads for the 2 km view, against E60's 0.5 s, which counted what had been generated by the time its picture was taken | `render_continent_far.gd` on opengl3 under Xvfb at 1600 by 900, Godot 4.7.2, the extension in release, the dev container's CPU |
| E82 | E79's run with the far ground, in the Proxmox container (where Godot's frames headless take about 7 ms), before and after the far ground is built for 1 ms a frame, where it was 4 coarse chunks a frame, and a group of 16 is drawn once none of its chunks is still due, where it was drawn again for each ([#487]) | before, one run: `land` and `roughness` show in 3 346 and 3 357 ms at the median, at most 3 656 ms. A probe splits it: every dropped chunk has arrived after 1.3 to 1.7 s, with about 1 130 coarse chunks then due; they take 282 frames at 4 a frame, 2.1 s, though building all 1 160 costs 150 ms of Godot's thread and their 570 group draws 320 ms. So the wait was bound by the count of frames, not by the work. After, two runs: 2 172 to 2 352 ms at the median, at most 2 488 ms; the chunks due take about 120 frames, 0.9 s, and their groups 100 draws in 60 ms. The near stages alone: 412 to 419 ms at the median on this CPU, `trees` 13.3 ms | `measure_preview.gd -- --far` and `measure_preview.gd` headless, Godot 4.7.2, the extension in release; the split from a throwaway probe timing the builds and draws and noting the frame at which every dropped chunk had arrived |
| E83 | A far ground in nine levels out to 71 km, columns of 8 m where it begins and 2 048 m at its end, each level the same height of ten octaves of noise at its own scale ([#535]); 30 s of flight at 30 m/s, 150 m over the ground, vsync off; four runs, on a host busy with other containers | the whole view stands 0.5 s after the start. About 11 000 frames a run: a frame takes 2.4 ms at the median, 6.5 to 7.4 at the 99th percentile and at most 8.6 to 11.6; the node's own time in it 0.1, 5.1 to 5.6 and 7.8 to 8.9 ms; the GPU's 2.2, 2.4 and at most 2.6 ms. So the slow frames are the node building the chunks a flight reaches, within its budgets. At the end 176 000 primitives in 126 draws, the far ground's 928 chunks 64 to 160 a level. Before a request went straight to a coarse stage's own chunks it listed 900 million of the lattice's, and the far ground had not come after a minute | `measure_far_levels.gd` at 1916 by 1053 on Forward+, Godot 4.8, the extension in release, the GTX 1080 in the Proxmox container |
| E84 | P2's flight, E75's, drawn: the hills preset generated live with its far levels out to 2 km, 20 s at 30 m/s and 60 m over the ground, vsync off; one run, on a host busy with other containers | a frame takes 6.0 ms at the median, 11.2 at the 99th percentile and 15.5 at most, so every frame is above 60 a second; the node's own time 6.6 ms at the 99th percentile and 9.1 at most. Its near and far levels generate 41 and 30 chunks a second of the flight, 51 600 and 68 700 of their own time | `measure_view.gd -- --seconds 20` at 1916 by 1053 on Forward+, Godot 4.8, the extension in release, the GTX 1080 in the Proxmox container |
| E85 | Trees that reach far: the hills preset with its `trees` stage's radius at 3, 20 and 40 chunks of 8 m, at 1080p on Forward+ in the Proxmox container, 25 m over the ground looking along a diagonal, vsync off; 200 frames standing, then 600 at 10 m/s; before and after the nature kit's meshes got levels of detail (`tools/level_nature_kit.gd`), one run each ([#536]) | standing, a frame at the median before and after: 4.6 and 4.6 ms at 24 m (175 plants in 127 draws), 7.1 and 6.3 at 160 m (1 631 in 393), 13.3 and 8.9 at 320 m (6 134 in 1 134). Triangles in the frame at 320 m, its shadows included: 22.8 million before, 5.1 after. Walking takes as long at the median, 10.8 ms at the 99th percentile at 320 m after. The view stands in 2.8, 4.5 and 7.7 s | a throwaway script that starts the preset with each radius and reads the frame times and `RenderingServer`'s counts; Godot 4.8, the release extension of the branch, GTX 1080 |
| E86 | What the far ground's canopy costs: the hills and mountains presets, trees out to 160 m, with `canopy_heights` and without, at 1080p on Forward+ in the Proxmox container (GTX 1080), 40 m over the ground looking along a diagonal, vsync off; 200 frames standing, one run each ([#536]) | a frame at the median with the canopy and without: 6.1 and 6.3 ms on the hills, 6.9 and 7.1 on the mountains, so nothing that one run tells from noise. The far ground's draws and triangles are the same but for the shadows' | the script of E85 with the camera higher, once on a copy of each preset without its canopy; Godot 4.8, the release extension of the branch |
| E87 | D25's playback drawn in the Proxmox container: `continent.tscn` baked whole through the node, then played from the directory in a window of 1916 by 1053 on Forward+, 20 s walking at 4.2 m/s and 20 s flying at 30 m/s, its far ground out to about 2 km, vsync off ([#442]); two runs, on a host busy with other containers | walking: p50 2.40 and 2.43 ms, p99 4.58 and 4.62, slowest 12.6 and 14.1. Flying: p50 2.65 and 2.64, p99 5.64 and 6.10, slowest 10.5 and 14.5, of which the node's own time 9.5 and 13.0. So no frame is over 16.7 ms and nothing like D25's 267 ms shows; what is left of the slowest frame is the node's. 1 987 MB at most, no stage ran | `measure_world_run.gd` headless, then `measure_playback.gd`, NVIDIA GeForce GTX 1080 on Vulkan, Xeon E5-2680 v4 with 28 threads, Godot 4.8, the extension in release; the directory had just been written, so its files may have been read from memory |
| E88 | E77's preview drawn in the Proxmox container: the islands preset at a view of one chunk, each parameter changed five times, alone and with its far ground (`--far`); two runs each, on a host busy with other containers | alone: `land` and `roughness` shown in 342 to 360 ms at the median and 525 at most, `trees` in 32 to 33. With the far ground: 1 996 to 2 289 ms at the median and 2 735 at most, `trees` in 34. The time is the CPU's, so P6's 200 ms is still the reference desktop's to decide | `measure_preview.gd` on Forward+, the machine of E87 |
| E89 | What the continent's bake holds in memory, by Vulkan driver: L64's bake on develop at `c1f37f4`, headless in the Proxmox container; two runs on NVIDIA's driver and one on llvmpipe, on a host busy with other containers | NVIDIA: 3 514 and 3 418 MB resident at most, llvmpipe: 2 246 MB, near the 2 106 of L64, which ran in the dev container and not on NVIDIA's Linux driver. So the same code peaks about 1.2 GB higher on NVIDIA's driver. The code before a sample kept what its columns read (L72) peaked at 3 408 MB on NVIDIA in one run, so that is not where the memory goes. The bake took 284 s on NVIDIA with nothing else of ours running and 274 s on llvmpipe | `measure_world_run.gd`, the machine of E87; for llvmpipe `VK_DRIVER_FILES` names its driver and `WGPU_ADAPTER_NAME` is unset |

### The development machine's full pass ([#39], 2026-12-28)

`mise run measure` on the development machine: a GTX 1080 on NVIDIA's Vulkan driver 580.196.07, a Xeon
E5-2680 v4 with 28 threads shared with other projects' containers, Godot 4.8, release builds of
`af11619`, whose library is develop's at `e7b2756`. Windowed runs draw 1916 by 1053 pixels on Forward+
with vsync off, each measured phase 20 s. Ranges are over three passes on one day unless a row says
otherwise. The others left the GPU at 0 % before and after every run, used 19 to 100 % of the CPU, and
kept something waiting for the disk up to 84 % of the time. The results are in the checkout's
`measurements/20261228-*` folders.

| ID | What | Result | Source |
|---|---|---|---|
| E90 | The continent baked from `continent.tscn` through the node's world run, headless, from an empty directory | 348, 413 and 383 s for 65 536 chunks, at most 3 425 to 3 521 MB held. Under M1's 10 minutes in every run ([#319]) | `measure_world_run.gd` |
| E91 | A new world from nothing, headless | the history 3.5 to 4.8 s; the whole world 316, 391 and 372 s with 39 settlements, at most 3 473 to 3 496 MB held. Under M2's 10 minutes in every run ([#319]) | `examples/new_world/measure.gd` |
| E92 | E87's playback of E90's directory: the three passes, then four runs with its files read into memory first, two of them with the driver's shader cache off (`__GL_SHADER_DISK_CACHE=0`) | walking: p50 2.43 to 2.48 ms, p99 3.84 to 4.87, slowest 17.4 to 27.0. Flying: p50 2.34 to 2.77, p99 5.35 to 6.17, slowest 16.0 to 23.3 in six runs, of which the node's own time 14.1 to 21.3, and 2 829 in one, of which the node's 14.8. So M1's 16.7 ms is missed by single frames in most runs, and those are the node's. The one long frame was spent outside the node; it did not come back, and turning the driver's cache off did not bring it back, so its cause is not known ([#442]). 2 004 MB at most, no stage ran | `measure_playback.gd` |
| E93 | P2's flight over the hills, E84's, with only the far ground's stages out to 2 km and the preset's trees at their own 160 m, which they reach since [#536]; three runs, the first on its own | p50 7.42 to 7.46 ms, p99 17.72, 15.42 and 11.50, slowest 26.6, 16.9 and 16.8; the node's own time at p99 11.46, 10.65 and 8.02. So the flight runs above 60 frames a second but for at most about one frame in a hundred. The near level generates 159 chunks a second of the flight and the far one 30; 43 600 to 69 300 and 59 900 to 96 900 of their own time | `measure_view.gd` |
| E94 | The small city preset walked at 4.2 m/s, D27's | p50 3.18, 4.02 and 3.60 ms, p99 5.39, 10.58 and 7.81, slowest 15.8, 23.7 and 20.3; the node's own time at p99 1.44, 2.10 and 1.57, at most 11.3, 17.3 and 15.2. The 2.10 came while others used 90 to 99 % of the CPU. P1's 8 ms slowest frame is missed in every run ([#563]) | `measure_city_preset.gd` |
| E95 | The islands preset's preview, E88's | alone: a changed `land` or `roughness` shown in 408 to 459 ms at the median and 538 at most, `trees` in 33 to 35. With the far ground: 2 317 to 2 982 ms at the median and 3 401 at most. Over P6's 200 ms ([#562]) | `measure_preview.gd` |
| E96 | The small city preset's time to a playable area and to its first town, headless, with no kernels cached and with them; six runs of the pair, the last three with the driver's own cache off for the cold run | cached: playable in 1.98 to 3.17 s, the town in 1.31 to 2.61. Cold: 12.8 and 11.5 s in the first pass, 2.0 to 2.3 and 1.6 to 1.9 s in the five since. Why the first took longer is not known; the driver's cache is not it. Under P3's 5 s with kernels cached in every run | `measure_first_play.gd` |
| E97 | The city streamed in Bevy, D1's | idle p99 5.00 to 8.25 ms over every phase. Streaming at 4.2 m/s, shared: p50 4.11 to 6.90, p99 7.27 to 10.09, slowest 10.7 to 16.4; own: p50 4.02 to 6.79, p99 5.96 to 9.09, slowest 9.7 to 15.3. At 30 m/s, shared: p50 4.26 to 6.50, p99 8.19 to 12.07, slowest 15.3 to 16.5; own: p50 4.27 to 4.56, p99 8.85 to 10.65, slowest 14.8 to 16.3; shared with batches of 16: p99 8.36 to 10.32, of 4: 8.54 to 10.41. The devices differ by less than the runs do, as in D1 and D12. The bare wgpu target: p50 0.20, p99 0.22 to 0.23 | `frame_times.rs`, `wgpu_frame_times.rs` |
| E98 | The city walked in Godot, D14's | at 4.2 m/s p50 5.37 to 7.65 ms, p99 10.04 to 15.14, slowest 34.3 to 36.6, the node's p99 0.08 to 0.09 and at most 8.6 to 11.1, a chunk drawn in 0.43 to 0.59 ms at the median. At 30 m/s p50 5.15 to 6.21, p99 29.4 to 31.6, the node's p99 6.1 to 8.3, slowest 49.7 and 72.9, and 5 837 in one run, of which the node's own time was at most 32.1. The walk misses P1's 8 ms slowest frame too ([#563]) | `measure_city.gd` |
| E99 | The demo scene's first 15 s in an export with Godot's shader baker and in one without, three runs of each, alternating, Godot's caches removed before each run: first as the driver keeps its own cache, then with that off | driver's cache kept: the first frame 61 to 69 ms baked, 62 and 66 unbaked, the slowest 150 to 189 and 145 to 263, besides the very first run, unbaked, at 301 and 3 341. Off: the first frame 223 to 257 ms baked, 221 and 244 unbaked, besides the first run after the export at 2 546; the slowest 1 930 to 2 446 baked, 2 158 to 2 546 unbaked, in either about 140 to 156 frames in. The first 120 frames take 2.1 s and the ground 1.5 to 1.7 s either way. So on NVIDIA's Vulkan the baker saves nothing these runs can tell, and one frame of about 2 s waits for the driver on a first start, baked or not ([#277]) | `first_frames.gd` |
| E100 | E54's walk through the cave pack at 4.2 m/s, headless, six runs | a volume chunk 7.4 to 10.0 ms on the stages' thread, a surface 0.62 to 0.81 ms; during the walk the node's own time p50 0.072 to 0.078 ms, p99 0.71 to 0.85, at most 7.4 to 10.3; the slowest frame since the start 11.3 to 17.2 ms, one collider body 8.8 to 15.5 of it. P1's node bar holds and its 8 ms slowest frame does not ([#563]) | `measure_volume.gd` |
| E101 | Grass at eye level, D17's, and the hills' far ground, D18's; one run | the grass's GPU time is -0.09 ms at radius 2 with every blade and -0.22 and -0.17 at radii 3 and 4 thinning, less than the rounds vary. The far ground: 8.00 ms a frame on the GPU seen oblique, 1 620 596 primitives, and 5.90 from the top, 1 084 632 | `measure_grass.gd`, `measure_far.gd` |
| E102 | The library without an engine: the islands preview of L33 and D22, and the whole continent of L47; one run | the preview's `roughness` and `land` regenerate in 169 and 136 ms at the median and 188 at most, `eroded` over 64 chunks 76 to 84 of it, `trees` in 2.5. The continent takes 372 s into 0.59 GB, its costliest stages in seconds summed over the threads `rock` 783, `uplift` 309, `eroded` 194 and `terrain` 193. The golden stages are bit for bit as recorded | `tests/interactive_edit.rs`, `wfc-devtools/tests/continent.rs`, `tests/golden_stages.rs` |

### Bevy ([#26], 2026-09-18)

Protocol: `wave_forge_bevy/tests`, Bevy 0.20, the generator on Bevy's own `RenderDevice` through
dozen, `#[ignore]`d tests run with `-- --ignored`.

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| E22 | A headless app with the real `DefaultPlugins` | generates a 2×2-chunk city on the device Bevy created over 22 frames, nothing failing | `real_render_plugin.rs` |
| E23 | A 4×4-chunk city through the plugin against the library on a device of its own | the same tiles, cell for cell: 16 chunks, 4 batches, 2 repairs, 0 rule violations | `shared_device.rs` |

### A kernel's compile on Direct3D 12 ([#566], 2027-01-01)

Protocol: one release build of the library on a GitHub `windows-2025` runner, which has no GPU, so
on Microsoft's software adapter (WARP); one chunk of the city solved twice per region shape, with
each shader compiler wgpu offers (`WGPU_DX12_COMPILER`), one run. Starting the first solve is the
shader compiler's time; waiting for it is mostly WARP turning the result into CPU code, which a GPU
driver does not do.

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| E103 | The city's kernel for 8×8×8 chunks without a halo and with one cell of it, with DXC and with FXC, the compiler wgpu falls back to on Windows | starting the first solve: DXC 0.59 and 0.95 s, FXC 83.3 and 133.3 s. Waiting for it: 132 and 236 s, and 360 and 645 s. The second solve: 73 and 113 ms, and 40 and 72 ms. So the minutes before D30's first frame are FXC's | a throwaway test at `0945370` |

### Slow frames, split ([#563], [#442], 2027-01-01)

Protocol: the development machine as in the full pass above, drawn in a window of 1916 by 1053 on
Forward+ with vsync off, the extension in release, phases of 20 s. Other containers used the host all
along; the load average stands beside what it bears on.

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| E104 | The city walked at 4.2 m/s, E98's, with each batch solved in one dispatch, in one on a queue of the lowest global priority, and split into dispatches; and what splitting costs a batch, the median of 15 | one dispatch: slowest frame 36.4 to 40.2 ms in three runs, the node's own time at most 1.3 and the slow frames those whose GPU time is a batch's. Low priority: 35.9 and 37.4. Split 32 times at 128 steps 18.4, 64 times at 32 steps 12.8, one run each; standing still, with nothing solved, 9.0 to 10.3. A batch of 1, 16, 64 and 256 regions takes 5.0, 23.5, 30.5 and 37.0 ms in one dispatch, 5.0, 29.5, 42.2 and 60.6 split 32 times, and 6.0, 31.8, 45.9 and 63.9 split 64 times, each solving the same regions to the same tiles | `measure_city.gd`; `a_batch_split_into_dispatches_against_one` |
| E105 | P1's three walks after the node's work is split over frames and the solver's batches are split 64 times, E94's, E98's and E100's; three runs at a load average of 30 to 58 on 28 threads, where those ran on a quieter host | the city: streaming, slowest 16.1 to 16.8 ms, p99 10.8 to 11.6, the node's p99 0.85 to 0.88 and at most 1.3 to 1.6; standing still, slowest 16.1 to 17.4, p99 10.8 to 11.9. The preset: slowest 11.2 to 12.8, the node's p99 1.32 to 1.56 and at most 6.0. The caves: slowest 10.6 to 10.8, the node's p99 1.33 to 1.43 and at most 3.1 to 4.0. Single runs on a quieter host: the preset 8.9 and 10.6, the caves 7.0. So the node keeps its bar, a streaming frame is no slower than a still one, and what is over 8 ms is drawing beside others' load | `measure_city.gd`, `measure_city_preset.gd`, `measure_volume.gd` |
| E106 | E92's playback once a played world reads its directory one chunk's file at a time ([#561]), of a directory on a memory disk; three runs | walking: p50 2.46 to 2.50 ms, p99 3.87 to 5.36, slowest 7.8 to 9.4. Flying: p50 2.71 to 2.77, p99 3.93 to 6.16, slowest 8.3 to 10.4; the node's own time at most 5.3 to 7.6. 842 MB at most. A fourth run, before these, met one frame of 131 ms walking, of which the node's was 0.1 | `measure_playback.gd` |

### A changed parameter in the editor ([#562], 2027-01-01)

Protocol: `measure_preview.gd` on Forward+ on the development machine, the near stages alone unless it
says otherwise, five changes a parameter, the window on a 60 Hz display with vsync on, so times come
in steps of 16.4 ms. The load average was 27 to 37 on 28 threads.

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| E107 | Where E95's time goes, and what generating on every core makes of it | on one thread, as E95 ran, a changed `land` shown in 435 ms at the median, the last product there after 386, of which the `flow` stage is 278: the preview lies in four of its regions, drained one after another. On every core with the regions still one by one, 379. With the regions drained at once, 213 to 246, of which the last frames waited for 2 322 signals at 256 a frame and not for the picture. Timed to the picture, three runs: `land` 165, 195 and 166 ms at the median, `roughness` 163, 196 and 179, at most 198; on one thread 478 and 443. With the far ground, one run: 1 701 and 1 953 ms, its products all there after 280 and the rest building far ground for a millisecond a frame | `measure_preview.gd`, `--threads 1` and `--far` |

### The crack between two far grounds ([#567], 2027-01-01)

Protocol: `render_far.gd`'s three views over magenta on the development machine, at a scale of 8
unless it says otherwise, drawn at 1152 by 648 and at the larger sizes named.

| ID | Measurement | Result | Protocol |
|---|---|---|---|
| E108 | D36's gap pixel: where it is, and what a skirt between neighbours makes of it | before: the view from above shows 1 gap pixel at 1152 by 648, with D36's 9 676 primitives, 2 at 1920 by 1080, 1 at 2560 by 1440 and at 3840 by 2160, and none at 1280 by 720 and 1600 by 900. The gaps stand on the border between two groups of far ground, which are drawn from a corner each, so their shared edge rounds apart. With a skirt below the edges two groups share: no gap in any view at 1152 by 648, 1600 by 900, 1920 by 1080 and 2560 by 1440, at scales of 8 and 4, on Vulkan and OpenGL; the view from high above draws 10 700 primitives for 9 732 | `render_far.gd` |

## The desktop

The owner's runs of `tools/measure.ps1` ([measuring.md](../guides/measuring.md)),
on native drivers rather than dozen. The standing protocol of the first run (2026-10-03, at
`1d11045`, before the script's `m1`, `m2` and `preset` parts existed): Windows 11 Home 10.0.26200, the
same AMD Ryzen 9 5900X and NVIDIA GeForce RTX 3070 as the dev container, 15.9 GB of memory, NVIDIA
driver 32.0.15.9186, Godot 4.7.2 official, rustc 1.98.1, release builds, each measured phase 20 s.
Every run passed. The results are in the owner's `measurements/20261003-230427/` folder.

| ID | What | Result | Source |
|---|---|---|---|
| D1 | The city streamed in Bevy around a focus and drawn at 1080p, on Vulkan: Bevy's device against one of the solver's own, at 4.2 and 30 m/s, and at 30 m/s with batches of at most 16 and 4 regions, each after an idle phase | idle p50 2.25 to 2.66 ms, p99 3.82 to 7.38 ms. Streaming at 4.2 m/s, shared: p50 2.80, p99 4.74, slowest 7.81 ms; own: p50 3.13, p99 8.26, slowest 20.67 ms. At 30 m/s, shared: p50 3.50, p99 7.14, slowest 9.37 ms; own: p50 3.56, p99 6.92, slowest 14.10 ms. Shared with batches of 16: p50 3.56, p99 6.97, slowest 12.08 ms; of 4: p50 3.53, p99 6.85, slowest 11.46 ms. So on NVIDIA and Vulkan the shared device is no worse than an own one, and smaller batches change nothing | `wave_forge_bevy/examples/frame_times.rs`, `WGPU_BACKEND=vulkan`; the example evicted nothing then, so every chunk the streaming phase passed stayed drawn, and it evicts a chunk beyond the focus's radius since [#473] |
| D2 | D1 on Direct3D 12 | idle, with nothing generating, p50 4.37 to 5.15 ms, p99 25.86 to 30.41 ms, slowest 98.3 to 143.1 ms; streaming p50 4.55 to 6.91 ms, p99 11.57 to 27.72 ms, slowest 111.5 to 353.4 ms, with either device. The idle phase is as slow as streaming, so the cost is the Direct3D 12 path's own frame pacing, not the solver ([#318]) | as D1, `WGPU_BACKEND=dx12` |
| D3 | The city walked in Godot with its module models drawn as a MultiMesh per module, on Forward+ | Vulkan: idle p50 4.25 ms, p99 7.42 ms; at 4.2 m/s p50 3.59, p99 7.02, slowest 22.23 ms; at 30 m/s p50 2.99, p99 17.89, slowest 44.33 ms. Direct3D 12: idle p50 3.35, p99 5.66 ms; at 4.2 m/s p50 2.89, p99 5.43, slowest 22.88 ms; at 30 m/s p50 2.93, p99 17.87, slowest 46.80 ms. The node's p99 printed with them (0.04 to 2.02 ms) was its p99 since the start, loading included, which the script no longer reports | `wave_forge_godot/godot/measure_city.gd` as at `1d11045`; the script evicted nothing then, so every chunk the streaming phase passed stayed drawn, and it evicts a chunk beyond the view since [#473] |
| D4 | E45 on Forward+: 25 chunks of grass at 8 blades a cell, a frame with and without grass | Direct3D 12: 0.59 ms with, 0.48 ms without; Vulkan: 0.69 ms either way; 12 800 blades drawn | `render_ground.gd` |
| D5 | E47 on Forward+: the ground's levels of detail over 225 chunks by `mesh_lod_threshold` | 0 px 10 944 primitives, 1 px 8 472, 4 px 1 624, 16 px 570, on both APIs, no gap pixel: the counts the container found | `render_lods.gd` |
| D6 | E52 on Forward+: the far ground beyond the near ground, three views | no gap pixel in any view, on both APIs; the coarse stage 48 000 to 55 000 chunks a second | `render_far.gd` |
| D7 | E39's history example, first town on a first and a second run | 0.6 and 0.8 s to the standing and burned villages' towns on the first run, 0.6 and 0.7 s on the second | `examples/history/check.gd` |
| D8 | E54's walk through the cave pack at 4.2 m/s, three runs, headless | a volume chunk 4.40 to 4.58 ms on the stages' thread, a surface 0.31 to 0.32 ms on Godot's; during the walk the node's own time per frame p50 0.016 to 0.017 ms, p99 0.110 to 0.140 ms, at most 3.88 to 4.00 ms; the slowest frame 5.52 to 5.97 ms, a body 4.0 to 4.2 ms. P1's bars hold ([#224]) | `measure_volume.gd` |
| D9 | L33's islands preview, a parameter changed five times | first preview 2.56 ms; `trees` median 0.09 ms; `roughness` and `land` median 2.16 and 2.18 ms, two orders under P6's 200 ms | `tests/interactive_edit.rs` |
| D10 | L47's whole continent run ahead of time, with L34's part of it | the whole run 676 s, 65 536 entries, 0.61 GB, against 526 s in the dev container: `rock` 178.6 s, `terrain` 137.1 s, `roughness` 27.6 s, `height` 23.5 s, `biome` 14.7 s. Over M1's 10 minutes ([#319]). The part: 64 chunks of ground in 57.1 s | `wfc-devtools/tests/continent.rs`, ignored tests, one thread |
| D11 | The golden stages on Windows | bit for bit as recorded on Linux | `tests/golden_stages.rs` |

The second run (2026-10-13, at `b497bab`, every part on both APIs) kept that protocol on NVIDIA
driver 32.0.15.9186 (591.86), which was out of date, with Discord, Spotify, Steam, Docker Desktop
running the dev container, Windows Settings and the Claude app open. Its windowed runs drew
1920 by 1061 pixels, a 1080p window less its title bar. Every part passed except the continent's
playback on Direct3D 12, which drew no first view within 300 s. That part and the continent's world
run were run again on 2026-10-14 on driver 32.0.16.1088 (610.88), which Windows Update installed
between the two, with the Claude app, Docker Desktop and Firefox open; both passed. The results are
in the owner's `measurements/20261013-222311.zip` and `measurements/20261014-193036.zip`, with
`20261013-desktop-NOTE.txt` on how they were taken.

| ID | What | Result | Source |
|---|---|---|---|
| D12 | D1 again | idle p50 1.86 to 1.90 ms, p99 2.53 to 3.19 ms. Streaming at 4.2 m/s, shared: p50 2.13, p99 3.18, slowest 6.15 ms; own: p50 2.12, p99 3.26, slowest 6.54 ms. At 30 m/s, shared: p50 2.91, p99 5.14, slowest 7.43 ms; own: p50 2.89, p99 5.64, slowest 11.34 ms. Shared with batches of 16: p50 2.90, p99 5.39, slowest 8.53 ms; of 4: p50 2.91, p99 5.06, slowest 7.35 ms. As in D1, the shared device is no worse than an own one on NVIDIA and Vulkan, and smaller batches change nothing ([#39]) | as D1 |
| D13 | D2 again | idle p50 3.84 to 6.26 ms, p99 8.71 to 27.39 ms, slowest 32.78 to 448.38 ms. Streaming at 4.2 m/s, shared: p50 5.81, p99 22.07, slowest 110.69 ms, and only 31 chunks streamed against 108 on Vulkan; own: p50 6.11, p99 21.71, slowest 36.46 ms. At 30 m/s, shared: p50 6.76, p99 12.72, slowest 36.30 ms; own: p50 8.30, p99 14.39, slowest 33.10 ms; batches of 16: p50 5.38, p99 9.66, slowest 29.56 ms, 385 chunks; of 4: p50 7.67, p99 11.70, slowest 82.82 ms. Idle is as slow as streaming again: the Direct3D 12 path's own cost, not the solver's ([#318]) | as D2 |
| D14 | The city walked in Godot, each chunk drawn as a MultiMesh per module, on Forward+, with the node's own time and what drawing a chunk costs Godot's thread | Vulkan: idle p50 3.06, p99 4.93 ms; at 4.2 m/s p50 2.87, p99 5.16, slowest 20.08 ms, the node p99 0.03 and at most 3.23 ms, a chunk drawn in 0.301 ms at the median and 0.531 at most; at 30 m/s p50 2.64, p99 12.74, slowest 29.88 ms, the node p99 1.30 and at most 3.76 ms, a chunk 0.322 and 0.686 ms. Direct3D 12: idle p50 2.83, p99 4.52 ms; at 4.2 m/s p50 2.69, p99 4.34, slowest 19.32 ms, the node at most 5.51 ms, a chunk 0.406 and 0.795 ms; at 30 m/s p50 2.47, p99 12.18, slowest 30.07 ms, the node p99 1.61 and at most 9.98 ms, a chunk 0.429 and 3.181 ms | `measure_city.gd` at `b497bab`, `--draw multimesh`, evicting nothing, as D3 |
| D15 | D14 with each chunk drawn as one merged mesh, a surface per module | Vulkan: idle p50 2.68, p99 3.97 ms; at 4.2 m/s p50 2.38, p99 3.61 ms but slowest 1 941.38 ms, a chunk drawn in 59.8 ms at the median and 116.0 at most; at 30 m/s only 399 frames in the phase, p99 1 118.79 and slowest 21 014.59 ms, a chunk 70.7 and 492.9 ms. Direct3D 12: idle p50 2.62 to 2.63, p99 4.08 to 4.20 ms; at 4.2 m/s slowest 2 679.34 ms, a chunk 89.8 and 157.2 ms; at 30 m/s 283 frames, p99 2 004.73 and slowest 14 500.26 ms, a chunk 100.8 and 420.7 ms. The merge is built in GDScript, so its cost per chunk is dearer than one built in the extension would be; what it saves is 0.2 to 0.4 ms of an idle frame against D14 ([#203]) | `measure_city.gd` at `b497bab`, `--draw merged`, since removed |
| D16 | D4 again | Direct3D 12: 0.54 ms a frame with grass, 0.51 without, the viewport's GPU time, divided by one frame too few as in E58, 0.343 and 0.337 ms; Vulkan: 0.84 and 0.73 ms, the GPU 0.354 and 0.342 ms; 12 800 blades drawn | `render_ground.gd` |
| D17 | E65 on Forward+: the hills preset's grass at eye level at 24 blades a column, its GPU time a frame as the difference with and without it over four rounds | radius 2 with every blade, 16 896 primitives: -0.030 ms (Direct3D 12, -0.045 to 0.001) and -0.044 ms (Vulkan, -0.049 to -0.037), the frame without it 1.058 and 1.121 ms; radius 3 thinning, 12 864 primitives: -0.042 and -0.050 ms; radius 4 thinning, 14 976 primitives: -0.047 and -0.051 ms. On this GPU the grass costs less than the rounds vary at every radius, and radius 3 or 4 thinning no more than radius 2 with every blade ([#386]) | `measure_grass.gd` |
| D18 | E67 on Forward+: the hills preset's far ground with the ground material | oblique: 1.804 ms a frame on the GPU (Direct3D 12) and 1.843 (Vulkan), 582 362 primitives over 1 156 far chunks; from the top: 1.613 and 1.651 ms, 661 984 primitives. At the near ground's edge, seen from the top, the near ground's median luminance 0.380 and the far ground's 0.419, over 800 points each | `measure_far.gd` |
| D19 | D5 and D6 again | the levels of detail and the far ground as in D5 and D6, no gap pixel on either API; the coarse height 55 774 chunks a second (Direct3D 12) and 60 980 (Vulkan), the far ground 56 410 and 62 795 | `render_lods.gd`, `render_far.gd` |
| D20 | D7 again | 0.6 s to both villages' towns on the first run; 0.5 and 0.6 s on the second | `examples/history/check.gd` |
| D21 | D8 again | a volume chunk 3.53 to 3.70 ms on the stages' thread, 5.67 ms at most, a surface 0.288 to 0.292 ms on Godot's; during the walk the node's own time per frame p50 0.014 ms, p99 0.066 to 0.080 ms, at most 3.49 to 3.52 ms; the slowest frame 4.75 to 5.59 ms, a body 3.35 to 3.65 ms. P1's bars hold | `measure_volume.gd` |
| D22 | L33's islands preview, a parameter changed five times, as the preset stands at `b497bab` with its erosion stages | first preview 67.09 ms; `trees` median 0.82 ms; `roughness` and `land` median 66.67 and 69.93 ms, at most 71.98 ms, of which `eroded` over 64 chunks 33.6 to 35.5 ms. Under P6's 200 ms | `tests/interactive_edit.rs` |
| D23 | L34's part of the continent | a town of each of the eight cultures in 40.0 s; the costliest stages in seconds `rock` 111.3, `uplift` 29.2, `terrain` 25.0, `eroded` 23.4, `ridges` 18.7, `height` 10.9, `biome` 10.8 | `wfc-devtools/tests/continent.rs`, ignored tests, one thread |
| D24 | L45's whole continent baked from `continent.tscn` through the node's world run, headless, from an empty directory | 708.1 s (driver 591.86) and 723.1 s (610.88), 65 536 chunks; the most the process held, its peak working set, 2 914 MB and 1 484 MB. Over M1's 10 minutes ([#319]). Why the two peaks differ by half is not known: Windows trims a working set under memory pressure, and other programs differed between the runs | `measure_world_run.gd` |
| D25 | L50's playback of D24's directory at 1080p on Forward+, its far ground out to about 2 km | Vulkan (591.86): walking p50 1.17, p99 1.63, slowest 6.60 ms; flying p50 1.19, p99 1.76, slowest 267.13 ms; at most 1 733 MB held. Direct3D 12 (610.88): walking p50 0.90, p99 1.64, slowest 7.41 ms; flying p50 0.91, p99 1.62, slowest 1 123.65 ms; at most 1 449 MB. No stage ran. On 591.86 Direct3D 12 drew no first view within 300 s. Flying misses M1's slowest frame of 16.7 ms on both APIs ([#442]) | `measure_playback.gd` |
| D26 | L49's new world from nothing, headless | until the run started, the node's start and the history with it, 3.1 s; the whole world 645.8 s with 38 settlements, at most 2 966 MB held. Over M2's 10 minutes | `examples/new_world/measure.gd` |
| D27 | E55's walk of the small city preset at 4.2 m/s on Forward+, with the node's own time | Vulkan: p50 1.23, p99 1.85, slowest 8.40 ms, the node p50 0.18, p99 0.42 and at most 6.23 ms; Direct3D 12: p50 1.15, p99 1.57, slowest 9.96 ms, the node p50 0.18, p99 0.37 and at most 7.83 ms. P1's 2 ms at the 99th percentile holds for the node on both APIs ([#307]) | `measure_city_preset.gd` |
| D28 | D11 again | bit for bit as recorded on Linux | `tests/golden_stages.rs` |

The third run (2026-12-31, at `6b7e98fb`, every part on both APIs, one run) kept that protocol on
Windows 11 Home 10.0.26300, NVIDIA driver 32.0.16.2124 (621.24) and Godot 4.8, with Firefox, Discord,
Spotify, Steam and the Claude app open and the GPU 10 to 15 % busy before it started. The PC was used
briefly around 15:50, during the volume runs. Its windowed runs drew 1920 by 1061 pixels again. Every
part passed except `render_far.gd`, on both APIs (D36). The results, with every
log and the pictures, are in [desktop-runs/2026-12-31](desktop-runs/2026-12-31/).

| ID | What | Result | Source |
|---|---|---|---|
| D29 | D12 again | idle p50 2.11 to 2.16 ms, p99 2.53 to 3.05 ms. Streaming at 4.2 m/s, shared: p50 2.17, p99 3.01, slowest 6.64 ms; own: p50 2.12, p99 2.91, slowest 6.22 ms. At 30 m/s, shared: p50 2.21, p99 4.21, slowest 8.41 ms; own: p50 2.30, p99 4.31, slowest 7.40 ms. Shared with batches of 16: p50 2.19, p99 4.11, slowest 7.95 ms; of 4: p50 2.19, p99 4.02, slowest 7.47 ms. The devices and the batches differ as little as in D1 and D12 ([#39]) | as D1 |
| D30 | D13 again | idle p50 3.31 to 4.16 ms, p99 12.83 to 24.91 ms, slowest 31.00 to 131.58 ms. Streaming at 4.2 m/s, shared: p50 3.52, p99 26.57, slowest 151.31 ms, and only 34 chunks streamed against 112 on Vulkan; own: p50 4.68, p99 7.50, slowest 27.93 ms, 112 chunks. At 30 m/s, shared: p50 2.91, p99 9.88, slowest 36.28 ms, 261 chunks against 748 on Vulkan; own: p50 4.05, p99 25.10, slowest 710.56 ms, 748 chunks; batches of 16: p50 2.81, p99 6.63, slowest 31.61 ms, 200 chunks; of 4: p50 2.79, p99 5.75, slowest 94.74 ms, 202 chunks. Idle is slow again ([#318]). From a run's first log line to the last timestamped one, printed as it begins to render, 391.7 to 396.7 s, as in D13's runs (392.0 to 396.9 s), against 0.2 to 0.4 s in D29's ([#566]) | as D2 |
| D31 | About what D29 and D30 draw, by wgpu alone | Vulkan: p50 0.13, p99 0.41, slowest 2.57 ms; Direct3D 12: p50 0.13, p99 0.29, slowest 2.42 ms. Without Bevy the two APIs pace a frame alike ([#318]) | `wgpu_frame_times.rs` |
| D32 | D14 again, evicting a chunk beyond the view | Vulkan: idle p50 2.97 to 2.99, p99 4.22 to 4.31 ms; at 4.2 m/s p50 2.73, p99 4.20, slowest 21.58 ms, the node p99 0.03 and at most 3.45 ms, a chunk drawn in 0.240 ms at the median and 0.540 at most; at 30 m/s p50 2.88, p99 13.00, slowest 47.01 ms, the node p99 2.08 and at most 6.61 ms, a chunk 0.303 and 0.595 ms. Direct3D 12: idle p50 2.85 to 2.87, p99 4.03 to 4.11 ms; at 4.2 m/s p50 2.65, p99 3.86, slowest 20.00 ms, the node at most 4.26 ms, a chunk 0.406 and 0.701 ms; at 30 m/s p50 2.73, p99 13.14, slowest 33.42 ms, the node p99 3.21 and at most 8.99 ms, a chunk 0.449 and 2.939 ms | `measure_city.gd` |
| D33 | D16 again | Direct3D 12: 0.57 ms a frame with grass, 0.43 without, the viewport's GPU time 0.331 and 0.312 ms; Vulkan: 0.73 and 0.66 ms, the GPU 0.337 and 0.323 ms; 12 800 blades drawn | `render_ground.gd` |
| D34 | D17 again | radius 2 with every blade, 16 896 primitives: -0.044 ms (Direct3D 12, -0.047 to -0.040) and -0.122 ms (Vulkan, -0.205 to -0.039); radius 3 thinning, 12 864 primitives: -0.055 and -0.116 ms; radius 4 thinning, 14 976 primitives: -0.045 and -0.085 ms. The grass still costs less than the rounds vary. The frame without it takes 2.28 to 2.46 ms, twice D17's 1.06 to 1.17 | `measure_grass.gd` |
| D35 | D18 again | oblique: 2.769 ms a frame on the GPU (Direct3D 12) and 2.953 (Vulkan), 1 623 606 primitives over 1 024 far chunks; from the top: 2.135 and 2.186 ms, 1 085 710 primitives. The near ground's median luminance at its edge 0.384 and the far ground's 0.419, over 800 points each | `measure_far.gd` |
| D36 | D19 again | the levels of detail as in D5. The far ground fails: one gap pixel in view 0 on both APIs, where D6 and D19 found none, with 9 676, 4 829 and 9 732 primitives in the three views ([#567]). The coarse height 65 747 chunks a second (Direct3D 12) and 67 382 (Vulkan), the far ground 67 829 and 66 502 | `render_lods.gd`, `render_far.gd` |
| D37 | D20 again | 0.7 s to the standing and 0.8 s to the burned village's town on the first run; 0.7 s to both on the second | `examples/history/check.gd` |
| D38 | D21 again | a volume chunk 3.52 to 3.61 ms on the stages' thread, 4.64 ms at most, a surface 0.253 to 0.268 ms on Godot's; during the walk the node's own time per frame p50 0.014 to 0.015 ms, p99 0.055 to 0.117 ms, at most 3.47 to 3.52 ms; the slowest frame 4.62 to 4.85 ms, a body 3.31 to 3.39 ms. P1's bars hold | `measure_volume.gd` |
| D39 | D22 again | first preview 72.80 ms; `trees` median 0.82 ms; `roughness` and `land` median 72.54 and 76.10 ms, at most 78.17 ms, of which `eroded` over 64 chunks 38.2 to 40.5 ms. Under P6's 200 ms | `tests/interactive_edit.rs` |
| D40 | D23 again, and D10's whole continent on every core | a town of each of the eight cultures in 41.7 s, 64 chunks of ground in 52.9 s. The whole run 496 s, 65 536 entries, 0.59 GB, its costliest stages in seconds summed over the threads `rock` 215.4, `uplift` 56.9, `terrain` 43.0, `eroded` 39.8, `ridges` 28.0, `biome` 21.3, `height` 19.3 | `wfc-devtools/tests/continent.rs`, ignored tests |
| D41 | D24's bake again | 638.7 s, 65 536 chunks, at most 3 380 MB held. Still over M1's 10 minutes in this run, where the development machine takes 348 to 413 s (E90) ([#319]) | `measure_world_run.gd` |
| D42 | D25's playback again, of D41's directory | Vulkan: walking p50 1.12, p99 1.75, slowest 7.78 ms; flying p50 1.19, p99 1.90, slowest 278.44 ms; at most 1 834 MB held. Direct3D 12: walking p50 0.82, p99 1.42, slowest 10.37 ms; flying p50 0.90, p99 1.56, slowest 388.15 ms; at most 1 570 MB. In the slowest flying frames the node's own time was 3.24 and 3.01 ms. No stage ran. Flying still misses M1's slowest frame of 16.7 ms on both APIs ([#442]) | `measure_playback.gd` |
| D43 | D26 again | until the run started, the node's start and the history with it, 2.3 s, the history 2.1 of it; the whole world 595.4 s with 39 settlements, at most 3 334 MB held. Under M2's 10 minutes in this run | `examples/new_world/measure.gd` |
| D44 | D27 again | Vulkan: p50 1.17, p99 1.65, slowest 9.58 ms, the node p50 0.19, p99 0.37 and at most 7.52 ms; Direct3D 12: p50 1.19, p99 1.58, slowest 12.05 ms, the node p50 0.20, p99 0.38 and at most 9.60 ms. P1's 2 ms at the 99th percentile holds for the node on both APIs | `measure_city_preset.gd` |
| D45 | E76's flight over the hills preset, 60 m up at 30 m/s, its far ground out to 2 km | Vulkan: p50 2.98, p99 5.19, slowest 7.76 ms, the node p99 3.76 and at most 5.41 ms; Direct3D 12: p50 2.73, p99 5.74, slowest 11.28 ms, the node p99 4.09 and at most 8.52 ms; 159 near and 30 far height chunks a second on both | `measure_view.gd` |
| D46 | E79's preview on Forward+, each parameter changed five times | alone: a changed `land` or `roughness` shown in 191 ms at the median and 192 at most, `trees` in 8.2 to 8.4, under P6's 200 ms. With the far ground: 637 ms at the median and 642 at most on Vulkan, 646 and 650 on Direct3D 12. The same on both APIs otherwise ([#562]) | `measure_preview.gd` |
| D47 | E74's time into a new world, with no kernels cached and with them; one run of the pair | playable in 1.18 s both times, the town in 0.88 and 0.89 s. Under P3's 5 s | `measure_first_play.gd` |
| D48 | E99's exports with and without the shader baker, three runs of each, alternating, on Vulkan, which is what the exports drew with here | the first frame 27.0 to 28.7 ms baked, 24.5 and 26.1 unbaked, the slowest 74.4 to 83.0 and 73.1 to 82.4, besides the very first run, unbaked, at 129.9 and 1 569.9. The first 120 frames take 0.53 s and the ground 0.83 to 0.84 s either way. The baker saves nothing these runs can tell, as in E99 ([#277]) | `first_frames.gd` |
| D49 | D28 again | bit for bit as recorded on Linux | `tests/golden_stages.rs` |

## Open questions

Measurements the current code still waits for.

- **What the numbers are on another vendor's GPU.** Both machines measured, the desktop (D1 to D49)
  and the development machine (E90 to E102), have NVIDIA's
  ([#39](https://github.com/AntonTegnelov/wave_forge/issues/39)).
- **Whether Godot should generate on its own `RenderingDevice`** instead of a device of its own. The
  development machine could measure it now, but there is no such backend to measure
  ([engine-integration.md](../architecture/engine-integration.md#godot-the-solver-stays-on-its-own-device)).
- **What the single frames of seconds are** that some runs meet outside the node: 2.8 s in one playback
  of seven (E92), 5.8 s in one city flight of three (E98), and 2.5 s in one city walk whose frames were
  also traced. None has been met twice in a row, and nothing in the node or the solver ran for as long.
- **What a kernel step's floor consists of.** At one chunk, µs per step fits about 11 µs plus
  0.85 µs per cell an invocation owns (K10), and the slowest chunk's step cost stays flat from 1 to
  64 chunks (K11), which rules out barriers as the main cost. The 11 µs is a fit to five points on
  one stack, not a measurement of what it is.
- **How much of the kernel's lead over the CPU is real.** The CPU reference is deliberately naive:
  it scans the whole chunk per collapse, clones the grid per collapse and thrashes under its undo on
  3 of 256 seeds (K20). An incremental selection and checkpoint undo would plausibly cut its time
  several fold, so the kernel's 3.3× over 24 threads (K20) is an upper bound on the GPU's advantage.
- **What a Prior computed upstream does to the solve.** Filtering domains before solving (driven
  WFC) removes collapses the kernel would otherwise pay for, and Rules stages are meant to compute
  such Priors ([stages.md](../architecture/stages.md)). Neither the speed-up nor the cost in quality
  has been measured.
- **Whether the city can be streaming-clean.** 181 repairs over 1 772 chunks (L27): about one chunk
  in ten needs a repair, which rewrites its neighbours. A module set that is sub-complete in N-WFC's
  sense would need none; whether the city's can be made so is untried.
- **Whether connectivity can be enforced across chunks.** A global constraint was only ever measured
  on the deleted solver (P5), and a block scheme cannot express a constraint larger than a block.
  Per-chunk connectivity with boundary contracts might compose; nothing has been tried
  ([constraints.md](../architecture/constraints.md)).
- **The 12.2 ms Godot frame** (E19). It has not recurred in the runs since the breakdown (E20)
  exists to explain it.

[#11]: https://github.com/AntonTegnelov/wave_forge/pull/11
[#17]: https://github.com/AntonTegnelov/wave_forge/pull/17
[#18]: https://github.com/AntonTegnelov/wave_forge/pull/18
[#21]: https://github.com/AntonTegnelov/wave_forge/pull/21
[#22]: https://github.com/AntonTegnelov/wave_forge/pull/22
[#23]: https://github.com/AntonTegnelov/wave_forge/pull/23
[#24]: https://github.com/AntonTegnelov/wave_forge/pull/24
[#25]: https://github.com/AntonTegnelov/wave_forge/pull/25
[#26]: https://github.com/AntonTegnelov/wave_forge/pull/26
[#27]: https://github.com/AntonTegnelov/wave_forge/pull/27
[#37]: https://github.com/AntonTegnelov/wave_forge/pull/37
[#50]: https://github.com/AntonTegnelov/wave_forge/pull/50
[#51]: https://github.com/AntonTegnelov/wave_forge/pull/51
[#52]: https://github.com/AntonTegnelov/wave_forge/pull/52
[#54]: https://github.com/AntonTegnelov/wave_forge/pull/54
[#55]: https://github.com/AntonTegnelov/wave_forge/pull/55
[#57]: https://github.com/AntonTegnelov/wave_forge/pull/57
[#58]: https://github.com/AntonTegnelov/wave_forge/pull/58
[#59]: https://github.com/AntonTegnelov/wave_forge/pull/59
[#61]: https://github.com/AntonTegnelov/wave_forge/pull/61
[#62]: https://github.com/AntonTegnelov/wave_forge/pull/62
[#75]: https://github.com/AntonTegnelov/wave_forge/pull/75
[#77]: https://github.com/AntonTegnelov/wave_forge/pull/77
[#78]: https://github.com/AntonTegnelov/wave_forge/pull/78
[#79]: https://github.com/AntonTegnelov/wave_forge/pull/79
[#82]: https://github.com/AntonTegnelov/wave_forge/pull/82
[#85]: https://github.com/AntonTegnelov/wave_forge/pull/85
[#87]: https://github.com/AntonTegnelov/wave_forge/issues/87
[#88]: https://github.com/AntonTegnelov/wave_forge/issues/88
[#91]: https://github.com/AntonTegnelov/wave_forge/issues/91
[#108]: https://github.com/AntonTegnelov/wave_forge/issues/108
[#111]: https://github.com/AntonTegnelov/wave_forge/issues/111
[#100]: https://github.com/AntonTegnelov/wave_forge/issues/100
[#118]: https://github.com/AntonTegnelov/wave_forge/issues/118
[#126]: https://github.com/AntonTegnelov/wave_forge/issues/126
[#146]: https://github.com/AntonTegnelov/wave_forge/issues/146
[#157]: https://github.com/AntonTegnelov/wave_forge/issues/157
[#44]: https://github.com/AntonTegnelov/wave_forge/issues/44
[#46]: https://github.com/AntonTegnelov/wave_forge/issues/46
[#47]: https://github.com/AntonTegnelov/wave_forge/issues/47
[#188]: https://github.com/AntonTegnelov/wave_forge/issues/188
[#183]: https://github.com/AntonTegnelov/wave_forge/issues/183
[#71]: https://github.com/AntonTegnelov/wave_forge/issues/71
[#218]: https://github.com/AntonTegnelov/wave_forge/issues/218
[#224]: https://github.com/AntonTegnelov/wave_forge/issues/224
[#48]: https://github.com/AntonTegnelov/wave_forge/issues/48
[#247]: https://github.com/AntonTegnelov/wave_forge/issues/247
[#263]: https://github.com/AntonTegnelov/wave_forge/pull/263
[#265]: https://github.com/AntonTegnelov/wave_forge/issues/265
[#307]: https://github.com/AntonTegnelov/wave_forge/issues/307
[#318]: https://github.com/AntonTegnelov/wave_forge/issues/318
[#319]: https://github.com/AntonTegnelov/wave_forge/issues/319
[#322]: https://github.com/AntonTegnelov/wave_forge/issues/322
[#325]: https://github.com/AntonTegnelov/wave_forge/issues/325
[#327]: https://github.com/AntonTegnelov/wave_forge/issues/327
[#329]: https://github.com/AntonTegnelov/wave_forge/issues/329
[#347]: https://github.com/AntonTegnelov/wave_forge/issues/347
[#335]: https://github.com/AntonTegnelov/wave_forge/issues/335
[#367]: https://github.com/AntonTegnelov/wave_forge/issues/367
[#375]: https://github.com/AntonTegnelov/wave_forge/issues/375
[#361]: https://github.com/AntonTegnelov/wave_forge/issues/361
[#360]: https://github.com/AntonTegnelov/wave_forge/issues/360
[#376]: https://github.com/AntonTegnelov/wave_forge/issues/376
[#377]: https://github.com/AntonTegnelov/wave_forge/issues/377
[#393]: https://github.com/AntonTegnelov/wave_forge/issues/393
[#323]: https://github.com/AntonTegnelov/wave_forge/issues/323
[#399]: https://github.com/AntonTegnelov/wave_forge/issues/399
[#363]: https://github.com/AntonTegnelov/wave_forge/issues/363
[#420]: https://github.com/AntonTegnelov/wave_forge/issues/420
[#427]: https://github.com/AntonTegnelov/wave_forge/issues/427
[#362]: https://github.com/AntonTegnelov/wave_forge/issues/362
[#39]: https://github.com/AntonTegnelov/wave_forge/issues/39
[#203]: https://github.com/AntonTegnelov/wave_forge/issues/203
[#386]: https://github.com/AntonTegnelov/wave_forge/issues/386
[#442]: https://github.com/AntonTegnelov/wave_forge/issues/442
[#266]: https://github.com/AntonTegnelov/wave_forge/issues/266
[#315]: https://github.com/AntonTegnelov/wave_forge/issues/315
[#259]: https://github.com/AntonTegnelov/wave_forge/issues/259
[#444]: https://github.com/AntonTegnelov/wave_forge/pull/444
[#450]: https://github.com/AntonTegnelov/wave_forge/pull/450
[#473]: https://github.com/AntonTegnelov/wave_forge/issues/473
[#487]: https://github.com/AntonTegnelov/wave_forge/issues/487
[#535]: https://github.com/AntonTegnelov/wave_forge/issues/535
[#536]: https://github.com/AntonTegnelov/wave_forge/issues/536
[#545]: https://github.com/AntonTegnelov/wave_forge/issues/545
[#490]: https://github.com/AntonTegnelov/wave_forge/issues/490
[#534]: https://github.com/AntonTegnelov/wave_forge/issues/534
[#514]: https://github.com/AntonTegnelov/wave_forge/issues/514
[#277]: https://github.com/AntonTegnelov/wave_forge/issues/277
[#561]: https://github.com/AntonTegnelov/wave_forge/issues/561
[#562]: https://github.com/AntonTegnelov/wave_forge/issues/562
[#563]: https://github.com/AntonTegnelov/wave_forge/issues/563
[#566]: https://github.com/AntonTegnelov/wave_forge/issues/566
[#567]: https://github.com/AntonTegnelov/wave_forge/issues/567
