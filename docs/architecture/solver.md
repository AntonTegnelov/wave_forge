# The solver

How one region is solved: the model the solver works on, the block kernel that solves a batch of
regions in one GPU submission, and the seams around it. How regions become a streamed world is in
[world.md](world.md). The numbers each decision rests on are in
[measurements.md](../research/measurements.md), and the story of the solver this one replaced is in
[per-collapse-solver.md](../research/per-collapse-solver.md).

## The model

### Topology

The model is a cubic lattice with six directions, and 2D is a world one cell deep. Rules are
expressed per direction.

This is not free: a one-deep world still carries the two vertical directions, so a rule set for a
2D tile set has to say something about them. There is no topology abstraction, and axis names in
rule files are fixed to `±x/±y/±z`; hexagonal or irregular grids wait for a game that needs one
([roadmap.md](../plan/roadmap.md#deferred)).

### Tiles and compiled rules

Rule files come in two forms, and one loader (`wfc_rules::loader::parse_rule_file`) tells them
apart. A **tile set** lists tiles with weights and every allowed adjacency by name; it suits a
handful of tiles and has no rotations. A **module set** describes each module by the connectors on
its six faces, and rotated variants, adjacency and weights are derived (`wfc_rules::modules`); the
city (`examples/city.ron`) is written this way. A module set can also be built in Rust.

Before solving, rules are **compiled** into a dense form: `RuleTable` holds, for each direction and
tile, a bitmask of compatible neighbour tiles. Propagation needs "which neighbour tiles does *any*
of my remaining tiles allow in this direction?", which is then a union of precomputed masks:
branch-free, and suited to both SIMD and a GPU. Named, symmetric rules exist for authors; the hot
path never sees them.

Weights are **quantised to integers** when a `Ruleset` is built (at most 65535, and at least 1 for
any positive weight). A choice is `hash % total` followed by a walk over the weights. A float walk
would not be reproducible across devices: drivers may fuse a multiply and an add, which changes the
last bit, and one bit is enough to pick another tile and send a region down another path.

### Possibility storage

A cell's remaining tiles are a bitmask. `Domains` holds every cell's mask in **one contiguous
`Vec<u32>`** (cells × words per cell), in the layout the shader reads, so a batch is uploaded and
read back without repacking. One array is cache-friendly, suits SIMD and crosses to the device as
it is; per-cell allocations would mean pointer chasing and a pack step on every transfer.

`TileMask` is the value type for one cell's mask, eight words wide (256 tiles) so it needs no
allocation. Hot code works on the words of `Domains` instead, because the city's 81 tiles need
three of those eight words and touching the other five costs more than the propagation.

### The prior

A cell's starting mask comes from a `Prior`: a mask per layer, a ban per world face, and overrides
for single cells. That is how "street level only on the bottom layer" or "no path pointing out of
the world" is said without the solver knowing what a street is, and it is the door through which
other stages drive WFC ([stages.md](stages.md)).

### Seeds and hashing

Every choice is a **stateless hash**: `pcg3d` over the world seed mixed with the region's id, the
number of contradictions the solve has met so far, and where the solve has got to (the round, and
the cell). The id is a hash of the chunk's coordinate, not its index in a batch. No random state is
carried anywhere, on the host or on the device.

A region is solved by hundreds of invocations at once and restored from checkpoints, so any carried
random state would make the result depend on scheduling. A hash of where and when a choice is made
is the same whatever order the lanes run in, which is what lets the same request give the same world
on any backend and at any invocation count ([world.md](world.md#what-determinism-means-here)).
Salting with the contradiction count is what makes a retried round choose differently.

## The block kernel

One workgroup solves one region, and a dispatch solves a batch of equally shaped regions. The
region's domains stay in workgroup memory for the whole solve, so propagation, selection, collapse
and recovery never leave the device. The host builds starting domains, dispatches once, and reads
results back once.

### The algorithm

A region is solved by repeating four steps until every cell is decided or the budget runs out.

1. **Propagate** as a *gather* sweep: every invocation recomputes its own cells' masks from their
   six neighbours, until a sweep changes nothing. A change bumps an epoch counter, so a sweep that
   finds no change ends the fixpoint.
2. **Select** every *local minimum* of the possibility count within a Chebyshev radius. A cell's
   key is its count with its index in the low bits, so ties go to the lowest cell index. Two local
   minima are always more than the radius apart, and the global minimum is always one.
3. **Collapse** each selected cell to one tile by the integer weight walk, each with its own hash.
4. **Recover** from a contradiction by restoring a checkpoint from a ring buffer, doubling how far
   back it goes when the same round fails again, and restarting the region with a fresh attempt
   when the ring cannot reach far enough.

**Why gather rather than scatter:** a scatter update writes a neighbour's mask, so two invocations
can lose each other's restriction, and making that safe means an atomic on every word. A gather
writes only the invocation's own cells, so a sweep is race-free by construction and needs one
barrier per sweep.

**Why local minima rather than the global one:** a global minimum means one collapse per round, and
a round's sweeps are the expensive part. Collapsing every local minimum keeps the workgroup busy,
and it pays only because recovery is cheap: with restart-only recovery a radius of 1 made 73 of 256
chunks fail, and with checkpoint undo the same radius is the fastest setting and none fail.

**Why the plain count rather than Shannon entropy:** the count is what the kernel already has, and
the measured difference did not justify the extra work. The tie-break is fixed by cell index rather
than scan order within a lane, so it does not depend on how cells are spread over invocations.

### Contradictions

A contradiction is normal for WFC, not an exceptional error. Inside the kernel it is recovered from
as above. When the recovery budget runs out, the region comes back with a **status** rather than an
error:

- `Exhausted`: attempts used up;
- `StepCap`: the hard step limit, which exists so a shader cannot hang a device. It counts steps of
  work, every workgroup step but a sweep that leaves propagation still moving: how many sweeps a
  fixpoint takes depends on the order the lanes ran in, so a budget counting them would cap a region
  on one device and solve it on another, and a repair portfolio would keep a different seed;
- `BorderContradiction`: propagating the starting domains alone empties a cell, so no arrangement
  satisfies the borders;
- `Superseded`: in a portfolio of seeds, a lower seed solved first, so this one stopped.

A game cannot show a dialog because a chunk failed. A status says which region and why, and the
world decides what to do: it repairs the chunk ([world.md](world.md#repairs)).

### Where each step runs

Measurement settled it ([#7](https://github.com/AntonTegnelov/wave_forge/issues/7)): **everything
runs on the device, in one submission per batch.** In the order the measurements forced it:

- A per-collapse loop is dominated by what surrounds each collapse, not by the collapse. Every
  round-trip drained the queue and copied the grid. With the whole region in workgroup memory there
  is no round-trip to pay for.
- Per-step cost tracks per-cell sweep work, not the number of barriers, so a kernel that sweeps a
  whole region per step is not wasteful.
- A batch lasts as long as its slowest region, so many regions per batch is what makes the device
  pay off.

**Beside an engine that draws on a device of its own, a batch is split into many short dispatches**
(`SolverConfig::beside_rendering`, which Godot's nodes use). A GPU does not draw in the middle of a
dispatch: a batch solved in one held a Godot frame up for as long as the batch took, up to 40 ms
([measurements.md](../research/measurements.md) E104). So a region that has taken
`SolverConfig::slice_steps` steps in a dispatch pauses, and the next of the batch's
`SolverConfig::slices` dispatches carries on. It pauses only at a fixpoint, before it chooses, where
its domains are already the newest entry of its checkpoint ring: what remains to keep is a few
counters, and resuming is the restore that undo does. The result and the work counted are the same
however a batch is split. All the dispatches are recorded in one submission, so the host hears once,
and a region that is done costs the remaining ones next to nothing. The last dispatch has no limit
of its own, and the budget of steps still caps every region.
Splitting makes a batch a third to three quarters slower, since each dispatch waits for its slowest
region, so it is not the default: a bake or a test draws nothing, and on a device the engine shares,
as Bevy's, one queue runs the whole batch before the frame behind it either way.

The CPU reference solver (`wfc_core::reference`) stays, behind a feature, as the fixpoint oracle and
the yardstick GPU numbers are printed against. It is not a fallback
([vision.md](../product/vision.md#non-goals)).

## Dispatch and the seams

### The solver seam

```rust
pub trait Solver {
    fn max_batch(&self) -> u32;
    fn accepts(&self, region: RegionShape) -> bool;
    fn start(&mut self, batch: RegionBatch) -> Result<JobId, SolverError>;
    fn poll(&mut self, job: JobId) -> Result<Option<BatchResult>, SolverError>;
    fn wait(&mut self, job: JobId) -> Result<BatchResult, SolverError>;
}
```

A batch of equally shaped regions goes in with their starting domains, ids, seeds and an optional
budget; per region, a status, statistics and the domains come back. A batch can be a **portfolio**:
one problem with different seeds, where a region stops once a lower one has solved.

The seam is job-based rather than async because the work is one submission, and what differs between
engines is only where the waiting happens ([overview.md](overview.md#threads)). `accepts` exists
because a region's workgroup memory is a hard device limit, so the world can ask before it builds a
batch that would be refused.

### Hot paths are generic

`BlockSolver<B: ComputeBackend>` and `WorldGenerator<S: Solver>` are generic, and the kernel is
specialised per region shape and word count by substituting constants into its WGSL. There is no
`dyn` on any path that runs per cell, per step or per batch.

The specialisation is not cosmetic. The same kernel with its mask words in a loop instead of written
out is 2.5× slower, because a mask indexed by a loop variable lands in scratch memory where one
written out stays in registers.

### The backend seam

`ComputeBackend` is everything the kernel needs from a device: limits, a pipeline from WGSL text,
buffers, writes, a dispatch with its readbacks, and either polling or waiting on a submission.
`can_poll` is part of it because some devices cannot be asked whether they are done without
blocking.

`WgpuBackend::from_env` builds a device of its own; `WgpuBackend::from_device` takes one an engine
already owns, which is how the Bevy plugin shares Bevy's. Sharing requires the plugin and the engine
to agree on a wgpu version, which is why `wave_forge_bevy` tracks the Bevy release that uses the
library's. Which adapters the dev container and CI use is in
[environment.md](../guides/environment.md).

## GPU specifics

- **wgpu** is the GPU layer because it is the only mature Rust option that covers Vulkan, Metal,
  DirectX 12 and WebGPU from one code base, which shipping inside Godot and Bevy on every desktop
  platform requires.
- **The shader is embedded in the binary** with `include_str!`, never read from disk at run time,
  because the library ships inside a game where the source tree does not exist. Shape constants and
  the mask helpers are substituted into that text per specialisation, which is also what a SPIR-V
  backend needs, since naga bakes overrides into a module per shape anyway.
- **Workgroup memory is the binding limit.** A region's domains, its selection scratch and its
  epochs must fit the device's per-workgroup allowance (32 KiB on the reference devices), so the
  solver refuses a shape that does not fit and names the numbers. The city's 81 tiles in an 8×8×8
  chunk with a halo of 3 need 38 288 B, so a repair's halo stops at 2 there. The kernel also copies
  the rule table into workgroup memory, where propagation reads it about a quarter faster, and
  reads it from its storage buffer instead when the region does not fit beside the copy
  (`SolverConfig::shared_rules`, [measurements.md](../research/measurements.md) K37): a culture of
  the maximal preset, 135 tiles, fits an 8×8×6 chunk with a halo of 1 only that way (K36). Bigger
  chunks still would need domains in a storage buffer, which nothing needs yet.
- **A dispatch is capped in steps.** A shader that does not terminate takes the display driver with
  it (Windows resets a device after about two seconds), so a region has a hard budget of steps of
  work and reports `StepCap` rather than running on. The city's regions sweep under four steps a
  step of work ([measurements.md](../research/measurements.md) L62), and one that sweeps eight times
  its budget without settling fails its batch as a solver error, since the rules cannot cause it.
- **Kernels are compiled once per region shape, ahead of time where possible, and cached across
  runs.** One pipeline takes seconds to compile on some drivers, which would otherwise look like a
  seconds-long solve. A pipeline depends on the region shape alone, so every batch size of one
  shape shares it; `BlockSolver::warm` compiles a list of shapes up front, the pipelines of
  different shapes at once, each on a thread of its own; and `WgpuBackend::cache_pipelines_in`
  keeps compiled pipelines in a file named for the adapter (its vendor and device), which roughly
  halves a later start's compile on the dev container's stack ([measurements.md](../research/measurements.md) E32
  to E34, E41). A driver is meant to refuse a cache an older version of it wrote; dozen did not
  when the host's Direct3D 12 driver was updated under it, and failed on the stale pipelines as out
  of memory, losing the device. Such a failure is reported as `BackendError::StaleCache` and deletes
  the file, so the next start compiles afresh, rather than crashing the process on every start. On
  Direct3D 12 the kernel is compiled by DXC, linked into Windows builds: FXC, the compiler Windows
  ships and wgpu falls back to, takes 83 to 133 s over one shape where DXC takes under a second
  (E103). A town compiles every kernel its world runs this way just before it is solved, on
  the stage runtime's town thread, so nothing else waits for it (E42). Compiling a pack's town
  kernels any earlier was measured and not taken (below).

## Alternatives that were measured or read and not taken

Each has its evidence in [measurements.md](../research/measurements.md) or
[per-collapse-solver.md](../research/per-collapse-solver.md).

- **A host loop that dispatches per collapse** (the original design): round-trips and grid copies
  dominated it, and no kernel speed-up could close the gap to a live budget. Deleted.
- **Scatter propagation with atomics:** correct, but it needs an atomic per word and a confirmation
  sweep; the gather sweep needs neither.
- **SAT or CDCL encodings of adjacency, and clause-sharing portfolios:** no competitive GPU
  implementation exists, and measured CPU ports were far slower than propagation with undo.
- **AC-4 support counters:** cells × 6 × tiles counters against a few words of bitset per cell, and
  they combine poorly with backtracking.
- **Compiling every town kernel a pack can need before its first town**
  ([#146](https://github.com/AntonTegnelov/wave_forge/issues/146)). A pack's Solve stages allow a
  known set of rule sets and site sizes, so the town solver could compile all their kernels from
  the moment the runtime is built. Measured on the dozen stack (E41, E42), it can only pay when the
  pack has one set of kernels. The history example, with two rule sets and towns one and two chunks
  wide (four sets of kernels, since an axis one chunk wide gets no halo), had its villages 17.6 and
  22.3 s after it asked for them instead of 5.0 and 5.9 s. Three reasons, each measured:
  - A rule set has one solver, and a compile cannot be interrupted, so a town asked for while a
    size it does not need is compiling waits for that whole compile, and then compiles its own.
  - Compiling everything at once does not remove the wait: compiles contend on this driver, so six
    pipelines at once take 8.5 s where one town's three take 8.0 s, and the town that needs two of
    the six gets them no sooner than by compiling its own.
  - There is little time to win before the first request. A town is asked for as soon as its site
    is known: the history example's first village arrives 5.0 s after the example asks for it, with
    a cached compile of about 3.7 s (E34), so its request reached the town thread about a second
    in. The compile itself is what is
    left, and the pipeline cache already brings the valley's first town to 3.9 to 4.0 s, inside
    P3's 5 s.

  Worth measuring again if a driver compiles pipelines in parallel without contending, or if a game
  asks for its first town long after start. A game with a loading screen can already compile ahead
  itself: `BlockSolver::warm` takes the shapes `WorldGenerator::kernel_shapes` lists for a town world,
  before the solver is handed to `WfcTowns`.
- **A low-priority GPU queue for the solver's own device**, through `VK_KHR_global_priority`, so the
  driver would prefer the engine's frame: on the development machine the streamed city's slowest
  frame was the same with it and without (E104). Priority decides which queue goes next, not when a
  running dispatch stops.
- **Nogood recording:** it helped the old solver on constraint-heavy rule sets, but the block kernel
  with checkpoint undo and a 32-seed repair portfolio places every chunk of the reference worlds
  without it.
- **Morton or other space-filling layouts:** the region lives in workgroup memory, where layout
  does not decide the cost.

## Open questions

- **Native numbers for the kernel's design.** The timings the kernel's shape was chosen from were
  taken through Mesa's dozen (Vulkan on Direct3D 12) or on lavapipe, and translation distorts
  dispatch and submission costs most. The solver's benchmarks pass on the development machine's
  native Vulkan, but the comparisons behind the choices (invocations per workgroup, selection
  radius, batch size) have not been repeated there.
- **A safe parallel-collapse radius.** Choices are not confluent, and no published algorithm says
  when two collapses cannot interact. A conservative bound for a specific rule set may exist; today
  the radius is a measured setting and undo absorbs the conflicts.
- **Sub-complete rule sets.** A rule set in which every partial arrangement extends would need no
  backtracking at all. Whether the city could be made one is a module-design question nobody has
  tried.
- **Per-cell cost as a curve.** Cost per step fits a floor plus a per-cell term on five points of one
  stack; what the floor is made of is unmeasured.
