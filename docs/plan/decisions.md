# Decisions

Choices the run made where the owner had not decided, newest last, each with the path not taken.
The owner delegated these on 2026-12-19 and reviews them once the queue in [todo.md](todo.md) is
empty; any can be changed then. Decisions the owner made are recorded in the documents that
own their topics.

## 2026-12-19: how CI covers Windows and macOS before a release (#461)

**Problem.** CI builds and tests on Ubuntu only, so a change that breaks the Windows or macOS build
of the extension would go unseen until a release is prepared.

**Choice: B.** A workflow on each push to `develop` builds the extension in release for Windows and
both macOS architectures and runs the non-GPU tests there, uploading nothing. It catches a platform
break on the merge that causes it, keeps pull requests as fast as they are, and stays clear of
distributing builds. It runs on no schedule, because GitHub runs scheduled workflows only from the
default branch, which only the owner updates. A manual release-build workflow (C) comes with the
release candidates, the last step of the queue.

**Not taken.** A, the same check on every pull request, would show a break on the pull request that
causes it, at the cost of slower pull requests and more jobs to keep green. D, nothing until the
release, would let platform breaks pile up.

## 2026-12-19: where G5's per-segment template WFC runs (#440)

**Problem.** G5 solves each segment of a zone with WFC from its own template, then joins the open
areas. Wave Forge's WFC runs only as towns, which are at least three layers deep, two chunks apart
and unreadable by other stages.

**Choice: B,** a 2D region WFC stage solved through the `TownSolver` seam on the GPU, its prior built
from a categories stage (a template per category), giving tiles and a field other stages read, with
templates learnt from images by the overlapping model. It is the general form stages.md already
plans ("WFC inside masks"), the only option where zones touch and the connect pass runs after the
WFC, and it serves G4's Wang tiles too.

**Not taken.** A, zones as towns, needs little new code but leaves a strip between zones, fake
layers and no WFC-then-connect order. C, hand-written module sets per segment, saves only the
learner, which is built already. D, deferring, leaves G5 unverified, and every story gates the
release.

## 2026-12-19: the godot-rust licence notice (#459)

**Problem.** The pull request with the notice of where godot-rust's MPL-2.0 source can be obtained
waited on the owner's reading of its wording.

**Choice:** merge it after checking it against `Cargo.lock`. It only states facts (crate names,
version, licence, where the source is) and ships nothing; the owner reads it before a release
([questions.md](questions.md)).

**Not taken:** keeping it open until the owner reads it, which holds a finished change out of
`develop` for no gain, since nothing is released before that reading.
