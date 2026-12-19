# TODO and run protocol

The queue of work and the rules for working it without stopping. An agent runs from the kickoff
prompt below, takes the tasks from the top, and keeps going until the definition of done holds.
The phases and why they come in this order are in [roadmap.md](roadmap.md); where things stand is in
[status.md](status.md); open questions are in [questions.md](questions.md) and every other choice
the run made is in [decisions.md](decisions.md). A finished task is deleted from this page in its own
pull request.

## Kickoff prompt

```text
You are building Wave Forge, a Rust library that generates game worlds on the GPU while a game runs,
with a Godot 4.8 extension and a Bevy plugin, from its plan, without stopping until it is finished.

The repository is https://github.com/AntonTegnelov/wave_forge, checked out wherever you are given it.
Start by reading every file in ~/.claude/rules/ if the machine has them, docs/README.md and the four
documents of its reading path (product/vision.md, architecture/overview.md, plan/status.md,
plan/roadmap.md), docs/product/user-stories.md, docs/guides/contributing.md, environment.md and
testing.md, and then docs/plan/todo.md, which is your queue and your run protocol. Follow its "How
to run" section exactly, beginning with "Before the first task".

Find out where you are running before anything else, as "Where the agent runs" says: a cloud
session or one of the owner's containers, with or without a GPU, Vulkan, Godot 4.8 and the GitHub
token. Record what you find, verify what this machine can verify, and list what waits for the
owner's machines. If environment.md describes a machine you are not on, correcting it is your task.

Work the tasks in docs/plan/todo.md from the top, one pull request each, through the full delivery
flow: a feature branch from develop, tests first, atomic verified commits, every format, lint and
test command clean with warnings as errors, the task deleted from the TODO and the stories'
statuses and story-coverage.md updated in the same pull request, a pull request to develop, green
CI, one claude-review judged once, a merge commit, the issues closed or commented by hand, the
branch cleaned up. Then take the next task at once. If you find a branch or pull request for the
first task already, an earlier run stopped inside it: continue it.

Never pause to ask the owner, and never wait for an answer. Wherever a rule or an issue says to ask
or tell the owner, take the decision you judge best and the owner would want, record it in
docs/plan/decisions.md with the path not taken, put it in docs/plan/questions.md if the owner should
look at it once the work is done, and continue. Read questions.md before every task and apply what
the owner has answered. When something can only be done on the owner's machines or by a person, never
skip it and never pretend it passed: list it under "For the owner" in questions.md, mark the story
"verified here, awaits the owner" once everything else passes, and continue. When a document turns
out wrong, fix it in the same pull request. When GitHub, CI, the network, the disk or a criterion
gets in the way, todo.md says what to do in "GitHub", "When CI cannot decide", "When the environment
gets in the way" and "When a criterion cannot be met as written". A checkpoint task checks the whole
so far for your own footing: merge its pull request and go straight on.

Never publish, release, tag, announce, share a build, promote develop to main, or upload anything to
crates.io or the Godot Asset Library: the project stays unannounced for now. Never copy anything of
the private game repositories into this one. Never create a repository; a new repository goes to
the owner as a question. Never grant yourself access: a missing credential, permission or
connection goes under "For the owner" and the run works on around it.

You are done when the definition of done in docs/plan/todo.md holds. Then rewrite
docs/plan/progress.md as the run's final summary, merge it, and stop.
```

## How to run

### Before the first task

1. Read [questions.md](questions.md) and apply every answer the owner has written there since the
   last run.
2. Find where you run ("Where the agent runs") and correct [environment.md](../guides/environment.md)
   if it describes another machine.
3. `git fetch` and look at open pull requests and branches. A branch or pull request for the first
   task means an earlier run stopped inside it: continue it rather than starting again.

### Each task

1. Read questions.md again. Read the issue the task names and the documents it touches.
2. Branch from `develop` in a worktree under `/root/work/.worktrees/wave_forge/` (or the cloud
   session's checkout).
3. Write the test that pins the contract first, then the change, committing each verified step and
   pushing after every commit or two.
4. Open a draft pull request to `develop` after the first push, naming its issues.
5. Run what [testing.md](../guides/testing.md) asks of every workspace the change touches: `cargo fmt
   --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`,
   and for Godot changes `wave_forge_godot/verify.sh release`.
6. In the same pull request: delete the task from this page, update the stories it moves (status,
   date, evidence), [story-coverage.md](story-coverage.md), [status.md](status.md) if it changes, and
   the reference page of what was built.
7. Mark it ready, wait for CI, then run `claude-review <number>` once and decide each finding once
   (fix, issue, or decline with a reason).
8. Merge with a merge commit, close the resolved issues by hand (a done-when item left open keeps
   the issue open, or is split into a new issue first), delete the branch locally and on `origin`.
9. Take the next task.

A task too large for one pull request is split here into the steps that are, before the first
step starts. Adjacent work found on the way becomes a new task in the right place in the queue, or an
issue, never part of the current pull request.

### Decisions

The owner has delegated every open decision to the run (2026-12-19): take the choice you judge best
and the owner would want, record it in [decisions.md](decisions.md) in the
[decision format](#decision-format), with the alternative not taken, and continue. Decisions the
owner already made (in the docs, issues or [roadmap.md](roadmap.md)) stand and are not reopened.
Once the queue is empty the owner reviews decisions.md and may change any of them.

#### Decision format

Each entry has the date, the issue, the problem in a sentence, the choice and why, and the path not
taken with what it would have given. A decision worth the owner's look also gets a line in
questions.md.

### For the owner

Work only the owner can do (desktop measurement runs, other GPUs, a person's walkthrough, a new
repository, a new access grant) is listed under "For the owner" in [questions.md](questions.md),
with the issue and what the owner runs. The run's final message of each session names the new
entries so the relay carries them to the central list of owner's tasks; the run never waits for
them.

## Where the agent runs

Find out, before the first task, and record it in the progress notes:

- **The owner's Proxmox container** (`/root/work/wave_forge` exists): NVIDIA GTX 1080 on NVIDIA's
  Vulkan and llvmpipe, 8 GB RAM, cargo and gh through `mise exec --`, Godot 4.8 under
  `/root/.local/share/godot-bin/`, the build disk shared with other containers
  ([environment.md](../guides/environment.md)). Everything but desktop measurements and other GPUs
  can be verified here.
- **A cloud session:** probably no GPU. Check `vulkaninfo --summary`; with no device, GPU tests run on
  lavapipe if Mesa is installed, and otherwise wait for CI, which has lavapipe and Godot.
- **Without Godot:** CI's Godot job runs `verify.sh`; a Godot change is verified there.

Timings measured anywhere other than the reference desktop name their machine and are never read as
a story's desktop bar.

## GitHub

- The token pushes to this repository, opens and merges pull requests, and may change workflows.
  If a push or merge fails on authentication, record it under "For the owner" and work on in
  branches; the queue continues, and merges wait for the token.
- `develop` is not the default branch: close issues by hand.
- Pull requests that change only Markdown, `docs/` or `LICENSE` get no CI; read them and check their
  links, then merge.
- The game repositories are private and read-only from here; they are read only to understand a
  report from a game. Nothing from them enters this repository.

## When CI cannot decide

- A check that fails on a change that cannot affect it (runner noise near a timing bound, a
  download that fails) is rerun once. Failing again, it is investigated as a real failure: a bound
  that only noise breaks gets its noise measured and recorded, never just widened.
- A CI job that cannot run at all (GitHub down, the runner queue stuck for hours): verify the whole
  suite locally, record the local results in the pull request, and continue with the next task on a
  branch stacked on this one. Merge once CI runs again.

## When the environment gets in the way

- `No space left on device`, exit 137 or I/O errors: check `df -h` and `free -m` first. The shared
  build disk fills from other containers; build in the worktree's own `target/` instead. Never
  delete another container's or the owner's data. If no disk has room, record it under "For the
  owner" and work on what needs no build (documents, investigations).
- No network: work locally, commit, push when it returns.
- A tool version that changed under the run (another session updated it): compare with
  `mise.toml` and `rust-toolchain.toml` before debugging the code.

## When a criterion cannot be met as written

Never weaken a story's criterion or an issue's done-when list to call it done. Look for the
mechanism that meets it (what do comparable systems do?), and try it. If it still cannot be met:
record the evidence and the options in decisions.md, take the best path, keep the story "in
progress" with the unmet criterion named, add a line to questions.md for the owner, and continue
with the next task. A criterion that needs other hardware is not unmet: it waits for the owner.

## Definition of done

- The queue below is empty.
- Every story in [user-stories.md](../product/user-stories.md) is verified, verified here and
  awaiting the owner, or in progress with every unmet criterion logged in decisions.md with its
  evidence.
- Every suite this machine can run is green: the three workspaces' tests, `verify.sh release`, and
  the opt-in slow tests of [testing.md](../guides/testing.md) that need no desktop.
- Release candidates are prepared and never published: the extension built for Windows, macOS and
  Linux by the release-build workflow, `cargo package` passing for the crates that will go to
  crates.io, and a release checklist for the owner.
- questions.md lists everything for the owner, and the documents are true to the code.

## Queue

Each task is one pull request unless it lists steps. Issues carry the details and done-when lists.

1. **Close #509.** #511 made `atlas` read a Blur or Delta once over the area; confirm the issue's
   case (a radius-30 Blur over 256 by 256) against its bar and close it with the number.
2. **The godot-rust notice (#459).** Take the open pull request: rebase it onto `develop`, check the
   notice against `wave_forge_godot/Cargo.lock`, merge. The owner reads the wording before a release
   (questions.md).
3. **The game repositories exist (#76, #89, #129).** The three games have their repositories; close
   the issues with a comment saying so.
4. **Windows and macOS builds in CI (#461, decision B).** A workflow on a schedule each night and on
   each push to `develop` that builds the extension in release for Windows, for both macOS
   architectures joined with `lipo`, and runs the non-GPU tests there. It uploads nothing.
5. **A 2D region WFC stage (#440, decision B).** One pull request per step:
   1. the stage kind and its pack format: a region solved in one layer through the `TownSolver` seam,
      its tiles a product with positional ids, the same in any order;
   2. the prior from a categories stage: a template per category, each segment allowed only its own
      template's modules;
   3. a field derived from the tiles ("open" per tile) that Passages and other stages read;
   4. the zone test pack solves its segments with templates, and G5's criteria are checked;
   5. both engines draw the tiles.
6. **G4's painted tiles and markers.** Painted tiles with marker colours and pixel scenes, as G4's
   criteria say, through the Painted stage.
7. **G4's Wang tiles** over the stage of task 5.
8. **G4's region jobs with path checks and stamps**, and G4's test pack and verification.
9. **Checkpoint.** Run every suite and `verify.sh release`, read status.md, story-coverage.md and
   the reference pages against the code, fix what drifted.
10. **The maximal continent's look (#310).** Bind scenes to the cultures' modules so towns are
    drawn, and draw the ground with the texture sets instead of index colours.
11. **The maximal continent's time (#319).** Make the costliest stages (`rock`, `terrain`) faster,
    measured in the container against the 526 s it took there; the desktop's 10 minutes wait for the
    owner.
12. **Flying over the playback (#442).** Find where the 0.3 to 1.1 s frames go when flying over the
    baked continent, reproduce them in the container, and spread or remove the work; the desktop's
    bar waits for the owner.
13. **Shaders as files (#277).** Ship the grass, ground and fluid shaders as `.gdshader` files
    loaded by path; the export measurement waits for the owner.
14. **N5 and N6 in the editor (#48).** A point's attributes on hover for N5 in Godot; the artist's
    confirming and renaming of proposed connectors for N6. Bevy's parts wait for Bevy's editor.
15. **Videos of the solve (#499).** A devtools command that renders a solve's rounds as a sequence
    of frames, and a video when `ffmpeg` is on the machine.
16. **Sediment transport (#348)** for the Droplets stage, from the MIT geotransport kernel only.
17. **Checkpoint**, as task 9.
18. **The stories left in progress.** For each of N1, N2, N11, P1, P2, P3, P5, P6, M1 and M2, read
    its criteria against the code and the measurements, build what is buildable here, and split
    what waits for the owner into "For the owner". P5 needs an integrated GPU: prepare its
    measurement in the desktop script.
19. **gdext's `api-4-8` (#271).** If a gdext release has it, build against it and close #271; if
    not, leave #271 open with the date checked.
20. **Approachability (#190).** The checks agents can run: an agent with no context follows each
    README and example from a clean checkout and records where it got stuck; fix what it finds.
    The walkthroughs by people go to the owner.
21. **Release candidates.** A manual release-build workflow that builds and packages the addon with
    all three platforms' libraries and uploads nothing; `cargo package` for the crates; a release
    checklist in [contributing.md](../guides/contributing.md#publishing-is-human-only).
22. **Final checkpoint and summary.** As task 9, then rewrite [progress.md](progress.md) as the run's
    summary.
