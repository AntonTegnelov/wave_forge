# Walkthroughs

Newcomers following the documentation from a clean checkout, recording where they got stuck: the
approachability checks of the user stories ([#190](https://github.com/AntonTegnelov/wave_forge/issues/190)).
Each entry says who walked, what they were asked to reach, how long it took, what got in the way
and what was done about it. The walkthroughs by people run near the release; until then these are
AI agents given no context but the task and the machine's facts (where Godot is, that there is no
display).

## 2026-12-19, three agents on develop

Each agent had its own clean checkout of `develop` at 24d1e8e and a warm shared build cache, and
built the extension in release. They ran headless Godot 4.8 in the dev container (Proxmox LXC, its
disk then saturated by other load), generating on its NVIDIA GTX 1080 through native Vulkan, so they
judged the world by its output, not by pictures. The times are wall clock, builds included.

**The Godot quick start (N1).** From `README.md` to a generated world in the agent's own new
project: reached in about 6 minutes, 2.5 of them the build. The default preset generated around the
camera with no error or warning. What got in the way:

- No doc said how to put the extension into your own project; the agent found `install.sh` by
  listing the folder. Fixed: [godot.md](../reference/godot.md#getting-started) opens with the steps,
  and the README points there.
- `install.sh` did not copy `wave_forge.gdextension`, so a project it installed into could not load
  the extension; the examples hid it by committing their own. Fixed: it copies the file and its icon
  when the project has none.
- Turning the addon on, making the project first and Jolt Physics were nowhere as steps. Fixed: the
  getting-started steps.
- `install.sh` also prepares the repository's own test project and exports the city's models, which
  a game's project does not need. Left as it is: the build is the same, and the extra work is under
  a minute.

**The history example (N11).** `examples/history/README.md` followed, then a new kind of site added
without Rust: the example ran in 4.5 minutes, 3.4 of them the build, and its check passed;
monasteries were added in about 3 minutes, each with a site, a town and levelled ground. What got in
the way:

- The README's "a new kind of site is a new table in the pack and the stages that read it" left out
  the three changes `main.gd` needs, which the agent found by reading it. Fixed: the README lists
  them.
- A saved `history.json` without the new table left the new stages empty without a word. Fixed: the
  README says to delete it.
- Nothing said how a second kind of site's Flatten combines with the first, or what the two rule
  sets hold. Fixed: [packs.md](../reference/packs.md#flatten) and the README.
- The main scene prints nothing, so headless only `check.gd` confirms it works. Fixed: step 2 names
  it.

**The new world example (M2).** `examples/new_world/README.md` followed until the world played:
reached in 28 minutes, of which the build took 3.7, generation 4.9 and about 12 were lost not
knowing the run had finished. What got in the way:

- The game printed nothing, so a run without a screen could not tell its phase. Fixed: `main.gd`
  prints each change of phase.
- Where the user folder is, and that a fresh checkout draws no towns until their models are bound
  (#310), were not said. Fixed: the README says both.
- The README's ten minutes for the run were five here. Fixed: five to ten.

All three noticed godot-rust's start-up line naming API 4.7 under Godot 4.8. The getting-started
section now says why (#271).
