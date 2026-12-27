# The faults found in `bevy_seedling`

The sound and names example ([bevy.md](../reference/bevy.md#sound-and-names)) works around several
behaviours of `bevy_seedling` 0.9.0, the audio crate the owner chose. This page says which of them are
bugs, which are not, and how each was checked, on 2026-12-27.

**Nothing here has been reported.** The owner decided on 2026-12-27 to wait, and to have no contact
with the project. Until he decides otherwise the example keeps its workarounds. This repository is
public, so neither this page nor a commit, issue or pull request about it links to the project's
repository or issues, or names its people.

## The verdicts

| | Finding | True? | A bug? |
|---|---|---|---|
| 1 | `get_effect` and `get_effect_mut` fail for a sound with more than one effect | yes | **yes**, in `bevy_seedling`, new in 0.9.0 |
| 2 | A sound played where no audio output has started panics | yes, but it need not end the app | **not clearly**: running without an output is unsupported, and the source says so |
| 3 | One-channel `InterleavedResourceF32` falls silent after its first block | yes, and it reaches further than one channel | **yes**, but in `firewheel-core` 0.15.0, the audio engine underneath, not in `bevy_seedling` |
| 4 | Only loaded files are resampled | yes | **no**: it is how the crate is designed |

## How they were checked

- By reading the sources published on crates.io: `bevy_seedling` 0.9.0 and 0.8.0, `firewheel-core`
  0.15.0 and 0.14.0, `firewheel-nodes` 0.15.0, `bevy_ecs` 0.20.0 and 0.19.0. 0.9.0 and 0.15.0 were
  the newest releases that day.
- By running each one in a crate of its own, without Wave Forge, beside a control that should work.
  Sound was rendered without a device, as the example's tests do.
- For 1 and 3, by applying the fix below to a local copy: the failure went away and the controls
  stayed as they were, so the cause is the one described.

Not checked: the projects' repositories and issue trackers, so either bug may already be known or
fixed there. Nothing was played through a real audio device.

## 1. `get_effect` fails for a sound with more than one effect

A bug. `EffectsQuery::get_effect` and `get_effect_mut` are documented to return an error "if the
query doesn't return exactly one entity".

| The sound's effects | Asked for | Expected | Got |
|---|---|---|---|
| volume | volume | found | found |
| volume, spatial | volume | found | `audio effects query matched multiple entities` |
| volume, volume | volume | that error | that error |

The second row is the shape of every sound in the crate's own `SpatialPool`.

**Cause.** `src/pool/sample_effects.rs`, lines 326 and 340, count
`self.iter_many_unique(effects.iter())` to see whether several effects match. Up to Bevy 0.19 that
iterator skipped entities that do not match the query. In 0.20 it yields an `Err` for each of them, so
the count is now of all the sound's effects. The next statement in both functions did get the
`.matched()` that 0.20 needs, and the count did not. In 0.8.0 on Bevy 0.19 the same line is right.

**Fix.** `self.iter_many_unique(effects.iter()).matched().count() > 1`, in both functions.

**Workaround.** Find the effect by its `EffectOf`, as the example does, or use
`iter_effects_mut(effects).matched()`.

## 2. A sound played without an audio output panics

True, but better called a missing feature than a bug. On a machine without an audio output:

| Plugins | Bevy's error handler | A sound played | Result |
|---|---|---|---|
| `SeedlingPlugins` | default | no | the app ends as it starts: the stream's error is returned by a system, which Bevy's default handler panics on |
| `SeedlingPlugins` | logs | no | runs |
| `SeedlingPlugins` | logs | yes | a panic, which Bevy catches and logs as `Command panicked`; the app runs on |
| `SeedlingCorePlugin` alone | default | no | runs |
| `SeedlingCorePlugin` alone | default | yes | the app ends |
| `SeedlingCorePlugin` and a stream | logs | yes | plays |

**Cause.** `Sampler::on_insert_hook` (`src/pool/mod.rs`, line 402) takes the `SampleRate` resource
with `world.resource`, which panics when it is missing, and that resource exists only once a stream
has started.

**Why it is not clearly a bug.** The crate never promises to run without an output. `SampleRate` is
documented as available only after the stream's start, and the function that starts the stream carries
the comment "TODO: it's not possible for the user to recover if this fails"
(`src/platform/cpal.rs`, line 93). So the author knows the limit. With the default setup a game
never reaches this panic, because it has already ended at the first row. That row is what matters to
players, and it would be a request for a feature: keep running, silent, without an output.

**Workaround.** Log errors rather than panic on them, and run the sound systems only once
`SampleRate` exists, as the example does.

## 3. Interleaved sound falls silent after its first block

A bug, in `firewheel-core`. `bevy_seedling` only passes the sound on; its documentation says that
anything implementing `SampleResource` can be played, which `InterleavedResourceF32` does.

Half a second of a 440 Hz tone, played through the mix in blocks of 10 ms:

| The same tone as | Blocks with sound | Cycles heard |
|---|---|---|
| a list of channels, `Vec<Vec<f32>>` | 51 | 220 |
| interleaved, two channels | 51 | 220 |
| interleaved, one channel | 2 | 5 |

Read directly with `fill_buffers`, ten frames at a time, one channel, three channels, and two
channels into a single buffer are all wrong from any start but 0. From frame 4 the read gives frames
8 to 13 and leaves the last four places untouched; from frame 10 on it writes nothing. It still
returns 10, the count of frames it claims to have filled.

**Cause.** `fill_buffers_interleaved` (`src/sample_resource.rs`, lines 227 to 239) cuts the data to
the part that starts at `start_frame`, then skips `start_frame` again when copying from that part.
Two channels into two buffers take a separate path that is right, which is why stereo works. 0.14.0
has the same code.

**Fix.** Skip `0` rather than `start_frame` in the call to `copy_from_channel_to_slice`.

**Next to it.** `fill_channel_deinterleaved`, a public helper in the same file that nothing in
`firewheel` or `bevy_seedling` 0.9.0 calls, has a similar fault: it limits the data to the requested
number of frames before skipping `start_frame`, so it also comes up short from any start but 0 and
also claims a full count. The fix above does not cover it.

**Workaround.** Give generated sound as a list of channels, as the example does.

## 4. Only loaded files are resampled

Not a bug. Half a second of a tone made at 24 kHz and played in a 48 kHz mix, with its rate given,
lasts a quarter of a second and sounds an octave too high. The file loader is documented to resample as
it loads, and `AudioSample::new` takes sound already in memory as it is, its rate being a note of what
it was before any resampling. Resampling such sound would be a new feature.

**Workaround.** Make generated sound at the output's `SampleRate`, as the example does.
