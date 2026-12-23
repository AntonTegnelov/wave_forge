//! Sound and place names in a Bevy game, through `bevy_seedling` and Fluent.
//!
//! The plugin gives a chunk's rooms and sounds (`WaveForgeWorld::region_tags`) and a location's
//! name as a translation key with arguments (`Site::name`), and depends on no audio or localisation
//! crate. This is the mapping a game writes on top:
//!
//! - Each emitter becomes a looped `SamplePlayer` for its key at its place, and each chunk's
//!   first room gets a hum of the example's own at its middle. Both go when their chunk is evicted or generated again.
//! - A sound in a room plays through the rooms' bus, which a reverb listens to; one outdoors plays
//!   through `bevy_seedling`'s own spatial pool, dry.
//! - A sound on the other side of a wall from the listener is muffled by a low-pass filter.
//! - A location's name is formatted by a Fluent bundle from its key and arguments.
//!
//! ```text
//! cargo run -p wave_forge_bevy --release --example sound_and_names
//! ```
//!
//! It needs a compute device for the city, and plays through the default audio output when there
//! is one; without one it logs an error and plays nothing. It prints what it routed and named, then
//! quits.

use bevy::app::{AppExit, ScheduleRunnerPlugin};
use bevy::prelude::*;
use bevy_seedling::context::SampleRate;
use bevy_seedling::prelude::*;
use fluent::concurrent::FluentBundle;
use fluent::{FluentArgs, FluentResource, FluentValue};
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;
use wave_forge::cell_boxes::CellBox;
use wave_forge::loader::parse_rule_file;
use wave_forge::stages::{Pack, PlaceName, Runtime};
use wave_forge::{BlockSolver, ChunkCoord, ChunkShape, WgpuBackend, WorldExtent};
use wave_forge_bevy::stages::{StageReady, StagesSettings, WaveForgeStages, WaveForgeStagesPlugin};
use wave_forge_bevy::{
    ChunkEvicted, ChunkUpdated, GenerationFocus, WaveForgePlugin, WaveForgeSettings,
    WaveForgeSystems, WaveForgeTiles, WaveForgeWorld,
};
use wfc_devtools::city::{self, city_prior};

const CHUNK: ChunkShape = ChunkShape::cube(8);

/// The frequency above which a wall takes a sound away, in hertz.
const WALL_CUTOFF_HZ: f32 = 400.0;

/// The cutoff at which `SpatialBasicNode` takes nothing away, in hertz.
const OPEN_CUTOFF_HZ: f32 = 20_480.0;

/// The key of the hum the example gives a room.
const ROOM_HUM: &str = "room_hum";

/// The bus every sound in a room is mixed on, which the rooms' reverb listens to.
#[derive(NodeLabel, Debug, Clone, PartialEq, Eq, Hash)]
struct RoomBus;

/// The players of the sounds in rooms, which play into [`RoomBus`].
#[derive(PoolLabel, Debug, Clone, PartialEq, Eq, Hash)]
struct RoomPool;

/// A pack with a location table, whose sites are named by translation keys.
const PLACES: &str = r#"(
    version: 1,
    stages: [
        (name: "ground", kind: Field(Constant(4.0))),
        (name: "places", kind: Locations(height: "ground", region: 4, kinds: [
            (name: "stone_circle", quota: 2, tries: 20),
        ])),
    ],
)"#;

/// The game's translations of the pack's place names.
const ENGLISH: &str =
    "wf-place-stone-circle = Stone Circle { $index } of { $region_x }, { $region_y }\n";

type CityWorld = WaveForgeWorld<BlockSolver<WgpuBackend>>;

/// Whether `point` lies inside any of `interiors`.
fn indoors(point: Vec3, interiors: &[CellBox]) -> bool {
    interiors.iter().any(|interior| {
        (0..3).all(|axis| point[axis] >= interior.min[axis] && point[axis] <= interior.max[axis])
    })
}

/// The cutoff a sound is heard with, in hertz: open when the listener is on the same side of the
/// walls as it, indoors or out, and muffled through a wall.
fn cutoff_hz(listener_indoors: bool, emitter_indoors: bool) -> f32 {
    if listener_indoors == emitter_indoors {
        OPEN_CUTOFF_HZ
    } else {
        WALL_CUTOFF_HZ
    }
}

/// A place's name in `bundle`'s language, or `None` if the bundle has no message for its key.
fn place_name(bundle: &FluentBundle<FluentResource>, name: &PlaceName) -> Option<String> {
    let pattern = bundle.get_message(&name.key)?.value()?;
    let mut args = FluentArgs::new();
    for &(arg, value) in &name.args {
        args.set(arg, FluentValue::from(value));
    }
    let mut errors = Vec::new();
    let text = bundle.format_pattern(pattern, Some(&args), &mut errors);
    errors.is_empty().then(|| text.into_owned())
}

/// A bundle of `source`, a Fluent resource in English, without the isolation marks that only a
/// bidirectional text renderer needs.
fn bundle(source: &str) -> FluentBundle<FluentResource> {
    let resource = FluentResource::try_new(source.to_owned()).expect("the translations parse");
    let mut bundle = FluentBundle::new_concurrent(vec!["en-GB".parse().expect("a language")]);
    bundle.set_use_isolating(false);
    bundle
        .add_resource(resource)
        .expect("no message is defined twice");
    bundle
}

#[derive(Resource)]
struct Names(FluentBundle<FluentResource>);

/// A looped sound for each emitter key the module set uses, and for a room's hum.
#[derive(Resource)]
struct Sounds(HashMap<String, Handle<AudioSample>>);

/// The rooms of each chunk that has sound, to tell whether the listener is indoors.
#[derive(Resource, Default)]
struct Rooms(HashMap<ChunkCoord, Vec<CellBox>>);

/// Whether the listener stands in a room.
#[derive(Resource, Default)]
struct ListenerIndoors(bool);

/// An emitter entity: its chunk, and whether it stands indoors.
#[derive(Component)]
struct ChunkSound {
    chunk: ChunkCoord,
    indoors: bool,
}

/// What the example routed and named, printed as it quits.
#[derive(Resource, Default)]
struct Report {
    indoors: usize,
    outdoors: usize,
    names: Vec<String>,
}

/// A quiet tone at `hz` of `seconds`, so the example needs no sound files. It is made at the output's
/// sample rate, since only loaded files are resampled to it.
fn tone(rate: NonZeroU32, hz: f32, seconds: f32) -> AudioSample {
    let frames = rate.get() as f32;
    let samples = (0..(frames * seconds) as u32)
        .map(|index| (index as f32 / frames * hz * std::f32::consts::TAU).sin() * 0.2)
        .collect();
    // One channel, by itself: `InterleavedResourceF32` plays one channel wrong in firewheel 0.15.
    AudioSample::new(vec![samples], rate)
}

fn load_sounds(
    mut commands: Commands,
    rate: Res<SampleRate>,
    mut samples: ResMut<Assets<AudioSample>>,
) {
    let fountain = samples.add(tone(rate.get(), 440.0, 1.0));
    let hum = samples.add(tone(rate.get(), 110.0, 1.0));
    commands.insert_resource(Sounds(HashMap::from([
        ("fountain".to_owned(), fountain),
        (ROOM_HUM.to_owned(), hum),
    ])));
}

/// Builds the rooms' part of the mix: their players, the bus those play into, and one reverb that
/// listens to the bus. Both the bus and the reverb go on to the game's sound effects.
fn build_room_bus(mut commands: Commands) {
    let reverb = commands
        .spawn(FreeverbNode {
            room_size: 0.7,
            width: 1.0,
            ..default()
        })
        .id();
    commands.entity(reverb).connect(SoundEffectsBus);
    commands
        .spawn((RoomBus, VolumeNode::default()))
        .connect(SoundEffectsBus)
        .connect(reverb);
    commands
        .spawn((
            SamplerPool(RoomPool),
            sample_effects![VolumeNode::default(), SpatialBasicNode::default()],
        ))
        .connect(RoomBus);
}

/// Plays `player` at `at`: through the rooms' bus indoors, and dry outdoors.
fn play_at(commands: &mut Commands, player: SamplePlayer, at: Vec3, sound: ChunkSound) {
    let indoors = sound.indoors;
    let mut playing = commands.spawn((player, Transform::from_translation(at), sound));
    if indoors {
        playing.insert(RoomPool);
    } else {
        playing.insert(SpatialPool);
    }
}

/// Gives a generated chunk's emitters their sounds and its first room a hum, replacing any it had.
/// A pool plays at most 32 sounds at a time by default, so a game with more has to choose.
#[allow(clippy::too_many_arguments)]
fn play_chunk_sounds(
    mut commands: Commands,
    mut updated: MessageReader<ChunkUpdated>,
    world: Res<CityWorld>,
    tiles: Res<WaveForgeTiles>,
    sounds: Res<Sounds>,
    mut rooms: ResMut<Rooms>,
    mut report: ResMut<Report>,
    playing: Query<(Entity, &ChunkSound)>,
) {
    for &ChunkUpdated(chunk) in updated.read() {
        stop(&mut commands, &playing, chunk);
        let tags = world
            .region_tags(chunk, &tiles)
            .expect("an updated chunk is generated");
        let emitters = tags
            .emitters
            .iter()
            .map(|emitter| (emitter.key.as_str(), Vec3::from_array(emitter.at)));
        let hum = tags.interiors.first().map(|room| {
            let middle = (Vec3::from_array(room.min) + Vec3::from_array(room.max)) / 2.0;
            (ROOM_HUM, middle)
        });
        for (key, at) in emitters.chain(hum) {
            let Some(sound) = sounds.0.get(key) else {
                continue;
            };
            let inside = indoors(at, &tags.interiors);
            if inside {
                report.indoors += 1;
            } else {
                report.outdoors += 1;
            }
            let player = SamplePlayer::new(sound.clone()).looping();
            let sound = ChunkSound {
                chunk,
                indoors: inside,
            };
            play_at(&mut commands, player, at, sound);
        }
        rooms.0.insert(chunk, tags.interiors);
    }
}

/// Stops and removes an evicted chunk's sounds.
fn stop_evicted_sounds(
    mut commands: Commands,
    mut evicted: MessageReader<ChunkEvicted>,
    mut rooms: ResMut<Rooms>,
    playing: Query<(Entity, &ChunkSound)>,
) {
    for &ChunkEvicted(chunk) in evicted.read() {
        stop(&mut commands, &playing, chunk);
        rooms.0.remove(&chunk);
    }
}

/// Removes the sounds of `chunk`; a player's sound stops with its entity.
fn stop(commands: &mut Commands, playing: &Query<(Entity, &ChunkSound)>, chunk: ChunkCoord) {
    for (entity, sound) in playing {
        if sound.chunk == chunk {
            commands.entity(entity).despawn();
        }
    }
}

/// Finds whether the listener stands in a room.
fn find_listener(
    world: Res<CityWorld>,
    rooms: Res<Rooms>,
    listener: Single<&GlobalTransform, With<SpatialListener3D>>,
    mut listener_indoors: ResMut<ListenerIndoors>,
) {
    let at = listener.translation();
    let chunk = world.settings().chunk_at(at);
    listener_indoors.0 = rooms
        .0
        .get(&chunk)
        .is_some_and(|interiors| indoors(at, interiors));
}

/// Muffles the sounds on the other side of a wall from the listener, fading over some hundredths of a
/// second. A sound gets its effects as it starts, so one that starts behind a wall is muffled from
/// the next frame.
fn muffle_through_walls(
    listener_indoors: Res<ListenerIndoors>,
    sounds: Query<&ChunkSound>,
    mut spatial: Query<(&EffectOf, &mut SpatialBasicNode)>,
) {
    for (effect, mut spatial) in &mut spatial {
        // The pools' own copies of the effect belong to no sound.
        if let Ok(sound) = sounds.get(effect.0) {
            spatial.muffle_cutoff_hz = cutoff_hz(listener_indoors.0, sound.indoors);
        }
    }
}

/// Names the locations of each chunk of the places stage as it arrives.
fn name_places(
    mut ready: MessageReader<StageReady>,
    stages: Res<WaveForgeStages>,
    names: Res<Names>,
    mut report: ResMut<Report>,
) {
    for message in ready.read() {
        let Some(sites) = stages.sites(&message.stage, message.chunk) else {
            continue;
        };
        for name in sites.iter().filter_map(|site| site.name()) {
            let text = place_name(&names.0, &name).unwrap_or(name.key);
            report.names.push(text);
        }
    }
}

/// Quits once the city around the listener is generated and some places are named.
fn finish(
    world: Res<CityWorld>,
    report: Res<Report>,
    sounds: Option<Res<Sounds>>,
    mut exit: MessageWriter<AppExit>,
) {
    if !world.is_idle() || report.names.is_empty() {
        return;
    }
    if sounds.is_some() {
        println!(
            "{} sounds indoors, through the rooms' reverb, and {} outdoors",
            report.indoors, report.outdoors
        );
    } else {
        println!("no audio output, so no sounds");
    }
    for name in &report.names {
        println!("a place: {name}");
    }
    exit.write(AppExit::Success);
}

fn main() {
    let city = city::city();
    let rules = parse_rule_file(city::CITY_RON).expect("the city's rule file loads");
    let settings = WaveForgeSettings {
        seed: 11,
        extent: WorldExtent::new(CHUNK)
            .with_x(0..4)
            .with_y(0..4)
            .with_z(0..1),
        halo: 1,
        cell_size: Vec3::splat(2.0),
        ..WaveForgeSettings::default()
    };
    let places = StagesSettings {
        chunk: [8, 8],
        cell_size: Vec3::new(2.0, 1.0, 2.0),
    };

    App::new()
        // `bevy_seedling` fails a system where there is no audio output, which would end the app: log
        // a failed system's error instead. This holds for every system of the app, so a game that
        // wants its own to end it checks for that here.
        .set_error_handler(bevy::ecs::error::error)
        .add_plugins(DefaultPlugins)
        // This crate's Bevy has no window, whose event loop would otherwise run the frames.
        .add_plugins(ScheduleRunnerPlugin::run_loop(Duration::from_secs_f64(
            1.0 / 60.0,
        )))
        .add_plugins(SeedlingPlugins)
        .add_plugins(
            WaveForgePlugin::from_rules(rules, city_prior(&city, CHUNK.z), settings)
                .expect("the city's weights make a rule set"),
        )
        .add_plugins(WaveForgeStagesPlugin::new(&["places"], places, || {
            let pack = Pack::parse(PLACES).map_err(|error| error.to_string())?;
            Ok(Runtime::new(Arc::new(pack), 5, [8, 8]))
        }))
        .insert_resource(Names(bundle(ENGLISH)))
        .init_resource::<Rooms>()
        .init_resource::<ListenerIndoors>()
        .init_resource::<Report>()
        .add_systems(
            Startup,
            (build_room_bus, |mut commands: Commands| {
                commands.spawn((
                    Transform::from_translation(Vec3::new(32.0, 1.0, 32.0)),
                    GenerationFocus::new(2),
                    SpatialListener3D,
                ));
            }),
        )
        .add_systems(
            PostStartup,
            load_sounds
                .after(SeedlingStartupSystems::StreamInitialization)
                .run_if(resource_exists::<SampleRate>),
        )
        .add_systems(
            Update,
            (
                (
                    play_chunk_sounds,
                    stop_evicted_sounds,
                    find_listener,
                    muffle_through_walls,
                )
                    .chain()
                    .after(WaveForgeSystems)
                    // Without an audio output there are no sounds, and `bevy_seedling` panics on one.
                    .run_if(resource_exists::<Sounds>),
                name_places,
                finish,
            ),
        )
        .run();
}

#[cfg(test)]
mod tests {
    use super::*;
    use audioadapter_buffers::direct::InterleavedSlice;
    use bevy_seedling::SeedlingCorePlugin;
    use bevy_seedling::firewheel::ActivateInfo;
    use bevy_seedling::firewheel::backend::BackendProcessInfo;
    use bevy_seedling::firewheel::node::StreamStatus;
    use bevy_seedling::firewheel::processor::FirewheelProcessor;
    use bevy_seedling::node::DiffRate;
    use bevy_seedling::platform::initialize_stream;
    use std::sync::Mutex;
    use wave_forge::FocusPoint;

    const ROOM: CellBox = CellBox {
        min: [0.0, 0.0, 0.0],
        max: [4.0, 2.0, 4.0],
    };

    #[test]
    fn a_point_in_a_room_is_indoors_and_one_beside_it_is_not() {
        let rooms = [ROOM];

        let inside = indoors(Vec3::new(2.0, 1.0, 2.0), &rooms);
        let outside = indoors(Vec3::new(6.0, 1.0, 2.0), &rooms);

        assert!(inside);
        assert!(!outside);
    }

    #[test]
    fn a_wall_between_a_sound_and_the_listener_muffles_it() {
        let both_in = cutoff_hz(true, true);
        let both_out = cutoff_hz(false, false);
        let from_outside = cutoff_hz(false, true);
        let from_inside = cutoff_hz(true, false);

        assert_eq!(both_in, OPEN_CUTOFF_HZ);
        assert_eq!(both_out, OPEN_CUTOFF_HZ);
        assert_eq!(from_outside, WALL_CUTOFF_HZ);
        assert_eq!(from_inside, WALL_CUTOFF_HZ);
    }

    const SAMPLE_RATE: NonZeroU32 = NonZeroU32::new(48_000).unwrap();
    /// Frames of sound the tests ask the mix for at a time, a hundredth of a second.
    const FRAMES: usize = 480;
    const CHANNELS: usize = 2;

    /// The mix, played by the test in place of an audio device.
    #[derive(Resource)]
    struct Player(Mutex<FirewheelProcessor>);

    /// Starts the mix without a device, when a device's plugin would start it.
    fn start_player(mut context: ResMut<AudioContext>, mut commands: Commands) {
        let processor = context
            .with(|context| {
                context.activate(ActivateInfo {
                    sample_rate: SAMPLE_RATE,
                    max_block_frames: NonZeroU32::new(FRAMES as u32).expect("not zero"),
                    num_stream_in_channels: CHANNELS as u32,
                    num_stream_out_channels: CHANNELS as u32,
                    input_to_output_latency_seconds: 0.0,
                })
            })
            .expect("the mix starts without a device");
        commands.insert_resource(Player(Mutex::new(processor)));
        initialize_stream(SampleRate::new(SAMPLE_RATE), commands);
    }

    /// The loudest sample of each tenth of a second of the example's mix, for a second after a tone
    /// at 2000 Hz of `seconds` starts beside the listener.
    fn peaks(seconds: f32, listener_indoors: bool, indoors: bool) -> Vec<f32> {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            TransformPlugin,
            SeedlingCorePlugin,
        ))
        // The test's frames take no time, which the mix's updates would otherwise wait for.
        .insert_resource(DiffRate(Duration::ZERO))
        .insert_resource(ListenerIndoors(listener_indoors))
        .add_systems(Startup, build_room_bus)
        .add_systems(Update, muffle_through_walls)
        .add_systems(
            PostStartup,
            start_player.in_set(SeedlingStartupSystems::StreamInitialization),
        );
        app.finish();
        app.cleanup();
        app.update();
        let sound = app
            .world_mut()
            .resource_mut::<Assets<AudioSample>>()
            .add(tone(SAMPLE_RATE, 2000.0, seconds));
        let mut commands = app.world_mut().commands();
        commands.spawn(SpatialListener3D);
        let player = SamplePlayer::new(sound);
        let chunk = ChunkCoord::new(0, 0, 0);
        play_at(
            &mut commands,
            player,
            Vec3::X,
            ChunkSound { chunk, indoors },
        );

        let silence = [0.0; FRAMES * CHANNELS];
        let mut heard = Vec::new();
        for block in 0..100 {
            app.update();
            let mut out = [0.0f32; FRAMES * CHANNELS];
            let player = app.world().resource::<Player>();
            player.0.lock().expect("one thread plays").process(
                &InterleavedSlice::new(&silence, CHANNELS, FRAMES).expect("a block"),
                &mut InterleavedSlice::new_mut(&mut out, CHANNELS, FRAMES).expect("a block"),
                BackendProcessInfo {
                    frames: FRAMES,
                    process_timestamp: None,
                    duration_since_stream_start: Duration::from_millis(10 * block),
                    input_stream_status: StreamStatus::empty(),
                    output_stream_status: StreamStatus::empty(),
                    dropped_frames: 0,
                    process_to_playback_delay: None,
                },
            );
            heard.push(
                out.iter()
                    .fold(0.0, |peak: f32, sample| peak.max(sample.abs())),
            );
        }
        heard
            .chunks(10)
            .map(|blocks| blocks.iter().copied().fold(0.0, f32::max))
            .collect()
    }

    fn loudest(peaks: &[f32]) -> f32 {
        peaks.iter().copied().fold(0.0, f32::max)
    }

    #[test]
    fn a_high_sound_is_much_quieter_through_a_wall() {
        let beside = peaks(1.0, false, false);
        let through_a_wall = peaks(1.0, true, false);

        // Past the fade.
        let rest = 5;
        assert!(
            loudest(&through_a_wall[rest..]) < 0.5 * loudest(&beside[rest..]),
            "beside {beside:?}, through a wall {through_a_wall:?}"
        );
    }

    #[test]
    fn a_sound_in_a_room_rings_on_after_it_ends_and_one_outdoors_does_not() {
        let room = peaks(0.05, true, true);
        let outdoors = peaks(0.05, false, false);

        assert!(loudest(&room) > 0.01, "the room is silent: {room:?}");
        assert!(
            loudest(&outdoors) > 0.01,
            "outdoors is silent: {outdoors:?}"
        );
        let rest = 5;
        assert!(
            loudest(&room[rest..]) > 0.001,
            "the room does not ring: {room:?}"
        );
        assert!(
            loudest(&outdoors[rest..]) < 0.0001,
            "the sound outdoors rings on: {outdoors:?}"
        );
    }

    #[test]
    fn a_place_name_is_its_translation_with_its_arguments() {
        let bundle = bundle(ENGLISH);
        let name = PlaceName {
            key: "wf-place-stone-circle".to_owned(),
            args: vec![("region_x", 3), ("region_y", -1), ("index", 0)],
        };

        let text = place_name(&bundle, &name);

        assert_eq!(text.as_deref(), Some("Stone Circle 0 of 3, -1"));
    }

    #[test]
    fn a_place_name_without_a_translation_is_none() {
        let bundle = bundle(ENGLISH);
        let name = PlaceName {
            key: "wf-place-ruined-tower".to_owned(),
            args: vec![("region_x", 0), ("region_y", 0), ("index", 0)],
        };

        let text = place_name(&bundle, &name);

        assert_eq!(text, None);
    }

    #[test]
    fn every_place_the_pack_names_has_a_translation() {
        let pack = Arc::new(Pack::parse(PLACES).expect("a valid pack"));
        let mut runtime = Runtime::new(pack, 5, [8, 8]);
        let bundle = bundle(ENGLISH);
        let area: Vec<ChunkCoord> = (-3..=3)
            .flat_map(|y| (-3..=3).map(move |x| ChunkCoord::new(x, y, 0)))
            .collect();
        let focus: Vec<FocusPoint> = area
            .iter()
            .map(|&chunk| FocusPoint::new(chunk, 0))
            .collect();

        runtime
            .request(&focus, &["places"])
            .expect("the pack has places");
        runtime.run_until_idle().expect("the stages run");
        let named: Vec<PlaceName> = area
            .iter()
            .flat_map(|&chunk| runtime.sites("places", chunk).expect("generated"))
            .filter_map(|site| site.name())
            .collect();

        assert!(!named.is_empty(), "the area holds no named place");
        for name in named {
            assert!(
                place_name(&bundle, &name).is_some(),
                "{} has no translation",
                name.key
            );
        }
    }
}
