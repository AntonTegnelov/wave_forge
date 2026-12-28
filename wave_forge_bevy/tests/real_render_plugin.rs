//! The plugin in a Bevy app whose own render plugin created the device.
//!
//! ```text
//! cargo test -p wave_forge_bevy --release --test real_render_plugin -- --ignored --nocapture --test-threads=1
//! ```
//!
//! `#[ignore]`d: it needs a compute device. `tests/shared_device.rs` checks what comes out of the
//! generator; what is in question here is the handover. Bevy requests its device asynchronously and
//! inserts it when its own `finish` runs, so this pins the two things a game depends on: that the
//! plugin sees the device when it is added after `DefaultPlugins`, and that generation runs on it.
//!
//! The app is headless. This crate's dev-dependency on Bevy has no windowing feature, so
//! `DefaultPlugins` brings no winit and needs no display.

use bevy::app::PluginsState;
use bevy::prelude::*;
use bevy::render::renderer::RenderDevice;
use std::time::{Duration, Instant};
use wave_forge::loader::parse_rule_file;
use wave_forge::{BlockSolver, ChunkCoord, ChunkShape, SolverConfig, WgpuBackend, WorldExtent};
use wave_forge_bevy::{
    GenerationFocus, WaveForgePlugin, WaveForgeSettings, WaveForgeSystems, WaveForgeTiles,
    WaveForgeWorld,
};
use wfc_devtools::city::{self, city_prior};

const CHUNK: ChunkShape = ChunkShape::cube(8);

type CityWorld = WaveForgeWorld<BlockSolver<WgpuBackend>>;

#[derive(Resource, Default)]
struct Built(Vec<ChunkCoord>);

/// What a game does with a chunk: read its tiles and build something from them. Here it only
/// records that every tile was decided, which is what a mesh builder would rely on.
fn build_chunks(
    world: Res<CityWorld>,
    mut built: ResMut<Built>,
    mut updated: MessageReader<wave_forge_bevy::ChunkUpdated>,
) {
    for event in updated.read() {
        let chunk = world
            .chunk(event.0)
            .expect("an updated chunk is in the store");
        assert_eq!(chunk.tiles.len(), CHUNK.cells() as usize);
        built.0.push(event.0);
    }
}

/// A 2 by 2 chunk city generated on Bevy's device by the plugin `configure` makes of the default
/// one, run until it is idle; and how many frames that took.
fn generated_city(configure: impl FnOnce(WaveForgePlugin) -> WaveForgePlugin) -> (App, u32) {
    let city = city::city();
    let rules = parse_rule_file(city::CITY_RON).expect("the city's rule file loads");
    let settings = WaveForgeSettings {
        seed: 11,
        extent: WorldExtent::new(CHUNK)
            .with_x(0..2)
            .with_y(0..2)
            .with_z(0..1),
        halo: 1,
        cell_size: Vec3::splat(2.0),
        ..WaveForgeSettings::default()
    };
    let plugin = WaveForgePlugin::from_rules(rules, city_prior(&city, CHUNK.z), settings)
        .expect("the city's weights make a rule set")
        .warm(1);

    let mut app = App::new();
    app.add_plugins(DefaultPlugins)
        // After Bevy's own plugins, so the device exists by the time this one finishes.
        .add_plugins(configure(plugin))
        .init_resource::<Built>()
        .add_systems(Update, build_chunks.after(WaveForgeSystems))
        .add_systems(Startup, |mut commands: Commands| {
            commands.spawn((
                GlobalTransform::from_translation(Vec3::new(8.0, 0.0, 8.0)),
                GenerationFocus::new(1),
            ));
        });

    // What `App::run` does before the first frame: let the renderer's device future resolve.
    let started = Instant::now();
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
        assert!(
            started.elapsed() < Duration::from_secs(60),
            "the renderer did not become ready"
        );
    }
    app.finish();
    app.cleanup();

    let deadline = Instant::now() + Duration::from_secs(120);
    let mut frames = 0u32;
    loop {
        app.update();
        frames += 1;
        if app.world().resource::<CityWorld>().is_idle() {
            app.update();
            return (app, frames);
        }
        assert!(
            Instant::now() < deadline,
            "still generating after 120 s: {:?}",
            app.world().resource::<CityWorld>().stats()
        );
    }
}

#[test]
#[ignore = "needs a compute device; run with --ignored in release mode"]
fn bevys_own_device_generates_a_city() {
    let city = city::city();

    let (app, frames) = generated_city(|plugin| plugin);

    let adapter = app
        .world()
        .get_resource::<RenderDevice>()
        .expect("Bevy created the device")
        .limits()
        .max_compute_workgroup_storage_size;
    let built = app.world().resource::<Built>();
    let world = app.world().resource::<CityWorld>();
    eprintln!(
        "real_render_plugin: {} chunks over {frames} frames on Bevy's device \
         ({adapter} B workgroup storage), {:?}",
        world.store().len(),
        world.stats()
    );

    assert_eq!(world.store().len(), 4, "the whole 2x2 world");
    assert_eq!(world.stats().failed, 0);
    assert!(
        !built.0.is_empty(),
        "a game's system saw the chunks it would build"
    );
    assert!(built.0.contains(&ChunkCoord::new(0, 0, 0)), "{:?}", built.0);
    let tiles = app.world().resource::<WaveForgeTiles>();
    assert_eq!(tiles.num_tiles(), city.modules.variants.len());
}

#[test]
#[ignore = "needs a compute device; run with --ignored in release mode"]
fn a_solver_config_of_one_region_a_batch_solves_each_chunk_in_a_batch_of_its_own() {
    let one = SolverConfig {
        max_batch: 1,
        ..SolverConfig::default()
    };

    let (app, _) = generated_city(|plugin| plugin.solver_config(one));

    let stats = app.world().resource::<CityWorld>().stats();
    assert_eq!(stats.failed, 0);
    assert_eq!(stats.solved, 4 + stats.repaired, "{stats:?}");
    assert!(stats.batches >= stats.solved, "{stats:?}");
}

/// The bytes a frozen world kept, by layer and chunk, shared with the test.
type Kept = std::collections::HashMap<(String, ChunkCoord), Vec<u8>>;

/// A store in memory the test can look into.
#[derive(Clone, Default)]
struct SharedStore(std::sync::Arc<std::sync::Mutex<Kept>>);

impl wave_forge::FrozenStore for SharedStore {
    fn keep(
        &mut self,
        layer: &str,
        chunk: ChunkCoord,
        bytes: Vec<u8>,
    ) -> Result<(), wave_forge::StoreError> {
        self.0
            .lock()
            .expect("not poisoned")
            .insert((layer.to_owned(), chunk), bytes);
        Ok(())
    }

    fn fetch(
        &mut self,
        layer: &str,
        chunk: ChunkCoord,
    ) -> Result<Option<Vec<u8>>, wave_forge::StoreError> {
        Ok(self
            .0
            .lock()
            .expect("not poisoned")
            .get(&(layer.to_owned(), chunk))
            .cloned())
    }
}

#[test]
#[ignore = "needs a compute device; run with --ignored in release mode"]
fn a_frozen_plugin_keeps_the_chunks_it_evicts_in_its_store() {
    let city = city::city();
    let rules = parse_rule_file(city::CITY_RON).expect("the city's rule file loads");
    let settings = WaveForgeSettings {
        seed: 11,
        extent: WorldExtent::new(CHUNK)
            .with_x(0..6)
            .with_y(0..1)
            .with_z(0..1),
        halo: 1,
        cell_size: Vec3::splat(2.0),
        evict_margin: Some(1),
        ..WaveForgeSettings::default()
    };
    let store = SharedStore::default();
    let mut app = App::new();
    app.add_plugins(DefaultPlugins).add_plugins(
        WaveForgePlugin::from_rules(rules, city_prior(&city, CHUNK.z), settings)
            .expect("the city's weights make a rule set")
            .frozen(Box::new(store.clone())),
    );
    let started = Instant::now();
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
        assert!(started.elapsed() < Duration::from_secs(60), "no renderer");
    }
    app.finish();
    app.cleanup();
    let focus = app
        .world_mut()
        .spawn((
            GlobalTransform::from_translation(Vec3::new(8.0, 0.0, 8.0)),
            GenerationFocus::new(0),
        ))
        .id();

    for x in 0..6 {
        let at = Vec3::new(16.0 * x as f32 + 8.0, 0.0, 8.0);
        *app.world_mut()
            .get_mut::<GlobalTransform>(focus)
            .expect("the focus") = GlobalTransform::from_translation(at);
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            app.update();
            if app.world().resource::<CityWorld>().is_idle() {
                break;
            }
            assert!(Instant::now() < deadline, "still generating");
        }
    }

    let kept = store.0.lock().expect("not poisoned");
    assert!(
        kept.contains_key(&("tiles".to_owned(), ChunkCoord::new(0, 0, 0))),
        "the chunk walked away from is in the store: {:?}",
        kept.keys().collect::<Vec<_>>()
    );
}
