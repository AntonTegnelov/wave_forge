//! A pack of stages in a Bevy app: a focus entity makes the stages generate around it, what
//! arrives is what the library's runtime generates, and moving away drops what was left behind.
//! The same holds for each chunk's ground, built from the height field, and a save made in one app
//! brings a player's edits back in another. An assembled piece stands where its stage grew it, and
//! bound kinds get an entity per point, piece or cave room, which goes with its chunk.

use bevy_app::{App, Startup, Update};
use bevy_asset::{Assets, Handle};
use bevy_color::{Color, ColorToComponents};
use bevy_ecs::message::{MessageReader, Messages};
use bevy_ecs::prelude::{
    Commands, Entity, Has, IntoScheduleConfigs, Query, Res, ResMut, Resource, With,
};
use bevy_image::Image;
use bevy_math::{Vec3, Vec4};
use bevy_mesh::{Mesh, MeshTag, VertexAttributeValues};
use bevy_pbr::StandardMaterial;
use bevy_transform::components::{GlobalTransform, Transform};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use wave_forge::stages::{
    Edit, Edits, Facts, GivenRow, Pack, Painting, PointId, RowId, Runtime, Save, Stamp, Value,
};
use wave_forge::towns::{Town, TownError, TownRequest, TownSolver};
use wave_forge::{
    ChunkCoord, ChunkShape, FocusPoint, GROUND_CHANNELS, WaterMesh, ground, ground_channels,
    ground_materials, ground_values, volume_height, volume_mesh, water_banks, water_surface,
};
use wave_forge_bevy::GenerationFocus;
use wave_forge_bevy::materials::{
    GroundMaterials, coloured_surface_mesh, far_ground_channels, far_ground_material,
};
use wave_forge_bevy::stages::{
    FarChunk, FarGroundDropped, FarGroundReady, FluidDropped, FluidReady, GroundDropped,
    GroundReady, InstanceSpawned, Placed, StageDropped, StagePlacements, StageReady, StagesSaved,
    StagesSettings, VolumeDropped, WaveForgeStages, WaveForgeStagesPlugin, WaveForgeStagesSystems,
    far_ground_bounds, far_ground_mesh, ground_mesh, surface_mesh, water_mesh,
};

const PACK: &str = r#"(
    version: 1,
    stages: [
        (name: "height", kind: Field(Mul(Noise(frequency: 0.04, octaves: 3), Constant(20.0)))),
        (name: "trees", kind: Scatter(kind: "tree", variants: 3, height: "height", spacing: 3, apart: 3)),
        (name: "cover", kind: Rules(rules: [(category: "high", when: [Greater(Input("height"), Constant(10.0))])], otherwise: "low")),
    ],
)"#;

const SETTINGS: StagesSettings = StagesSettings {
    chunk: [8, 8],
    cell_size: Vec3::new(2.0, 1.0, 2.0),
};

fn runtime() -> Runtime {
    Runtime::new(
        Arc::new(Pack::parse(PACK).expect("a valid pack")),
        4,
        SETTINGS.chunk,
    )
}

#[derive(Resource, Default)]
struct Seen {
    ready: Vec<(String, ChunkCoord)>,
    dropped: Vec<(String, ChunkCoord)>,
    grounds: Vec<ChunkCoord>,
    grounds_dropped: Vec<ChunkCoord>,
    volumes_dropped: Vec<ChunkCoord>,
    saves: Vec<Save>,
}

fn collect(
    mut seen: ResMut<Seen>,
    mut ready: MessageReader<StageReady>,
    mut dropped: MessageReader<StageDropped>,
    mut grounds: MessageReader<GroundReady>,
    mut grounds_dropped: MessageReader<GroundDropped>,
    mut volumes_dropped: MessageReader<VolumeDropped>,
    mut saves: MessageReader<StagesSaved>,
) {
    seen.ready
        .extend(ready.read().map(|m| (m.stage.clone(), m.chunk)));
    seen.dropped
        .extend(dropped.read().map(|m| (m.stage.clone(), m.chunk)));
    seen.grounds.extend(grounds.read().map(|m| m.0));
    seen.grounds_dropped
        .extend(grounds_dropped.read().map(|m| m.0));
    seen.volumes_dropped
        .extend(volumes_dropped.read().map(|m| m.0));
    seen.saves.extend(saves.read().map(|m| m.0.clone()));
}

fn plugin() -> WaveForgeStagesPlugin {
    WaveForgeStagesPlugin::new(&["height", "trees", "cover"], SETTINGS, || Ok(runtime()))
}

fn app() -> App {
    app_with(plugin())
}

fn app_with(plugin: WaveForgeStagesPlugin) -> App {
    let mut app = App::new();
    app.add_plugins(plugin)
        .init_resource::<Seen>()
        .add_systems(Update, collect.after(WaveForgeStagesSystems))
        .add_systems(Startup, |mut commands: Commands| {
            commands.spawn((GlobalTransform::default(), GenerationFocus::new(1)));
        });
    app
}

/// Runs frames until `done`, or fails after ten seconds.
fn run_until(app: &mut App, done: impl Fn(&App) -> bool) {
    let started = Instant::now();
    while !done(app) {
        app.update();
        assert!(
            app.world()
                .resource::<WaveForgeStages>()
                .failure()
                .is_none(),
            "{:?}",
            app.world().resource::<WaveForgeStages>().failure()
        );
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "nothing arrived in 10 s"
        );
    }
    app.update();
}

fn around_origin() -> Vec<ChunkCoord> {
    (-1..=1)
        .flat_map(|y| (-1..=1).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect()
}

#[test]
fn a_ground_has_materials_only_once_it_is_built() {
    // The cavity's stage generated a chunk nearer than the ground's and the materials' keeps the
    // grounds around the origin waiting for it with their materials known.
    let pack = PACK.replacen(
        "stages: [",
        r#"stages: [
        (name: "shade", kind: Field(Mul(Noise(frequency: 0.1, octaves: 1), Constant(0.5)))),"#,
        1,
    );
    let plugin = WaveForgeStagesPlugin::new(
        &["height", "trees", "cover", "shade"],
        SETTINGS,
        move || {
            Ok(Runtime::new(
                Arc::new(Pack::parse(&pack).expect("a valid pack")),
                4,
                SETTINGS.chunk,
            ))
        },
    )
    .with_ground("height")
    .with_ground_materials("cover")
    .with_ground_cavity("shade")
    .with_radius("height", 2)
    .with_radius("cover", 2);
    let mut app = app_with(plugin);

    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .ground(ChunkCoord::new(0, 0, 0))
            .is_some()
    });
    for _ in 0..30 {
        app.update();
    }

    let stages = app.world().resource::<WaveForgeStages>();
    for chunk in around_origin() {
        assert_eq!(
            stages.ground_materials(chunk).is_some(),
            stages.ground(chunk).is_some(),
            "{chunk:?}"
        );
    }
}

#[test]
fn what_arrives_is_what_the_runtime_generates() {
    let mut app = app();
    let mut direct = runtime();
    direct
        .request(
            &[FocusPoint::new(ChunkCoord::new(0, 0, 0), 1)],
            &["height", "trees"],
        )
        .expect("stages");
    direct.run_until_idle().expect("the stages run");

    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        around_origin()
            .iter()
            .all(|&c| stages.points("trees", c).is_some())
    });

    let stages = app.world().resource::<WaveForgeStages>();
    for chunk in around_origin() {
        assert_eq!(stages.field("height", chunk), direct.field("height", chunk));
        assert_eq!(stages.points("trees", chunk), direct.points("trees", chunk));
        let hash = stages.chunk_hash(chunk, &["height", "trees"]);
        assert!(hash.is_some(), "{chunk:?} has every stage, so a hash");
        assert_eq!(hash, direct.chunk_hash(chunk, &["height", "trees"]));
    }
    let seen = app.world().resource::<Seen>();
    assert!(
        seen.ready
            .contains(&("trees".to_owned(), ChunkCoord::new(0, 0, 0)))
    );
}

#[test]
fn a_point_stands_where_the_lattice_puts_it_in_bevys_world() {
    let mut app = app();
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .points("trees", ChunkCoord::new(0, 0, 0))
            .is_some_and(|points| !points.is_empty())
    });
    let stages = app.world().resource::<WaveForgeStages>();
    let point = &stages
        .points("trees", ChunkCoord::new(0, 0, 0))
        .expect("arrived")[0];

    let at = stages.translation_of(point);

    assert_eq!(at.x, point.position[0] * 2.0);
    assert_eq!(at.y, point.position[2]);
    assert_eq!(at.z, point.position[1] * 2.0);
    let standing = stages.transform_of(point);
    assert_eq!(standing.translation, at);
    assert!(
        (standing.rotation * Vec3::Y - Vec3::Y).length() < 1e-5,
        "an upright tree"
    );
    assert_eq!(standing.scale, Vec3::ONE);
}

#[test]
fn a_stretched_turned_point_stands_as_its_basis_says() {
    let pack = PACK.replace(
        "spacing: 3, apart: 3)",
        "spacing: 3, apart: 3, scale: (0.8, 1.3), stretch: (1.15, 1.15))",
    );
    let make = move || {
        Ok(Runtime::new(
            Arc::new(Pack::parse(&pack).expect("a valid pack")),
            4,
            SETTINGS.chunk,
        ))
    };
    let mut app = app_with(WaveForgeStagesPlugin::new(
        &["height", "trees", "cover"],
        SETTINGS,
        make,
    ));
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .points("trees", ChunkCoord::new(0, 0, 0))
            .is_some_and(|points| !points.is_empty())
    });
    let stages = app.world().resource::<WaveForgeStages>();
    let points = stages
        .points("trees", ChunkCoord::new(0, 0, 0))
        .expect("arrived");

    for point in points {
        let matrix = stages.transform_of(point).compute_affine().matrix3;
        let rows = point.y_up_basis();

        assert!((point.stretch - 1.15).abs() < 1e-6, "{point:?}");
        for (row, wanted) in rows.iter().enumerate() {
            for (column, wanted) in wanted.iter().enumerate() {
                let got = matrix.col(column)[row];
                assert!(
                    (got - wanted).abs() < 1e-5,
                    "{point:?}: row {row}, column {column}"
                );
            }
        }
    }
}

#[test]
fn moving_away_drops_what_was_left_behind() {
    let mut app = app();
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .points("trees", ChunkCoord::new(0, 0, 0))
            .is_some()
    });

    app.add_systems(
        Update,
        |mut focus: Query<&mut GlobalTransform, With<GenerationFocus>>| {
            for mut at in &mut focus {
                *at = GlobalTransform::from_translation(Vec3::new(800.0, 0.0, 800.0));
            }
        },
    );
    run_until(&mut app, |app| {
        app.world()
            .resource::<Seen>()
            .dropped
            .contains(&("trees".to_owned(), ChunkCoord::new(0, 0, 0)))
    });

    assert!(
        app.world()
            .resource::<WaveForgeStages>()
            .points("trees", ChunkCoord::new(0, 0, 0))
            .is_none()
    );
}

#[test]
fn the_ground_that_arrives_is_the_librarys_ground_of_the_same_fields() {
    let mut app = app_with(plugin().with_ground("height"));
    let mut direct = runtime();
    direct
        .request(
            &[FocusPoint::new(ChunkCoord::new(0, 0, 0), 1)],
            &["height", "trees"],
        )
        .expect("stages");
    direct.run_until_idle().expect("the stages run");

    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        around_origin().iter().all(|&c| stages.ground(c).is_some())
    });

    let stages = app.world().resource::<WaveForgeStages>();
    let cell = SETTINGS.cell_size.to_array();
    for chunk in around_origin() {
        let expected = ground(chunk, |at| direct.field("height", at), cell);
        assert_eq!(stages.ground(chunk), expected.as_ref(), "chunk {chunk:?}");
    }
    let seen = app.world().resource::<Seen>();
    for chunk in around_origin() {
        assert_eq!(
            seen.grounds.iter().filter(|&&c| c == chunk).count(),
            1,
            "{chunk:?} is announced once"
        );
    }
}

#[test]
fn the_grounds_materials_are_the_librarys_categories_of_its_vertices() {
    let mut app = app_with(
        plugin()
            .with_ground("height")
            .with_ground_materials("cover")
            // The ground reads the materials of the chunks beyond its far edges too.
            .with_radius("cover", 2),
    );
    let mut direct = runtime();
    direct
        .request(
            &[FocusPoint::new(ChunkCoord::new(0, 0, 0), 2)],
            &["height", "cover"],
        )
        .expect("stages");
    direct.run_until_idle().expect("the stages run");

    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        around_origin()
            .iter()
            .all(|&c| stages.ground_materials(c).is_some())
    });

    let stages = app.world().resource::<WaveForgeStages>();
    for chunk in around_origin() {
        let expected = ground_materials(chunk, |at| direct.categories("cover", at));
        assert_eq!(
            stages.ground_materials(chunk),
            expected.as_deref(),
            "chunk {chunk:?}"
        );
    }
}

/// Rooms laid out by a Wfc stage from a template on the CPU reference solver, on flat ground.
const ROOMS_PACK: &str = r#"(
    version: 1,
    stages: [
        (name: "height", kind: Field(Constant(0.0))),
        (name: "rooms", kind: Wfc(rules: "rooms", region: 2,
            legend: [(0, "wall"), (1, "floor")], otherwise: "wall")),
    ],
)"#;

fn rooms_runtime() -> Runtime {
    let rooms = wave_forge::template::Template {
        width: 4,
        height: 4,
        cells: &[0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1],
    };
    let file = wave_forge::loader::parse_rule_file(
        &wave_forge::template::learn(rooms, 2, true).expect("a template"),
    )
    .expect("a module set");
    let towns = wave_forge::towns::WfcTowns::new(ChunkShape {
        x: SETTINGS.chunk[0],
        y: SETTINGS.chunk[1],
        z: 1,
    })
    .with_rules("rooms", file, |ruleset| {
        Ok(wfc_core::reference::ReferenceSolver::new(ruleset))
    })
    .expect("the rules compile");
    Runtime::new(
        Arc::new(Pack::parse(ROOMS_PACK).expect("a valid pack")),
        4,
        SETTINGS.chunk,
    )
    .with_towns(Box::new(towns))
    .expect("matching chunks")
}

#[test]
fn a_wfc_stages_categories_are_the_grounds_materials() {
    let mut app = app_with(
        WaveForgeStagesPlugin::new(&["height", "rooms"], SETTINGS, || Ok(rooms_runtime()))
            .with_ground("height")
            .with_ground_materials("rooms")
            // The ground reads the height and materials of the chunks beyond its far edges too,
            // and nothing else here pulls the height that far.
            .with_radius("height", 2)
            .with_radius("rooms", 2),
    );
    let mut direct = rooms_runtime();
    direct
        .request(
            &[FocusPoint::new(ChunkCoord::new(0, 0, 0), 2)],
            &["height", "rooms"],
        )
        .expect("stages");
    direct.run_until_idle().expect("the stages run");

    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        around_origin()
            .iter()
            .all(|&c| stages.ground_materials(c).is_some())
    });

    let stages = app.world().resource::<WaveForgeStages>();
    for chunk in around_origin() {
        let expected = ground_materials(chunk, |at| direct.categories("rooms", at));
        assert_eq!(
            stages.ground_materials(chunk),
            expected.as_deref(),
            "chunk {chunk:?}"
        );
    }
}

#[test]
fn the_grounds_channels_are_the_librarys_values_of_its_vertices() {
    // The pack and a cavity of 0 to 1 that rises with the ground.
    let pack = || {
        let text = PACK.replace(
            "    ],\n)",
            "        (name: \"hollow\", kind: Field(Clamp(Mul(Input(\"height\"), Constant(0.05)), 0.0, 1.0))),\n    ],\n)",
        );
        Arc::new(Pack::parse(&text).expect("a valid pack"))
    };
    let mut app = app_with(
        WaveForgeStagesPlugin::new(&["height", "cover", "hollow"], SETTINGS, move || {
            Ok(Runtime::new(pack(), 4, SETTINGS.chunk))
        })
        .with_ground("height")
        .with_ground_materials("cover")
        .with_ground_cavity("hollow")
        .with_ground_cover("hollow")
        // The ground reads the materials and channels of the chunks beyond its far edges too.
        .with_radius("cover", 2)
        .with_radius("hollow", 2),
    );
    let mut direct = Runtime::new(pack(), 4, SETTINGS.chunk);
    direct
        .request(
            &[FocusPoint::new(ChunkCoord::new(0, 0, 0), 2)],
            &["height", "hollow"],
        )
        .expect("stages");
    direct.run_until_idle().expect("the stages run");

    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        around_origin()
            .iter()
            .all(|&c| stages.ground_channels(c).is_some())
    });

    let stages = app.world().resource::<WaveForgeStages>();
    for chunk in around_origin() {
        let cavity = ground_values(chunk, |at| direct.field("hollow", at));
        let expected = ground_channels([cavity.clone(), None, cavity]);
        assert_eq!(
            stages.ground_channels(chunk),
            expected.as_deref(),
            "chunk {chunk:?}"
        );
    }
}

/// The water checks' valley, with its river given as a row.
fn water_runtime() -> Runtime {
    let text = std::fs::read_to_string(format!(
        "{}/../tests/fixtures/water.world.ron",
        env!("CARGO_MANIFEST_DIR")
    ))
    .expect("the water pack");
    let pack = Arc::new(Pack::parse(&text).expect("a valid pack"));
    let mut facts = Facts::new(Arc::clone(&pack), 9).expect("facts");
    let river = GivenRow {
        id: 1,
        values: BTreeMap::from([
            ("x0".to_owned(), Value::Number(2.0)),
            ("y0".to_owned(), Value::Number(32.0)),
            ("x1".to_owned(), Value::Number(62.0)),
            ("y1".to_owned(), Value::Number(32.0)),
            ("width".to_owned(), Value::Number(1.5)),
        ]),
    };
    facts.give("rivers", vec![river]).expect("the river");
    let mut runtime = Runtime::new(pack, 9, SETTINGS.chunk);
    runtime.set_facts(facts).expect("facts");
    runtime
}

#[test]
fn a_chunks_water_is_the_librarys_of_its_level_and_ground() {
    let runtime = water_runtime;
    let mut app = App::new();
    app.add_plugins(
        WaveForgeStagesPlugin::new(&["ground", "water"], SETTINGS, move || Ok(runtime()))
            .with_ground("ground")
            .with_water("water")
            .with_radius("water", 4),
    )
    .add_systems(Startup, |mut commands: Commands| {
        commands.spawn((
            GlobalTransform::from_translation(Vec3::new(48.0, 0.0, 64.0)),
            GenerationFocus::new(3),
        ));
    });
    let river = [ChunkCoord::new(2, 4, 0), ChunkCoord::new(3, 4, 0)];
    let mut direct = runtime();
    direct
        .request(
            &[FocusPoint::new(ChunkCoord::new(3, 4, 0), 2)],
            &["ground", "water"],
        )
        .expect("stages");
    direct.run_until_idle().expect("the stages run");

    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        river.iter().all(|&c| stages.water(c).is_some())
    });

    let stages = app.world().resource::<WaveForgeStages>();
    for chunk in river {
        let expected = water_surface(
            chunk,
            |at| direct.field("water", at),
            |at| direct.field("ground", at),
            SETTINGS.cell_size.to_array(),
            None,
        );
        let water = stages.water(chunk);
        assert_eq!(water, expected.as_ref(), "chunk {chunk:?}");
        assert!(
            water.is_some_and(|water| !water.indices.is_empty()),
            "no water on {chunk:?}"
        );
    }
}

#[test]
fn a_chunks_ground_is_wet_along_its_waters_banks() {
    let mut app = App::new();
    app.add_plugins(
        WaveForgeStagesPlugin::new(&["ground", "water"], SETTINGS, || Ok(water_runtime()))
            .with_ground("ground")
            .with_water("water")
            .with_radius("water", 4),
    )
    .add_systems(Startup, |mut commands: Commands| {
        commands.spawn((
            GlobalTransform::from_translation(Vec3::new(48.0, 0.0, 64.0)),
            GenerationFocus::new(3),
        ));
    });
    let river = [ChunkCoord::new(2, 4, 0), ChunkCoord::new(3, 4, 0)];
    let mut direct = water_runtime();
    direct
        .request(
            &[FocusPoint::new(ChunkCoord::new(3, 4, 0), 2)],
            &["ground", "water"],
        )
        .expect("stages");
    direct.run_until_idle().expect("the stages run");

    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        river.iter().all(|&c| stages.ground_channels(c).is_some())
    });

    let stages = app.world().resource::<WaveForgeStages>();
    for chunk in river {
        let banks = water_banks(
            chunk,
            |at| direct.field("water", at),
            |at| direct.field("ground", at),
            None,
        )
        .expect("the fields around the chunk");
        let wetness: Vec<f32> = stages
            .ground_channels(chunk)
            .expect("channels")
            .chunks(GROUND_CHANNELS)
            .map(|vertex| vertex[1])
            .collect();
        assert_eq!(wetness, banks, "chunk {chunk:?}");
        assert!(
            banks.iter().any(|&wet| wet > 0.0 && wet < 1.0),
            "no bank on {chunk:?}"
        );
    }
}

#[test]
fn a_water_mesh_carries_each_vertexs_depth_in_its_first_uv() {
    let water = WaterMesh {
        chunk: ChunkCoord::new(0, 0, 0),
        size: [2, 1],
        positions: vec![[0.5, 1.0, 0.5], [1.5, 0.2, 0.5]],
        normals: vec![[0.0, 1.0, 0.0]; 2],
        depths: vec![0.8, 0.0],
        indices: Vec::new(),
    };

    let mesh = water_mesh(&water);

    let Some(VertexAttributeValues::Float32x2(uvs)) = mesh.attribute(Mesh::ATTRIBUTE_UV_0) else {
        panic!("no first UV");
    };
    assert_eq!(uvs, &vec![[0.8, 0.0], [0.0, 0.0]]);
}

#[test]
fn a_chunks_ambience_is_the_runtimes() {
    // The water checks' valley with the default ambience, its river given as a row.
    let text = std::fs::read_to_string(format!(
        "{}/../tests/fixtures/water.world.ron",
        env!("CARGO_MANIFEST_DIR")
    ))
    .expect("the water pack")
    .replacen(
        "stages: [",
        r#"ambience: [
            (key: "water_river", kind: River(curves: "rivers", height: "terrain")),
            (key: "water_lake", kind: Lake(lakes: "lakes", height: "terrain")),
        ],
        stages: ["#,
        1,
    );
    let pack = Arc::new(Pack::parse(&text).expect("a valid pack"));
    let runtime = {
        let pack = Arc::clone(&pack);
        move || {
            let mut facts = Facts::new(Arc::clone(&pack), 9).expect("facts");
            let river = GivenRow {
                id: 1,
                values: BTreeMap::from([
                    ("x0".to_owned(), Value::Number(2.0)),
                    ("y0".to_owned(), Value::Number(32.0)),
                    ("x1".to_owned(), Value::Number(62.0)),
                    ("y1".to_owned(), Value::Number(32.0)),
                    ("width".to_owned(), Value::Number(1.5)),
                ]),
            };
            facts.give("rivers", vec![river]).expect("the river");
            let mut runtime = Runtime::new(Arc::clone(&pack), 9, SETTINGS.chunk);
            runtime.set_facts(facts).expect("facts");
            runtime
        }
    };
    let mut app = App::new();
    let build = runtime.clone();
    app.add_plugins(WaveForgeStagesPlugin::new(
        &["rivers", "terrain", "lakes"],
        SETTINGS,
        move || Ok(build()),
    ))
    .add_systems(Startup, |mut commands: Commands| {
        commands.spawn((
            GlobalTransform::from_translation(Vec3::new(56.0, 0.0, 64.0)),
            GenerationFocus::new(2),
        ));
    });
    let chunks = [ChunkCoord::new(3, 4, 0), ChunkCoord::new(3, 3, 0)];
    let mut direct = runtime();
    direct
        .request(
            &[FocusPoint::new(ChunkCoord::new(3, 4, 0), 2)],
            &["rivers", "terrain", "lakes"],
        )
        .expect("stages");
    direct.run_until_idle().expect("the stages run");

    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        chunks
            .iter()
            .all(|&c| stages.ambience(c, pack.ambience()).is_some())
    });

    let stages = app.world().resource::<WaveForgeStages>();
    for chunk in chunks {
        let expected = direct.ambience(chunk, SETTINGS.cell_size.to_array());
        assert_eq!(
            stages.ambience(chunk, pack.ambience()),
            expected,
            "chunk {chunk:?}"
        );
    }
    let along = stages
        .ambience(chunks[0], pack.ambience())
        .expect("arrived");
    assert!(
        along.iter().any(|emitter| emitter.key == "water_river"),
        "no river sound"
    );
}

#[test]
fn a_ground_mesh_has_a_vertex_per_column_and_its_neighbours_edge() {
    let mut app = app_with(plugin().with_ground("height"));
    let origin = ChunkCoord::new(0, 0, 0);
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .ground(origin)
            .is_some()
    });
    let ground = app
        .world()
        .resource::<WaveForgeStages>()
        .ground(origin)
        .expect("arrived");

    let mesh = ground_mesh(ground);

    assert_eq!(ground.size, [9, 9]);
    assert_eq!(mesh.count_vertices(), ground.positions.len());
    assert_eq!(
        mesh.indices().expect("indexed").len(),
        ground.levels[0].indices.len()
    );
}

#[test]
fn moving_away_drops_the_ground() {
    let mut app = app_with(plugin().with_ground("height"));
    let origin = ChunkCoord::new(0, 0, 0);
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .ground(origin)
            .is_some()
    });

    app.add_systems(
        Update,
        |mut focus: Query<&mut GlobalTransform, With<GenerationFocus>>| {
            for mut at in &mut focus {
                *at = GlobalTransform::from_translation(Vec3::new(800.0, 0.0, 800.0));
            }
        },
    );
    run_until(&mut app, |app| {
        app.world()
            .resource::<Seen>()
            .grounds_dropped
            .contains(&origin)
    });

    assert!(
        app.world()
            .resource::<WaveForgeStages>()
            .ground(origin)
            .is_none()
    );
}

#[test]
fn categories_arrive_as_the_runtime_generates_them() {
    let mut app = app();
    let mut direct = runtime();
    direct
        .request(&[FocusPoint::new(ChunkCoord::new(0, 0, 0), 1)], &["cover"])
        .expect("stages");
    direct.run_until_idle().expect("the stages run");

    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        around_origin()
            .iter()
            .all(|&c| stages.categories("cover", c).is_some())
    });

    let stages = app.world().resource::<WaveForgeStages>();
    for chunk in around_origin() {
        assert_eq!(
            stages.categories("cover", chunk),
            direct.categories("cover", chunk),
            "{chunk:?}"
        );
    }
}

#[test]
fn each_stage_reports_what_it_has_cost() {
    let mut app = app();

    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        !stages.timings().is_empty()
            && stages
                .timings()
                .iter()
                .all(|(_, timing)| timing.products >= 9)
    });

    let stages = app.world().resource::<WaveForgeStages>();
    let names: Vec<&str> = stages
        .timings()
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    assert_eq!(names, ["height", "trees", "cover"]);
}

/// A straight line across each region, at a row hashed from its west edge.
struct Lines;

impl wave_forge::stages::regions::RegionJob for Lines {
    fn run(
        &self,
        input: &wave_forge::stages::regions::RegionInput<'_>,
    ) -> Result<wave_forge::stages::regions::Attempt, wave_forge::stages::StageError> {
        use wave_forge::stages::regions::{Attempt, Curve, CurveId, Edge};
        let ([x0, y0], [x1, _]) = input.columns();
        let row = y0 as f32 + (input.edge_hash(Edge::West, 0) % 8) as f32;
        Ok(Attempt::Accepted(vec![Curve {
            id: CurveId::Region {
                region: input.region(),
                index: 0,
            },
            points: vec![[x0 as f32, row], [x1 as f32 + 1.0, row]],
            values: vec![0.0, 0.0],
            heights: Vec::new(),
        }]))
    }
}

const REGIONS: &str = r#"(
    version: 1,
    stages: [
        (name: "lines", kind: Region(job: "lines", region: 2)),
    ],
)"#;

fn lines_runtime() -> Runtime {
    Runtime::new(
        Arc::new(Pack::parse(REGIONS).expect("a valid pack")),
        4,
        SETTINGS.chunk,
    )
    .with_region_job("lines", Lines)
}

#[test]
fn a_region_jobs_curves_arrive_as_the_runtime_makes_them() {
    let mut app = app_with(WaveForgeStagesPlugin::new(&["lines"], SETTINGS, || {
        Ok(lines_runtime())
    }));
    let mut direct = lines_runtime();
    direct
        .request(&[FocusPoint::new(ChunkCoord::new(0, 0, 0), 1)], &["lines"])
        .expect("stages");
    direct.run_until_idle().expect("the stages run");

    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        around_origin()
            .iter()
            .all(|&c| stages.curves("lines", c).is_some())
    });

    let stages = app.world().resource::<WaveForgeStages>();
    for chunk in around_origin() {
        assert_eq!(
            stages.curves("lines", chunk),
            direct.curves("lines", chunk),
            "{chunk:?}"
        );
    }
}

const FACTS: &str = r#"(
    version: 1,
    tables: [(name: "villages", kind: Given(columns: [("population", Number)]))],
    stages: [(name: "wealth", kind: Field(Add(Noise(frequency: 0.05, octaves: 2), Row("villages", "population"))))],
)"#;

/// Facts for `pack`, the pack the runtime was made with, with one village of `population`.
fn villages(pack: &Arc<Pack>, population: f32) -> Facts {
    let mut facts = Facts::new(Arc::clone(pack), 4).expect("facts");
    facts
        .give(
            "villages",
            vec![GivenRow {
                id: 1,
                values: BTreeMap::from([("population".to_owned(), Value::Number(population))]),
            }],
        )
        .expect("villages");
    facts
}

#[test]
fn new_facts_drop_the_stages_that_read_them_and_regenerate_them() {
    let pack = Arc::new(Pack::parse(FACTS).expect("a valid pack"));
    let (for_thread, facts) = (Arc::clone(&pack), villages(&pack, 10.0));
    let mut app = app_with(WaveForgeStagesPlugin::new(
        &["wealth"],
        SETTINGS,
        move || {
            let mut runtime = Runtime::new(for_thread, 4, SETTINGS.chunk);
            runtime
                .set_facts(facts)
                .map_err(|error| error.to_string())?;
            runtime
                .focus("villages", RowId(vec![1]))
                .map_err(|error| error.to_string())?;
            Ok(runtime)
        },
    ));
    let origin = ChunkCoord::new(0, 0, 0);
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .field("wealth", origin)
            .is_some()
    });
    let before = app
        .world()
        .resource::<WaveForgeStages>()
        .field("wealth", origin)
        .expect("arrived")
        .values
        .clone();

    app.world()
        .resource::<WaveForgeStages>()
        .set_facts(villages(&pack, 60.0));
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .field("wealth", origin)
            .is_some_and(|field| field.values != before)
    });

    let after = &app
        .world()
        .resource::<WaveForgeStages>()
        .field("wealth", origin)
        .expect("arrived")
        .values;
    assert!(
        app.world()
            .resource::<Seen>()
            .dropped
            .contains(&("wealth".to_owned(), origin))
    );
    for (low, high) in before.iter().zip(after) {
        assert!((high - low - 50.0).abs() < 1e-3, "{low} then {high}");
    }
}

const PAINTED: &str = r#"(
    version: 1,
    stages: [(name: "biome", kind: Painted(painting: "map", origin: (-64.0, -64.0), cell: 128.0,
        legend: [((0, 128, 0), "forest"), ((0, 0, 255), "sea")], otherwise: "sea"))],
)"#;

/// A painting of one pixel of `colour`, covering the chunks around the origin.
fn one_pixel(colour: [u8; 4]) -> Painting {
    Painting {
        width: 1,
        height: 1,
        pixels: vec![colour],
    }
}

#[test]
fn a_new_painting_drops_the_stages_that_read_it_and_regenerates_them() {
    let pack = Arc::new(Pack::parse(PAINTED).expect("a valid pack"));
    let names = pack.kind("biome").expect("a stage").categories();
    let sea = names.iter().position(|name| *name == "sea").expect("sea") as u8;
    let mut app = app_with(WaveForgeStagesPlugin::new(
        &["biome"],
        SETTINGS,
        move || {
            let mut runtime = Runtime::new(Arc::clone(&pack), 4, SETTINGS.chunk);
            runtime
                .give_painting("map", one_pixel([0, 128, 0, 255]))
                .map_err(|error| error.to_string())?;
            Ok(runtime)
        },
    ));
    let origin = ChunkCoord::new(0, 0, 0);
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .categories("biome", origin)
            .is_some()
    });
    let before = app
        .world()
        .resource::<WaveForgeStages>()
        .categories("biome", origin)
        .expect("arrived")
        .values
        .clone();

    app.world()
        .resource::<WaveForgeStages>()
        .give_painting("map", one_pixel([0, 0, 255, 255]));
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .categories("biome", origin)
            .is_some_and(|categories| categories.values.iter().all(|&c| c == sea))
    });

    assert!(before.iter().all(|&c| c != sea), "{before:?}");
    assert!(
        app.world()
            .resource::<Seen>()
            .dropped
            .contains(&("biome".to_owned(), origin))
    );
}

#[test]
fn a_target_with_a_radius_of_its_own_reaches_past_the_focus() {
    let mut app = app_with(plugin().with_radius("height", 3));

    // Stages generate in the pack's order, cover last, so once cover has the focus's whole ring
    // every trees chunk a radius would give has had its turn.
    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        stages.field("height", ChunkCoord::new(3, 0, 0)).is_some()
            && around_origin()
                .into_iter()
                .all(|chunk| stages.categories("cover", chunk).is_some())
    });

    let stages = app.world().resource::<WaveForgeStages>();
    assert!(stages.points("trees", ChunkCoord::new(1, 0, 0)).is_some());
    assert!(stages.points("trees", ChunkCoord::new(2, 0, 0)).is_none());
    assert!(stages.field("height", ChunkCoord::new(4, 0, 0)).is_none());
}

/// The trees in the chunk at the origin, once they have arrived.
fn trees_at_origin(app: &mut App) -> Vec<wave_forge::stages::Point> {
    let origin = ChunkCoord::new(0, 0, 0);
    run_until(app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .points("trees", origin)
            .is_some()
    });
    app.world()
        .resource::<WaveForgeStages>()
        .points("trees", origin)
        .expect("arrived")
        .to_vec()
}

#[test]
fn a_save_made_in_one_app_brings_a_felled_tree_back_felled_in_another() {
    let mut first = app();
    let felled = trees_at_origin(&mut first)[0].clone();
    let mut edits = Edits::default();
    edits.push(Edit::Remove {
        point: PointId::from(felled.id),
        at: [felled.position[0], felled.position[1]],
    });
    first
        .world()
        .resource::<WaveForgeStages>()
        .set_edits(edits.clone());
    first.world().resource::<WaveForgeStages>().request_save();
    run_until(&mut first, |app| {
        !app.world().resource::<Seen>().saves.is_empty()
    });
    let save = first.world().resource::<Seen>().saves[0].clone();

    let mut second = app();
    second
        .world()
        .resource::<WaveForgeStages>()
        .load(save.clone());
    let trees = trees_at_origin(&mut second);

    assert_eq!(save.edits, edits);
    assert!(trees.iter().all(|tree| tree.id != felled.id), "{trees:?}");
}

const VILLAGE: &str = r#"(
    version: 1,
    stages: [
        (name: "ground", kind: Field(Mul(Noise(frequency: 0.03, octaves: 2), Constant(12.0)))),
        (name: "villages", kind: Sites(height: "ground", region: 6, size: (2, 3), chance: 1.0)),
        (name: "village", kind: Assemble(sites: "villages", start: "square", max: 14, min: 5, pieces: [
            (name: "square", size: (4, 4, 1), doors: [
                (at: (3, 1, 0), facing: East, kind: "street"),
                (at: (0, 2, 0), facing: West, kind: "street"),
            ]),
            (name: "street", size: (1, 4, 1), weight: 3, doors: [
                (at: (0, 0, 0), facing: South, kind: "street"),
                (at: (0, 3, 0), facing: North, kind: "street"),
                (at: (0, 1, 0), facing: East, kind: "house"),
                (at: (0, 2, 0), facing: West, kind: "house"),
            ]),
            (name: "house", size: (3, 3, 1), weight: 2, doors: [(at: (1, 0, 0), facing: South, kind: "house")]),
        ])),
    ],
)"#;

#[test]
fn an_assembled_house_placed_by_its_transform_opens_its_door_onto_a_street() {
    let pack = Arc::new(Pack::parse(VILLAGE).expect("a valid pack"));
    let for_thread = Arc::clone(&pack);
    let mut app = app_with(
        WaveForgeStagesPlugin::new(&["village"], SETTINGS, move || {
            Ok(Runtime::new(for_thread, 21, SETTINGS.chunk))
        })
        .with_radius("village", 4),
    );
    let area: Vec<ChunkCoord> = (-4..=4)
        .flat_map(|y| (-4..=4).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect();
    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        area.iter()
            .all(|&chunk| stages.stamps("village", chunk).is_some())
    });
    let stages = app.world().resource::<WaveForgeStages>();
    let mut stamps: Vec<Stamp> = Vec::new();
    for &chunk in &area {
        for stamp in stages.stamps("village", chunk).expect("arrived") {
            if !stamps.contains(stamp) {
                stamps.push(stamp.clone());
            }
        }
    }
    let column = |at: Vec3| {
        (
            (at.x / SETTINGS.cell_size.x).floor() as i64,
            (at.z / SETTINGS.cell_size.z).floor() as i64,
        )
    };
    let covers = |stamp: &Stamp, (x, y): (i64, i64)| {
        (stamp.min[0]..stamp.max[0]).contains(&x) && (stamp.min[1]..stamp.max[1]).contains(&y)
    };

    let mut checked = 0;
    for house in stamps.iter().filter(|stamp| &*stamp.piece == "house") {
        let transform = stages.stamp_transform(house);
        let door = column(transform.transform_point(Vec3::new(0.0, 0.0, -SETTINGS.cell_size.z)));
        let outside =
            column(transform.transform_point(Vec3::new(0.0, 0.0, -2.0 * SETTINGS.cell_size.z)));
        assert!(covers(house, door), "{house:?}: door at {door:?}");
        if (-32..40).contains(&outside.0) && (-32..40).contains(&outside.1) {
            assert!(
                stamps
                    .iter()
                    .any(|other| &*other.piece == "street" && covers(other, outside)),
                "{house:?}: its door at {door:?} opens onto no street"
            );
            checked += 1;
        }
    }
    assert!(checked >= 3, "{checked} houses checked");
}

#[derive(bevy_ecs::prelude::Component)]
struct Tree;

#[derive(bevy_ecs::prelude::Component)]
struct House;

/// The placed entities of a marker, with their transforms and what they stand for.
fn placed<T: bevy_ecs::prelude::Component>(app: &mut App) -> Vec<(Transform, Placed)> {
    let mut query = app
        .world_mut()
        .query_filtered::<(&Transform, &Placed), With<T>>();
    query
        .iter(app.world())
        .map(|(transform, placed)| (*transform, placed.clone()))
        .collect()
}

#[test]
fn every_tree_of_a_bound_kind_gets_an_entity_that_goes_with_its_chunk() {
    let mut app = app();
    app.insert_resource(StagePlacements::default().bind("tree", |entity| {
        entity.insert(Tree);
    }));
    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        around_origin()
            .iter()
            .all(|&chunk| stages.points("trees", chunk).is_some())
    });
    let spawned = app.world().resource::<Messages<InstanceSpawned>>().len();

    let trees = placed::<Tree>(&mut app);

    let stages = app.world().resource::<WaveForgeStages>();
    let mut expected = 0;
    for chunk in around_origin() {
        for point in stages.points("trees", chunk).expect("arrived") {
            expected += 1;
            let entity = trees
                .iter()
                .find(|(_, placed)| placed.id == point.id)
                .expect("an entity for every tree");
            assert_eq!(entity.0, stages.transform_of(point));
            assert_eq!(entity.1.chunk, chunk);
        }
    }
    assert_eq!(trees.len(), expected);
    assert!(spawned > 0);

    app.add_systems(
        Update,
        |mut focus: Query<&mut GlobalTransform, With<GenerationFocus>>| {
            for mut at in &mut focus {
                *at = GlobalTransform::from_translation(Vec3::new(800.0, 0.0, 800.0));
            }
        },
    );
    run_until(&mut app, |app| {
        app.world()
            .resource::<Seen>()
            .dropped
            .contains(&("trees".to_owned(), ChunkCoord::new(0, 0, 0)))
    });
    let trees = placed::<Tree>(&mut app);
    let stages = app.world().resource::<WaveForgeStages>();
    assert!(
        trees
            .iter()
            .all(|(_, placed)| stages.points("trees", placed.chunk).is_some())
    );
}

/// What the second of a kind's two bindings gives.
#[derive(bevy_ecs::prelude::Component)]
struct Second;

#[test]
fn a_point_takes_its_variants_binding_and_carries_its_look_as_its_tag() {
    let mut app = app();
    app.insert_resource(
        StagePlacements::default()
            .bind("tree", |entity| {
                entity.insert(Tree);
            })
            .bind("tree", |entity| {
                entity.insert((Tree, Second));
            }),
    );
    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        around_origin()
            .iter()
            .all(|&chunk| stages.points("trees", chunk).is_some())
    });

    let mut query = app
        .world_mut()
        .query_filtered::<(&Placed, &MeshTag, Has<Second>), With<Tree>>();
    let entities: Vec<(Placed, u32, bool)> = query
        .iter(app.world())
        .map(|(placed, tag, second)| (placed.clone(), tag.value, second))
        .collect();

    let stages = app.world().resource::<WaveForgeStages>();
    let mut variants = [0; 3];
    for chunk in around_origin() {
        for point in stages.points("trees", chunk).expect("arrived") {
            let (_, tag, second) = entities
                .iter()
                .find(|(placed, _, _)| placed.id == point.id)
                .expect("an entity for every tree");
            // Three variants over two bindings: the third takes the first again.
            assert_eq!(*second, point.variant == 1, "variant {}", point.variant);
            assert_eq!(*tag, point.look());
            variants[usize::from(point.variant)] += 1;
        }
    }
    assert!(variants.iter().all(|&count| count > 0), "{variants:?}");
}

#[test]
fn a_piece_overlapping_several_chunks_gets_one_entity() {
    let pack = Arc::new(Pack::parse(VILLAGE).expect("a valid pack"));
    let mut app = app_with(
        WaveForgeStagesPlugin::new(&["village"], SETTINGS, move || {
            Ok(Runtime::new(pack, 21, SETTINGS.chunk))
        })
        .with_radius("village", 4),
    );
    app.insert_resource(StagePlacements::default().bind("house", |entity| {
        entity.insert(House);
    }));
    let area: Vec<ChunkCoord> = (-4..=4)
        .flat_map(|y| (-4..=4).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect();
    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        area.iter()
            .all(|&chunk| stages.stamps("village", chunk).is_some())
    });

    let houses = placed::<House>(&mut app);

    let stages = app.world().resource::<WaveForgeStages>();
    let mut owned = std::collections::BTreeSet::new();
    for &chunk in &area {
        for stamp in stages.stamps("village", chunk).expect("arrived") {
            if &*stamp.piece == "house" && stamp.id.chunk == chunk {
                owned.insert(stamp.id);
            }
        }
    }
    let ids: std::collections::BTreeSet<_> = houses.iter().map(|(_, placed)| placed.id).collect();
    assert!(owned.len() >= 3, "{} houses", owned.len());
    assert_eq!(houses.len(), ids.len(), "no house placed twice");
    assert_eq!(ids, owned);
}

/// A pack with ground at full detail near the focus and at a coarse scale of 8 beyond it.
const CAVE: &str = r#"(
    version: 1,
    stages: [
        (name: "level", kind: Cave(region: 8, depth: (-30.0, -10.0), patterns: [Star],
            count: (4, 6), apart: 12.0, rerolls: 8, rooms: [(name: "cavern", size: (7, 7, 5))])),
        (name: "enemies", kind: Spawn(cave: "level", budget: 4, kinds: [(kind: "grunt", cost: 1)])),
    ],
)"#;

#[derive(bevy_ecs::prelude::Component)]
struct Cavern;

#[derive(bevy_ecs::prelude::Component)]
struct Grunt;

#[test]
fn a_caves_rooms_and_its_spawned_points_get_an_entity_each() {
    let pack = Arc::new(Pack::parse(CAVE).expect("a valid pack"));
    let mut app = app_with(
        WaveForgeStagesPlugin::new(&["level", "enemies"], SETTINGS, move || {
            Ok(Runtime::new(pack, 5, SETTINGS.chunk))
        })
        .with_radius("level", 4)
        .with_radius("enemies", 4),
    );
    app.insert_resource(
        StagePlacements::default()
            .bind("cavern", |entity| {
                entity.insert(Cavern);
            })
            .bind("grunt", |entity| {
                entity.insert(Grunt);
            }),
    );
    let area: Vec<ChunkCoord> = (-4..=4)
        .flat_map(|y| (-4..=4).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect();
    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        area.iter().all(|&chunk| {
            stages.stamps("level", chunk).is_some() && stages.points("enemies", chunk).is_some()
        })
    });

    let caverns = placed::<Cavern>(&mut app);
    let grunts = placed::<Grunt>(&mut app);

    let stages = app.world().resource::<WaveForgeStages>();
    let (mut rooms, mut spawns) = (
        std::collections::BTreeSet::new(),
        std::collections::BTreeSet::new(),
    );
    for &chunk in &area {
        for stamp in stages.stamps("level", chunk).expect("arrived") {
            if stamp.id.chunk == chunk {
                rooms.insert(stamp.id);
            }
        }
        for point in stages.points("enemies", chunk).expect("arrived") {
            spawns.insert(point.id);
        }
    }
    let ids = |placed: &[(Transform, Placed)]| {
        placed
            .iter()
            .map(|(_, placed)| placed.id)
            .collect::<std::collections::BTreeSet<_>>()
    };
    assert!(
        rooms.len() >= 4 && spawns.len() >= 16,
        "{rooms:?} {spawns:?}"
    );
    assert_eq!((caverns.len(), ids(&caverns)), (rooms.len(), rooms));
    assert_eq!((grunts.len(), ids(&grunts)), (spawns.len(), spawns));
}

const FAR_PACK: &str = r#"(
    version: 1,
    stages: [
        (name: "height", kind: Field(Mul(Noise(frequency: 0.01, octaves: 3), Constant(10.0)))),
        (name: "far", scale: 8, kind: Field(Mul(Noise(frequency: 0.01, octaves: 3), Constant(10.0)))),
        (name: "far_surface", scale: 8, kind: Rules(rules: [(category: "high", when: [Greater(Input("far"), Constant(0.0))])], otherwise: "low")),
        (name: "far_occlusion", scale: 8, kind: Horizon(input: "far", reach: 4)),
    ],
)"#;

/// The first far ground's chunk over the player.
const FAR_ORIGIN: FarChunk = FarChunk {
    level: 0,
    chunk: ChunkCoord { x: 0, y: 0, z: 0 },
};

fn far_app() -> App {
    app_with(
        WaveForgeStagesPlugin::new(&["height", "far"], SETTINGS, || {
            Ok(Runtime::new(
                Arc::new(Pack::parse(FAR_PACK).expect("a valid pack")),
                4,
                SETTINGS.chunk,
            ))
        })
        .with_ground("height")
        .with_far_ground("far", 8)
        .with_radius("far", 24),
    )
}

#[test]
fn a_far_grounds_material_holds_its_categories_on_its_grid_of_coarse_columns() {
    let mut app = app_with(
        WaveForgeStagesPlugin::new(&["height", "far", "far_surface"], SETTINGS, || {
            Ok(Runtime::new(
                Arc::new(Pack::parse(FAR_PACK).expect("a valid pack")),
                4,
                SETTINGS.chunk,
            ))
        })
        .with_ground("height")
        .with_far_ground("far", 8)
        .with_far_ground_materials("far_surface")
        .with_radius("far", 24)
        .with_radius("far_surface", 24),
    );
    let chunk = ChunkCoord::new(1, 0, 0);
    let at = FarChunk { level: 0, chunk };
    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        stages.far_ground(at).is_some() && stages.categories("far_surface", chunk).is_some()
    });
    let stages = app.world().resource::<WaveForgeStages>();
    let mut images = Assets::<Image>::default();

    let material = far_ground_material(
        stages,
        at,
        |category| category + 3,
        StandardMaterial::default(),
        Handle::default(),
        &mut images,
    )
    .expect("its far ground and its categories arrived");

    // A coarse column of 8 cells to a lattice chunk of 8: one far square a chunk, 9 vertices a side
    // for the 8 chunks a coarse chunk covers, 16 world units apart.
    let far = stages.far_ground(at).expect("built");
    let columns = stages.categories("far_surface", chunk).expect("arrived");
    let expected: Vec<u8> =
        wave_forge::far_ground_categories(far, columns, 8, SETTINGS.cell_size.to_array())
            .into_iter()
            .take(9 * 9)
            .map(|category| category + 3)
            .collect();
    let ids = images.get(&material.extension.materials).expect("the ids");
    assert_eq!((ids.width(), ids.height()), (9, 9));
    assert_eq!(ids.data.as_deref(), Some(expected.as_slice()));
    let corner = stages.far_ground_corner(at);
    assert_eq!(
        material.extension.grid,
        Vec4::new(corner.x, corner.z, 16.0, 16.0)
    );
    assert_eq!(
        material.extension.layout,
        Vec4::new(1.0 / 16.0, 1.0 / 16.0, 8.0, 0.0)
    );
    assert_ne!(material.extension.layout, GroundMaterials::NEAR_LAYOUT);
}

#[test]
fn a_far_grounds_channels_hold_each_vertexs_cavity_from_the_coarse_column_under_it() {
    let mut app = app_with(
        WaveForgeStagesPlugin::new(&["height", "far", "far_occlusion"], SETTINGS, || {
            Ok(Runtime::new(
                Arc::new(Pack::parse(FAR_PACK).expect("a valid pack")),
                4,
                SETTINGS.chunk,
            ))
        })
        .with_ground("height")
        .with_far_ground("far", 8)
        .with_radius("far", 24)
        .with_radius("far_occlusion", 24),
    );
    let chunk = ChunkCoord::new(1, 0, 0);
    let at = FarChunk { level: 0, chunk };
    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        stages.far_ground(at).is_some() && stages.field("far_occlusion", chunk).is_some()
    });
    let stages = app.world().resource::<WaveForgeStages>();

    let channels = far_ground_channels(stages, at, "far_occlusion")
        .expect("its far ground and its cavity arrived");

    // As the material's ids: 9 vertices a side, each the value of the coarse column under it, as
    // red of four floats, the rest zero.
    let far = stages.far_ground(at).expect("built");
    let field = stages.field("far_occlusion", chunk).expect("arrived");
    let expected: Vec<f32> =
        wave_forge::far_ground_values(far, field, 8, SETTINGS.cell_size.to_array())
            .into_iter()
            .take(9 * 9)
            .flat_map(|value| [value, 0.0, 0.0, 0.0])
            .collect();
    assert_eq!((channels.width(), channels.height()), (9, 9));
    let held: Vec<f32> = channels
        .data
        .as_deref()
        .expect("data")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&bytes| f32::from_le_bytes(bytes))
        .collect();
    assert_eq!(held, expected);
    assert!(
        held.iter().any(|&value| value > 0.0),
        "no vertex is occluded"
    );
}

#[test]
fn the_far_ground_is_the_librarys_and_leaves_out_the_chunks_with_ground() {
    let mut app = far_app();

    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        stages.far_ground(FAR_ORIGIN).is_some() && stages.ground(ChunkCoord::new(0, 0, 0)).is_some()
    });

    let stages = app.world().resource::<WaveForgeStages>();
    let origin = ChunkCoord::new(0, 0, 0);
    let expected = wave_forge::far_ground(
        origin,
        8,
        |at| stages.field("far", at),
        SETTINGS.cell_size.to_array(),
        |fine| stages.ground(fine),
    )
    .expect("the fields around it arrived");
    assert_eq!(stages.far_ground(FAR_ORIGIN), Some(&expected));
    assert_eq!(
        stages.far_ground_corner(FAR_ORIGIN),
        stages.chunk_corner(origin)
    );
    let far = far_ground_mesh(stages, FAR_ORIGIN).expect("built");
    // A grid vertex per lattice chunk or finer along each side, and a skirt below two of the sides.
    let side = 8 * wave_forge::far_steps(SETTINGS.chunk[0], 8) as usize + 1;
    assert_eq!(
        far.count_vertices(),
        expected.positions.len() + 2 * side,
        "the mesh holds the far ground's vertices and its skirt's"
    );
}

#[test]
fn moving_away_drops_the_far_ground() {
    let mut app = far_app();
    app.init_resource::<Drawn>()
        .add_systems(Update, draw.after(WaveForgeStagesSystems));
    let drawn = |app: &App| app.world().resource::<Drawn>().0.contains(&FAR_ORIGIN);
    run_until(&mut app, |app| drawn(app));

    let mut focus = app
        .world_mut()
        .query_filtered::<&mut GlobalTransform, With<GenerationFocus>>();
    for mut at in focus.iter_mut(app.world_mut()) {
        *at = GlobalTransform::from_translation(Vec3::new(8000.0, 0.0, 8000.0));
    }
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .far_ground(FAR_ORIGIN)
            .is_none()
    });

    assert!(
        !drawn(&app),
        "its chunk is gone but never announced as dropped"
    );
}

/// Two levels of one ground, at scales of 4 and 8: the first reaches 12 chunks, its radius less a
/// chunk of each, and the last 40.
fn levels_app() -> App {
    const PACK: &str = r#"(
        version: 1,
        stages: [
            (name: "height", kind: Field(Mul(Noise(frequency: 0.02, octaves: 3, name: Some("hills")), Constant(20.0)))),
            (name: "far", scale: 4, kind: Field(Mul(Noise(frequency: 0.02, octaves: 3, name: Some("hills")), Constant(20.0)))),
            (name: "farther", scale: 8, kind: Field(Mul(Noise(frequency: 0.02, octaves: 3, name: Some("hills")), Constant(20.0)))),
        ],
    )"#;
    app_with(
        WaveForgeStagesPlugin::new(&["height", "far", "farther"], SETTINGS, || {
            Ok(Runtime::new(
                Arc::new(Pack::parse(PACK).expect("a valid pack")),
                4,
                SETTINGS.chunk,
            ))
        })
        .with_ground("height")
        .with_far_ground("far", 4)
        .with_far_ground("farther", 8)
        .with_radius("far", 24)
        .with_radius("farther", 48),
    )
}

/// The far ground's chunks a game has spawned by its messages.
#[derive(Resource, Default)]
struct Drawn(std::collections::BTreeSet<FarChunk>);

fn draw(
    mut drawn: ResMut<Drawn>,
    mut dropped: MessageReader<FarGroundDropped>,
    mut ready: MessageReader<FarGroundReady>,
) {
    for FarGroundDropped(at) in dropped.read() {
        assert!(drawn.0.remove(at), "{at:?} was dropped but never drawn");
    }
    drawn.0.extend(ready.read().map(|&FarGroundReady(at)| at));
}

/// How many of `drawn`'s chunks cover the lattice chunk `(x, y)`.
fn covering(drawn: &Drawn, x: i32, y: i32) -> usize {
    let covers = |at: &&FarChunk| {
        let scale = [4, 8][at.level];
        at.chunk == ChunkCoord::new(x.div_euclid(scale), y.div_euclid(scale), 0)
    };
    drawn.0.iter().filter(covers).count()
}

#[test]
fn a_game_that_follows_the_messages_draws_every_place_in_reach_under_one_level() {
    let mut app = levels_app();
    app.init_resource::<Drawn>()
        .add_systems(Update, draw.after(WaveForgeStagesSystems));
    let settled = |app: &App, centre: i32| {
        let drawn = app.world().resource::<Drawn>();
        let near = FarChunk {
            level: 0,
            chunk: ChunkCoord::new(centre.div_euclid(4), centre.div_euclid(4), 0),
        };
        drawn.0.contains(&near)
            && (-40..=40).step_by(5).all(|x| {
                (-40..=40)
                    .step_by(5)
                    .all(|y| covering(drawn, centre + x, centre + y) == 1)
            })
    };

    run_until(&mut app, |app| settled(app, 0));
    let mut focus = app
        .world_mut()
        .query_filtered::<&mut GlobalTransform, With<GenerationFocus>>();
    for mut at in focus.iter_mut(app.world_mut()) {
        // The middle of the lattice chunk 20 along x and z, chunks being 16 units wide.
        *at = GlobalTransform::from_translation(Vec3::new(328.0, 0.0, 328.0));
    }
    run_until(&mut app, |app| settled(app, 20));

    let drawn = app.world().resource::<Drawn>();
    assert!(drawn.0.iter().any(|at| at.level == 1));
}

/// How many vertices each drawn chunk's mesh had when it was last announced.
#[derive(Resource, Default)]
struct Meshed(BTreeMap<FarChunk, usize>);

fn mesh_ready(
    stages: Res<WaveForgeStages>,
    mut meshed: ResMut<Meshed>,
    mut ready: MessageReader<FarGroundReady>,
) {
    for &FarGroundReady(at) in ready.read() {
        let mesh = far_ground_mesh(&stages, at).expect("announced");
        meshed.0.insert(at, mesh.count_vertices());
    }
}

#[test]
fn a_skirt_hangs_between_neighbours_and_where_a_level_ends_in_the_mesh_last_announced() {
    let mut app = levels_app();
    app.init_resource::<Drawn>()
        .init_resource::<Meshed>()
        .add_systems(Update, (draw, mesh_ready).after(WaveForgeStagesSystems));
    run_until(&mut app, |app| {
        let drawn = app.world().resource::<Drawn>();
        (-40..=40)
            .step_by(5)
            .all(|x| (-40..=40).step_by(5).all(|y| covering(drawn, x, y) == 1))
    });
    let world = app.world();
    let (drawn, meshed) = (&world.resource::<Drawn>().0, &world.resource::<Meshed>().0);
    let stages = world.resource::<WaveForgeStages>();

    let (mut open, mut closed) = (0, 0);
    for &at in drawn.iter().filter(|at| at.level == 0) {
        let ends = [(-1, 0), (1, 0), (0, -1), (0, 1)]
            .iter()
            .filter(|(dx, dy)| {
                let chunk = ChunkCoord::new(at.chunk.x + dx, at.chunk.y + dy, 0);
                // Towards lower x and y every chunk has one, for the neighbour there.
                dx + dy < 0 || !drawn.contains(&FarChunk { level: 0, chunk })
            })
            .count();
        let ground = stages.far_ground(at).expect("drawn").positions.len();
        let hung = meshed[&at] - ground;
        let side = 4 * wave_forge::far_steps(SETTINGS.chunk[0], 4) as usize + 1;
        assert_eq!(hung, ends * side, "{at:?}: {ends} edges");
        if ends == 2 {
            closed += 1;
        } else {
            open += 1;
        }
    }
    assert!(open > 0 && closed > 0, "{open} at the end, {closed} inside");
}

#[test]
#[should_panic(expected = "the far ground's materials \"kinds\" need the radius of \"far\"")]
fn a_far_grounds_materials_that_reach_less_far_are_refused() {
    let mut app = App::new();
    app.add_plugins(
        WaveForgeStagesPlugin::new(&["far", "kinds"], SETTINGS, || {
            unreachable!("refused before it is built")
        })
        .with_far_ground("far", 4)
        .with_far_ground_materials("kinds")
        .with_radius("far", 24)
        .with_radius("kinds", 20),
    );
}

#[test]
fn a_world_without_a_focus_drops_the_far_ground() {
    let mut app = levels_app();
    app.init_resource::<Drawn>()
        .add_systems(Update, draw.after(WaveForgeStagesSystems));
    run_until(&mut app, |app| {
        !app.world().resource::<Drawn>().0.is_empty()
    });

    let focuses: Vec<Entity> = app
        .world_mut()
        .query_filtered::<Entity, With<GenerationFocus>>()
        .iter(app.world())
        .collect();
    for focus in focuses {
        app.world_mut().despawn(focus);
    }

    run_until(&mut app, |app| app.world().resource::<Drawn>().0.is_empty());
}

#[test]
fn a_levels_mesh_carries_the_next_levels_surface_and_stays_within_its_bounds() {
    let mut app = levels_app();
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .far_ground(FAR_ORIGIN)
            .is_some()
    });
    let stages = app.world().resource::<WaveForgeStages>();
    let planet = 10_000.0;

    let mesh = far_ground_mesh(stages, FAR_ORIGIN).expect("built");
    let bounds = far_ground_bounds(stages, FAR_ORIGIN, planet).expect("built");

    let far = stages.far_ground(FAR_ORIGIN).expect("built");
    let expected = wave_forge::far_ground_coarser(
        far,
        4,
        8,
        |at| stages.field("farther", at),
        SETTINGS.cell_size.to_array(),
    )
    .expect("the next level's fields arrived");
    let Some(VertexAttributeValues::Float32x2(first)) = mesh.attribute(Mesh::ATTRIBUTE_UV_0) else {
        panic!("no first UV");
    };
    let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        panic!("no positions");
    };
    for (carried, next) in first.iter().zip(&expected) {
        assert_eq!(carried, &[next[0], next[1]]);
    }
    // The corner of a chunk of 4 that begins where the level ends, 12 out, of 16 units a chunk.
    let away = 2.0 * (16.0_f32 * 16.0).powi(2);
    let drop = away / (2.0 * planet);
    let (low, high) = (bounds.min().y, bounds.max().y);
    for (&[_, y, _], &[next, _]) in positions.iter().zip(first) {
        assert!(y.min(next) - drop >= low - 1e-3 && y.max(next) <= high + 1e-3);
    }
}

#[test]
fn the_ground_height_is_the_librarys_where_the_ground_is() {
    let mut app = app_with(plugin().with_ground("height"));
    let origin = ChunkCoord::new(0, 0, 0);
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .ground(origin)
            .is_some()
    });

    let stages = app.world().resource::<WaveForgeStages>();
    for (x, z) in [(1.0, 1.0), (5.3, 9.7), (13.1, 2.2), (15.0, 15.0)] {
        let got = stages.ground_height(Vec3::new(x, 100.0, z));

        let expected = wave_forge::ground_height(
            [x, z],
            SETTINGS.chunk,
            |at| stages.field("height", at),
            SETTINGS.cell_size.to_array(),
        );
        assert!(got.is_some(), "({x}, {z}) is on the ground");
        assert_eq!(got, expected, "({x}, {z})");
    }
}

#[test]
fn the_noise_configuration_is_reflected_and_registered() {
    use bevy_reflect::GetPath;
    use wave_forge::noise::NoiseConfig;
    let app = app();
    let mut noise = NoiseConfig::default();

    *noise
        .path_mut::<f32>("frequency")
        .expect("a reflected field") = 0.25;

    assert_eq!(noise.frequency, 0.25);
    let registry = app
        .world()
        .resource::<bevy_ecs::reflect::AppTypeRegistry>()
        .read();
    assert!(
        registry
            .get(std::any::TypeId::of::<NoiseConfig>())
            .is_some(),
        "the plugin registers the noise configuration"
    );
}

/// A cave volume, solid along its lowest level and empty along its highest.
const VOLUME_PACK: &str = r#"(
    version: 1,
    noises: {
        "caves": (noise_type: SimplexSmooth, seed: 11, frequency: 0.12, fractal_octaves: 2),
    },
    stages: [
        (name: "caves", kind: Volume(
            density: Max(Min(FastNoise("caves"), Sub(Constant(5.0), Z)), Sub(Constant(-3.0), Z)),
            bottom: -4,
            top: 6,
            materials: Some((rules: [(category: "high", when: [Greater(Z, Constant(0.0))])], otherwise: "low")),
        )),
    ],
)"#;

#[test]
fn each_chunks_surface_is_the_librarys_and_goes_with_its_volume() {
    let mut app = app_with(
        WaveForgeStagesPlugin::new(&["caves"], SETTINGS, || {
            Ok(Runtime::new(
                Arc::new(Pack::parse(VOLUME_PACK).expect("a valid pack")),
                4,
                SETTINGS.chunk,
            ))
        })
        .with_volume("caves"),
    );
    let origin = ChunkCoord::new(0, 0, 0);
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .surface(origin)
            .is_some()
    });

    let stages = app.world().resource::<WaveForgeStages>();
    let expected = volume_mesh(
        origin,
        |at| stages.volume("caves", at),
        SETTINGS.cell_size.to_array(),
    )
    .expect("the volumes around it arrived");
    assert!(!expected.indices.is_empty());
    assert_eq!(stages.surface(origin), Some(&expected));
    assert_eq!(
        surface_mesh(&expected).count_vertices(),
        expected.positions.len()
    );
    let palette = [Color::srgb(0.2, 0.7, 0.2), Color::srgb(0.5, 0.5, 0.5)];
    let coloured = coloured_surface_mesh(&expected, &palette);
    let Some(VertexAttributeValues::Float32x4(colours)) = coloured.attribute(Mesh::ATTRIBUTE_COLOR)
    else {
        panic!("a coloured surface has vertex colours");
    };
    for (colour, &material) in colours.iter().zip(&expected.materials) {
        assert_eq!(
            *colour,
            palette[usize::from(material)].to_linear().to_f32_array()
        );
    }

    let mut focus = app
        .world_mut()
        .query_filtered::<&mut GlobalTransform, With<GenerationFocus>>();
    for mut at in focus.iter_mut(app.world_mut()) {
        *at = GlobalTransform::from_translation(Vec3::new(8000.0, 0.0, 8000.0));
    }
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .surface(origin)
            .is_none()
    });
    let dropped: Vec<ChunkCoord> = app
        .world_mut()
        .resource_mut::<Messages<VolumeDropped>>()
        .drain()
        .map(|message| message.0)
        .collect();
    assert!(dropped.contains(&origin), "{dropped:?}");
}

#[test]
fn each_chunks_fluid_surface_is_the_librarys_and_goes_with_its_fluid() {
    let pack = VOLUME_PACK.replace(
        "    ],\n)",
        r#"        (name: "pools", kind: Aquifer(volume: "caves", cell: (6, 4), level: (-3.0, 2.0),
            materials: Some((rules: [(category: "lava", when: [Less(Z, Constant(-0.5))])], otherwise: "water")))),
    ],
)"#,
    );
    let mut app = app_with(
        WaveForgeStagesPlugin::new(&["caves", "pools"], SETTINGS, move || {
            Ok(Runtime::new(
                Arc::new(Pack::parse(&pack).expect("a valid pack")),
                4,
                SETTINGS.chunk,
            ))
        })
        .with_volume("caves")
        .with_fluid("pools"),
    );
    let origin = ChunkCoord::new(0, 0, 0);
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .fluid(origin)
            .is_some()
    });

    let stages = app.world().resource::<WaveForgeStages>();
    let expected = volume_mesh(
        origin,
        |at| stages.volume("pools", at),
        SETTINGS.cell_size.to_array(),
    )
    .expect("the fluid around it arrived");
    assert!(!expected.indices.is_empty());
    assert_eq!(stages.fluid(origin), Some(&expected));
    assert_ne!(stages.fluid(origin), stages.surface(origin));
    let ready: Vec<ChunkCoord> = app
        .world_mut()
        .resource_mut::<Messages<FluidReady>>()
        .drain()
        .map(|message| message.0)
        .collect();
    assert!(ready.contains(&origin), "{ready:?}");

    let mut focus = app
        .world_mut()
        .query_filtered::<&mut GlobalTransform, With<GenerationFocus>>();
    for mut at in focus.iter_mut(app.world_mut()) {
        *at = GlobalTransform::from_translation(Vec3::new(8000.0, 0.0, 8000.0));
    }
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .fluid(origin)
            .is_none()
    });
    let dropped: Vec<ChunkCoord> = app
        .world_mut()
        .resource_mut::<Messages<FluidDropped>>()
        .drain()
        .map(|message| message.0)
        .collect();
    assert!(dropped.contains(&origin), "{dropped:?}");
}

#[test]
fn without_a_ground_the_ground_height_is_the_librarys_top_of_the_volume() {
    let mut app = app_with(
        WaveForgeStagesPlugin::new(&["caves"], SETTINGS, || {
            Ok(Runtime::new(
                Arc::new(Pack::parse(VOLUME_PACK).expect("a valid pack")),
                4,
                SETTINGS.chunk,
            ))
        })
        .with_volume("caves"),
    );
    let origin = ChunkCoord::new(0, 0, 0);
    run_until(&mut app, |app| {
        app.world()
            .resource::<WaveForgeStages>()
            .surface(origin)
            .is_some()
    });

    let stages = app.world().resource::<WaveForgeStages>();
    // Points of the origin's chunk more than a cell from its sides, so its surface alone holds them.
    for (x, z) in [(3.1, 4.7), (8.0, 8.0), (12.9, 5.5), (6.6, 13.3)] {
        let got = stages.ground_height(Vec3::new(x, 100.0, z));

        let expected = volume_height(
            [x, z],
            SETTINGS.chunk,
            |at| stages.surface(at),
            SETTINGS.cell_size.to_array(),
        );
        assert!(got.is_some(), "({x}, {z}) is on the volume");
        assert_eq!(got, expected, "({x}, {z})");
    }
}

#[test]
fn a_dig_in_a_neighbour_builds_again_the_surface_that_reads_it() {
    let mut app = app_with(
        WaveForgeStagesPlugin::new(&["caves"], SETTINGS, || {
            Ok(Runtime::new(
                Arc::new(Pack::parse(VOLUME_PACK).expect("a valid pack")),
                4,
                SETTINGS.chunk,
            ))
        })
        .with_volume("caves"),
    );
    let (origin, beside) = (ChunkCoord::new(0, 0, 0), ChunkCoord::new(1, 0, 0));
    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        stages.surface(origin).is_some() && stages.volume("caves", beside).is_some()
    });
    let before = app
        .world()
        .resource::<WaveForgeStages>()
        .volume("caves", beside)
        .cloned();
    app.world_mut()
        .resource_mut::<Seen>()
        .volumes_dropped
        .clear();

    // A ball in the chunk beside the origin that reaches only its first column, which the
    // origin's surface reads but the origin's volume does not hold.
    app.world().resource::<WaveForgeStages>().set_edits(Edits {
        log: vec![Edit::Dig {
            stage: "caves".to_owned(),
            at: [10.2, 4.5, 1.5],
            radius: 1.0,
        }],
    });
    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        app.world()
            .resource::<Seen>()
            .volumes_dropped
            .contains(&origin)
            && stages.volume("caves", beside).is_some()
            && stages.volume("caves", beside).cloned() != before
            && stages.surface(origin).is_some()
    });

    let stages = app.world().resource::<WaveForgeStages>();
    let expected = volume_mesh(
        origin,
        |at| stages.volume("caves", at),
        SETTINGS.cell_size.to_array(),
    );
    assert_eq!(stages.surface(origin), expected.as_ref());
}

#[test]
fn a_raise_in_a_neighbour_builds_again_the_ground_that_reads_it() {
    let mut app = app_with(plugin().with_ground("height"));
    let (origin, beside) = (ChunkCoord::new(0, 0, 0), ChunkCoord::new(1, 0, 0));
    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        stages.ground(origin).is_some() && stages.field("height", beside).is_some()
    });
    let before = app
        .world()
        .resource::<WaveForgeStages>()
        .field("height", beside)
        .expect("arrived")
        .get(0, 3);

    // The first column of the chunk beside the origin, which the origin's ground reaches to but
    // does not hold.
    app.world().resource::<WaveForgeStages>().set_edits(Edits {
        log: vec![Edit::Raise {
            stage: "height".to_owned(),
            column: (8, 3),
            by: 5.0,
        }],
    });
    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        stages
            .field("height", beside)
            .is_some_and(|field| field.get(0, 3) == before + 5.0)
            && stages.ground(origin).is_some_and(|mesh| {
                mesh.positions[3 * mesh.size[0] as usize + 8][1]
                    == (before + 5.0) * SETTINGS.cell_size.y
            })
    });

    let stages = app.world().resource::<WaveForgeStages>();
    let expected = ground(
        origin,
        |at| stages.field("height", at),
        SETTINGS.cell_size.to_array(),
    );
    assert_eq!(stages.ground(origin), expected.as_ref());
}

/// A store in memory, by layer and chunk.
#[derive(Default)]
struct Memory(BTreeMap<(String, (i32, i32)), Vec<u8>>);

impl wave_forge::FrozenStore for Memory {
    fn keep(
        &mut self,
        layer: &str,
        chunk: ChunkCoord,
        bytes: Vec<u8>,
    ) -> Result<(), wave_forge::StoreError> {
        self.0.insert((layer.to_owned(), (chunk.x, chunk.y)), bytes);
        Ok(())
    }

    fn fetch(
        &mut self,
        layer: &str,
        chunk: ChunkCoord,
    ) -> Result<Option<Vec<u8>>, wave_forge::StoreError> {
        Ok(self.0.get(&(layer.to_owned(), (chunk.x, chunk.y))).cloned())
    }
}

#[test]
fn a_played_world_arrives_as_generated_with_no_stage_run() {
    let text = PACK.replace(
        "version: 1,",
        "version: 1,\n    bound: Some(Rect(min: (-24.0, -24.0), max: (23.0, 23.0))),",
    );
    let pack = Arc::new(Pack::parse(&text).expect("a valid pack"));
    let targets = ["height", "trees", "cover"];
    let mut store = Memory::default();
    Runtime::new(Arc::clone(&pack), 4, SETTINGS.chunk)
        .run_world(
            &targets,
            &mut store,
            |_| std::ops::ControlFlow::Continue(()),
        )
        .expect("a bounded pack");
    let mut direct = Runtime::new(Arc::clone(&pack), 4, SETTINGS.chunk);
    direct
        .request(
            &[FocusPoint::new(ChunkCoord::new(0, 0, 0), 1)],
            &["height", "trees"],
        )
        .expect("stages");
    direct.run_until_idle().expect("the stages run");
    let mut app = app_with(
        WaveForgeStagesPlugin::play(&targets, SETTINGS, pack, Box::new(store))
            .with_ground("height"),
    );

    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        around_origin()
            .iter()
            .all(|&c| stages.ground(c).is_some() && stages.points("trees", c).is_some())
    });

    let stages = app.world().resource::<WaveForgeStages>();
    let cell = SETTINGS.cell_size.to_array();
    for chunk in around_origin() {
        let expected = ground(chunk, |at| direct.field("height", at), cell);
        assert_eq!(stages.ground(chunk), expected.as_ref(), "chunk {chunk:?}");
        assert_eq!(stages.points("trees", chunk), direct.points("trees", chunk));
    }
    assert!(
        stages.timings().is_empty(),
        "a stage ran: {:?}",
        stages.timings()
    );
}

#[test]
fn a_chunks_navigation_source_is_the_librarys_of_the_same_ground() {
    let mut app = app_with(plugin().with_ground("height"));
    let mut direct = runtime();
    direct
        .request(&[FocusPoint::new(ChunkCoord::new(0, 0, 0), 2)], &["height"])
        .expect("stages");
    direct.run_until_idle().expect("the stages run");

    run_until(&mut app, |app| {
        let stages = app.world().resource::<WaveForgeStages>();
        around_origin().iter().all(|&c| stages.ground(c).is_some())
    });

    let stages = app.world().resource::<WaveForgeStages>();
    let cell = SETTINGS.cell_size.to_array();
    let side = [
        SETTINGS.chunk[0] as f32 * cell[0],
        SETTINGS.chunk[1] as f32 * cell[2],
    ];
    let expected = wave_forge::surface_nav_source(
        ChunkCoord::new(0, 0, 0),
        side,
        |_| true,
        |chunk| {
            let corner = [chunk.x as f32 * side[0], 0.0, chunk.y as f32 * side[1]];
            ground(chunk, |at| direct.field("height", at), cell)
                .map(|mesh| mesh.surface_triangles(corner))
        },
        3.0,
        0.25,
    )
    .expect("every neighbour's ground");
    let source = stages
        .nav_source(ChunkCoord::new(0, 0, 0), |_| true, 3.0, 0.25)
        .expect("every neighbour's ground");
    assert!(!source.triangles.is_empty());
    assert_eq!(source, expected);
}

/// A town solver that is slow to drop, as a GPU solver's device is, and says when it has been.
struct SlowToDrop(Arc<AtomicBool>);

impl TownSolver for SlowToDrop {
    fn chunk_shape(&self) -> ChunkShape {
        ChunkShape { x: 8, y: 8, z: 2 }
    }

    fn solve(&mut self, _request: &TownRequest<'_>) -> Result<Town, TownError> {
        unreachable!("no town is asked for")
    }

    fn tile_values(&self, _rules: &str) -> Result<Vec<Option<u32>>, TownError> {
        Ok(Vec::new())
    }
}

impl Drop for SlowToDrop {
    fn drop(&mut self) {
        std::thread::sleep(Duration::from_millis(100));
        self.0.store(true, Ordering::SeqCst);
    }
}

// An app ends as its process is about to, and a device still being torn down on the stages'
// thread when the process exits faults in the driver.
#[test]
fn a_dropped_app_has_dropped_its_stages_town_solver() {
    let dropped = Arc::new(AtomicBool::new(false));
    let solver = SlowToDrop(Arc::clone(&dropped));
    let mut app = app_with(WaveForgeStagesPlugin::new(
        &["height"],
        SETTINGS,
        move || {
            runtime()
                .with_towns(Box::new(solver))
                .map_err(|error| error.to_string())
        },
    ));
    app.update();

    drop(app);

    assert!(dropped.load(Ordering::SeqCst));
}
