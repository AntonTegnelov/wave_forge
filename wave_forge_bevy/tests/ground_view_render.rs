//! The far ground's movement drawn by Bevy's own renderer: a wall whose top carries the height the
//! next level has there stands where its own height is while the player is near, at the next level's
//! once the player is far, and sinks by the curve of a planet, as [`GroundView`] changes.
//!
//! ```text
//! cargo test -p wave_forge_bevy --release --test ground_view_render -- --ignored --nocapture --test-threads=1
//! ```
//!
//! `#[ignore]`d: it needs a device. The app is headless and renders into an image, which it reads
//! back from the GPU.

use bevy::app::PluginsState;
use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::camera::{ImageRenderTarget, RenderTarget, ScalingMode};
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy::render::gpu_readback::{Readback, ReadbackComplete};
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages};
use bevy::render::view::Msaa;
use std::time::{Duration, Instant};
use wave_forge::{ChunkCoord, GroundMesh};
use wave_forge_bevy::materials::{
    GroundLook, GroundMaterial, GroundView, WaveForgeMaterialsPlugin, ground_material_of,
    palette_image,
};

/// The picture's side in pixels, 4 to a world unit.
const SIZE: u32 = 64;
/// The wall's top, and what the next level has there.
const TOP: f32 = 0.0;
const NEXT: f32 = 4.0;

#[derive(Resource, Default)]
struct Pixels(Option<Vec<u8>>);

/// The height the wall's top is drawn at in the middle of the picture, whose own middle is 0.
fn drawn_top(app: &App) -> Option<f32> {
    let pixels = app.world().resource::<Pixels>().0.as_ref()?;
    let row = (0..SIZE).find(|y| pixels[((y * SIZE + SIZE / 2) * 4) as usize] > 128)?;
    Some((SIZE as f32 / 2.0 - row as f32) / 4.0)
}

#[test]
#[ignore = "needs a device; run with --ignored in release mode"]
fn the_ground_moves_onto_the_next_level_and_sinks_with_the_planet() {
    let mut app = App::new();
    app.add_plugins((DefaultPlugins, WaveForgeMaterialsPlugin))
        .init_resource::<Pixels>();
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
    spawn_wall(app.world_mut());

    let near = GroundView {
        focus: Vec2::ZERO,
        ..GroundView::default()
    };
    let cases = [
        ("near", near, TOP),
        (
            "far",
            GroundView {
                focus: Vec2::new(100.0, 0.0),
                ..near
            },
            NEXT,
        ),
        // The wall's vertices are its corners, 20 units ahead and 9 aside.
        (
            "on a planet",
            GroundView {
                focus: Vec2::new(0.0, -20.0),
                planet_radius: 50.0,
                ..near
            },
            TOP - (20.0 * 20.0 + 9.0 * 9.0) / (2.0 * 50.0),
        ),
    ];
    for (name, view, expected) in cases {
        app.insert_resource(view);
        app.world_mut().resource_mut::<Pixels>().0 = None;
        let started = Instant::now();
        // A picture read back may be of a frame before the change, so a few go by first.
        for _ in 0..10 {
            app.update();
        }
        while drawn_top(&app).is_none_or(|top| (top - expected).abs() > 0.3) {
            app.update();
            assert!(
                started.elapsed() < Duration::from_secs(30),
                "{name}: the wall's top is at {:?}, not {expected}",
                drawn_top(&app)
            );
        }
        println!("{name}: {:?}", drawn_top(&app));
    }
}

/// A wall across the picture from far below up to `TOP`, and the camera that looks at it.
fn spawn_wall(world: &mut World) {
    let (low, high) = (-20.0, TOP);
    let corners = [[-9.0, low], [9.0, low], [9.0, high], [-9.0, high]];
    let positions: Vec<[f32; 3]> = corners.iter().map(|&[x, y]| [x, y, 0.0]).collect();
    let coarser: Vec<[f32; 2]> = [low, low, NEXT, NEXT].map(|height| [height, 0.0]).to_vec();
    let mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 1.0, 0.0]; 4])
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, coarser)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_1, vec![[0.0, 0.0]; 4])
    .with_inserted_indices(Indices::U32(vec![0, 1, 2, 0, 2, 3]));
    let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);

    let palette = palette_image(&[Color::WHITE]);
    let palette = world.resource_mut::<Assets<Image>>().add(palette);
    let grid = GroundMesh {
        chunk: ChunkCoord::new(0, 0, 0),
        size: [2, 2],
        positions: vec![[0.0; 3]; 4],
        normals: vec![[0.0, 1.0, 0.0]; 4],
        levels: Vec::new(),
        heights: vec![0.0; 4],
    };
    let mut material = ground_material_of(
        &grid,
        &[0; 4],
        Vec3::ZERO,
        Vec3::ONE,
        StandardMaterial {
            unlit: true,
            cull_mode: None,
            ..default()
        },
        palette,
        &mut world.resource_mut::<Assets<Image>>(),
    );
    material.extension.look = GroundLook::flat();
    // Between 20 and 30 units from the player: the wall is at most 9 away along x.
    material.extension.morph = Vec2::new(20.0, 30.0);
    let material = world.resource_mut::<Assets<GroundMaterial>>().add(material);
    world.spawn((Mesh3d(mesh), MeshMaterial3d(material), NoFrustumCulling));

    let mut target = Image::new_fill(
        Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[0, 0, 0, 255],
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    target.texture_descriptor.usage |=
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC | TextureUsages::TEXTURE_BINDING;
    let target = world.resource_mut::<Assets<Image>>().add(target);
    world.spawn((
        Camera3d::default(),
        RenderTarget::Image(ImageRenderTarget::from(target.clone())),
        Projection::Orthographic(OrthographicProjection {
            scaling_mode: ScalingMode::Fixed {
                width: 16.0,
                height: 16.0,
            },
            ..OrthographicProjection::default_3d()
        }),
        Tonemapping::None,
        Msaa::Off,
        Transform::from_xyz(0.0, 0.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    world.spawn(Readback::texture(target)).observe(
        |readback: On<ReadbackComplete>, mut pixels: ResMut<Pixels>| {
            pixels.0 = Some(readback.data.clone());
        },
    );
}
