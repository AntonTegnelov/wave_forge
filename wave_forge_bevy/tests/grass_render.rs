//! Grass drawn by Bevy's own renderer: blades grow only where the cover is, sway while the wind
//! blows and stand still once it drops, shrink away over the fade's band about the chunk, and take
//! the colour of the ground under them at their base.
//!
//! ```text
//! cargo test -p wave_forge_bevy --release --test grass_render -- --ignored --nocapture --test-threads=1
//! ```
//!
//! `#[ignore]`d: it needs a device. The app is headless and renders into an image, which it reads
//! back from the GPU every frame. Only the grass is drawn, unlit, on black, so every lit pixel is a
//! blade.

use bevy::app::PluginsState;
use bevy::asset::RenderAssetUsages;
use bevy::camera::{ImageRenderTarget, RenderTarget};
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::prelude::*;
use bevy::render::gpu_readback::{Readback, ReadbackComplete};
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages};
use bevy::render::view::Msaa;
use std::sync::Arc;
use std::time::{Duration, Instant};
use wave_forge::stages::{Field, Pack, Runtime};
use wave_forge::{ChunkCoord, FocusPoint, GroundMesh, ground};
use wave_forge_bevy::materials::{
    GrassFade, GrassMaterial, WaveForgeMaterialsPlugin, Wind, grass_bounds_of, grass_material_of,
    grass_mesh, ground_material_of, palette_image,
};

const PACK: &str = r#"(
    version: 1,
    stages: [
        (name: "height", kind: Field(Constant(0.0))),
        (name: "side", kind: Rules(rules: [(category: "west", when: [Less(X, Constant(4.0))])], otherwise: "east")),
        (name: "cover", kind: Field(Is("side", ["west"]))),
    ],
)"#;

/// Pixels along each side: a row of 128 is 512 bytes, which a texture's readback needs no padding
/// for.
const SIZE: u32 = 128;

#[derive(Resource, Default)]
struct Pixels(Option<Vec<u8>>);

/// Runs frames for `seconds` of the clock, and returns the last picture read back.
fn run_for(app: &mut App, seconds: f32) -> Vec<u8> {
    let started = Instant::now();
    while started.elapsed() < Duration::from_secs_f32(seconds)
        || app.world().resource::<Pixels>().0.is_none()
    {
        app.update();
        assert!(started.elapsed() < Duration::from_secs(60), "no picture");
    }
    app.world()
        .resource::<Pixels>()
        .0
        .clone()
        .expect("read back")
}

/// How many pixels are lit in the columns from `from` up to but not including `to`.
fn lit(pixels: &[u8], from: u32, to: u32) -> usize {
    (0..SIZE)
        .flat_map(|y| (from..to).map(move |x| ((y * SIZE + x) * 4) as usize))
        .filter(|&at| pixels[at..at + 3].iter().any(|&channel| channel > 8))
        .count()
}

/// How many pixels are mostly red, a colour no blade of grass has.
fn red(pixels: &[u8]) -> usize {
    pixels
        .chunks(4)
        .filter(|pixel| pixel[0] > 40 && pixel[0] > 2 * pixel[1].max(pixel[2]))
        .count()
}

fn changed(a: &[u8], b: &[u8]) -> usize {
    a.chunks(4).zip(b.chunks(4)).filter(|(a, b)| a != b).count()
}

/// The pack's chunk at the origin: its ground and its cover.
fn chunk_ground() -> (GroundMesh, Field) {
    let mut runtime = Runtime::new(
        Arc::new(Pack::parse(PACK).expect("a valid pack")),
        1,
        [8, 8],
    );
    let chunk = ChunkCoord::new(0, 0, 0);
    runtime
        .request(&[FocusPoint::new(chunk, 1)], &["height", "cover"])
        .expect("stages");
    runtime.run_until_idle().expect("the stages run");
    let mesh = ground(chunk, |at| runtime.field("height", at), [1.0; 3]).expect("a ground");
    let cover = runtime.field("cover", chunk).expect("cover").clone();
    (mesh, cover)
}

/// An app drawing a chunk of grass covered on its west half, seen from its south edge, a few cells
/// up: the chunk's rows lie 5 to 13 cells from the camera along the ground. Returns the app, the
/// grass's material and the ground it stands on.
fn grass_app() -> (App, Handle<GrassMaterial>, GroundMesh) {
    let (mesh, cover) = chunk_ground();

    let mut app = App::new();
    app.add_plugins((DefaultPlugins, WaveForgeMaterialsPlugin))
        .init_resource::<Pixels>()
        .insert_resource(ClearColor(Color::BLACK));
    let started = Instant::now();
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
        assert!(started.elapsed() < Duration::from_secs(60), "no renderer");
    }
    app.finish();
    app.cleanup();
    let world = app.world_mut();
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
    let material = {
        let mut images = world.resource_mut::<Assets<Image>>();
        grass_material_of(
            &mesh,
            &cover,
            Vec3::ONE,
            16,
            StandardMaterial {
                unlit: true,
                ..default()
            },
            &mut images,
        )
    };
    let material = world.resource_mut::<Assets<GrassMaterial>>().add(material);
    let handle = material.clone();
    let blades = world
        .resource_mut::<Assets<Mesh>>()
        .add(grass_mesh([8, 8], 16));
    world.spawn((
        Mesh3d(blades),
        MeshMaterial3d(material),
        Transform::IDENTITY,
        grass_bounds_of(&mesh, Vec3::ONE),
    ));
    world.spawn((
        Camera3d::default(),
        RenderTarget::Image(ImageRenderTarget::from(target.clone())),
        Tonemapping::None,
        // Dithering would change pixels from frame to frame by itself.
        DebandDither::Disabled,
        Msaa::Off,
        Transform::from_xyz(4.5, 4.0, -5.0).looking_at(Vec3::new(4.5, 0.0, 4.5), Vec3::Y),
    ));
    world.spawn(Readback::texture(target)).observe(
        |readback: On<ReadbackComplete>, mut pixels: ResMut<Pixels>| {
            pixels.0 = Some(readback.data.clone());
        },
    );
    // Pipelines compile over the first seconds, drawing nothing until they are ready.
    let started = Instant::now();
    while lit(&run_for(&mut app, 0.1), 0, SIZE) == 0 {
        assert!(
            started.elapsed() < Duration::from_secs(60),
            "nothing was drawn"
        );
    }
    (app, handle, mesh)
}

#[test]
#[ignore = "needs a device; run with --ignored in release mode"]
fn blades_grow_only_where_the_cover_is_and_sway_in_the_wind() {
    let (mut app, _, _) = grass_app();
    app.world_mut()
        .insert_resource(Wind(Vec4::new(1.0, 0.0, 0.3, 3.0)));

    let first = run_for(&mut app, 0.1);
    let later = run_for(&mut app, 0.5);
    app.world_mut()
        .insert_resource(Wind(Vec4::new(1.0, 0.0, 0.0, 3.0)));
    let calm = run_for(&mut app, 0.3);
    let still = run_for(&mut app, 0.5);

    let (left, right) = (lit(&first, 0, SIZE / 3), lit(&first, SIZE * 2 / 3, SIZE));
    let (swaying, standing) = (changed(&first, &later), changed(&calm, &still));
    println!(
        "{left} lit on the left third, {right} on the right; {swaying} pixels changed in the wind, {standing} without"
    );
    assert!(left.max(right) > 100 && left.min(right) == 0);
    assert!(swaying > 0);
    assert_eq!(standing, 0);
}

#[test]
#[ignore = "needs a device; run with --ignored in release mode"]
fn blades_shrink_away_over_the_fade_and_none_stand_beyond_it() {
    let (mut app, material, _) = grass_app();
    app.world_mut()
        .insert_resource(Wind(Vec4::new(1.0, 0.0, 0.0, 3.0)));
    // The fade reaches the material through the resource, about the chunk's centre.
    let fade_to = |app: &mut App, band: Vec2| {
        app.world_mut().insert_resource(GrassFade {
            band,
            span: Vec2::splat(8.0),
            focus: Vec2::splat(4.0),
        });
        lit(&run_for(app, 0.3), 0, SIZE)
    };

    let whole = fade_to(&mut app, Vec2::new(1e9, 2e9));
    let partly = fade_to(&mut app, Vec2::new(0.25, 0.45));
    let gone = fade_to(&mut app, Vec2::new(-2.0, -1.0));
    let faded = app
        .world()
        .resource::<Assets<GrassMaterial>>()
        .get(&material)
        .expect("the grass material")
        .extension
        .settings
        .fade
        .band;

    println!(
        "{whole} pixels lit unfaded, {partly} faded from 2 to 3.6 cells of the centre, {gone} faded before it"
    );
    assert_eq!(
        faded,
        Vec2::new(-2.0, -1.0),
        "the material took the resource's fade"
    );
    assert!(0 < partly && partly < whole, "{partly} of {whole}");
    assert_eq!(gone, 0);
}

#[test]
#[ignore = "needs a device; run with --ignored in release mode"]
fn blades_take_the_colour_of_the_ground_under_them_at_their_base() {
    let (mut app, material, mesh) = grass_app();
    app.world_mut()
        .insert_resource(Wind(Vec4::new(1.0, 0.0, 0.0, 3.0)));
    let world = app.world_mut();
    let ground = {
        let mut images = world.resource_mut::<Assets<Image>>();
        let palette = images.add(palette_image(&[Color::BLACK, Color::srgb(1.0, 0.0, 0.0)]));
        ground_material_of(
            &mesh,
            &vec![1; (mesh.size[0] * mesh.size[1]) as usize],
            Vec3::ZERO,
            Vec3::ONE,
            StandardMaterial::default(),
            palette,
            &mut images,
        )
    };

    let own = red(&run_for(&mut app, 0.3));
    app.world_mut()
        .resource_mut::<Assets<GrassMaterial>>()
        .get_mut(&material)
        .expect("the grass material")
        .extension
        .take_ground_colours(&ground.extension);
    let taken = red(&run_for(&mut app, 0.3));

    println!("{own} red pixels with the grass's own colours, {taken} on a red ground");
    assert_eq!(own, 0);
    assert!(taken > 50, "{taken}");
}

#[test]
fn blades_are_drawn_from_both_sides_with_the_skys_normal_whatever_the_base() {
    let (mesh, cover) = chunk_ground();
    let base = StandardMaterial {
        double_sided: true,
        ..default()
    };

    let grass = grass_material_of(
        &mesh,
        &cover,
        Vec3::ONE,
        16,
        base,
        &mut Assets::<Image>::default(),
    );

    // A double-sided material flips a back face's normal, so a blade's back would face the ground.
    assert!(!grass.base.double_sided);
    assert_eq!(grass.base.cull_mode, None);
}
