//! Reference materials for what the stages build (docs/reference/bevy.md, "Ground materials",
//! "Grass" and "Wind").
//!
//! [`WaveForgeMaterialsPlugin`] registers them and embeds their shaders; a game that renders adds
//! it after Bevy's own plugins. [`GroundMaterial`] draws a chunk's ground with a colour per
//! material, blended between the ground's vertices, from [`WaveForgeStages::ground_materials`].
//! [`GrassMaterial`] draws grass from a cover field over one mesh of blades every chunk shares,
//! and [`VegetationMaterial`] a plant's mesh, both swaying in the [`Wind`].

use crate::stages::{FarChunk, WaveForgeStages};
use bevy_app::{App, Plugin, Update};
use bevy_asset::{
    Asset, AssetEvent, Assets, Handle, RenderAssetUsages, embedded_asset, uuid_handle,
};
use bevy_camera::primitives::Aabb;
use bevy_camera::visibility::NoAutoAabb;
use bevy_color::{Color, ColorToComponents, ColorToPacked};
use bevy_ecs::change_detection::DetectChanges;
use bevy_ecs::prelude::{MessageReader, Res, ResMut, Resource};
use bevy_image::Image;
use bevy_material::AlphaMode;
use bevy_math::{IVec2, IVec4, Vec2, Vec3, Vec4};
use bevy_mesh::{Mesh, PrimitiveTopology};
use bevy_pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin, StandardMaterial};
use bevy_reflect::TypePath;
use bevy_render::render_resource::{
    AsBindGroup, Extent3d, ShaderType, TextureDimension, TextureFormat, TextureViewDescriptor,
    TextureViewDimension,
};
use bevy_render::storage::ShaderBuffer;
use bevy_shader::ShaderRef;
use wave_forge::stages::Field;
use wave_forge::{
    ChunkCoord, GROUND_CHANNELS, GrassThinning, GroundMesh, GroundRelief, VolumeMesh,
    far_ground_categories, far_ground_values,
};

/// How many colours a palette holds: one per category a Rules stage can have.
const PALETTE: usize = 256;

/// How [`GroundMaterial`] draws the ground beyond the palette's colours: the same settings, under
/// the same names, as the Godot ground shader's uniforms.
#[derive(ShaderType, Clone, Copy, Debug, PartialEq)]
pub struct GroundLook {
    /// Rock on steep ground is the ground's own colour muted and darkened; or, as far as alpha is
    /// above zero, this colour (linear RGB) instead.
    pub rock_colour: Vec4,
    /// The slopes (one minus the normal's height) at which rock starts and has taken over.
    pub rock_slope: Vec2,
    /// How strongly the rock is banded in strata, 0 to 1.
    pub strata: f32,
    /// How far noise breaks the line where materials meet, 0 to 1.
    pub edge_noise: f32,
    /// How much a broad noise varies the colour across the land, 0 to 1.
    pub macro_variation: f32,
    /// How much fine grain and detail normal the ground has near the camera, 0 to 1.
    pub detail: f32,
    /// How far a full cavity in the ground's channels darkens the ground, 0 to 1.
    pub cavity_darkening: f32,
    /// How far full wetness in the ground's channels darkens the ground, 0 to 1.
    pub wet_darkening: f32,
    /// The perceptual roughness fully wet ground takes.
    pub wet_roughness: f32,
    /// How far fully covered ground beyond the grass tints toward `cover_colour`, 0 to 1.
    pub cover_tint: f32,
    /// The colour covered ground tints toward, its grass's seen from afar, linear RGB.
    pub cover_colour: Vec4,
    /// How deep the gullies that run down steep ground along its fall line read, in colour and in
    /// its normal, 0 to 1: finer than a column, so a wall too narrow for the Erode stage still
    /// shows them.
    pub gullies: f32,
    /// How far the materials' micro-heights ([`GroundMaterials::relief`]) move the line where they
    /// meet, 0 to 1.
    pub relief_blend: f32,
    /// The heights, in world units, over which a ramp's height runs from 0 to 1
    /// ([`GroundMaterials::ramps`]).
    pub ramp_heights: Vec2,
    /// How wide one tile of a texture set ([`GroundMaterials::texture_layers`]) is, in world units.
    pub texture_size: f32,
    /// How far a texture set's normal leans the ground's, 0 to 2.
    pub texture_normal: f32,
    /// How far a texture set's own roughness moves the ground's from the base material's, 0 to 1:
    /// photographed sets tend to read glossier than ground does in sunlight.
    pub texture_roughness: f32,
    /// Where covered ground tints in: the grass's fade, which the [`GrassFade`] resource gives
    /// every ground material, so the ground is as it is where the blades stand and tinted where
    /// they have gone. Farther than any view by default, so nothing is tinted. Last and aligned to
    /// 16 bytes, where a struct within a uniform has to start, as the shader lays it out.
    #[shader(align(16))]
    pub cover_fade: GrassFade,
}

impl Default for GroundLook {
    /// Rock from the ground's own colour, and every noise on: the Godot shader's defaults.
    fn default() -> Self {
        Self {
            rock_colour: Color::srgb(0.42, 0.40, 0.38)
                .to_linear()
                .to_vec4()
                .with_w(0.0),
            rock_slope: Vec2::new(0.3, 0.5),
            strata: 0.6,
            edge_noise: 0.5,
            macro_variation: 0.5,
            detail: 1.0,
            cavity_darkening: 0.6,
            wet_darkening: 0.45,
            wet_roughness: 0.35,
            cover_tint: 0.5,
            // Measured grass (docs/research/terrain-look.md, "Measured albedo").
            cover_colour: Color::srgb(0.376, 0.384, 0.231).to_linear().to_vec4(),
            cover_fade: GrassFade::default(),
            gullies: 0.5,
            relief_blend: 0.6,
            ramp_heights: Vec2::new(0.0, 1.0),
            texture_size: 3.0,
            texture_normal: 1.0,
            texture_roughness: 0.25,
        }
    }
}

impl GroundLook {
    /// The palette's colours alone, blended between the vertices: no rock, noise or grain.
    #[must_use]
    pub fn flat() -> Self {
        Self {
            // Steeper than any ground can be, so nothing turns to rock.
            rock_slope: Vec2::new(2.0, 3.0),
            strata: 0.0,
            edge_noise: 0.0,
            macro_variation: 0.0,
            detail: 0.0,
            gullies: 0.0,
            relief_blend: 0.0,
            ..Self::default()
        }
    }
}

/// What [`GroundMaterial`] adds to a `StandardMaterial`: the chunk's grid, its material id per
/// ground vertex, the palette, the look and the ground's channels.
#[derive(Asset, AsBindGroup, TypePath, Clone, Debug)]
pub struct GroundMaterials {
    /// The chunk's corner on the ground plane (x, z) and a cell's width along x and z.
    #[uniform(100)]
    pub grid: Vec4,
    /// One texel per ground vertex, its material id / 255 in red.
    #[texture(101, sample_type = "float", filterable = false)]
    pub materials: Handle<Image>,
    /// A colour per material id, 256 by 1.
    #[texture(102, sample_type = "float", filterable = false)]
    pub palette: Handle<Image>,
    /// How the ground is drawn beyond the palette's colours.
    #[uniform(103)]
    pub look: GroundLook,
    /// Per ground vertex its cavity, wetness and cover, 0 to 1 ([`ground_channels_image`]); a
    /// single texel of zeros for a ground without channels.
    #[texture(104, sample_type = "float", filterable = false)]
    pub channels: Handle<Image>,
    /// Each material's ramp ([`ramp_image`]); a single texel of zeros, no ramp, by default.
    #[texture(105, sample_type = "float", filterable = false)]
    pub ramps: Handle<Image>,
    /// Each material's micro-height ([`relief_image`]); every material the default,
    /// [`GroundRelief::DEFAULT`], unless a game gives others.
    #[texture(106, sample_type = "float", filterable = false)]
    pub relief: Handle<Image>,
    /// Where the first vertex stands from `grid`'s corner, in cells along x and z, and how many
    /// fine cells wide one cell is: [`GroundMaterials::NEAR_LAYOUT`] for a chunk's ground, and
    /// [`far_ground_material`]'s for the far ground, whose cells are coarse columns.
    #[uniform(107)]
    pub layout: Vec4,
    /// Per material, the layer of the texture set it is drawn with instead of its colour, ramp and
    /// relief ([`texture_layer_image`]); a single texel of zeros, every material in its colour, by
    /// default.
    #[texture(108, sample_type = "float", filterable = false)]
    pub texture_layers: Handle<Image>,
    /// The texture sets' colours with their heights in alpha, a 2D array of a layer per set, with
    /// mipmaps and a repeating sampler, as a game loads them (a KTX2 array, say);
    /// [`no_texture_sets`] by default.
    #[texture(109, dimension = "2d_array")]
    #[sampler(110)]
    pub albedo_height: Handle<Image>,
    /// The texture sets' OpenGL normals with their roughness in alpha, by layer as
    /// `albedo_height`; [`no_texture_sets`] by default.
    #[texture(111, dimension = "2d_array")]
    #[sampler(112)]
    pub normal_roughness: Handle<Image>,
    /// Between which distances from [`GroundView::focus`], along the farther axis and in chunks, a
    /// far ground's vertices move onto the next, coarser level ([`far_ground_material`]); farther
    /// than any view for ground that never moves.
    #[uniform(113)]
    pub morph: Vec2,
    /// The [`GroundView`], one buffer for every material.
    #[storage(114, read_only)]
    pub view: Handle<ShaderBuffer>,
}

/// No vertex moves onto a coarser level.
const NO_MORPH: Vec2 = Vec2::new(1e9, 2e9);

/// Where the ground and the water are seen from. A game with a far ground in levels, or on a planet,
/// sets it every frame; every ground and water material reads it from one buffer, so it costs the
/// same however much ground is drawn.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct GroundView {
    /// The player's place on the ground plane (x, z), as [`crate::GenerationFocus`] follows it: what
    /// the far ground's levels lie around and the planet curves away from.
    pub focus: Vec2,
    /// A chunk's width along x and z, in world units.
    pub span: Vec2,
    /// The planet's radius in world units, which the ground and the water curve away by, so distant
    /// land sinks below the horizon; 0 for a flat world. The Earth's look has 7 320 000 m, more than
    /// its 6 371 000 since air bends light along the ground. Only what is drawn moves, by 7 mm at
    /// 320 m.
    pub planet_radius: f32,
}

impl Default for GroundView {
    fn default() -> Self {
        Self {
            focus: Vec2::ZERO,
            span: Vec2::ONE,
            planet_radius: 0.0,
        }
    }
}

impl GroundView {
    /// As `ground_view.wesl` lays it out.
    fn buffer(&self) -> ShaderBuffer {
        let curvature = if self.planet_radius > 0.0 {
            0.5 / self.planet_radius
        } else {
            0.0
        };
        let data = vec![
            self.focus.x,
            self.focus.y,
            self.span.x,
            self.span.y,
            curvature,
            0.0,
        ];
        ShaderBuffer::new(data, RenderAssetUsages::default())
    }
}

/// The buffer [`GroundView`] is written to.
const GROUND_VIEW: Handle<ShaderBuffer> = uuid_handle!("0f5f1f5b-3c7e-4c52-9a53-6c1c0a4de7b1");

/// Writes the [`GroundView`] to its buffer when it changes.
fn view_ground(view: Res<GroundView>, mut buffers: ResMut<Assets<ShaderBuffer>>) {
    if view.is_changed() {
        buffers
            .insert(&GROUND_VIEW, view.buffer())
            .expect("a handle of a fixed id");
    }
}

impl GroundMaterials {
    /// A chunk's ground's layout: its first vertex at its first cell's centre, cells of one cell.
    pub const NEAR_LAYOUT: Vec4 = Vec4::new(0.5, 0.5, 1.0, 0.0);
}

/// The image of the ground's reliefs for [`GroundMaterials::relief`], one per palette colour by
/// index, 256 by 1: each material's pebbles, cracks, tufts and feature size, the default past the
/// reliefs given.
#[must_use]
pub fn relief_image(reliefs: &[GroundRelief]) -> Image {
    Image::new(
        Extent3d {
            width: PALETTE as u32,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        GroundRelief::texels(reliefs, PALETTE)
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
        TextureFormat::Rgba32Float,
        RenderAssetUsages::RENDER_WORLD,
    )
}

/// The image of the ground's texture layers for [`GroundMaterials::texture_layers`], one per
/// palette colour by index, 256 by 1: the layer of the texture set each material is drawn with, or
/// none for its colour, as for a material past the layers given. With none given it is a single
/// texel of zeros.
///
/// # Panics
///
/// If a layer is 255 or more: the image holds a layer plus one in a byte.
#[must_use]
pub fn texture_layer_image(layers: &[Option<u8>]) -> Image {
    let texels: Vec<u8> = if layers.is_empty() {
        vec![0]
    } else {
        (0..PALETTE)
            .map(|index| {
                layers.get(index).copied().flatten().map_or(0, |layer| {
                    layer.checked_add(1).expect("a texture layer below 255")
                })
            })
            .collect()
    };
    Image::new(
        Extent3d {
            width: texels.len() as u32,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        texels,
        TextureFormat::R8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    )
}

/// A texture array of one black texel, for a ground drawn without texture sets.
#[must_use]
pub fn no_texture_sets() -> Image {
    let mut image = Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![0; 4],
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    // One layer would otherwise be viewed as a plain 2D texture.
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..TextureViewDescriptor::default()
    });
    image
}

/// A palette colour's ramp: the colour it runs toward, and how far the ground's height (0 to 1 over
/// [`GroundLook::ramp_heights`]), its slope (0 flat to 1 sheer), its cavity and its wetness each move
/// it along, from -1 to 1, summed and clamped to the ramp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundRamp {
    /// The colour at the ramp's far end.
    pub toward: Color,
    /// How far height, slope, cavity and wetness move the colour along, in that order.
    pub by: Vec4,
}

/// The image of the ground's ramps for [`GroundMaterials::ramps`], one per palette colour by index,
/// 256 by 2: each ramp's far colour, linear, in row 0 and its drivers in row 1. Colours past the
/// ramps given have none; with none given it is a single texel of zeros.
#[must_use]
pub fn ramp_image(ramps: &[GroundRamp]) -> Image {
    let (width, texels): (usize, Vec<f32>) = if ramps.is_empty() {
        (1, vec![0.0; 4])
    } else {
        let toward = (0..PALETTE).flat_map(|index| {
            ramps
                .get(index)
                .map_or([0.0; 4], |ramp| ramp.toward.to_linear().to_f32_array())
        });
        let by = (0..PALETTE)
            .flat_map(|index| ramps.get(index).map_or([0.0; 4], |ramp| ramp.by.to_array()));
        (PALETTE, toward.chain(by).collect())
    };
    Image::new(
        Extent3d {
            width: width as u32,
            height: (texels.len() / 4 / width) as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        texels.iter().copied().flat_map(f32::to_le_bytes).collect(),
        TextureFormat::Rgba32Float,
        RenderAssetUsages::RENDER_WORLD,
    )
}

impl MaterialExtension for GroundMaterials {
    fn vertex_shader() -> ShaderRef {
        "embedded://wave_forge_bevy/shaders/ground_view.wesl".into()
    }

    /// The same movement in the prepass, so depth and shadows follow the ground.
    fn prepass_vertex_shader() -> ShaderRef {
        "embedded://wave_forge_bevy/shaders/ground_view.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://wave_forge_bevy/shaders/ground.wesl".into()
    }
}

/// A chunk's ground with a colour per material: Bevy's `StandardMaterial` for everything but the
/// base colour, which the ground's materials give.
pub type GroundMaterial = ExtendedMaterial<StandardMaterial, GroundMaterials>;

/// Registers the reference materials and their shaders. Add it after Bevy's rendering plugins.
pub struct WaveForgeMaterialsPlugin;

impl Plugin for WaveForgeMaterialsPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "shaders/ground.wesl");
        embedded_asset!(app, "shaders/ground_view.wesl");
        embedded_asset!(app, "shaders/grass.wesl");
        embedded_asset!(app, "shaders/vegetation.wesl");
        embedded_asset!(app, "shaders/water.wesl");
        app.add_plugins((
            MaterialPlugin::<GroundMaterial>::default(),
            MaterialPlugin::<GrassMaterial>::default(),
            MaterialPlugin::<VegetationMaterial>::default(),
            MaterialPlugin::<WaterMaterial>::default(),
        ))
        .init_resource::<Wind>()
        .init_resource::<GrassFade>()
        .init_resource::<GroundView>()
        .add_systems(
            Update,
            (
                blow::<GrassMaterials>,
                blow::<VegetationMaterials>,
                fade::<GrassMaterials>,
                fade::<GroundMaterials>,
                view_ground,
            ),
        );
    }
}

/// Where grass fades out, so it ends without a visible edge: by how many chunks a point lies from
/// `focus` along the farther axis, blades shrink between `band.x` and `band.y` and covered ground
/// tints in toward its grass's colour over the same band. Measured from the chunk the app gives
/// grass around rather than from the camera, it follows the square of chunks that have grass
/// wherever the camera is. Changing it reaches every grass and ground material in the next frame,
/// and a material added later gets it as it is. Farther than any view by default.
#[derive(Resource, ShaderType, Clone, Copy, Debug, PartialEq)]
pub struct GrassFade {
    /// The chunks from `focus`, along the farther axis, from which blades shrink and at which they
    /// are gone.
    pub band: Vec2,
    /// A chunk's width along x and z, in world units.
    pub span: Vec2,
    /// The centre of the chunk the grass is given around, on the ground plane, in world units.
    pub focus: Vec2,
}

impl Default for GrassFade {
    fn default() -> Self {
        Self {
            band: Vec2::new(1e9, 2e9),
            span: Vec2::ONE,
            focus: Vec2::ZERO,
        }
    }
}

impl GrassFade {
    /// The fade of grass on the chunks within `radius` of `chunk` (along x and z), chunks `span`
    /// wide: over the outer chunk of the square they make, or the outer half of it for `chunk`
    /// alone. As the Godot node's `grass_radius` fades.
    #[must_use]
    pub fn of_radius(radius: u32, chunk: IVec2, span: Vec2) -> Self {
        let end = radius as f32 + 0.5;
        Self {
            band: Vec2::new(end - (end / 2.0).min(1.0), end),
            span,
            focus: (chunk.as_vec2() + 0.5) * span,
        }
    }
}

/// A reference material that fades with the grass.
trait Fades: MaterialExtension {
    fn fade(&mut self) -> &mut GrassFade;
}

impl Fades for GrassMaterials {
    fn fade(&mut self) -> &mut GrassFade {
        &mut self.settings.fade
    }
}

impl Fades for GroundMaterials {
    fn fade(&mut self) -> &mut GrassFade {
        &mut self.look.cover_fade
    }
}

/// Gives every material of `E` the grass's fade when it changes, and a material added since it last
/// changed the fade as it is.
fn fade<E: Fades>(
    grass: Res<GrassFade>,
    mut added: MessageReader<AssetEvent<ExtendedMaterial<StandardMaterial, E>>>,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, E>>>,
) {
    if grass.is_changed() {
        added.clear();
        for (_, material) in materials.iter_mut() {
            *material.extension.fade() = *grass;
        }
        return;
    }
    for event in added.read() {
        // A material added and removed within one frame is gone by now.
        if let AssetEvent::Added { id } = event
            && let Some(mut material) = materials.get_mut(*id)
        {
            *material.extension.fade() = *grass;
        }
    }
}

/// The wind grass and plants sway in: a direction along x and z, a strength in world units at a
/// blade's or a plant's tip, and a speed. Changing it reaches every grass and vegetation material in
/// the next frame, and a material added later gets it as it is.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct Wind(pub Vec4);

impl Default for Wind {
    /// Blowing gently along +x.
    fn default() -> Self {
        Self(Vec4::new(1.0, 0.0, 0.15, 1.5))
    }
}

/// A reference material that sways in the [`Wind`].
trait Sways: MaterialExtension {
    fn wind(&mut self) -> &mut Vec4;
}

/// Gives every material of `E` the wind when it changes, and a material added since the wind last
/// changed the wind as it is.
fn blow<E: Sways>(
    wind: Res<Wind>,
    mut added: MessageReader<AssetEvent<ExtendedMaterial<StandardMaterial, E>>>,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, E>>>,
) {
    if wind.is_changed() {
        added.clear();
        for (_, material) in materials.iter_mut() {
            *material.extension.wind() = wind.0;
        }
        return;
    }
    for event in added.read() {
        // A material added and removed within one frame is gone by now.
        if let AssetEvent::Added { id } = event
            && let Some(mut material) = materials.get_mut(*id)
        {
            *material.extension.wind() = wind.0;
        }
    }
}

/// What the grass shader reads about a chunk's grass.
#[derive(ShaderType, Clone, Copy, Debug)]
pub struct GrassSettings {
    /// A cell's width along x and z, then a blade's height and width.
    pub cell_and_blade: Vec4,
    /// The wind, as [`Wind`] gives it.
    pub wind: Vec4,
    /// The chunk along x and z, then the blades per column its mesh has ([`grass_mesh`]), then the
    /// blades per column of a full set, of which a smaller mesh holds a column's first by rank
    /// ([`GrassMaterials::draw_blades`]).
    pub chunk_and_count: IVec4,
    /// A blade's colour at its root, linear RGBA.
    pub base_colour: Vec4,
    /// A blade's colour at its tip, linear RGBA.
    pub tip_colour: Vec4,
    /// A dry blade's colour at its tip, linear RGBA.
    pub dry_colour: Vec4,
    /// Clumps: how wide one is in world units, how far its blades lean its way at the tip, the share
    /// of them that are dry, then how far a blade's base takes the ground's colour, 0 without the
    /// ground's colours ([`GrassMaterials::take_ground_colours`]).
    pub clump: Vec4,
    /// From how far and to how far from the camera, in world units, blades thin out, then the share
    /// of them still standing at the far end ([`wave_forge::GrassThinning`]).
    pub thinning: Vec4,
    /// Where blades shrink away, as the [`GrassFade`] resource gives it.
    pub fade: GrassFade,
}

/// What [`GrassMaterial`] adds to a `StandardMaterial`: the chunk's settings, the ground's height
/// per vertex and the cover per column.
#[derive(Asset, AsBindGroup, TypePath, Clone, Debug)]
pub struct GrassMaterials {
    /// The chunk's grass: its grid, blades, wind and colours.
    #[uniform(100)]
    pub settings: GrassSettings,
    /// One texel per ground vertex, its height in world units.
    #[texture(101, sample_type = "float", filterable = false)]
    pub heights: Handle<Image>,
    /// One texel per column, its cover from 0 to 1.
    #[texture(102, sample_type = "float", filterable = false)]
    pub cover: Handle<Image>,
    /// The ground's material per vertex and its palette, as its [`GroundMaterials`] has them; a
    /// texel of zeros each until [`GrassMaterials::take_ground_colours`] gives them.
    #[texture(103, sample_type = "float", filterable = false)]
    pub materials: Handle<Image>,
    #[texture(104, sample_type = "float", filterable = false)]
    pub palette: Handle<Image>,
}

impl GrassMaterials {
    /// Gives the blades' bases the colours of the ground `ground` draws, as far as the reference
    /// shader's 0.6: its material per vertex and its palette.
    pub fn take_ground_colours(&mut self, ground: &GroundMaterials) {
        self.materials = ground.materials.clone();
        self.palette = ground.palette.clone();
        self.settings.clump.w = 0.6;
    }

    /// Draws the grass from a mesh of `blades` per column ([`grass_mesh`]), a column's first of the
    /// full set by rank: as many as [`wave_forge::grass_blades_needed`] says the chunk shows, so a
    /// chunk far away costs less and looks the same.
    pub fn draw_blades(&mut self, blades: u32) {
        self.settings.chunk_and_count.z = blades as i32;
    }
}

impl MaterialExtension for GrassMaterials {
    fn vertex_shader() -> ShaderRef {
        "embedded://wave_forge_bevy/shaders/grass.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://wave_forge_bevy/shaders/grass.wesl".into()
    }

    /// The blades are placed in the vertex shader, which the prepass would not run.
    fn enable_prepass() -> bool {
        false
    }

    /// Grass casts no shadow: thousands of blades would cost the shadow pass more than their
    /// shadows add.
    fn enable_shadows() -> bool {
        false
    }
}

/// A chunk's grass: Bevy's `StandardMaterial` for lighting, the blades placed and coloured by the
/// grass shader.
pub type GrassMaterial = ExtendedMaterial<StandardMaterial, GrassMaterials>;

impl Sways for GrassMaterials {
    fn wind(&mut self) -> &mut Vec4 {
        &mut self.settings.wind
    }
}

/// What the vegetation shader reads about a kind of plant.
#[derive(ShaderType, Clone, Copy, Debug)]
pub struct VegetationSettings {
    /// The wind, as [`Wind`] gives it.
    pub wind: Vec4,
    /// The height, in the mesh's own units, at which the plant bends fully, then how far its outer
    /// parts flutter, in the mesh's own units at full wind.
    pub bend: Vec4,
    /// How far each plant's random varies its colour, brighter and warmer or darker and cooler,
    /// then how far it goes toward `dry_albedo` as its first appearance value goes to 1: both from
    /// its `MeshTag`, the point's look (`Point::look`), which the stages plugin gives every point's
    /// entity.
    pub look: Vec4,
    /// The colour a plant goes toward as it dries, linear RGB.
    pub dry_albedo: Vec4,
}

/// What [`VegetationMaterial`] adds to a `StandardMaterial`: how the plant bends and how its
/// colour varies.
#[derive(Asset, AsBindGroup, TypePath, Clone, Debug)]
pub struct VegetationMaterials {
    /// The plant's bending and the wind.
    #[uniform(100)]
    pub settings: VegetationSettings,
}

impl MaterialExtension for VegetationMaterials {
    fn vertex_shader() -> ShaderRef {
        "embedded://wave_forge_bevy/shaders/vegetation.wesl".into()
    }

    /// The plant's colour varied by its look.
    fn fragment_shader() -> ShaderRef {
        "embedded://wave_forge_bevy/shaders/vegetation.wesl".into()
    }

    /// The same bending in the prepass, so depth, shadows and motion vectors follow the plant.
    fn prepass_vertex_shader() -> ShaderRef {
        "embedded://wave_forge_bevy/shaders/vegetation.wesl".into()
    }
}

impl Sways for VegetationMaterials {
    fn wind(&mut self) -> &mut Vec4 {
        &mut self.settings.wind
    }
}

/// A plant that bends in the [`Wind`]: Bevy's `StandardMaterial` for its looks, the vegetation
/// shader for its vertices.
pub type VegetationMaterial = ExtendedMaterial<StandardMaterial, VegetationMaterials>;

/// How the reference water shader draws lakes and rivers by their depth, which
/// [`crate::stages::water_mesh`] gives every vertex.
#[derive(ShaderType, Clone, Copy, Debug)]
pub struct WaterLook {
    /// The water's colour where it is shallow, linear RGB.
    pub shallow_colour: Vec4,
    /// The water's colour where it is deep, linear RGB.
    pub deep_colour: Vec4,
    /// How opaque the water is at its shallowest and its deepest.
    pub opacity: Vec2,
    /// The depth, in world units, over which the water turns from shallow to deep and from clear to
    /// opaque: about two thirds of the way at this depth.
    pub clarity: f32,
    /// The depth, in world units, over which the water fades in from the shore.
    pub shore: f32,
}

impl Default for WaterLook {
    /// The Godot reference water shader's defaults.
    fn default() -> Self {
        Self {
            shallow_colour: Color::srgb(0.30, 0.42, 0.38).to_linear().to_vec4(),
            deep_colour: Color::srgb(0.03, 0.10, 0.13).to_linear().to_vec4(),
            opacity: Vec2::new(0.6, 0.95),
            clarity: 1.0,
            shore: 0.25,
        }
    }
}

/// What [`WaterMaterial`] adds to a `StandardMaterial`: how the water is drawn by its depth.
#[derive(Asset, AsBindGroup, TypePath, Clone, Debug)]
pub struct WaterMaterials {
    #[uniform(100)]
    pub look: WaterLook,
    /// The [`GroundView`], so the water curves away with the ground.
    #[storage(114, read_only)]
    pub view: Handle<ShaderBuffer>,
}

impl MaterialExtension for WaterMaterials {
    fn vertex_shader() -> ShaderRef {
        "embedded://wave_forge_bevy/shaders/ground_view.wesl".into()
    }

    fn prepass_vertex_shader() -> ShaderRef {
        "embedded://wave_forge_bevy/shaders/ground_view.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://wave_forge_bevy/shaders/water.wesl".into()
    }
}

/// Lakes and rivers drawn by their depth: Bevy's `StandardMaterial` for the light, the reference
/// water shader for the colour and how opaque the water is.
pub type WaterMaterial = ExtendedMaterial<StandardMaterial, WaterMaterials>;

/// The reference water material: a smooth, blended `StandardMaterial` under the default
/// [`WaterLook`].
#[must_use]
pub fn water_material() -> WaterMaterial {
    WaterMaterial {
        base: StandardMaterial {
            alpha_mode: AlphaMode::Blend,
            perceptual_roughness: 0.06,
            ..StandardMaterial::default()
        },
        extension: WaterMaterials {
            look: WaterLook::default(),
            view: GROUND_VIEW,
        },
    }
}

/// A plant's material: `base` for its looks, bending fully at `bend_height` and fluttering its
/// outer parts by `flutter`, both in the mesh's own units. Its phase in the wind is hashed from
/// where each plant stands and its stiffness is its scale, so every plant's top sways by about the
/// wind's strength in world units, a larger plant leaning less. Its colour varies by its random by
/// 0.15 and dries toward a measured dry grass by its first appearance value, as far as 0.6, as the
/// Godot shader's defaults do.
#[must_use]
pub fn vegetation_material(
    base: StandardMaterial,
    bend_height: f32,
    flutter: f32,
) -> VegetationMaterial {
    VegetationMaterial {
        base,
        extension: VegetationMaterials {
            settings: VegetationSettings {
                wind: Wind::default().0,
                bend: Vec4::new(bend_height, flutter, 0.0, 0.0),
                look: Vec4::new(0.15, 0.6, 0.0, 0.0),
                // A measured dry grass (docs/research/terrain-look.md, "Measured albedo").
                dry_albedo: Color::srgb(0.365, 0.322, 0.212).to_linear().to_vec4(),
            },
        },
    }
}

/// The mesh of blades every chunk's grass shares: `per_column` blades for each of `columns`, each a
/// triangle carrying its index in its second UV channel, from which the grass shader places it.
#[must_use]
pub fn grass_mesh(columns: [u32; 2], per_column: u32) -> Mesh {
    let blades = (columns[0] * columns[1] * per_column) as usize;
    let shape = [[-0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 0.0]];
    let positions: Vec<[f32; 3]> = (0..blades).flat_map(|_| shape).collect();
    let normals: Vec<[f32; 3]> = vec![[0.0, 1.0, 0.0]; positions.len()];
    let uvs: Vec<[f32; 2]> = positions.iter().map(|p| [p[0], p[1]]).collect();
    let blade: Vec<[f32; 2]> = (0..blades)
        .flat_map(|index| [[index as f32, 0.0]; 3])
        .collect();
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_1, blade)
}

/// A chunk's grass material, once its ground is built and `cover`, a field stage's product for the
/// chunk, has arrived: `per_column` blades a column, as its [`grass_mesh`] has, `base` for
/// lighting. Its images go into `images`.
#[must_use]
pub fn grass_material(
    stages: &WaveForgeStages,
    chunk: ChunkCoord,
    cover: &Field,
    per_column: u32,
    base: StandardMaterial,
    images: &mut Assets<Image>,
) -> Option<GrassMaterial> {
    let mesh = stages.ground(chunk)?;
    Some(grass_material_of(
        mesh,
        cover,
        stages.settings().cell_size,
        per_column,
        base,
        images,
    ))
}

/// The grass material of a chunk whose ground is `mesh` and cover `cover`, with cells of `cell`:
/// what [`grass_material`] makes from the plugin's resource, for a ground built some other way.
#[must_use]
pub fn grass_material_of(
    mesh: &GroundMesh,
    cover: &Field,
    cell: Vec3,
    per_column: u32,
    base: StandardMaterial,
    images: &mut Assets<Image>,
) -> GrassMaterial {
    let heights: Vec<u8> = mesh.heights.iter().flat_map(|h| h.to_le_bytes()).collect();
    let heights = Image::new(
        Extent3d {
            width: mesh.size[0],
            height: mesh.size[1],
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        heights,
        TextureFormat::R32Float,
        RenderAssetUsages::RENDER_WORLD,
    );
    let covered: Vec<u8> = cover
        .values
        .iter()
        .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    let covered = Image::new(
        Extent3d {
            width: cover.size[0],
            height: cover.size[1],
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        covered,
        TextureFormat::R8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    GrassMaterial {
        // A blade is one triangle, seen from both sides, its normal the sky's on either: a double-sided
        // material would flip it on the back and draw the back black.
        base: StandardMaterial {
            cull_mode: None,
            double_sided: false,
            ..base
        },
        extension: GrassMaterials {
            settings: GrassSettings {
                cell_and_blade: Vec4::new(cell.x, cell.z, 0.6, 0.07),
                wind: Wind::default().0,
                chunk_and_count: IVec4::new(
                    mesh.chunk.x,
                    mesh.chunk.y,
                    per_column as i32,
                    per_column as i32,
                ),
                // Measured grass, dark at the base and light at the tip, and dry grass
                // (docs/research/terrain-look.md, "Measured albedo").
                base_colour: Color::srgb(0.31, 0.306, 0.157).to_linear().to_vec4(),
                tip_colour: Color::srgb(0.435, 0.435, 0.267).to_linear().to_vec4(),
                dry_colour: Color::srgb(0.365, 0.322, 0.212).to_linear().to_vec4(),
                clump: Vec4::new(1.5, 0.15, 0.2, 0.0),
                thinning: Vec4::new(
                    GrassThinning::REFERENCE.from,
                    GrassThinning::REFERENCE.to,
                    GrassThinning::REFERENCE.keep,
                    0.0,
                ),
                fade: GrassFade::default(),
            },
            heights: images.add(heights),
            cover: images.add(covered),
            materials: images.add(Image::new_fill(
                Extent3d::default(),
                TextureDimension::D2,
                &[0],
                TextureFormat::R8Unorm,
                RenderAssetUsages::RENDER_WORLD,
            )),
            palette: images.add(palette_image(&[])),
        },
    }
}

/// A chunk's grass's bounds, relative to its corner: the chunk and its heights, since the shader
/// moves the blades far from where the mesh has them. Insert both components on the grass's
/// entity: without [`NoAutoAabb`], Bevy replaces the bounds with the mesh's own whenever the
/// entity's mesh changes, and culls the chunk's grass wherever the mesh's corner is out of view.
#[must_use]
pub fn grass_bounds(stages: &WaveForgeStages, chunk: ChunkCoord) -> Option<(Aabb, NoAutoAabb)> {
    Some(grass_bounds_of(
        stages.ground(chunk)?,
        stages.settings().cell_size,
    ))
}

/// The bounds of grass over the ground `mesh` with cells of `cell`, relative to the chunk's corner.
#[must_use]
pub fn grass_bounds_of(mesh: &GroundMesh, cell: Vec3) -> (Aabb, NoAutoAabb) {
    let (low, high) = mesh
        .heights
        .iter()
        .fold((f32::MAX, f32::MIN), |(low, high), &h| {
            (low.min(h), high.max(h))
        });
    let max = Vec3::new(
        mesh.size[0] as f32 * cell.x,
        high + 2.0 * cell.y,
        mesh.size[1] as f32 * cell.z,
    );
    (
        Aabb::from_min_max(Vec3::new(0.0, low - cell.y, 0.0), max),
        NoAutoAabb,
    )
}

/// The colour of category `index` from `colours`, the categories past its end taking colours of
/// their own from their index.
#[must_use]
pub fn palette_colour(colours: &[Color], index: usize) -> Color {
    colours
        .get(index)
        .copied()
        .unwrap_or_else(|| Color::hsl(index as f32 * 222.5 % 360.0, 0.35, 0.45))
}

/// A palette for [`GroundMaterial`]: `colours` by category index, the categories past its end
/// taking colours of their own from their index.
#[must_use]
pub fn palette_image(colours: &[Color]) -> Image {
    let texels: Vec<u8> = (0..PALETTE)
        .flat_map(|index| palette_colour(colours, index).to_srgba().to_u8_array())
        .collect();
    Image::new(
        Extent3d {
            width: PALETTE as u32,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        texels,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    )
}

/// A chunk's volume surface as a Bevy mesh with each vertex in its material's colour from
/// `colours` ([`palette_colour`]), which a `StandardMaterial` multiplies its base colour by; the
/// same as [`crate::stages::surface_mesh`] for a stage without materials.
#[must_use]
pub fn coloured_surface_mesh(surface: &VolumeMesh, colours: &[Color]) -> Mesh {
    let mesh = crate::stages::surface_mesh(surface);
    if surface.materials.is_empty() {
        return mesh;
    }
    let vertex_colours: Vec<[f32; 4]> = surface
        .materials
        .iter()
        .map(|&material| {
            palette_colour(colours, usize::from(material))
                .to_linear()
                .to_f32_array()
        })
        .collect();
    mesh.with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, vertex_colours)
}

/// The ground material of `chunk`, once its ground is built with materials: `base` for all but
/// the colour, and a colour per material from `palette`. Its id image goes into `images`.
#[must_use]
pub fn ground_material(
    stages: &WaveForgeStages,
    chunk: ChunkCoord,
    base: StandardMaterial,
    palette: Handle<Image>,
    images: &mut Assets<Image>,
) -> Option<GroundMaterial> {
    let (mesh, ids) = (stages.ground(chunk)?, stages.ground_materials(chunk)?);
    let settings = stages.settings();
    let mut material = ground_material_of(
        mesh,
        ids,
        stages.chunk_corner(chunk),
        settings.cell_size,
        base,
        palette,
        images,
    );
    if let Some(channels) = stages.ground_channels(chunk) {
        material.extension.channels = images.add(ground_channels_image(mesh.size, channels));
    }
    Some(material)
}

/// The image of a chunk's ground channels for [`GroundMaterials::channels`]: `channels` as
/// [`wave_forge::ground_channels`] lays them out, [`GROUND_CHANNELS`] floats per vertex of a ground
/// of `size` vertices, padded to four, since a texture has no format of three floats.
///
/// # Panics
/// If `channels` does not hold [`GROUND_CHANNELS`] values per vertex.
#[must_use]
pub fn ground_channels_image(size: [u32; 2], channels: &[f32]) -> Image {
    assert_eq!(
        channels.len(),
        GROUND_CHANNELS * (size[0] * size[1]) as usize,
        "a value per channel per vertex"
    );
    Image::new(
        Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        channels
            .chunks(GROUND_CHANNELS)
            .flat_map(|vertex| [vertex[0], vertex[1], vertex[2], 0.0])
            .flat_map(f32::to_le_bytes)
            .collect(),
        TextureFormat::Rgba32Float,
        RenderAssetUsages::RENDER_WORLD,
    )
}

/// The ground material of a chunk's ground `mesh` whose vertices' material ids are `ids`
/// ([`wave_forge::ground_materials`]), with its corner at `corner` and cells of `cell`: what
/// [`ground_material`] makes from the plugin's resource, for a ground built some other way. It
/// has no channels; [`ground_channels_image`] gives `extension.channels` a chunk's.
#[must_use]
pub fn ground_material_of(
    mesh: &GroundMesh,
    ids: &[u8],
    corner: Vec3,
    cell: Vec3,
    base: StandardMaterial,
    palette: Handle<Image>,
    images: &mut Assets<Image>,
) -> GroundMaterial {
    let materials = Image::new(
        Extent3d {
            width: mesh.size[0],
            height: mesh.size[1],
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        ids.to_vec(),
        TextureFormat::R8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    GroundMaterial {
        base,
        extension: GroundMaterials {
            grid: Vec4::new(corner.x, corner.z, cell.x, cell.z),
            materials: images.add(materials),
            palette,
            look: GroundLook::default(),
            channels: images.add(ground_channels_image([1, 1], &[0.0; GROUND_CHANNELS])),
            ramps: images.add(ramp_image(&[])),
            relief: images.add(relief_image(&[])),
            layout: GroundMaterials::NEAR_LAYOUT,
            morph: NO_MORPH,
            view: GROUND_VIEW,
            texture_layers: images.add(texture_layer_image(&[])),
            albedo_height: images.add(no_texture_sets()),
            normal_roughness: images.add(no_texture_sets()),
        },
    }
}

/// The ground material of a chunk of the far ground, once it is built, by the Rules stage
/// [`crate::stages::WaveForgeStagesPlugin::with_far_ground_materials`] gives its level: each vertex
/// of its grid of coarse columns takes the category of the column under it
/// ([`wave_forge::far_ground_categories`]), which `palette_index` maps to a colour of `palette`, the near ground's say, so the ramps and
/// reliefs the game gives the near ground's materials by index serve it too. Its cells are the
/// coarse columns and the noise breaking its borders as coarse, so its colours, borders and rock
/// meet the near ground's. Spawn it with [`crate::stages::far_ground_mesh`] at
/// [`WaveForgeStages::far_ground_corner`]; `base` for all but the colour. In a level with a coarser
/// one beyond it, it moves the mesh's vertices onto that level's surface before the level ends, by
/// their distance from [`GroundView::focus`]. `None` until the chunk is built, or if its level was
/// given no Rules stage.
#[must_use]
pub fn far_ground_material(
    stages: &WaveForgeStages,
    at: FarChunk,
    palette_index: impl Fn(u8) -> u8,
    base: StandardMaterial,
    palette: Handle<Image>,
    images: &mut Assets<Image>,
) -> Option<GroundMaterial> {
    let far = stages.far_ground(at)?;
    let columns = stages.far_ground_categories(at)?;
    let scale = stages.far_ground_levels()[at.level].scale;
    let cell = stages.settings().cell_size;
    let side = stages.far_ground_side(at.level);
    let ids: Vec<u8> = far_ground_categories(far, columns, scale, cell.to_array())
        .into_iter()
        .take((side * side) as usize)
        .map(&palette_index)
        .collect();
    let chunk_cells = stages.settings().chunk;
    // The grid's squares, in world units.
    let spacing = Vec2::new(
        chunk_cells[0] as f32 * cell.x,
        chunk_cells[1] as f32 * cell.z,
    ) * scale as f32
        / (side - 1) as f32;
    let first = Vec2::new(0.5 * cell.x, 0.5 * cell.z) / spacing;
    let corner = stages.far_ground_corner(at);
    let materials = Image::new(
        Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        ids,
        TextureFormat::R8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    Some(GroundMaterial {
        base,
        extension: GroundMaterials {
            grid: Vec4::new(corner.x, corner.z, spacing.x, spacing.y),
            materials: images.add(materials),
            palette,
            look: GroundLook::default(),
            channels: images.add(ground_channels_image([1, 1], &[0.0; GROUND_CHANNELS])),
            ramps: images.add(ramp_image(&[])),
            relief: images.add(relief_image(&[])),
            layout: Vec4::new(first.x, first.y, spacing.x / cell.x, 0.0),
            morph: stages
                .far_ground_morph(at.level)
                .map_or(NO_MORPH, Vec2::from_array),
            view: GROUND_VIEW,
            // The far ground draws every category in its colour.
            texture_layers: images.add(texture_layer_image(&[])),
            albedo_height: images.add(no_texture_sets()),
            normal_roughness: images.add(no_texture_sets()),
        },
    })
}

/// The channels of a far ground chunk's material ([`far_ground_material`]), for its
/// `extension.channels`: each vertex of its grid takes the value of `cavity`, a field stage at its
/// level's scale (a Horizon stage over the far height, say), of the column under it
/// ([`wave_forge::far_ground_values`]) as its cavity, with no wetness or cover, so the far ground
/// darkens as the near ground does by its channels. `None` until the far ground and the stage's
/// chunk are both there, or without a far ground.
#[must_use]
pub fn far_ground_channels(stages: &WaveForgeStages, at: FarChunk, cavity: &str) -> Option<Image> {
    let far = stages.far_ground(at)?;
    let field = stages.field(cavity, at.chunk)?;
    let scale = stages.far_ground_levels()[at.level].scale;
    let cell = stages.settings().cell_size;
    let side = stages.far_ground_side(at.level);
    let channels: Vec<f32> = far_ground_values(far, field, scale, cell.to_array())
        .into_iter()
        .take((side * side) as usize)
        .flat_map(|value| [value, 0.0, 0.0])
        .collect();
    Some(ground_channels_image([side, side], &channels))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::MinimalPlugins;
    use bevy::asset::{AssetApp, AssetPlugin};

    fn grass() -> GrassMaterial {
        GrassMaterial {
            base: StandardMaterial::default(),
            extension: GrassMaterials {
                settings: GrassSettings {
                    cell_and_blade: Vec4::ONE,
                    wind: Wind::default().0,
                    chunk_and_count: IVec4::ZERO,
                    base_colour: Vec4::ONE,
                    tip_colour: Vec4::ONE,
                    dry_colour: Vec4::ONE,
                    clump: Vec4::ONE,
                    thinning: Vec4::ONE,
                    fade: GrassFade::default(),
                },
                heights: Handle::default(),
                cover: Handle::default(),
                materials: Handle::default(),
                palette: Handle::default(),
            },
        }
    }

    #[test]
    fn a_material_added_after_the_wind_changed_sways_in_that_wind() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<GrassMaterial>()
            .init_resource::<Wind>()
            .add_systems(Update, blow::<GrassMaterials>);
        let wind = Wind(Vec4::new(0.0, 1.0, 0.4, 2.0));
        app.insert_resource(wind);
        app.update();
        app.update();

        let grass = app
            .world_mut()
            .resource_mut::<Assets<GrassMaterial>>()
            .add(grass());
        app.update();
        app.update();

        let materials = app.world().resource::<Assets<GrassMaterial>>();
        assert_eq!(
            materials
                .get(&grass)
                .expect("added")
                .extension
                .settings
                .wind,
            wind.0
        );
    }

    #[test]
    fn a_material_added_after_the_fade_changed_takes_that_fade() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<GrassMaterial>()
            .init_resource::<GrassFade>()
            .add_systems(Update, fade::<GrassMaterials>);
        let fade = GrassFade::of_radius(2, IVec2::new(3, -1), Vec2::splat(16.0));
        app.insert_resource(fade);
        app.update();
        app.update();

        let grass = app
            .world_mut()
            .resource_mut::<Assets<GrassMaterial>>()
            .add(grass());
        app.update();
        app.update();

        let materials = app.world().resource::<Assets<GrassMaterial>>();
        assert_eq!(
            materials
                .get(&grass)
                .expect("added")
                .extension
                .settings
                .fade,
            fade
        );
    }

    #[test]
    fn grass_fades_over_the_outer_chunk_of_its_square_about_the_chunks_centre() {
        let (one, alone) = (
            GrassFade::of_radius(1, IVec2::new(3, -1), Vec2::new(16.0, 24.0)),
            GrassFade::of_radius(0, IVec2::ZERO, Vec2::splat(16.0)),
        );

        assert_eq!(one.band, Vec2::new(0.75, 1.5));
        assert_eq!(one.focus, Vec2::new(56.0, -12.0));
        assert_eq!(alone.band, Vec2::new(0.25, 0.5));
    }
}
