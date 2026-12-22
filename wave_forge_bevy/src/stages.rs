//! A world generated from a pack of stages (docs/reference/bevy.md), in Bevy.
//!
//! [`WaveForgeStagesPlugin`] runs the stages on a thread of their own through
//! [`wave_forge::stages::StageWorker`], asks for the chunks around every [`GenerationFocus`], and
//! sends a [`StageReady`] or [`StageDropped`] message for each product that arrives or goes. A
//! game reads the products from the [`WaveForgeStages`] resource. The runtime, and the town solver
//! with any GPU device it needs, are built on that thread, so a town solver gets a device of its
//! own there rather than Bevy's.
//!
//! A game binds a kind (a point's kind, or a piece's or cave room's name) to what its entities
//! hold through [`StagePlacements`], once per variant: every point or piece of a bound kind gets an
//! entity at its transform with a [`Placed`] component and what its variant's binding gives, a
//! point's also a `MeshTag` of its look for the vegetation shader, announced by [`InstanceSpawned`]
//! and despawned with its chunk.
//!
//! With [`WaveForgeStagesPlugin::with_ground`], the plugin also builds each chunk's ground from a
//! height field stage once the fields around it have arrived, and says so with [`GroundReady`]: a
//! [`GroundMesh`] a game turns into a [`Mesh`] with [`ground_mesh`] and hands its heights to the
//! height-field collider of its physics crate. With [`WaveForgeStagesPlugin::with_volume`], it
//! builds each chunk's surface from a Volume stage the same way and says so with [`VolumeReady`]: a
//! [`VolumeMesh`] a game turns into a [`Mesh`] with [`surface_mesh`] and hands to the trimesh
//! collider of its physics crate, since a height field cannot hold an overhang. With
//! [`WaveForgeStagesPlugin::with_fluid`], it builds a fluid's surface as well and says so with
//! [`FluidReady`], for a game to draw see-through and never collide with.

use crate::GenerationFocus;
use crate::levels::{LevelDetail, bounds_radius, level_ranges, visibility};
use bevy_app::{App, Plugin, Update};
use bevy_asset::RenderAssetUsages;
use bevy_camera::primitives::Aabb;
use bevy_camera::visibility::VisibilityRange;
use bevy_ecs::message::{Message, MessageReader, MessageWriter};
use bevy_ecs::prelude::{
    Commands, Component, Entity, IntoScheduleConfigs, Query, ResMut, Resource, With,
};
use bevy_ecs::system::{EntityCommands, Local, SystemParam};
use bevy_light::DirectionalLight;
use bevy_log::warn;
use bevy_math::{Mat3, Quat, Vec3};
use bevy_mesh::{Indices, Mesh, MeshTag, PrimitiveTopology};
use bevy_transform::components::{GlobalTransform, Transform};
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};
use wave_forge::ambience::chunk_ambience;
use wave_forge::noise::NoiseConfig;
use wave_forge::stages::AmbienceDef;
use wave_forge::stages::regions::Curve;
use wave_forge::stages::{
    Categories, Edits, Facts, Field, Pack, Painting, Point, RowId, Runtime, Save, Site, StageEvent,
    StageTiming, StageWorker, Stamp, TownChunk, Volume,
};
use wave_forge::{
    ChunkCoord, Emitter, FarGround, FarLevel, FocusPoint, FrozenStore, GROUND_CHANNELS, GroundMesh,
    InstanceId, NavSource, NavSourceError, VolumeMesh, WaterMesh, far_chunks_drawn,
    far_chunks_reading, far_ground, far_ground_coarser, far_level_ground, far_levels, far_morphs,
    far_skirt, far_steps, ground, ground_channels, ground_materials, ground_readers, ground_values,
    surface_nav_source, volume_mesh, water_banks, water_surface,
};

/// A stage's product for a chunk is ready to read from [`WaveForgeStages`].
#[derive(Message, Clone, Debug, PartialEq, Eq)]
pub struct StageReady {
    pub stage: String,
    pub chunk: ChunkCoord,
}

/// A stage's product for a chunk is no longer needed and was dropped.
#[derive(Message, Clone, Debug, PartialEq, Eq)]
pub struct StageDropped {
    pub stage: String,
    pub chunk: ChunkCoord,
}

/// The save [`WaveForgeStages::request_save`] asked for, to write to disk with [`Save::to_ron`].
#[derive(Message, Clone, Debug, PartialEq)]
pub struct StagesSaved(pub Save);

/// Generation stopped, and why.
#[derive(Message, Clone, Debug, PartialEq, Eq)]
pub struct StagesFailed(pub String);

/// What a game gives the entities of a kind, a point's kind or a piece's or cave room's name:
/// a `SceneRoot` of a glTF scene, a mesh and a material, a collider, anything.
type Spawn = Box<dyn Fn(&mut EntityCommands) + Send + Sync>;

/// Kinds bound to what their entities hold, one binding per variant, and the entities each stage's
/// chunk has.
///
/// Insert it, and bind kinds with [`StagePlacements::bind`], before the stages it binds arrive:
/// a chunk is placed as it arrives.
#[derive(Resource, Default)]
pub struct StagePlacements {
    bound: HashMap<String, Vec<Spawn>>,
    placed: HashMap<(String, ChunkCoord), Vec<Entity>>,
}

impl StagePlacements {
    /// Gives the entities of the next variant of `kind`, the first the first time, what `spawn`
    /// inserts, beside its [`Transform`] and [`Placed`]: binding a kind again adds a variant. A
    /// point takes the binding its `variant` names, counting round the bindings again past the
    /// last, so a kind whose stage draws four variants may be bound twice.
    #[must_use]
    pub fn bind(
        mut self,
        kind: &str,
        spawn: impl Fn(&mut EntityCommands) + Send + Sync + 'static,
    ) -> Self {
        self.bound
            .entry(kind.to_owned())
            .or_default()
            .push(Box::new(spawn));
        self
    }
}

/// An entity placed for a point or a piece: its stage and chunk, and its id, as the stage's
/// products give it.
#[derive(Component, Clone, Debug, PartialEq, Eq)]
pub struct Placed {
    pub stage: String,
    pub chunk: ChunkCoord,
    pub id: InstanceId,
}

/// An entity was placed for a point or a piece of a bound kind.
#[derive(Message, Clone, Debug, PartialEq, Eq)]
pub struct InstanceSpawned {
    pub entity: Entity,
    pub placed: Placed,
}

/// A chunk's ground is ready to read from [`WaveForgeStages::ground`].
#[derive(Message, Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroundReady(pub ChunkCoord);

/// A chunk's ground was dropped, since a field or material it reads was: its own or a
/// neighbour's. A neighbour's generated again, after a raise say, builds it again with
/// [`GroundReady`].
#[derive(Message, Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroundDropped(pub ChunkCoord);

/// A chunk of one of the far ground's levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FarChunk {
    /// The level, counted from 0 for the first [`WaveForgeStagesPlugin::with_far_ground`].
    pub level: usize,
    /// The chunk of the level's coarse stage.
    pub chunk: ChunkCoord,
}

/// A chunk of the far ground is to be drawn, for the first time or again since its ground changed:
/// [`far_ground_mesh`] makes its mesh. What it takes the place of is announced with
/// [`FarGroundDropped`] in the same frame.
#[derive(Message, Clone, Copy, Debug, PartialEq, Eq)]
pub struct FarGroundReady(pub FarChunk);

/// A chunk of the far ground is no longer to be drawn: it was dropped, or another level's chunks
/// have taken its place.
#[derive(Message, Clone, Copy, Debug, PartialEq, Eq)]
pub struct FarGroundDropped(pub FarChunk);

/// A chunk's volume surface is ready to read from [`WaveForgeStages::surface`].
#[derive(Message, Clone, Copy, Debug, PartialEq, Eq)]
pub struct VolumeReady(pub ChunkCoord);

/// A chunk's surface was dropped, since a volume it reads was: its own or a neighbour's. A
/// neighbour's volume generated again, after an edit say, builds it again with [`VolumeReady`].
#[derive(Message, Clone, Copy, Debug, PartialEq, Eq)]
pub struct VolumeDropped(pub ChunkCoord);

/// A chunk's fluid surface is ready to read from [`WaveForgeStages::fluid`].
#[derive(Message, Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluidReady(pub ChunkCoord);

/// A chunk's fluid surface was dropped, since a fluid volume it reads was, as [`VolumeDropped`]
/// says of the volume's.
#[derive(Message, Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluidDropped(pub ChunkCoord);

/// How chunks and cells sit in Bevy's world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StagesSettings {
    /// Columns per chunk along the lattice's x and y, as the runtime was built with.
    pub chunk: [u32; 2],
    /// One cell's size along Bevy's x, y and z; a field's value is a height in cells.
    pub cell_size: Vec3,
}

/// The stages' products, as of the last frame. Dropping it, as the app ends, waits for the stages'
/// thread to end, so the runtime's devices are gone before the process exits.
#[derive(Resource)]
pub struct WaveForgeStages {
    worker: JoinedWorker,
    /// Each target and a radius of its own, if it has one.
    targets: Vec<(String, Option<u32>)>,
    settings: StagesSettings,
    asked: Vec<FocusPoint>,
    /// The field stage the ground is built from, if any.
    ground_stage: Option<String>,
    grounds: HashMap<ChunkCoord, GroundMesh>,
    /// The Rules or Area stage whose categories are the ground's materials, if any.
    ground_material_stage: Option<String>,
    /// Each built ground's category per vertex, with a material stage.
    ground_ids: HashMap<ChunkCoord, Vec<u8>>,
    /// The field stages whose values are the ground's cavity and wetness, if any.
    ground_channel_stages: [Option<String>; GROUND_CHANNELS],
    /// Each built ground's channels, cavity then wetness per vertex, with a channel stage.
    ground_channels: HashMap<ChunkCoord, Vec<f32>>,
    /// The field stage of the lakes' and rivers' level, if any.
    water_stage: Option<String>,
    /// Each built ground's water, with a water stage.
    waters: HashMap<ChunkCoord, WaterMesh>,
    /// The far ground's levels, finest first; none without a far ground.
    far: Vec<FarLayer>,
    /// The chunk the far ground's levels were last laid around.
    far_focus: Option<ChunkCoord>,
    /// The Volume stage the surface is built from, if any.
    volume_stage: Option<String>,
    surfaces: HashMap<ChunkCoord, VolumeMesh>,
    /// The fluid stage the fluid's surface is built from, if any.
    fluid_stage: Option<String>,
    fluids: HashMap<ChunkCoord, VolumeMesh>,
}

impl WaveForgeStages {
    /// A 64-bit hash of what `stage` holds for `chunk`, over its every bit, if it has arrived: the
    /// same on every machine given the same seed, pack and edits, so peers compare it to confirm
    /// they agree ([`wave_forge::stages::Runtime::product_hash`]).
    #[must_use]
    pub fn product_hash(&self, stage: &str, chunk: ChunkCoord) -> Option<u64> {
        self.worker.product_hash(stage, chunk)
    }

    /// A 64-bit hash of what `chunk` holds of each of `stages`, in that order, once every one has
    /// arrived ([`wave_forge::stages::Runtime::chunk_hash`]).
    #[must_use]
    pub fn chunk_hash(&self, chunk: ChunkCoord, stages: &[&str]) -> Option<u64> {
        self.worker.chunk_hash(chunk, stages)
    }

    /// A field stage's values for a chunk, if it has arrived.
    #[must_use]
    pub fn field(&self, stage: &str, chunk: ChunkCoord) -> Option<&Field> {
        self.worker.field(stage, chunk)
    }

    /// A Rules stage's categories for a chunk, if they have arrived: indices into the categories
    /// the stage names ([`wave_forge::stages::StageKind::categories`]).
    #[must_use]
    pub fn categories(&self, stage: &str, chunk: ChunkCoord) -> Option<&Categories> {
        self.worker.categories(stage, chunk)
    }

    /// A Region stage's curves that pass through a chunk, if they have arrived, in the lattice's
    /// columns: the lattice's x and y are Bevy's x and z.
    #[must_use]
    pub fn curves(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Curve]> {
        self.worker.curves(stage, chunk)
    }

    /// A Sites stage's sites overlapping a chunk, if they have arrived.
    #[must_use]
    pub fn sites(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Site]> {
        self.worker.sites(stage, chunk)
    }

    /// A Solve stage's town in a chunk, if it lies in a site and has arrived.
    #[must_use]
    pub fn tiles(&self, stage: &str, chunk: ChunkCoord) -> Option<&TownChunk> {
        self.worker.tiles(stage, chunk)
    }

    /// A Scatter stage's points in a chunk, if they have arrived.
    #[must_use]
    pub fn points(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Point]> {
        self.worker.points(stage, chunk)
    }

    /// An Assemble stage's pieces overlapping a chunk, if they have arrived.
    #[must_use]
    pub fn stamps(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Stamp]> {
        self.worker.stamps(stage, chunk)
    }

    /// Where an assembled piece stands in Bevy's world: at the centre of its footprint on its
    /// floor, turned about +Y, where a scene of the piece authored at turn 0 with its footprint
    /// centred on its origin goes.
    #[must_use]
    pub fn stamp_transform(&self, stamp: &Stamp) -> Transform {
        let rows = stamp.y_up_basis();
        let column = |c: usize| Vec3::new(rows[0][c], rows[1][c], rows[2][c]);
        let [x, y, floor] = stamp.position;
        let cell = self.settings.cell_size;
        Transform {
            translation: Vec3::new(x * cell.x, floor * cell.y, y * cell.z),
            rotation: Quat::from_mat3(&Mat3::from_cols(column(0), column(1), column(2))),
            scale: Vec3::ONE,
        }
    }

    /// Where a point stands in Bevy's world: the lattice's x and y across Bevy's x and z, its
    /// height up Bevy's y.
    #[must_use]
    pub fn translation_of(&self, point: &Point) -> Vec3 {
        let [x, y, height] = point.position;
        let cell = self.settings.cell_size;
        Vec3::new(x * cell.x, height * cell.y, y * cell.z)
    }

    /// How a point stands in Bevy's world: where [`WaveForgeStages::translation_of`] puts it,
    /// turned, leant and scaled as its stage made it.
    #[must_use]
    pub fn transform_of(&self, point: &Point) -> Transform {
        // The basis is a rotation times its scale along each of its own axes, `scale` across and
        // `scale` times `stretch` up: each column's length is its scale, and the columns divided by
        // their lengths are the rotation. Bevy scales before it rotates, so this is the basis.
        let rows = point.y_up_basis();
        let column = |c: usize| Vec3::new(rows[0][c], rows[1][c], rows[2][c]);
        let (x, y, z) = (column(0), column(1), column(2));
        Transform {
            translation: self.translation_of(point),
            rotation: Quat::from_mat3(&Mat3::from_cols(
                x.normalize(),
                y.normalize(),
                z.normalize(),
            )),
            scale: Vec3::new(x.length(), y.length(), z.length()),
        }
    }

    /// A chunk's ground, once its height field and the eight around it have arrived: a mesh in
    /// Bevy's axes relative to [`WaveForgeStages::chunk_corner`], and the same heights as a grid.
    #[must_use]
    pub fn ground(&self, chunk: ChunkCoord) -> Option<&GroundMesh> {
        self.grounds.get(&chunk)
    }

    /// A chunk's lakes and rivers, built with its ground from the stage
    /// [`WaveForgeStagesPlugin::with_water`] names ([`wave_forge::water_surface`]): a mesh in
    /// Bevy's axes relative to [`WaveForgeStages::chunk_corner`], with no triangles where the chunk
    /// has no water. `None` without a water stage or before the chunk's ground is built.
    #[must_use]
    pub fn water(&self, chunk: ChunkCoord) -> Option<&WaterMesh> {
        self.waters.get(&chunk)
    }

    /// A Volume stage's values for a chunk, if they have arrived.
    #[must_use]
    pub fn volume(&self, stage: &str, chunk: ChunkCoord) -> Option<&Volume> {
        self.worker.volume(stage, chunk)
    }

    /// A chunk's volume surface, once its volume and the eight around it have arrived: a mesh in
    /// Bevy's axes relative to [`WaveForgeStages::chunk_corner`], for drawing with
    /// [`surface_mesh`] and for a trimesh collider alike. A surface without triangles is built too.
    #[must_use]
    pub fn surface(&self, chunk: ChunkCoord) -> Option<&VolumeMesh> {
        self.surfaces.get(&chunk)
    }

    /// A chunk's fluid surface, as [`WaveForgeStages::surface`] gives the volume's: each vertex's
    /// material is its pool's, water or lava say, and it faces from the fluid out.
    #[must_use]
    pub fn fluid(&self, chunk: ChunkCoord) -> Option<&VolumeMesh> {
        self.fluids.get(&chunk)
    }

    /// The far ground of a chunk of one of its levels, if it is built, whether or not it is drawn:
    /// it goes at [`WaveForgeStages::far_ground_corner`] with [`far_ground_mesh`]. The first level's
    /// leaves out where a chunk has ground of its own ([`wave_forge::far_ground`]).
    #[must_use]
    pub fn far_ground(&self, at: FarChunk) -> Option<&FarGround> {
        let built = self.far.get(at.level)?.built.get(&at.chunk)?;
        Some(&built.ground)
    }

    /// The far ground's levels, finest first: each one's scale and how far it is drawn. Empty
    /// without a far ground.
    #[must_use]
    pub fn far_ground_levels(&self) -> Vec<FarLevel> {
        self.far.iter().map(|layer| layer.level).collect()
    }

    /// The categories of the stage [`WaveForgeStagesPlugin::with_far_ground_materials`] gives the
    /// level of `at`, over its chunk; `None` until they have arrived, or without such a stage.
    #[must_use]
    pub fn far_ground_categories(&self, at: FarChunk) -> Option<&Categories> {
        let stage = self.far.get(at.level)?.materials.as_ref()?;
        self.worker.categories(stage, at.chunk)
    }

    /// Where a chunk of the far ground goes in Bevy's world: the corner of the first chunk of the
    /// lattice it covers.
    ///
    /// # Panics
    /// If the far ground has no such level.
    #[must_use]
    pub fn far_ground_corner(&self, at: FarChunk) -> Vec3 {
        let scale = self.far[at.level].level.scale as i32;
        self.chunk_corner(ChunkCoord::new(at.chunk.x * scale, at.chunk.y * scale, 0))
    }

    /// Between which distances from the first [`GenerationFocus`], along the farther axis and in
    /// chunks of the lattice, the vertices of `level` move onto the next level's surface
    /// ([`wave_forge::far_morphs`]); `None` for the last level, whose vertices never move.
    #[must_use]
    pub fn far_ground_morph(&self, level: usize) -> Option<[f32; 2]> {
        let ground = self.ground_stage.as_ref().map_or(0, |ground| {
            let own = self.targets.iter().find(|(target, _)| target == ground);
            own.and_then(|&(_, radius)| radius)
                .or(self.asked.first().map(|focus| focus.radius))
                .unwrap_or(0)
        });
        far_morphs(ground, &self.far_ground_levels())
            .get(level)
            .copied()
    }

    /// How many vertices the grid of a chunk of the far ground's `level` has along each side.
    pub(crate) fn far_ground_side(&self, level: usize) -> u32 {
        let columns = self.settings.chunk[0];
        let scale = self.far[level].level.scale;
        if level == 0 {
            scale * far_steps(columns, scale) + 1
        } else {
            columns + 1
        }
    }

    /// How deep a skirt hangs below the edges of a chunk of `level`: enough to cover the pixel where
    /// two levels' edges meet.
    fn far_skirt_depth(&self, level: usize) -> f32 {
        if level + 1 == self.far.len() {
            return 0.0;
        }
        0.1 * self.far[level].level.scale as f32 * self.settings.cell_size.x
    }

    /// The height of the ground at a translation in Bevy's world, where its mesh at full detail
    /// stands above that point of the ground plane ([`wave_forge::ground_height`]): what a game
    /// stands a player or an object on. Without a ground, the highest point of the volume's
    /// surface there ([`wave_forge::volume_height`]), the top of the ground over a cave. `None`
    /// until the fields of the ground's stage around it have arrived, or the surfaces within a cell
    /// of it are built, and without a ground or a volume.
    #[must_use]
    pub fn ground_height(&self, translation: Vec3) -> Option<f32> {
        let Some(stage) = self.ground_stage.as_ref() else {
            self.volume_stage.as_ref()?;
            return wave_forge::volume_height(
                [translation.x, translation.z],
                self.settings.chunk,
                |at| self.surfaces.get(&at),
                self.settings.cell_size.to_array(),
            );
        };
        wave_forge::ground_height(
            [translation.x, translation.z],
            self.settings.chunk,
            |at| self.worker.field(stage, at),
            self.settings.cell_size.to_array(),
        )
    }

    /// The category of every vertex of a chunk's ground, in the order of its positions, from the
    /// stage [`WaveForgeStagesPlugin::with_ground_materials`] names; `None` without one or before
    /// the chunk's ground is built.
    #[must_use]
    pub fn ground_materials(&self, chunk: ChunkCoord) -> Option<&[u8]> {
        self.ground_ids.get(&chunk).map(Vec::as_slice)
    }

    /// The channels of every vertex of a chunk's ground, cavity, wetness and cover, from the stages
    /// [`WaveForgeStagesPlugin::with_ground_cavity`], [`WaveForgeStagesPlugin::with_ground_wetness`]
    /// and [`WaveForgeStagesPlugin::with_ground_cover`] name, as [`wave_forge::ground_channels`]
    /// lays them out; `None` without either or before the chunk's ground is built.
    #[must_use]
    pub fn ground_channels(&self, chunk: ChunkCoord) -> Option<&[f32]> {
        self.ground_channels.get(&chunk).map(Vec::as_slice)
    }

    /// The sounds the terrain makes in a chunk, as `defs`, the pack's ambience
    /// ([`wave_forge::stages::Pack::ambience`]), declares them: emitters along its rivers, as loud
    /// as their flow, and at its lakes' shores ([`wave_forge::ambience::chunk_ambience`]), in
    /// Bevy's world. `None` until the curves and fields they read have arrived, which the stages'
    /// radii have to reach: one chunk beyond the chunk.
    #[must_use]
    pub fn ambience(&self, chunk: ChunkCoord, defs: &[AmbienceDef]) -> Option<Vec<Emitter>> {
        chunk_ambience(
            defs,
            chunk,
            self.settings.chunk,
            |stage, at| self.worker.curves(stage, at),
            |stage, at| self.worker.field(stage, at),
            self.settings.cell_size.to_array(),
        )
    }

    /// How chunks and cells sit in Bevy's world, as the plugin was given it.
    #[must_use]
    pub const fn settings(&self) -> StagesSettings {
        self.settings
    }

    /// What a game's navigation crate bakes a chunk's navigation mesh from, as
    /// [`wave_forge::surface_nav_source`] gathers it: the triangles of the chunk's ground and
    /// volume surface and of its neighbours', out to `border`, in Bevy's world, counter-clockwise
    /// seen from where agents walk, with bounds starting on a whole `cell_height`. `in_world`
    /// says which chunks the world holds (all of them without the pack's bound). A game adds its
    /// towns' collider shapes itself, with [`wave_forge::InstanceSet::placed`].
    ///
    /// # Errors
    /// [`NavSourceError::Missing`] until the chunk and its neighbours in the world have their
    /// ground and surface; [`NavSourceError::BorderTooWide`] for a border wider than a chunk.
    pub fn nav_source(
        &self,
        chunk: ChunkCoord,
        in_world: impl Fn(ChunkCoord) -> bool,
        border: f32,
        cell_height: f32,
    ) -> Result<NavSource, NavSourceError> {
        let (settings, cell) = (self.settings, self.settings.cell_size);
        let chunk_size = [
            settings.chunk[0] as f32 * cell.x,
            settings.chunk[1] as f32 * cell.z,
        ];
        let triangles = |at: ChunkCoord| {
            let corner = self.chunk_corner(at).to_array();
            let mut triangles = Vec::new();
            if self.ground_stage.is_some() {
                triangles.extend(self.grounds.get(&at)?.surface_triangles(corner));
            }
            if self.volume_stage.is_some() {
                triangles.extend(self.surfaces.get(&at)?.triangles(corner));
            }
            Some(triangles)
        };
        surface_nav_source(chunk, chunk_size, in_world, triangles, border, cell_height)
    }

    /// Where a chunk's corner sits on Bevy's ground plane, which a chunk's ground is relative to.
    #[must_use]
    pub fn chunk_corner(&self, chunk: ChunkCoord) -> Vec3 {
        let (settings, cell) = (self.settings, self.settings.cell_size);
        Vec3::new(
            chunk.x as f32 * settings.chunk[0] as f32 * cell.x,
            0.0,
            chunk.y as f32 * settings.chunk[1] as f32 * cell.z,
        )
    }

    /// What each stage has cost on the stages' thread, as of the last frame, in the order the pack
    /// lists them.
    #[must_use]
    pub fn timings(&self) -> &[(String, StageTiming)] {
        self.worker.timings()
    }

    /// Why generation stopped, if it did.
    #[must_use]
    pub fn failure(&self) -> Option<&str> {
        self.worker.failure()
    }

    /// Gives the stages new tables of facts. A game keeps its own [`Facts`], gives it rows, and
    /// hands a copy here; what the change makes stale arrives as [`StageDropped`], then as
    /// [`StageReady`] again. An error stops generation and arrives as [`StagesFailed`].
    pub fn set_facts(&self, facts: Facts) {
        self.worker.set_facts(facts);
    }

    /// Gives the stages the player's edits, a log a game keeps and saves: what the change reaches
    /// arrives as [`StageDropped`], then as [`StageReady`] again with the edits applied. An error
    /// stops generation and arrives as [`StagesFailed`].
    pub fn set_edits(&self, edits: Edits) {
        self.worker.set_edits(edits);
    }

    /// Asks for a save of the world: the edits a game made, less those of ephemeral stages, and
    /// the frozen stages' chunks as first generated, stamped with the generator's version and the
    /// pack's digest. It arrives as [`StagesSaved`] in a later frame.
    pub fn request_save(&self) {
        self.worker.request_save();
    }

    /// Brings the world back from `save`: its edits, and the frozen stages' chunks as they were
    /// first generated, even under a changed pack. What it changes arrives as [`StageDropped`],
    /// then as [`StageReady`] again. An edit the pack refuses stops generation and arrives as
    /// [`StagesFailed`]. A game that calls [`set_edits`] afterwards hands it the save's edits with
    /// its own after them.
    ///
    /// [`set_edits`]: WaveForgeStages::set_edits
    pub fn load(&self, save: Save) {
        self.worker.load(save);
    }

    /// Focuses the stages on the row `id` of `table`, whose columns stages read through
    /// [`wave_forge::stages::Expr::Row`], with what that makes stale arriving as [`set_facts`]
    /// says.
    ///
    /// [`set_facts`]: WaveForgeStages::set_facts
    pub fn focus(&self, table: &str, id: RowId) {
        self.worker.focus(table, id);
    }

    /// Gives the Painted and Wang stages that read painting `name` its pixels, as
    /// [`wave_forge::stages::Runtime::give_painting`] says, with what that makes stale arriving as
    /// [`set_facts`] says. A painting a legend refuses stops generation and arrives as
    /// [`StagesFailed`].
    ///
    /// [`set_facts`]: WaveForgeStages::set_facts
    pub fn give_painting(&self, name: &str, painting: Painting) {
        self.worker.give_painting(name, painting);
    }
}

/// A chunk's ground as a Bevy mesh at full detail: positions, normals and the first level's
/// triangles, the surface facing up and the skirt out.
#[must_use]
pub fn ground_mesh(ground: &GroundMesh) -> Mesh {
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, ground.positions.clone())
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, ground.normals.clone())
    .with_inserted_indices(Indices::U32(ground.levels[0].indices.clone()))
}

/// A chunk's lakes and rivers as a Bevy mesh, facing up, to spawn at
/// [`WaveForgeStages::chunk_corner`].
#[must_use]
pub fn water_mesh(water: &WaterMesh) -> Mesh {
    // Each vertex's depth in the first UV's x, which the reference water shader tints and fades
    // the water by.
    let depths: Vec<[f32; 2]> = water.depths.iter().map(|&depth| [depth, 0.0]).collect();
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, water.positions.clone())
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, water.normals.clone())
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, depths)
    .with_inserted_indices(Indices::U32(water.indices.clone()))
}

/// A chunk's volume surface as a Bevy mesh, facing from solid to empty.
#[must_use]
pub fn surface_mesh(surface: &VolumeMesh) -> Mesh {
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, surface.positions.clone())
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, surface.normals.clone())
    .with_inserted_indices(Indices::U32(surface.indices.clone()))
}

/// A chunk of the far ground as a Bevy mesh, to spawn at [`WaveForgeStages::far_ground_corner`]
/// with the bounds [`far_ground_bounds`] gives: the surface facing up and its walls both ways.
/// `None` until it is built.
///
/// In a level with a coarser one beyond it, each vertex carries the height and the normal the ground
/// has there in that level, the height and the normal's x in the first UV and the normal's z in the
/// second's x, which [`crate::materials::GroundMaterial`] moves it to; and a short skirt hangs below
/// the edges beyond which the level draws no chunk, which covers the single pixels between the edges
/// of two levels.
#[must_use]
pub fn far_ground_mesh(stages: &WaveForgeStages, at: FarChunk) -> Option<Mesh> {
    let layer = stages.far.get(at.level)?;
    let FarBuilt { ground, coarser } = layer.built.get(&at.chunk)?;
    let (mut positions, mut normals) = (ground.positions.clone(), ground.normals.clone());
    let mut indices = ground.indices.clone();
    let mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    if coarser.is_empty() {
        return Some(
            mesh.with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
                .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
                .with_inserted_indices(Indices::U32(indices)),
        );
    }
    let mut coarser = coarser.clone();
    let side = stages.far_ground_side(at.level);
    let ends = BESIDE.map(|(dx, dy)| {
        let beside = ChunkCoord::new(at.chunk.x + dx, at.chunk.y + dy, 0);
        !layer.shown.contains(&beside)
    });
    let (hung, skirt) = far_skirt(side, positions.len() as u32, ends);
    let depth = stages.far_skirt_depth(at.level);
    for top in hung {
        let [x, y, z] = positions[top as usize];
        let [height, nx, ny, nz] = coarser[top as usize];
        positions.push([x, y - depth, z]);
        normals.push(normals[top as usize]);
        coarser.push([height - depth, nx, ny, nz]);
    }
    indices.extend(skirt);
    let first: Vec<[f32; 2]> = coarser.iter().map(|&[height, x, ..]| [height, x]).collect();
    let second: Vec<[f32; 2]> = coarser.iter().map(|&[.., z]| [z, 0.0]).collect();
    Some(
        mesh.with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, first)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_1, second)
            .with_inserted_indices(Indices::U32(indices)),
    )
}

/// The bounds a chunk of the far ground is drawn within wherever the ground shader moves its
/// vertices: onto the next level's surface, and down by the curve of a planet of `planet_radius`
/// world units (0 for a flat world). Give the entity them with Bevy's `NoAutoAabb`, or the chunk
/// disappears while part of it is in view. `None` until it is built.
#[must_use]
pub fn far_ground_bounds(
    stages: &WaveForgeStages,
    at: FarChunk,
    planet_radius: f32,
) -> Option<Aabb> {
    let layer = stages.far.get(at.level)?;
    let FarBuilt { ground, coarser } = layer.built.get(&at.chunk)?;
    let moved = ground
        .positions
        .iter()
        .zip(coarser)
        .map(|(&[x, _, z], next)| Vec3::new(x, next[0], z));
    let points = ground.positions.iter().copied().map(Vec3::from_array);
    let mut bounds = Aabb::enclosing(points.chain(moved))?;
    let settings = stages.settings;
    let span = (settings.chunk[0] as f32 * settings.cell_size.x)
        .max(settings.chunk[1] as f32 * settings.cell_size.z);
    // The far corner of the furthest chunk the level can draw.
    let furthest = std::f32::consts::SQRT_2 * (layer.level.reach + layer.level.scale) as f32 * span;
    let below = stages.far_skirt_depth(at.level)
        + if planet_radius > 0.0 {
            furthest * furthest / (2.0 * planet_radius)
        } else {
            0.0
        };
    bounds.center.y -= below / 2.0;
    bounds.half_extents.y += below / 2.0;
    Some(bounds)
}

/// One level of detail of a chunk's ground, ready to spawn at the chunk's corner.
pub struct GroundLevelMesh {
    /// The level's [`wave_forge::GroundLevel::step`].
    pub step: u32,
    /// The full mesh's positions and normals with the level's triangles, skirt included.
    pub mesh: Mesh,
    /// The distances from the camera the level is drawn at, from the centre of the mesh's bounds.
    pub range: VisibilityRange,
}

/// A chunk's ground as one mesh per level of detail, each with the distances from the camera it is
/// drawn at: a coarser level once its error, seen from anywhere in the chunk, spans at most
/// `detail.pixels`. The skirts let neighbours at different levels meet without a gap. A level no
/// distance would draw, because a coarser one strays as little, is left out.
#[must_use]
pub fn ground_levels(ground: &GroundMesh, detail: LevelDetail) -> Vec<GroundLevelMesh> {
    let errors: Vec<f32> = ground.levels.iter().map(|level| level.error).collect();
    let ranges = level_ranges(
        &errors,
        bounds_radius(&ground.positions),
        detail.per_error(),
        0.0,
    );
    ranges
        .iter()
        .zip(&ground.levels)
        .filter(|(range, _)| range.start < range.end)
        .map(|(range, level)| {
            let mesh = Mesh::new(
                PrimitiveTopology::TriangleList,
                RenderAssetUsages::default(),
            )
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, ground.positions.clone())
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, ground.normals.clone())
            .with_inserted_indices(Indices::U32(level.indices.clone()));
            GroundLevelMesh {
                step: level.step,
                mesh,
                range: visibility(range),
            }
        })
        .collect()
}

type Build = Box<dyn FnOnce() -> Result<Runtime, String> + Send>;

/// Where a plugin's stages come from.
enum Source {
    /// A runtime the closure builds on the stages' own thread, which generates them.
    Generate(Build),
    /// A world [`Runtime::run_world`] wrote to a store, played with nothing generated.
    Play(Arc<Pack>, Box<dyn FrozenStore>),
}

/// Generates the `targets` stages of a pack around every [`GenerationFocus`], or plays a world
/// generated ahead of time.
pub struct WaveForgeStagesPlugin {
    source: Mutex<Option<Source>>,
    /// Each target and a radius of its own, if it has one.
    targets: Vec<(String, Option<u32>)>,
    settings: StagesSettings,
    ground_stage: Option<String>,
    ground_material_stage: Option<String>,
    ground_channel_stages: [Option<String>; GROUND_CHANNELS],
    water_stage: Option<String>,
    far_ground_stages: Vec<FarStage>,
    volume_stage: Option<String>,
    fluid_stage: Option<String>,
}

impl WaveForgeStagesPlugin {
    /// A plugin whose runtime `build` makes, on the stages' own thread.
    #[must_use]
    pub fn new(
        targets: &[&str],
        settings: StagesSettings,
        build: impl FnOnce() -> Result<Runtime, String> + Send + 'static,
    ) -> Self {
        Self::from_source(targets, settings, Source::Generate(Box::new(build)))
    }

    /// A plugin that plays the world [`Runtime::run_world`] wrote to `store` from `pack`, as
    /// [`StageWorker::play`] does: the targets' chunks around every focus come from the store,
    /// nothing is generated, and the plugin builds the ground, surfaces and entities from them as
    /// it builds a generated world's. A chunk the store lacks stops the stages with
    /// [`StagesFailed`].
    #[must_use]
    pub fn play(
        targets: &[&str],
        settings: StagesSettings,
        pack: Arc<Pack>,
        store: Box<dyn FrozenStore>,
    ) -> Self {
        Self::from_source(targets, settings, Source::Play(pack, store))
    }

    fn from_source(targets: &[&str], settings: StagesSettings, source: Source) -> Self {
        Self {
            source: Mutex::new(Some(source)),
            targets: targets
                .iter()
                .map(|target| ((*target).to_owned(), None))
                .collect(),
            settings,
            ground_stage: None,
            ground_material_stage: None,
            ground_channel_stages: [None, None, None],
            water_stage: None,
            far_ground_stages: Vec::new(),
            volume_stage: None,
            fluid_stage: None,
        }
    }

    /// Generates the target `stage` within `radius` chunks of every focus, not the focus's own
    /// radius: ground far out, locations nearer and clutter nearest, say.
    ///
    /// # Panics
    /// If `stage` is not one of the plugin's targets.
    #[must_use]
    pub fn with_radius(mut self, stage: &str, radius: u32) -> Self {
        let target = self
            .targets
            .iter_mut()
            .find(|(target, _)| target == stage)
            .unwrap_or_else(|| panic!("{stage:?} is not one of the plugin's targets"));
        target.1 = Some(radius);
        self
    }

    /// Builds each chunk's ground from the field stage `stage`, a height in cells per column,
    /// and announces it with [`GroundReady`]. The stage has to be generated, as a target or as
    /// what a target reads; a chunk's ground needs the fields around it, so it reaches one chunk
    /// less than the fields do.
    #[must_use]
    pub fn with_ground(mut self, stage: &str) -> Self {
        self.ground_stage = Some(stage.to_owned());
        self
    }

    /// Builds a far ground beyond the ground from the coarse field stage `stage` of `scale`
    /// (the pack's [`wave_forge::stages::Pack::scale`]), one mesh per chunk of it, and announces
    /// each with [`FarGroundReady`], again whenever ground comes or goes on or beside it. Give the
    /// stage a radius of its own with [`WaveForgeStagesPlugin::with_radius`], as far as the ground
    /// should reach; a coarse chunk's far ground needs the fields around it, so it reaches one
    /// coarse chunk less.
    ///
    /// Called again, it adds a coarser level beyond the last, so the ground coarsens with distance
    /// and reaches tens of kilometres ([`wave_forge::far_levels`]); the levels lie around the first
    /// [`GenerationFocus`]. Draw them with [`crate::materials::GroundMaterial`], which moves each
    /// level's vertices onto the next one's, or they crack where they meet.
    ///
    /// # Panics
    /// When the plugin is built, if its chunks are not square (the far ground has as many far
    /// squares along each side of a chunk), if a level's stage has no radius of its own, or if the
    /// levels do not follow each other as [`wave_forge::far_levels`] needs.
    #[must_use]
    pub fn with_far_ground(mut self, stage: &str, scale: u32) -> Self {
        self.far_ground_stages.push(FarStage {
            height: stage.to_owned(),
            materials: None,
            scale,
        });
        self
    }

    /// Gives the last level [`WaveForgeStagesPlugin::with_far_ground`] added the categories of the
    /// Rules stage `stage`, at its scale and with its radius, as materials: a chunk of the level
    /// then also waits for them, and [`crate::materials::far_ground_material`] draws it by them.
    ///
    /// # Panics
    /// If no far ground was added.
    #[must_use]
    pub fn with_far_ground_materials(mut self, stage: &str) -> Self {
        self.far_ground_stages
            .last_mut()
            .expect("a far ground to give materials")
            .materials = Some(stage.to_owned());
        self
    }

    /// Builds each chunk's surface from the Volume or Carve stage `stage` at scale 1, where its
    /// values cross
    /// zero, and announces it with [`VolumeReady`]. The stage has to be generated, as a target or
    /// as what a target reads; a chunk's surface needs the volumes around it, so it reaches one
    /// chunk less than the volumes do.
    #[must_use]
    pub fn with_volume(mut self, stage: &str) -> Self {
        self.volume_stage = Some(stage.to_owned());
        self
    }

    /// Builds each chunk's fluid surface from the Volume, Carve or Aquifer stage `stage` at scale
    /// 1, water and lava in a volume's caves say, as [`WaveForgeStagesPlugin::with_volume`] builds
    /// the volume's, and announces it with [`FluidReady`]. A game draws it see-through, by its
    /// vertices' materials, and gives it no collider.
    #[must_use]
    pub fn with_fluid(mut self, stage: &str) -> Self {
        self.fluid_stage = Some(stage.to_owned());
        self
    }

    /// Gives the ground the categories of the Rules or Area stage `stage` as materials: a chunk's
    /// ground then also waits for them, and [`WaveForgeStages::ground_materials`] gives them per
    /// vertex, for [`crate::materials::ground_material`]. The stage has to be generated too, one
    /// chunk beyond the ground, since a chunk's ground reads the materials beyond its far edges.
    #[must_use]
    pub fn with_ground_materials(mut self, stage: &str) -> Self {
        self.ground_material_stage = Some(stage.to_owned());
        self
    }

    /// Gives the ground the values of the field stage `stage`, 0 to 1, as its cavity, which
    /// [`crate::materials::GroundMaterial`] darkens: a chunk's ground then also waits for them, and
    /// [`WaveForgeStages::ground_channels`] gives them per vertex. Generated one chunk beyond the
    /// ground, as the materials are.
    #[must_use]
    pub fn with_ground_cavity(mut self, stage: &str) -> Self {
        self.ground_channel_stages[0] = Some(stage.to_owned());
        self
    }

    /// Gives the ground the values of the field stage `stage`, 0 to 1, as its wetness, which
    /// [`crate::materials::GroundMaterial`] darkens and smooths, as
    /// [`WaveForgeStagesPlugin::with_ground_cavity`] gives its cavity.
    #[must_use]
    pub fn with_ground_wetness(mut self, stage: &str) -> Self {
        self.ground_channel_stages[1] = Some(stage.to_owned());
        self
    }

    /// Gives the ground the values of the field stage `stage`, 0 to 1, as its cover, which
    /// [`crate::materials::GroundMaterial`] tints toward its grass's colour, so covered ground
    /// beyond the grass reads as the same meadow; the grass's own cover field, say. As
    /// [`WaveForgeStagesPlugin::with_ground_cavity`] gives the cavity.
    #[must_use]
    pub fn with_ground_cover(mut self, stage: &str) -> Self {
        self.ground_channel_stages[2] = Some(stage.to_owned());
        self
    }

    /// Gives the ground its lakes and rivers from the field stage `stage`, the water's level at the
    /// ground's scale (docs/reference/packs.md, "Water surfaces"): a chunk's ground then also waits
    /// for it, and [`WaveForgeStages::water`] gives the chunk's water, which [`water_mesh`] makes a
    /// mesh of. Generated one chunk beyond the ground, as the materials are.
    #[must_use]
    pub fn with_water(mut self, stage: &str) -> Self {
        self.water_stage = Some(stage.to_owned());
        self
    }
}

/// The stages' worker, whose thread is joined when it drops: a device still being torn down on it
/// when the process exits faults in the driver, and an app is dropped as it ends.
struct JoinedWorker(Option<StageWorker>);

impl std::ops::Deref for JoinedWorker {
    type Target = StageWorker;

    fn deref(&self) -> &StageWorker {
        self.0.as_ref().expect("taken only when dropped")
    }
}

impl std::ops::DerefMut for JoinedWorker {
    fn deref_mut(&mut self) -> &mut StageWorker {
        self.0.as_mut().expect("taken only when dropped")
    }
}

impl Drop for JoinedWorker {
    fn drop(&mut self) {
        let worker = self.0.take().expect("taken only here");
        // A thread that panicked was reported through the worker already.
        let _ = worker.finish().join();
    }
}

/// The set both of the plugin's systems run in, so a game can order its own work around them.
#[derive(bevy_ecs::schedule::SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WaveForgeStagesSystems;

impl Plugin for WaveForgeStagesPlugin {
    fn build(&self, app: &mut App) {
        let [x, y] = self.settings.chunk;
        assert!(
            self.far_ground_stages.is_empty() || x == y,
            "the far ground needs chunks of as many columns along x as along y, not {x} by {y}"
        );
        let source = self
            .source
            .lock()
            .expect("a plugin is built by one thread")
            .take()
            .expect("a plugin is built once");
        let worker = match source {
            Source::Generate(build) => StageWorker::spawn(build),
            Source::Play(pack, store) => StageWorker::play(pack, self.settings.chunk, store),
        };
        app.insert_resource(WaveForgeStages {
            worker: JoinedWorker(Some(worker)),
            targets: self.targets.clone(),
            settings: self.settings,
            asked: Vec::new(),
            ground_stage: self.ground_stage.clone(),
            grounds: HashMap::new(),
            ground_material_stage: self.ground_material_stage.clone(),
            ground_ids: HashMap::new(),
            ground_channel_stages: self.ground_channel_stages.clone(),
            ground_channels: HashMap::new(),
            water_stage: self.water_stage.clone(),
            waters: HashMap::new(),
            far: far_layers(&self.far_ground_stages, &self.targets),
            far_focus: None,
            volume_stage: self.volume_stage.clone(),
            surfaces: HashMap::new(),
            fluid_stage: self.fluid_stage.clone(),
            fluids: HashMap::new(),
        })
        .add_message::<StageReady>()
        .add_message::<StageDropped>()
        .add_message::<StagesFailed>()
        .add_message::<StagesSaved>()
        .add_message::<GroundReady>()
        .add_message::<InstanceSpawned>()
        .add_message::<GroundDropped>()
        .add_message::<FarGroundReady>()
        .add_message::<FarGroundDropped>()
        .add_message::<VolumeReady>()
        .add_message::<VolumeDropped>()
        .add_message::<FluidReady>()
        .add_message::<FluidDropped>()
        .register_type::<NoiseConfig>()
        .add_systems(
            Update,
            (follow_focus, drain, place, warn_if_unlit)
                .chain()
                .in_set(WaveForgeStagesSystems),
        );
    }
}

/// Warns once, when the first ground or volume surface arrives, if no `DirectionalLight` lights the
/// world: Bevy has no sun of its own, so the terrain would be drawn by its flat ambient light
/// alone (docs/reference/bevy.md, "First look").
fn warn_if_unlit(
    mut grounds: MessageReader<GroundReady>,
    mut volumes: MessageReader<VolumeReady>,
    suns: Query<(), With<DirectionalLight>>,
    mut looked: Local<bool>,
) {
    let arrived = grounds.read().count() + volumes.read().count() > 0;
    if *looked || !arrived {
        return;
    }
    *looked = true;
    if suns.is_empty() {
        warn!(
            "wave forge: the world has no DirectionalLight, so the terrain is drawn by the flat \
             ambient light alone; spawn a sun (and an atmosphere for a sky), as the first_look \
             example does"
        );
    }
}

/// Builds into `built` the surface of `stage` of every chunk that reads a volume that `arrived`
/// and has none yet, once the volumes around it have all arrived, and returns those it built. A
/// chunk still waiting for a volume around it is looked at again when that volume arrives.
fn build_surfaces(
    worker: &StageWorker,
    stage: &str,
    arrived: &[ChunkCoord],
    voxel: [f32; 3],
    built: &mut HashMap<ChunkCoord, VolumeMesh>,
) -> Vec<ChunkCoord> {
    let mut ready = Vec::new();
    for chunk in arrived.iter().copied().flat_map(ground_readers) {
        if built.contains_key(&chunk) {
            continue;
        }
        let Some(surface) = volume_mesh(chunk, |at| worker.volume(stage, at), voxel) else {
            continue;
        };
        built.insert(chunk, surface);
        ready.push(chunk);
    }
    ready
}

/// Asks for the chunks around every focus when they change.
fn follow_focus(
    mut stages: ResMut<WaveForgeStages>,
    focus: Query<(&GlobalTransform, &GenerationFocus)>,
) {
    let settings = stages.settings;
    let wanted: Vec<FocusPoint> = focus
        .iter()
        .map(|(at, focus)| {
            let place = at.translation();
            let chunk = ChunkCoord::new(
                (place.x / (settings.chunk[0] as f32 * settings.cell_size.x)).floor() as i32,
                (place.z / (settings.chunk[1] as f32 * settings.cell_size.z)).floor() as i32,
                0,
            );
            FocusPoint::new(chunk, focus.radius)
        })
        .collect();
    if wanted == stages.asked {
        return;
    }
    let targets: Vec<(&str, Option<u32>)> = stages
        .targets
        .iter()
        .map(|(target, radius)| (target.as_str(), *radius))
        .collect();
    stages.worker.request_each(&wanted, &targets);
    stages.asked = wanted;
}

/// What [`drain`] says about the ground, the far ground, and the volume's and fluid's surfaces.
#[derive(SystemParam)]
struct GroundWriters<'w> {
    ready: MessageWriter<'w, GroundReady>,
    dropped: MessageWriter<'w, GroundDropped>,
    far_ready: MessageWriter<'w, FarGroundReady>,
    far_dropped: MessageWriter<'w, FarGroundDropped>,
    volume_ready: MessageWriter<'w, VolumeReady>,
    volume_dropped: MessageWriter<'w, VolumeDropped>,
    fluid_ready: MessageWriter<'w, FluidReady>,
    fluid_dropped: MessageWriter<'w, FluidDropped>,
}

/// Takes what the stages' thread finished, as messages, and builds the ground it completed.
fn drain(
    mut stages: ResMut<WaveForgeStages>,
    mut ready: MessageWriter<StageReady>,
    mut dropped: MessageWriter<StageDropped>,
    mut failed: MessageWriter<StagesFailed>,
    mut saved: MessageWriter<StagesSaved>,
    mut grounds: GroundWriters,
) {
    let had_failed = stages.worker.failure().is_some();
    let ground_stage = stages.ground_stage.clone();
    let material_stage = stages.ground_material_stage.clone();
    let channel_stages = stages.ground_channel_stages.clone();
    let water_stage = stages.water_stage.clone();
    // The stages a chunk's ground reads: its field, its materials, its channels and its water.
    let read = |stage: &String| {
        ground_stage.as_ref() == Some(stage)
            || material_stage.as_ref() == Some(stage)
            || channel_stages
                .iter()
                .flatten()
                .any(|channel| channel == stage)
            || water_stage.as_ref() == Some(stage)
    };
    // Taken out while the rest of the resource is read, and put back below.
    let mut far = std::mem::take(&mut stages.far);
    let mut far_changed = false;
    let volume_stage = stages.volume_stage.clone();
    let fluid_stage = stages.fluid_stage.clone();
    let mut arrived = Vec::new();
    let mut volumes_arrived = Vec::new();
    let mut fluids_arrived = Vec::new();
    // Chunks whose ground came or went, which changes the far ground over and beside them.
    let mut near_changed = Vec::new();
    for event in stages.worker.drain() {
        match event {
            StageEvent::Generated { stage, chunk } => {
                far_product_arrived(&mut far, &stage, chunk);
                // A chunk's ground reads the materials and channels of itself and of the chunks
                // beyond its far edges, which are among the chunks whose ground reads a field of
                // this chunk.
                if read(&stage) {
                    arrived.push(chunk);
                }
                if volume_stage.as_ref() == Some(&stage) {
                    volumes_arrived.push(chunk);
                }
                if fluid_stage.as_ref() == Some(&stage) {
                    fluids_arrived.push(chunk);
                }
                ready.write(StageReady { stage, chunk });
            }
            StageEvent::Dropped { stage, chunk } => {
                // A chunk's ground reads the fields and materials of the chunks around it, so it goes
                // with any of them, and comes back when they have all arrived again.
                if read(&stage) {
                    for reader in ground_readers(chunk) {
                        if stages.grounds.remove(&reader).is_some() {
                            stages.ground_ids.remove(&reader);
                            stages.ground_channels.remove(&reader);
                            stages.waters.remove(&reader);
                            near_changed.push(reader);
                            grounds.dropped.write(GroundDropped(reader));
                        }
                    }
                }
                if volume_stage.as_ref() == Some(&stage) {
                    for reader in ground_readers(chunk) {
                        if stages.surfaces.remove(&reader).is_some() {
                            grounds.volume_dropped.write(VolumeDropped(reader));
                        }
                    }
                }
                if fluid_stage.as_ref() == Some(&stage) {
                    for reader in ground_readers(chunk) {
                        if stages.fluids.remove(&reader).is_some() {
                            grounds.fluid_dropped.write(FluidDropped(reader));
                        }
                    }
                }
                for layer in far.iter_mut().filter(|layer| layer.stage == stage) {
                    layer.due.remove(&chunk);
                    far_changed |= layer.built.remove(&chunk).is_some();
                }
                dropped.write(StageDropped { stage, chunk });
            }
            StageEvent::Saved => {
                let save = stages
                    .worker
                    .take_save()
                    .expect("a Saved event carries a save");
                saved.write(StagesSaved(save));
            }
            StageEvent::Judged { .. } => {
                unreachable!("the plugin asks for no Scatter report")
            }
        }
    }
    if let Some(stage) = &ground_stage {
        let cell = stages.settings.cell_size.to_array();
        for chunk in arrived.into_iter().flat_map(ground_readers) {
            if stages.grounds.contains_key(&chunk) {
                continue;
            }
            let Some(mesh) = ground(chunk, |at| stages.worker.field(stage, at), cell) else {
                continue;
            };
            // The materials wait with the ground and are kept only with it, so a chunk that drops
            // while it waits for another stage leaves nothing behind.
            let ids = match &material_stage {
                None => None,
                Some(materials) => {
                    let Some(ids) =
                        ground_materials(chunk, |at| stages.worker.categories(materials, at))
                    else {
                        continue;
                    };
                    Some(ids)
                }
            };
            // A channel's values, none for a channel not set, or wait for its stage.
            let channel = |stage: &Option<String>| match stage {
                None => Some(None),
                Some(stage) => ground_values(chunk, |at| stages.worker.field(stage, at)).map(Some),
            };
            let (Some(cavity), Some(wetness), Some(cover)) = (
                channel(&channel_stages[0]),
                channel(&channel_stages[1]),
                channel(&channel_stages[2]),
            ) else {
                continue;
            };
            // The chunk's lakes and rivers, or wait for the water's field.
            let water = match &water_stage {
                None => None,
                Some(water) => {
                    let Some(surface) = water_surface(
                        chunk,
                        |at| stages.worker.field(water, at),
                        |at| stages.worker.field(stage, at),
                        cell,
                        None,
                    ) else {
                        continue;
                    };
                    Some(surface)
                }
            };
            // The water's banks are wet too, or wait for the water around the chunk.
            let wetness = match &water_stage {
                None => wetness,
                Some(water) => {
                    let Some(banks) = water_banks(
                        chunk,
                        |at| stages.worker.field(water, at),
                        |at| stages.worker.field(stage, at),
                        None,
                    ) else {
                        continue;
                    };
                    Some(match wetness {
                        Some(wetness) => {
                            wetness.iter().zip(&banks).map(|(a, b)| a.max(*b)).collect()
                        }
                        None => banks,
                    })
                }
            };
            if let Some(channels) = ground_channels([cavity, wetness, cover]) {
                stages.ground_channels.insert(chunk, channels);
            }
            if let Some(water) = water {
                stages.waters.insert(chunk, water);
            }
            if let Some(ids) = ids {
                stages.ground_ids.insert(chunk, ids);
            }
            stages.grounds.insert(chunk, mesh);
            near_changed.push(chunk);
            grounds.ready.write(GroundReady(chunk));
        }
    }
    let voxel = stages.settings.cell_size.to_array();
    let stages = &mut *stages;
    if let Some(stage) = &volume_stage {
        for chunk in build_surfaces(
            &stages.worker,
            stage,
            &volumes_arrived,
            voxel,
            &mut stages.surfaces,
        ) {
            grounds.volume_ready.write(VolumeReady(chunk));
        }
    }
    if let Some(stage) = &fluid_stage {
        for chunk in build_surfaces(
            &stages.worker,
            stage,
            &fluids_arrived,
            voxel,
            &mut stages.fluids,
        ) {
            grounds.fluid_ready.write(FluidReady(chunk));
        }
    }
    if let Some(finest) = far.first_mut() {
        for fine in near_changed {
            finest
                .due
                .extend(far_chunks_reading(fine, finest.level.scale));
        }
        let rebuilt = build_far_grounds(stages, &mut far);
        let focus = stages.asked.first().map(|focus| focus.chunk);
        if far_changed || !rebuilt.is_empty() || focus != stages.far_focus {
            show_far_grounds(focus, &mut far, &rebuilt, &mut grounds);
            stages.far_focus = focus;
        }
    }
    stages.far = far;
    if let (false, Some(reason)) = (had_failed, stages.worker.failure()) {
        failed.write(StagesFailed(reason.to_owned()));
    }
}

/// A point's or piece's kind, transform and id, and a point's variant and look.
type Item<'a> = (&'a str, Transform, InstanceId, Option<(u8, u32)>);

/// Spawns an entity for every point or piece of a bound kind in each chunk that arrived, and
/// despawns those of each chunk dropped. A piece overlapping several chunks is placed once, by the
/// chunk holding its footprint's centre.
fn place(
    mut commands: Commands,
    stages: ResMut<WaveForgeStages>,
    placements: Option<ResMut<StagePlacements>>,
    mut ready: MessageReader<StageReady>,
    mut dropped: MessageReader<StageDropped>,
    mut spawned: MessageWriter<InstanceSpawned>,
) {
    let Some(mut placements) = placements else {
        ready.clear();
        dropped.clear();
        return;
    };
    for StageDropped { stage, chunk } in dropped.read() {
        for entity in placements
            .placed
            .remove(&(stage.clone(), *chunk))
            .into_iter()
            .flatten()
        {
            commands.entity(entity).despawn();
        }
    }
    for StageReady { stage, chunk } in ready.read() {
        let items: Vec<Item<'_>> = if let Some(points) = stages.points(stage, *chunk) {
            points
                .iter()
                .map(|point| {
                    (
                        &*point.kind,
                        stages.transform_of(point),
                        point.id,
                        Some((point.variant, point.look())),
                    )
                })
                .collect()
        } else if let Some(stamps) = stages.stamps(stage, *chunk) {
            stamps
                .iter()
                .filter(|stamp| stamp.id.chunk == *chunk)
                .map(|stamp| (&*stamp.piece, stages.stamp_transform(stamp), stamp.id, None))
                .collect()
        } else {
            continue;
        };
        let mut entities = Vec::new();
        for (kind, transform, id, point) in items {
            let Some(variants) = placements.bound.get(kind) else {
                continue;
            };
            let variant = point.map_or(0, |(variant, _)| usize::from(variant));
            let spawn = &variants[variant % variants.len()];
            let placed = Placed {
                stage: stage.clone(),
                chunk: *chunk,
                id,
            };
            let mut entity = commands.spawn((transform, placed.clone()));
            if let Some((_, look)) = point {
                entity.insert(MeshTag::new(look));
            }
            spawn(&mut entity);
            let entity = entity.id();
            spawned.write(InstanceSpawned { entity, placed });
            entities.push(entity);
        }
        if let Some(old) = placements.placed.insert((stage.clone(), *chunk), entities) {
            for entity in old {
                commands.entity(entity).despawn();
            }
        }
    }
}

/// A stage a level of the far ground is built from, as the plugin is given it.
struct FarStage {
    height: String,
    materials: Option<String>,
    scale: u32,
}

/// One level of the far ground.
struct FarLayer {
    stage: String,
    /// The Rules stage its chunks wait for, if any.
    materials: Option<String>,
    level: FarLevel,
    built: HashMap<ChunkCoord, FarBuilt>,
    /// Its chunks that may have to be built, or built again.
    due: BTreeSet<ChunkCoord>,
    /// Its chunks announced to be drawn.
    shown: BTreeSet<ChunkCoord>,
}

/// A built chunk of the far ground.
struct FarBuilt {
    ground: FarGround,
    /// The next level's height and normal at each vertex; empty in the last level.
    coarser: Vec<[f32; 4]>,
}

/// The far ground's levels from its `stages`, each reaching as far as its radius among `targets`
/// lets it.
fn far_layers(stages: &[FarStage], targets: &[(String, Option<u32>)]) -> Vec<FarLayer> {
    let radius_of = |stage: &str| {
        targets
            .iter()
            .find(|(target, _)| target == stage)
            .and_then(|&(_, radius)| radius)
            .unwrap_or_else(|| panic!("the far ground's stage {stage:?} needs a radius of its own"))
    };
    let reached: Vec<(u32, u32)> = stages
        .iter()
        .map(|far| {
            let radius = radius_of(&far.height);
            if let Some(materials) = &far.materials {
                assert!(
                    radius_of(materials) >= radius,
                    "the far ground's materials {materials:?} need the radius of {:?}, {radius}, or it ends where they do",
                    far.height
                );
            }
            (far.scale, radius)
        })
        .collect();
    let levels = far_levels(&reached).unwrap_or_else(|problem| panic!("the far ground: {problem}"));
    stages
        .iter()
        .zip(levels)
        .map(|(far, level)| FarLayer {
            stage: far.height.clone(),
            materials: far.materials.clone(),
            level,
            built: HashMap::new(),
            due: BTreeSet::new(),
            shown: BTreeSet::new(),
        })
        .collect()
}

/// The chunks across a chunk's edges, in the order [`far_skirt`] takes the edges in.
const BESIDE: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

/// `chunk` and the eight around it.
fn ring(chunk: ChunkCoord) -> impl Iterator<Item = ChunkCoord> {
    (-1..=1)
        .flat_map(move |dy| (-1..=1).map(move |dx| ChunkCoord::new(chunk.x + dx, chunk.y + dy, 0)))
}

/// Makes due every chunk of the levels `far` that may have waited for `chunk` of `stage`.
fn far_product_arrived(far: &mut [FarLayer], stage: &str, chunk: ChunkCoord) {
    for index in 0..far.len() {
        let next = far
            .get(index + 1)
            .filter(|next| next.stage == stage)
            .map(|next| next.level.scale);
        let layer = &mut far[index];
        if layer.stage == stage {
            layer.due.extend(ring(chunk));
        }
        if layer.materials.as_deref() == Some(stage) {
            layer.due.insert(chunk);
        }
        if let Some(scale) = next {
            let split = (scale / layer.level.scale) as i32;
            let under = ring(chunk).flat_map(|over| {
                (0..split * split).map(move |k| {
                    ChunkCoord::new(over.x * split + k % split, over.y * split + k / split, 0)
                })
            });
            // One that is built had all nine, so this one was generated again and the heights it
            // holds are old.
            layer.due.extend(under);
        }
    }
}

/// Builds the chunks of the levels `far` that are due and whose stages have arrived, and returns
/// them. One that still waits is due again once what it waits for arrives.
fn build_far_grounds(stages: &WaveForgeStages, far: &mut [FarLayer]) -> BTreeSet<FarChunk> {
    let cell = stages.settings.cell_size.to_array();
    let mut rebuilt = BTreeSet::new();
    for index in 0..far.len() {
        let next = far
            .get(index + 1)
            .map(|next| (next.stage.clone(), next.level.scale));
        let layer = &mut far[index];
        let scale = layer.level.scale;
        for chunk in std::mem::take(&mut layer.due) {
            let field = |at| stages.worker.field(&layer.stage, at);
            let ground = if index == 0 {
                far_ground(chunk, scale, field, cell, |fine| stages.grounds.get(&fine))
            } else {
                far_level_ground(chunk, scale, field, cell)
            };
            let Some(ground) = ground else {
                continue;
            };
            if let Some(materials) = &layer.materials
                && stages.worker.categories(materials, chunk).is_none()
            {
                continue;
            }
            let coarser = match &next {
                None => Some(Vec::new()),
                Some((stage, coarser_scale)) => far_ground_coarser(
                    &ground,
                    scale,
                    *coarser_scale,
                    |at| stages.worker.field(stage, at),
                    cell,
                ),
            };
            let Some(coarser) = coarser else {
                continue;
            };
            layer.built.insert(chunk, FarBuilt { ground, coarser });
            rebuilt.insert(FarChunk {
                level: index,
                chunk,
            });
        }
    }
    rebuilt
}

/// Announces which chunks of the levels `far` are drawn from now on, again those `rebuilt` and those
/// beside a chunk that came or went, whose skirts changed, and which no longer are drawn, with the
/// player in the lattice chunk `focus`; without a player none is.
fn show_far_grounds(
    focus: Option<ChunkCoord>,
    far: &mut [FarLayer],
    rebuilt: &BTreeSet<FarChunk>,
    grounds: &mut GroundWriters,
) {
    let levels: Vec<FarLevel> = far.iter().map(|layer| layer.level).collect();
    let drawn = match focus {
        Some(focus) => far_chunks_drawn(focus, &levels, |level, chunk| {
            far[level].built.contains_key(&chunk)
        }),
        None => vec![BTreeSet::new(); levels.len()],
    };
    for (level, (layer, drawn)) in far.iter_mut().zip(drawn).enumerate() {
        for &chunk in layer.shown.difference(&drawn) {
            grounds
                .far_dropped
                .write(FarGroundDropped(FarChunk { level, chunk }));
        }
        for &chunk in &drawn {
            let at = FarChunk { level, chunk };
            let beside_changed = BESIDE.iter().any(|&(dx, dy)| {
                let beside = ChunkCoord::new(chunk.x + dx, chunk.y + dy, 0);
                layer.shown.contains(&beside) != drawn.contains(&beside)
            });
            if rebuilt.contains(&at) || !layer.shown.contains(&chunk) || beside_changed {
                grounds.far_ready.write(FarGroundReady(at));
            }
        }
        layer.shown = drawn;
    }
}
