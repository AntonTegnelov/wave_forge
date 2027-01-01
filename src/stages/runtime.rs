//! Generating a pack's stages around focus points, providers first.
//!
//! A stage's output for a chunk is a pure function of the world seed, the stage, the chunk and what
//! its inputs hold within the stage's reach of that chunk (docs/architecture/stages.md, "The
//! execution contract"). The runtime makes that hold by construction: before a stage runs for a
//! chunk, every chunk of its inputs that the chunk's area grown by the reach overlaps is generated,
//! and the stage reads them only through a view bounded by that area. Whatever order chunks are
//! asked for in, each is computed from the same inputs and comes out the same.

use super::assemble::Growth;
use super::brushes::{MAX_BRUSH_RADIUS, MAX_COORDINATE};
use super::caves::{self, CavePlan, CaveRules};
use super::connected::connected;
use super::droplets::{Droplets, drain, region_draw};
use super::edits::{Edit, Edits};
use super::erode::{Erosion, erode, fitted_slope};
use super::evaluate::{Leaves, evaluate, holds, pruned};
use super::facts::{Facts, Row, RowId, Table};
use super::glacier::{Glacier, glaciate};
use super::lakes::lake_surface;
use super::network::SitePaths;
use super::pack::{
    Column, DropletsGive, Expr, LocationKind, MAX_APPEARANCE, MAX_CATEGORIES, MAX_SCATTER_SLOTS,
    Output, Pack, Persist, Profile, Reach, Rule, Stage, StageKind, Stairs, TableKind,
    point_stage_id, salt,
};
use super::passages::passages;
use super::regions::{Attempt, Curve, CurveId, Edge, RegionInput, RegionJob, edge_hash, region_of};
use super::rivers::DownhillRivers;
use super::save::{FrozenChunk, Save};
use super::talus::{Talus, slump};
use super::town_thread::{Done, Job, Masked, Solved, Stopped, TownKey, TownThread};
use super::uplift::{Uplift, raise};
use crate::ambience::chunk_ambience;
use crate::frozen::{FrozenStore, StoreError};
use crate::noise::NoiseConfig;
use crate::products::InstanceId;
use crate::region_tags::Emitter;
use crate::scheduler::FocusPoint;
use crate::towns::{Town, TownSolver};
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use wfc_core::ChunkCoord;
use wfc_core::hash::pcg3d;

/// A value per cell column of one chunk.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct Field {
    /// The chunk it covers.
    pub chunk: ChunkCoord,
    /// Columns along the lattice's x and y.
    pub size: [u32; 2],
    /// Row by row, x fastest.
    pub values: Vec<f32>,
}

impl Field {
    /// The value of the column at `x`, `y` within the chunk.
    ///
    /// # Panics
    /// If the column is outside the chunk.
    #[must_use]
    pub fn get(&self, x: u32, y: u32) -> f32 {
        assert!(x < self.size[0] && y < self.size[1], "column ({x}, {y})");
        self.values[(y * self.size[0] + x) as usize]
    }
}

/// A value per voxel of one chunk: its columns, each from level `bottom` up.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct Volume {
    /// The chunk it covers.
    pub chunk: ChunkCoord,
    /// Columns along the lattice's x and y, and levels.
    pub size: [u32; 3],
    /// The level of the lowest voxels; a level is as tall as a column is wide.
    pub bottom: i32,
    /// Level by level, each row by row with x fastest.
    pub values: Vec<f32>,
    /// Every voxel's material, an index into the stage's categories, in the order of `values`;
    /// empty for a stage without materials.
    pub materials: Vec<u8>,
}

impl Volume {
    /// The value of the voxel at column `x`, `y` within the chunk and `level` from its bottom.
    ///
    /// # Panics
    /// If the voxel is outside the chunk.
    #[must_use]
    pub fn get(&self, x: u32, y: u32, level: u32) -> f32 {
        let [sx, sy, sz] = self.size;
        assert!(x < sx && y < sy && level < sz, "voxel ({x}, {y}, {level})");
        self.values[((level * sy + y) * sx + x) as usize]
    }

    /// The material of the voxel at column `x`, `y` within the chunk and `level` from its bottom.
    ///
    /// # Panics
    /// If the voxel is outside the chunk, or the stage has no materials.
    #[must_use]
    pub fn material(&self, x: u32, y: u32, level: u32) -> u8 {
        let [sx, sy, sz] = self.size;
        assert!(x < sx && y < sy && level < sz, "voxel ({x}, {y}, {level})");
        self.materials[((level * sy + y) * sx + x) as usize]
    }
}

/// What names a site, and the town on it.
#[derive(
    Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Deserialize, serde::Serialize,
)]
pub enum SiteId {
    /// A Sites stage's site: the region that owns it, which has at most one.
    Region(i32, i32),
    /// A TableSites stage's site: the row it stands for.
    Row(RowId),
    /// A Locations stage's site: its region and its place in the order the region placed its
    /// sites.
    Location {
        /// The region that placed it, along the lattice's x and y.
        region: (i32, i32),
        /// Its place in the order the region placed its sites, from 0.
        index: u32,
    },
}

/// A settlement site: a rectangle of whole chunks at one height.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct Site {
    /// Which site it is.
    pub id: SiteId,
    /// The kind a location table gave it; none for a Sites or TableSites stage's site.
    pub kind: Option<Arc<str>>,
    /// The chunks it covers, from `min` up to but not including `max`, along the lattice's x and y.
    pub min: (i32, i32),
    /// Where the chunks it covers end, not included.
    pub max: (i32, i32),
    /// The height its ground is levelled to.
    pub height: f32,
}

/// A place's name for a game to show: a translation key and the arguments a translation may use,
/// never a finished string, so every language names places its own way.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaceName {
    /// `wf-place-<kind>`, the kind's name with its underscores as hyphens: lowercase ASCII with
    /// hyphens, which a Fluent message id, a `.po` msgid and a CSV key all accept.
    pub key: String,
    /// `region_x` and `region_y`, the region that placed the site, and `index`, its place among
    /// the region's sites, so a translation can tell sites of one kind apart.
    pub args: Vec<(&'static str, i64)>,
}

/// The translation key of a place of `kind`, as [`PlaceName::key`] gives it.
pub(crate) fn place_key(kind: &str) -> String {
    format!("wf-place-{}", kind.replace('_', "-"))
}

impl Site {
    /// The site's name, for a site a location table placed; a Sites or TableSites stage's site
    /// has none, and a row's name is the game's.
    #[must_use]
    pub fn name(&self) -> Option<PlaceName> {
        let SiteId::Location { region, index } = self.id else {
            return None;
        };
        let kind = self.kind.as_deref()?;
        Some(PlaceName {
            key: place_key(kind),
            args: vec![
                ("region_x", i64::from(region.0)),
                ("region_y", i64::from(region.1)),
                ("index", i64::from(index)),
            ],
        })
    }

    /// How far the world column `x`, `y` is from the site's footprint, in columns, for chunks of
    /// `size` columns; zero inside it.
    #[must_use]
    pub fn distance(&self, x: i64, y: i64, size: [u32; 2]) -> f32 {
        let span = |at: i64, min: i32, max: i32, size: u32| {
            let low = i64::from(min) * i64::from(size);
            let high = i64::from(max) * i64::from(size) - 1;
            (low - at).max(at - high).max(0) as f32
        };
        let dx = span(x, self.min.0, self.max.0, size[0]);
        let dy = span(y, self.min.1, self.max.1, size[1]);
        (dx * dx + dy * dy).sqrt()
    }

    fn overlaps(&self, chunk: ChunkCoord) -> bool {
        (self.min.0..self.max.0).contains(&chunk.x) && (self.min.1..self.max.1).contains(&chunk.y)
    }
}

/// One chunk of a site's town.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct TownChunk {
    /// The site's id, which names the town.
    pub site: SiteId,
    /// The site's levelled height, where an engine puts the town's lowest layer.
    pub height: f32,
    /// The rule set the town was solved with, whose tiles `tiles` holds: the stage's `rules`, or
    /// the one its row's names column chose.
    pub rules: Arc<str>,
    /// The chunk's tiles, x fastest, then y, then z, as a WFC chunk stores them.
    pub tiles: Arc<[u16]>,
}

/// A piece an Assemble stage placed: a prefab an engine binds a scene to by the piece's name.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct Stamp {
    /// Positional: the chunk and the cell of its footprint's centre, the stage, and its place in
    /// its assembly's growth, so it never changes when other assemblies do.
    pub id: InstanceId,
    /// The site it was grown on.
    pub site: SiteId,
    /// The piece's name in the stage.
    pub piece: Arc<str>,
    /// The centre of its footprint along the lattice's x and y, and its floor's height, in cells.
    pub position: [f32; 3],
    /// Its turn about the vertical from the piece as authored, as a fraction of a whole turn: 0,
    /// 0.25, 0.5 or 0.75, from +x toward +y.
    pub turn: f32,
    /// The columns it covers, from `min` up to but not including `max`.
    pub min: [i64; 2],
    /// Where the columns it covers end, not included.
    pub max: [i64; 2],
}

impl Stamp {
    /// Its turn in a Y-up engine's axes (the lattice's x, the height, the lattice's y), as the rows
    /// of a 3x3 matrix, exact for each quarter turn: a quarter turn takes the piece's +x to the
    /// lattice's +y.
    #[must_use]
    pub fn y_up_basis(&self) -> [[f32; 3]; 3] {
        let quarter = (self.turn * 4.0).round() as i32;
        let (sin, cos) = match quarter.rem_euclid(4) {
            0 => (0.0, 1.0),
            1 => (1.0, 0.0),
            2 => (0.0, -1.0),
            _ => (-1.0, 0.0),
        };
        [[cos, 0.0, -sin], [0.0, 1.0, 0.0], [sin, 0.0, cos]]
    }
}

/// A point a Scatter stage placed.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct Point {
    /// Positional: the chunk, the stage and the column, so it never changes when other points do.
    pub id: InstanceId,
    /// What an engine binds a scene or a model to.
    pub kind: Arc<str>,
    /// Where it stands, in cells: x and y along the lattice's ground, z the height field's value.
    pub position: [f32; 3],
    /// Its turn about its own up, as a fraction of a whole turn.
    pub turn: f32,
    /// How much larger than its model it stands, 1 for as large.
    pub scale: f32,
    /// Its up, a unit vector along the lattice's x, y and height: straight up unless the stage
    /// tilts it or stands it along the ground.
    pub up: [f32; 3],
    /// Which of its kind's variants it is, from 0: the model an engine binds it to among its
    /// kind's. Always 0 but for a Scatter stage's points.
    #[serde(default)]
    pub variant: u8,
    /// A hashed number from 0 to 1, the same for the point whenever and in whatever order it is
    /// placed, for an engine to vary its look by. Always 0 but for a Scatter stage's points.
    #[serde(default)]
    pub random: f32,
    /// How much taller than wide it stands against its model: its height is scaled by `scale`
    /// times this, its width by `scale` alone.
    #[serde(default = "unstretched")]
    pub stretch: f32,
    /// The values of its Scatter stage's appearance fields at its column, in their order, 0 past
    /// them: what an engine's shader tints it by, a dryness say.
    #[serde(default)]
    pub appearance: [f32; MAX_APPEARANCE],
}

const fn unstretched() -> f32 {
    1.0
}

impl Point {
    /// Its random and its appearance packed into one number for an engine's shader, each in 255ths
    /// of 0 to 1: the random in bits 0 to 7, the first appearance value in bits 8 to 15 and the
    /// second in bits 16 to 23, an appearance outside 0 to 1 clamped. Below 2^24, so a 32-bit float
    /// holds it exactly.
    #[must_use]
    pub fn look(&self) -> u32 {
        let byte = |value: f32| (value.clamp(0.0, 1.0) * 255.0).round() as u32;
        byte(self.random) | byte(self.appearance[0]) << 8 | byte(self.appearance[1]) << 16
    }

    /// Its rotation and scale in a Y-up engine's axes (the lattice's x, the height, the lattice's
    /// y), as the rows of a 3x3 matrix: stretched along its height by `stretch`, turned by `turn`
    /// about the vertical, leant so the vertical becomes `up`, and scaled by `scale`.
    #[must_use]
    pub fn y_up_basis(&self) -> [[f32; 3]; 3] {
        let (sin, cos) = sin_cos(self.turn * std::f32::consts::TAU);
        let turned = [[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]];
        // The rotation taking the vertical to `up` about the axis perpendicular to both.
        let up = [self.up[0], self.up[2], self.up[1]];
        let (axis, lean_sin, lean_cos) = {
            let cross = [up[2], 0.0, -up[0]];
            let length = libm::hypotf(cross[0], cross[2]);
            if length < 1e-6 {
                ([1.0, 0.0, 0.0], 0.0, up[1].signum())
            } else {
                ([cross[0] / length, 0.0, cross[2] / length], length, up[1])
            }
        };
        let [kx, ky, kz] = axis;
        let skew = [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]];
        let mut leant = [[0.0; 3]; 3];
        for (row, leant_row) in leant.iter_mut().enumerate() {
            for (col, value) in leant_row.iter_mut().enumerate() {
                let identity = f32::from(u8::from(row == col));
                let squared: f32 = (0..3).map(|k| skew[row][k] * skew[k][col]).sum();
                *value = identity + skew[row][col] * lean_sin + squared * (1.0 - lean_cos);
            }
        }
        let mut basis = [[0.0; 3]; 3];
        for (row, basis_row) in basis.iter_mut().enumerate() {
            for (col, value) in basis_row.iter_mut().enumerate() {
                let sum: f32 = (0..3).map(|k| leant[row][k] * turned[k][col]).sum();
                let stretch = if col == 1 { self.stretch } else { 1.0 };
                *value = sum * self.scale * stretch;
            }
        }
        basis
    }
}

/// A category per cell column of one chunk: an index into the categories its Rules stage names
/// ([`crate::stages::StageKind::categories`]).
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct Categories {
    /// The chunk it covers.
    pub chunk: ChunkCoord,
    /// Columns along the lattice's x and y.
    pub size: [u32; 2],
    /// Row by row, x fastest.
    pub values: Vec<u8>,
}

impl Categories {
    /// The category of the column at `x`, `y` within the chunk.
    ///
    /// # Panics
    /// If the column is outside the chunk.
    #[must_use]
    pub fn get(&self, x: u32, y: u32) -> u8 {
        assert!(x < self.size[0] && y < self.size[1], "column ({x}, {y})");
        self.values[(y * self.size[0] + x) as usize]
    }
}

/// What a stage holds for one chunk.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub enum Product {
    /// A value per column of the chunk.
    Field(Field),
    /// A value per voxel of the chunk.
    Volume(Volume),
    /// A category per column of the chunk.
    Categories(Categories),
    /// The sites whose footprint overlaps the chunk.
    Sites(Vec<Site>),
    /// The chunk's part of a town, or nothing for a chunk outside every site.
    Tiles(Option<TownChunk>),
    /// The points whose column lies in the chunk.
    Points(Vec<Point>),
    /// The curves of the chunk's region that pass through the chunk.
    Curves(Vec<Curve>),
    /// The pieces of assemblies whose footprint overlaps the chunk.
    Stamps(Vec<Stamp>),
}

impl Product {
    /// The kind of output a stage of this product makes.
    const fn output(&self) -> Output {
        match self {
            Self::Field(_) => Output::Field,
            Self::Volume(_) => Output::Volume,
            Self::Categories(_) => Output::Categories,
            Self::Sites(_) => Output::Sites,
            Self::Tiles(_) => Output::Tiles,
            Self::Points(_) => Output::Points,
            Self::Curves(_) => Output::Curves,
            Self::Stamps(_) => Output::Pieces,
        }
    }

    /// Why this product cannot be chunk `chunk` of a runtime of chunks `size` columns a side, if
    /// it cannot: it holds another chunk, has another size, or has too few or too many values.
    fn misfit(&self, chunk: ChunkCoord, size: [u32; 2]) -> Option<String> {
        let (own, columns, values, levels) = match self {
            Self::Field(field) => (field.chunk, field.size, field.values.len(), 1),
            Self::Categories(categories) => (
                categories.chunk,
                categories.size,
                categories.values.len(),
                1,
            ),
            Self::Volume(volume) => {
                if !volume.materials.is_empty() && volume.materials.len() != volume.values.len() {
                    return Some(format!(
                        "it has {} materials for {} values",
                        volume.materials.len(),
                        volume.values.len()
                    ));
                }
                (
                    volume.chunk,
                    [volume.size[0], volume.size[1]],
                    volume.values.len(),
                    volume.size[2],
                )
            }
            Self::Sites(_)
            | Self::Tiles(_)
            | Self::Points(_)
            | Self::Curves(_)
            | Self::Stamps(_) => {
                return None;
            }
        };
        let expected = u64::from(columns[0]) * u64::from(columns[1]) * u64::from(levels);
        if own != chunk {
            Some(format!("it holds chunk {own:?}"))
        } else if columns != size {
            Some(format!(
                "it is {columns:?} columns, the runtime's chunks {size:?}"
            ))
        } else if values as u64 != expected {
            Some(format!("it has {values} values for {expected} places"))
        } else {
            None
        }
    }

    /// The footprints of a sites stage's sites or an Assemble stage's pieces, each with what names
    /// it.
    fn levelled(&self, size: [u32; 2]) -> Vec<(LevelledId, Levelled)> {
        let columns = |chunk: (i32, i32)| {
            [
                i64::from(chunk.0) * i64::from(size[0]),
                i64::from(chunk.1) * i64::from(size[1]),
            ]
        };
        match self {
            Self::Sites(sites) => sites
                .iter()
                .map(|site| {
                    let footprint = Levelled {
                        min: columns(site.min),
                        max: columns(site.max),
                        height: site.height,
                    };
                    (LevelledId::Site(site.id.clone()), footprint)
                })
                .collect(),
            Self::Stamps(stamps) => stamps
                .iter()
                .map(|stamp| {
                    let footprint = Levelled {
                        min: stamp.min,
                        max: stamp.max,
                        height: stamp.position[2],
                    };
                    (LevelledId::Stamp(stamp.id), footprint)
                })
                .collect(),
            Self::Field(_)
            | Self::Volume(_)
            | Self::Categories(_)
            | Self::Tiles(_)
            | Self::Points(_)
            | Self::Curves(_) => {
                unreachable!("inputs are type checked when the pack loads")
            }
        }
    }

    fn sites(&self) -> &[Site] {
        match self {
            Self::Sites(sites) => sites,
            Self::Field(_)
            | Self::Categories(_)
            | Self::Tiles(_)
            | Self::Points(_)
            | Self::Curves(_)
            | Self::Volume(_)
            | Self::Stamps(_) => {
                unreachable!("inputs are type checked when the pack loads")
            }
        }
    }
}

/// A site and the pieces grown on it.
type Assembly = (Site, Arc<[Stamp]>);

/// What names a footprint, so one seen from several chunks is counted once.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum LevelledId {
    Site(SiteId),
    Stamp(InstanceId),
}

/// A rectangle of columns at a height: a site's or an assembled piece's, which Flatten levels the
/// ground under and Scatter keeps a margin from.
#[derive(Clone, Copy, Debug)]
struct Levelled {
    /// The columns it covers, from `min` up to but not including `max`.
    min: [i64; 2],
    max: [i64; 2],
    height: f32,
}

impl Levelled {
    /// How far the column `x`, `y` is from it, in columns; zero inside it.
    fn distance(&self, x: i64, y: i64) -> f32 {
        let span = |at: i64, low: i64, high: i64| (low - at).max(at - (high - 1)).max(0) as f32;
        let dx = span(x, self.min[0], self.max[0]);
        let dy = span(y, self.min[1], self.max[1]);
        (dx * dx + dy * dy).sqrt()
    }
}

/// What generating one stage has cost so far: how many products, and the milliseconds they took
/// in all and at most. A Solve stage's time includes the towns it solved.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StageTiming {
    /// How many products the stage has generated.
    pub products: u64,
    /// The milliseconds they took in all.
    pub ms: f64,
    /// The milliseconds the slowest of them took.
    pub slowest_ms: f64,
}

/// Why generating a stage failed.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum StageError {
    /// A stage was asked for by a name the pack does not give one.
    #[error("no stage is named {0:?}")]
    UnknownStage(String),
    /// A stage read an input further from its chunk than its reach allows. That is a bug in the
    /// stage: its reach has to be declared as large as what it reads.
    #[error(
        "stage {stage:?} read {input:?} {needed} cells beyond its chunk, but its reach is {reach}"
    )]
    OutOfReach {
        /// The stage that read too far.
        stage: String,
        /// The input it read.
        input: String,
        /// Its reach, in cells.
        reach: u32,
        /// How far beyond its chunk it read, in cells.
        needed: u32,
    },
    /// A Solve stage was generated, but the runtime was given no town solver
    /// ([`Runtime::with_towns`]).
    #[error("stage {0:?} solves towns, but the runtime was given no town solver")]
    NoTownSolver(String),
    /// A Region stage names a region job the runtime was not given
    /// ([`Runtime::with_region_job`]).
    #[error("stage {0:?} names a region job the runtime was not given")]
    NoRegionJob(String),
    /// Only stages computed column by column from what they read, or over a region of such
    /// stages, can be sampled without chunks ([`Runtime::sample`]).
    #[error(
        "stage {0:?} cannot be sampled without chunks: it is not a field, rules, nearest, painted, \
         blur, delta, horizon, erode, area, lakes, droplets, talus, connected or passages stage over \
         such stages"
    )]
    NotSampled(String),
    /// Only a Sites stage's sites, a hash of their region, can be found without chunks.
    #[error("stage {0:?} cannot be searched without chunks: it is not a Sites stage")]
    NotLocated(String),
    /// A stage computed a region at a time could not compute a region within its budget: every
    /// attempt was rejected.
    #[error("stage {stage:?} gave up on region {region:?} after {} attempts: {}", log.len(), log.join("; "))]
    RegionRejected {
        /// The stage that gave up.
        stage: String,
        /// The region, along the lattice's x and y.
        region: (i32, i32),
        /// Why each attempt was rejected, in the order they were made.
        log: Vec<String>,
    },
    /// A noise was replaced by a name the pack does not give one ([`Runtime::with_noise`]).
    #[error("the pack names no noise {0:?}")]
    UnknownNoise(String),
    /// A noise given in place of the pack's cannot be sampled ([`NoiseConfig::check`]).
    #[error("the noise {name:?}: {message}")]
    Noise {
        /// The noise's name in the pack.
        name: String,
        /// Why it cannot be sampled.
        message: String,
    },
    /// An edit or a stroke is refused, a stage asked for a Scatter report is no Scatter stage,
    /// or RON text is not an edits log or a save; the message says which.
    #[error("an edit cannot be applied: {0}")]
    Edit(String),
    /// The chunks of a finite world were asked for, but the pack gives the world no bound.
    #[error("the pack gives the world no bound")]
    Unbounded,
    /// A table was asked for by a name the pack does not give one.
    #[error("no table is named {0:?}")]
    UnknownTable(String),
    /// A table's rows were refused or could not be generated, or a focused row is not in it.
    #[error("table {table:?}: {message}")]
    Table {
        /// The table's name.
        table: String,
        /// What is wrong.
        message: String,
    },
    /// A stage reads the focused row of a table no row of which is focused
    /// ([`Runtime::focus`]).
    #[error("a stage reads the focused row of table {0:?}, but no row of it is focused")]
    NoFocus(String),
    /// A stage or a focus reads facts, but the runtime was given none ([`Runtime::set_facts`]).
    #[error("the runtime was given no facts, which a stage or a focus reads")]
    NoFacts,
    /// A Painted or Wang stage reads a painting the runtime was not given
    /// ([`Runtime::give_painting`]).
    #[error("a stage reads painting {0:?}, which the runtime was not given")]
    NoPainting(String),
    /// A painting's pixels do not fill the picture, hold a colour the legend of a stage reading it
    /// does not know, or do not make a sheet of the tiles a Wang stage reading it lays.
    #[error("painting {painting:?}: {message}")]
    Painting {
        /// The painting's name.
        painting: String,
        /// What is wrong.
        message: String,
    },
    /// A parameter set is not one the pack declares, or its value is outside its range
    /// ([`Runtime::set_params`]).
    #[error("a parameter: {0}")]
    Param(String),
    /// The facts given were made for another pack or seed than the runtime's.
    #[error("the facts were made for another pack or seed than the runtime's")]
    OtherFacts,
    /// A curve is not one its stage can use: a region job's curve whose values or heights do not
    /// match its points or are not finite, or a curve read with a radius out of range or no height
    /// to draw it at.
    #[error("stage {stage:?} cannot draw curve {curve:?}: {message}")]
    Curve {
        /// The stage that made or reads the curve.
        stage: String,
        /// The curve.
        curve: CurveId,
        /// What is wrong with it.
        message: String,
    },
    /// The town solver given works on chunks of another size than the runtime's
    /// ([`Runtime::with_towns`]).
    #[error("the town solver's chunks are {solver:?} columns, the runtime's {runtime:?}")]
    ChunkMismatch {
        /// The solver's chunk size, in columns along the lattice's x and y.
        solver: [u32; 2],
        /// The runtime's chunk size, in columns along the lattice's x and y.
        runtime: [u32; 2],
    },
    /// The thread the town solver runs on stopped.
    #[error("the town solver's thread stopped")]
    TownsStopped,
    /// The frozen store could not keep or give back a chunk.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// A frozen chunk from a save or a store was generated for chunks of another size than the
    /// runtime's, or does not hold the chunk it is kept as.
    #[error("the frozen chunk {chunk:?} of stage {stage:?} does not fit the runtime: {message}")]
    Frozen {
        /// The frozen stage.
        stage: String,
        /// The chunk it is kept as.
        chunk: ChunkCoord,
        /// How it does not fit.
        message: String,
    },
    /// The town solver could not solve a Solve stage's town on a site.
    #[error("stage {stage:?} could not solve the town of {site:?}: {message}")]
    Town {
        /// The Solve stage.
        stage: String,
        /// The site the town stands on.
        site: SiteId,
        /// The solver's reason.
        message: String,
    },
    /// An Assemble stage's assembly on a site stayed under its least number of pieces after
    /// every reroll.
    #[error("stage {stage:?} grew fewer than {min} pieces on {site:?} after every reroll")]
    Assemble {
        /// The Assemble stage.
        stage: String,
        /// The site the assembly grew on.
        site: SiteId,
        /// The least number of pieces it has to have.
        min: u32,
    },
}

/// One input of a stage, readable only within the stage's reach of the chunk being generated: a
/// field's values, or a Rules stage's category indices.
pub struct FieldView<'a> {
    stage: &'a str,
    input: &'a str,
    /// The reach along the lattice's x, which is what errors report.
    reach: u32,
    size: [u32; 2],
    /// The columns the view may read, in world columns of the reading stage, inclusive.
    min: [i64; 2],
    max: [i64; 2],
    /// The input's columns per column of the reading stage: 1 at the same scale, more for a coarser
    /// input, which a field is read from between its columns and a category from the one it covers.
    ratio: u32,
    chunks: BTreeMap<(i32, i32), &'a Product>,
}

impl FieldView<'_> {
    /// The input's value at the world column `x`, `y`: a field's value, or the index of a
    /// category.
    ///
    /// # Errors
    /// [`StageError::OutOfReach`] if the column is further from the chunk than the reach.
    pub fn get(&self, x: i64, y: i64) -> Result<f32, StageError> {
        let beyond =
            |value: i64, axis: usize| (self.min[axis] - value).max(value - self.max[axis]).max(0);
        let outside = beyond(x, 0).max(beyond(y, 1));
        if outside > 0 {
            return Err(StageError::OutOfReach {
                stage: self.stage.to_owned(),
                input: self.input.to_owned(),
                reach: self.reach,
                needed: self.reach + u32::try_from(outside).expect("a small distance"),
            });
        }
        let categorical = matches!(self.chunks.values().next(), Some(Product::Categories(_)));
        between(self.ratio, categorical, x, y, |x, y| Ok(self.at(x, y)))
    }

    /// The input's own value at one of its columns, which the view holds.
    fn at(&self, x: i64, y: i64) -> f32 {
        let (cx, cy) = (i64::from(self.size[0]), i64::from(self.size[1]));
        let chunk = (
            i32::try_from(x.div_euclid(cx)).expect("a chunk coordinate"),
            i32::try_from(y.div_euclid(cy)).expect("a chunk coordinate"),
        );
        let product = self
            .chunks
            .get(&chunk)
            .expect("the runtime generates every chunk within reach first");
        let (x, y) = (x.rem_euclid(cx) as u32, y.rem_euclid(cy) as u32);
        match product {
            Product::Field(field) => field.get(x, y),
            Product::Categories(categories) => f32::from(categories.get(x, y)),
            Product::Sites(_)
            | Product::Tiles(_)
            | Product::Points(_)
            | Product::Curves(_)
            | Product::Volume(_)
            | Product::Stamps(_) => {
                unreachable!("inputs are type checked when the pack loads")
            }
        }
    }
}

/// A Region stage's index and one of its regions.
type RegionKey = (usize, (i32, i32));

/// A picture a game paints and gives a Painted stage by name ([packs.md](packs.md#painted)):
/// `width` by `height` pixels as RGBA, row by row as image files hold them, so that pixel (x, y)
/// is `pixels[y * width + x]`. Alpha is not read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Painting {
    /// Its width, in pixels.
    pub width: u32,
    /// Its height, in pixels.
    pub height: u32,
    /// Its pixels as RGBA, row by row.
    pub pixels: Vec<[u8; 4]>,
}

/// `f` of every item, in the items' order, worked out on up to `threads` threads at once, each
/// taking the next item no thread has taken, so a dear item holds up no other. A panic in `f` is
/// passed on as it was.
pub(crate) fn map_on_threads<T: Sync, R: Send>(
    threads: usize,
    items: &[T],
    f: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let threads = threads.min(items.len());
    if threads <= 1 {
        return items.iter().map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let mut made: Vec<(usize, R)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(i) else {
                            return mine;
                        };
                        mine.push((i, f(item)));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| {
                worker
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    });
    made.sort_by_key(|(i, _)| *i);
    made.into_iter().map(|(_, made)| made).collect()
}

/// A product generated and the milliseconds it took, or why it could not be.
type Generated = Result<(Product, f64), StageError>;

/// The milliseconds a stage's chunks of a step are expected to take before they are shared out
/// between threads.
const PARALLEL_MS: f64 = 2.0;

/// A chunk a step generates: where it is in its stage's queue, its product if it is frozen and
/// kept, and the milliseconds getting it ready took.
struct Pending {
    at: usize,
    chunk: ChunkCoord,
    frozen: Option<Arc<Product>>,
    ms: f64,
}

/// A region a Region stage's job accepted: its curves, and why each attempt before was rejected.
struct ComputedRegion {
    curves: Arc<[Curve]>,
    rejected: Vec<String>,
}

/// How an expression reads its inputs: a stage's value at one of the reading stage's columns,
/// already brought to the reading stage's scale.
type Read<'r> = dyn Fn(&str, i64, i64) -> Result<f32, StageError> + 'r;

/// Generates a pack's stages for the chunks focus points ask for.
pub struct Runtime {
    pack: Arc<Pack>,
    seed: u64,
    /// Columns per chunk along the lattice's x and y.
    size: [u32; 2],
    /// Which chunks of each stage the current request needs.
    needed: BTreeMap<usize, BTreeSet<ChunkCoord>>,
    /// Each stage's needed chunks not generated yet, farthest first so the nearest is last, which
    /// `step` takes from; `None` once the request or the products held have changed, and sorted
    /// again when `step` next needs it, so a step of a few products costs no sort of them all.
    queued: Option<BTreeMap<usize, Vec<ChunkCoord>>>,
    focus: Vec<FocusPoint>,
    /// The current request's targets, each with its own radius or none: asked for again when a
    /// change drops a computed region, whose inputs a request leaves out once it is computed.
    targets: Vec<(usize, Option<u32>)>,
    products: BTreeMap<(usize, ChunkCoord), Arc<Product>>,
    towns: Option<TownThread>,
    /// Towns asked of the town thread and not back yet, by Solve stage and site, with the ticket
    /// of the request and the site, dropped as solved towns are.
    solving: BTreeMap<(usize, SiteId), (u64, Site)>,
    /// The ticket of the next town request.
    ticket: u64,
    /// Towns solved, by Solve stage and site, with the site, kept while a chunk it covers is
    /// needed.
    solved: BTreeMap<(usize, SiteId), (Site, Arc<Town>)>,
    /// Assemblies grown, by Assemble stage and site, with the site, kept as towns are.
    assembled: BTreeMap<(usize, SiteId), Assembly>,
    /// What each stage has cost, by stage index.
    timings: Vec<StageTiming>,
    /// Each stage's categories, as [`StageKind::categories`] names them, by stage index: listed
    /// once, since rules and `Is` look them up at every column and voxel.
    categories: Vec<Vec<String>>,
    /// The region jobs Region stages name, by name.
    region_jobs: BTreeMap<String, Box<dyn RegionJob>>,
    /// Regions computed, by Region stage and region, kept while a chunk of their region is needed.
    regions: BTreeMap<RegionKey, ComputedRegion>,
    /// Location tables placed, by Locations stage and region, kept while a chunk of their region
    /// is needed.
    placed: BTreeMap<RegionKey, Arc<Placed>>,
    /// The fields of the stages computed a region at a time (a Lakes stage's water, a Droplets
    /// stage's worn ground), by stage and region: the region's columns row by row, kept while a
    /// chunk of their region is needed.
    region_fields: BTreeMap<RegionKey, Arc<[f32]>>,
    /// The same fields computed for sampling, from samples of their inputs, when generation holds
    /// none, the latest [`SAMPLED_REGIONS`] of them: kept behind a lock since sampling borrows the
    /// runtime shared.
    sampled_fields: Mutex<VecDeque<(RegionKey, Arc<[f32]>)>>,
    /// Cave levels planned, by Cave stage and region, kept while a chunk of their region is needed.
    caves: BTreeMap<RegionKey, Arc<CavePlan>>,
    /// Tunnels found, by Tunnels stage and its cave's region, kept as the cave's plan is.
    tunnels: BTreeMap<RegionKey, Arc<[Curve]>>,
    /// Points placed by budget, by Deposit or Spawn stage and its cave's region, kept as the
    /// cave's plan is.
    budgeted: BTreeMap<RegionKey, Arc<[Point]>>,
    facts: Option<Facts>,
    /// The player's edits, folded from their log, applied to every product as it is generated.
    edits: Folded,
    /// The log the edits were folded from, which a save keeps.
    log: Edits,
    /// Every chunk of a frozen stage as it was first generated, before the edits, by stage index
    /// and chunk: what it is from then on, and what a save keeps. With a store, only those a
    /// request needs; the others wait in the store.
    frozen: BTreeMap<(usize, ChunkCoord), Arc<Product>>,
    /// Where frozen chunks no request needs wait, if the game gave one.
    store: Option<Box<dyn FrozenStore>>,
    /// The noises Field expressions read by name: the pack's, with any the engine replaced.
    noises: BTreeMap<String, NoiseConfig>,
    /// The focused row of each table that has one, by table index.
    focused: BTreeMap<usize, Row>,
    /// How many threads a step generates a stage's products on at once.
    pub(crate) threads: NonZeroUsize,
    /// The paintings Painted stages read, by name, as the game gave them.
    paintings: BTreeMap<String, Painting>,
    /// The value of each of the pack's parameters, by name: as given, or its default.
    params: BTreeMap<String, f32>,
    /// Each TableSites stage's sites, by stage index: the row each stands for and the chunks it
    /// covers, from the facts.
    footprints: BTreeMap<usize, Arc<[Footprint]>>,
}

/// A location table placed in one region: its sites, and a line per kind on what it placed and
/// refused.
struct Placed {
    sites: Vec<Site>,
    log: Vec<String>,
}

/// A log of edits folded into what generation looks up.
#[derive(Clone, Debug, Default, PartialEq)]
struct Folded {
    removed: BTreeSet<InstanceId>,
    /// Where each moved point stands now, and its turn.
    moved: BTreeMap<InstanceId, ([f32; 3], f32)>,
    /// What each field stage's column has been raised by in all, by stage index and column.
    raised: BTreeMap<(usize, (i64, i64)), f32>,
    /// Where each removed or moved point stood when it was generated.
    stood: BTreeMap<InstanceId, [f32; 2]>,
    /// Every dig and fill, by stage index, in the log's order.
    shaped: Vec<(usize, Ball)>,
}

/// A ball dug out of a volume or filled into it, in cells.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Ball {
    at: [f32; 3],
    radius: f32,
    fill: bool,
}

impl Ball {
    /// The chunks of a stage of `scale` with chunks of `size` columns whose voxels the ball can
    /// change: those within a cell of it.
    fn chunks(&self, scale: u32, size: [u32; 2]) -> BTreeSet<ChunkCoord> {
        let [(x0, x1), (y0, y1)] = self.chunk_span(scale, size);
        (y0..=y1)
            .flat_map(|y| (x0..=x1).map(move |x| ChunkCoord::new(x, y, 0)))
            .collect()
    }

    /// Whether the ball can change a voxel of `chunk` of a stage of `scale` with chunks of `size`
    /// columns: whether `chunk` is one of [`Ball::chunks`].
    fn reaches(&self, chunk: ChunkCoord, scale: u32, size: [u32; 2]) -> bool {
        let [(x0, x1), (y0, y1)] = self.chunk_span(scale, size);
        (x0..=x1).contains(&chunk.x) && (y0..=y1).contains(&chunk.y)
    }

    /// The lowest and highest chunk along x and along y of [`Ball::chunks`].
    fn chunk_span(&self, scale: u32, size: [u32; 2]) -> [(i32, i32); 2] {
        let reach = self.radius + CARVE_MARGIN;
        let chunk =
            |cells: f32, axis: usize| (cells / scale as f32 / size[axis] as f32).floor() as i32;
        [0, 1].map(|axis| {
            (
                chunk(self.at[axis] - reach, axis),
                chunk(self.at[axis] + reach, axis),
            )
        })
    }

    /// `value` of the voxel centred at `voxel`, in cells, dug or filled by the ball.
    fn shape(&self, voxel: [f32; 3], value: f32) -> f32 {
        let outside = libm::hypotf(
            libm::hypotf(voxel[0] - self.at[0], voxel[1] - self.at[1]),
            voxel[2] - self.at[2],
        ) - self.radius;
        match (outside < CARVE_MARGIN, self.fill) {
            (false, _) => value,
            (true, false) => value.min(outside),
            (true, true) => value.max(-outside),
        }
    }
}

/// Which chunks of a stage no longer hold what they would be generated as now.
enum Stale {
    All,
    Chunks(BTreeSet<ChunkCoord>),
}

/// Where a table's row puts its site: the row, and the chunks from `min` up to but not including
/// `max`.
#[derive(Clone, Debug, PartialEq)]
struct Footprint {
    row: RowId,
    min: (i32, i32),
    max: (i32, i32),
}

/// The chunks of a stage at `scale` that cover the lattice chunks within `radius` of `centre` along
/// each axis: as many as the stage has there, however many of the lattice they cover.
pub(super) fn chunks_around(
    centre: ChunkCoord,
    [across, along]: [i32; 2],
    scale: u32,
) -> impl Iterator<Item = ChunkCoord> {
    let scale = scale as i32;
    let range = move |centre: i32, radius: i32| {
        (centre - radius).div_euclid(scale)..=(centre + radius).div_euclid(scale)
    };
    range(centre.y, along)
        .flat_map(move |y| range(centre.x, across).map(move |x| ChunkCoord::new(x, y, 0)))
}

impl Runtime {
    /// A runtime for `pack`, with chunks of `size` columns.
    #[must_use]
    pub fn new(pack: Arc<Pack>, seed: u64, size: [u32; 2]) -> Self {
        Self {
            timings: vec![StageTiming::default(); pack.stages.len()],
            categories: pack
                .stages
                .iter()
                .map(|stage| {
                    stage
                        .kind
                        .categories()
                        .into_iter()
                        .map(str::to_owned)
                        .collect()
                })
                .collect(),
            noises: pack.noises.clone(),
            params: pack
                .params
                .iter()
                .map(|(name, param)| (name.clone(), param.default))
                .collect(),
            region_jobs: BTreeMap::new(),
            regions: BTreeMap::new(),
            placed: BTreeMap::new(),
            region_fields: BTreeMap::new(),
            sampled_fields: Mutex::new(VecDeque::new()),
            caves: BTreeMap::new(),
            tunnels: BTreeMap::new(),
            budgeted: BTreeMap::new(),
            pack,
            seed,
            size,
            needed: BTreeMap::new(),
            queued: None,
            focus: Vec::new(),
            targets: Vec::new(),
            products: BTreeMap::new(),
            towns: None,
            solving: BTreeMap::new(),
            ticket: 0,
            solved: BTreeMap::new(),
            assembled: BTreeMap::new(),
            facts: None,
            edits: Folded::default(),
            log: Edits::default(),
            frozen: BTreeMap::new(),
            store: None,
            focused: BTreeMap::new(),
            threads: NonZeroUsize::MIN,
            paintings: BTreeMap::new(),
            footprints: BTreeMap::new(),
        }
    }

    /// Gives the runtime the facts its stages read, replacing any it had, and drops every product
    /// that read a table that changed, returning them as (stage, chunk) as
    /// [`Runtime::request`] does; the request regenerates them. On an error nothing changes.
    ///
    /// # Errors
    /// [`StageError::OtherFacts`] if the facts were made for another pack or seed, and
    /// [`StageError::Table`] if a focused row is not in its table any more, or a TableSites stage's
    /// row has a position that is not finite, a size that is not a whole number from 1 to its
    /// `max_size`, or a site within a chunk of another row's.
    pub fn set_facts(&mut self, facts: Facts) -> Result<Vec<(String, ChunkCoord)>, StageError> {
        if !facts.made_for(&self.pack, self.seed) {
            return Err(StageError::OtherFacts);
        }
        let mut footprints = BTreeMap::new();
        for (index, stage) in self.pack.stages.iter().enumerate() {
            match stage.kind {
                StageKind::TableSites { .. } => {
                    footprints.insert(index, self.footprints_of(stage, &facts)?);
                }
                StageKind::TableCurves { .. } => self.check_curves(index, &facts)?,
                _ => {}
            }
        }
        let mut focused = BTreeMap::new();
        for (&table, row) in &self.focused {
            let now = facts.tables()[table]
                .row(&row.id)
                .ok_or_else(|| StageError::Table {
                    table: self.pack.tables[table].name.clone(),
                    message: format!(
                        "the focused row {:?} is not in the table any more",
                        row.id.0
                    ),
                })?;
            focused.insert(table, now.clone());
        }
        let mut stale = BTreeMap::new();
        for (index, stage) in self.pack.stages.iter().enumerate() {
            let chunks = match &stage.kind {
                StageKind::TableSites { .. } => {
                    self.moved_sites(index, &facts, &footprints[&index])
                }
                StageKind::TableCurves { .. } => self.moved_curves(index, &facts),
                _ if stage
                    .tables
                    .iter()
                    .any(|table| self.focused.get(table) != focused.get(table)) =>
                {
                    Stale::All
                }
                _ => continue,
            };
            stale.insert(index, chunks);
        }
        self.facts = Some(facts);
        self.focused = focused;
        self.footprints = footprints;
        self.invalidate(stale)
    }

    /// Whether every row of TableCurves stage `index` makes a curve: a finite start and end, and a
    /// radius from 0 to the `max_radius` of every Apply stage that draws it.
    fn check_curves(&self, index: usize, facts: &Facts) -> Result<(), StageError> {
        let stage = &self.pack.stages[index];
        let StageKind::TableCurves { table, .. } = &stage.kind else {
            unreachable!("called for TableCurves stages")
        };
        let widest = self
            .pack
            .stages
            .iter()
            .filter_map(|reader| match reader.kind {
                StageKind::Apply { max_radius, .. }
                    if reader.inputs.iter().any(|&(input, _)| input == index) =>
                {
                    Some(max_radius)
                }
                _ => None,
            })
            .min();
        let rows = facts.table(table).expect("linked when loaded");
        for row in &rows.rows {
            let curve = self.table_curve(index, rows, row);
            let radius = curve.values[0];
            let finite = curve
                .points
                .iter()
                .flatten()
                .all(|value| value.is_finite() && value.abs() <= MAX_COORDINATE);
            // The chunks a curve is drawn in are found over its extent, so a curve across a
            // continent is fine and one across the whole lattice is not.
            let extent = (0..2).all(|axis| {
                let along = curve.points.iter().map(|point| point[axis]);
                along.clone().fold(f32::MIN, f32::max) - along.fold(f32::MAX, f32::min)
                    <= MAX_CURVE_EXTENT
            });
            if !finite
                || !extent
                || !(0.0..=widest.map_or(f32::MAX, |widest| widest as f32)).contains(&radius)
            {
                return Err(StageError::Table {
                    table: table.clone(),
                    message: format!(
                        "stage {:?}: row {:?} makes a curve through {:?} of radius {radius}; \
                         points lie within {MAX_COORDINATE} cells of the origin and \
                         {MAX_CURVE_EXTENT} of each other along each axis, and a radius is from \
                         0 to {}",
                        stage.name,
                        row.id.0,
                        curve.points,
                        widest.map_or_else(|| "any".to_owned(), |widest| widest.to_string())
                    ),
                });
            }
        }
        Ok(())
    }

    /// The straight curve TableCurves stage `index` makes of `row` of `rows`.
    fn table_curve(&self, index: usize, rows: &Table, row: &Row) -> Curve {
        let StageKind::TableCurves {
            from, to, radius, ..
        } = &self.pack.stages[index].kind
        else {
            unreachable!("called for TableCurves stages")
        };
        let value = |column: &str| row.values[rows.column(column).expect("checked when loaded")];
        let radius = value(radius);
        Curve {
            id: CurveId::Row(row.id.clone()),
            points: vec![
                [value(&from.0), value(&from.1)],
                [value(&to.0), value(&to.1)],
            ],
            values: vec![radius, radius],
            heights: Vec::new(),
        }
    }

    /// The chunks TableCurves stage `index` holds differently with `facts`: those every row added,
    /// removed or changed passes through, where it was and where it is.
    fn moved_curves(&self, index: usize, facts: &Facts) -> Stale {
        let Some(old) = &self.facts else {
            return Stale::All;
        };
        let StageKind::TableCurves { table, .. } = &self.pack.stages[index].kind else {
            unreachable!("called for TableCurves stages")
        };
        let (before, after) = (
            old.table(table).expect("linked when loaded"),
            facts.table(table).expect("linked when loaded"),
        );
        let mut chunks = BTreeSet::new();
        for (rows, others) in [(before, after), (after, before)] {
            for row in &rows.rows {
                if others.row(&row.id) == Some(row) {
                    continue;
                }
                chunks.extend(self.chunks_touched(&self.table_curve(index, rows, row)));
            }
        }
        Stale::Chunks(chunks)
    }

    /// The chunks whose columns a curve passes through, as a chunk's product counts them.
    fn chunks_touched(&self, curve: &Curve) -> Vec<ChunkCoord> {
        let [sx, sy] = self.size.map(|size| size as f32);
        let (mut low, mut high) = ([f32::MAX; 2], [f32::MIN; 2]);
        for point in &curve.points {
            for axis in 0..2 {
                low[axis] = low[axis].min(point[axis]);
                high[axis] = high[axis].max(point[axis]);
            }
        }
        let (x0, x1) = (
            (low[0] / sx).floor() as i32 - 1,
            (high[0] / sx).floor() as i32 + 1,
        );
        let (y0, y1) = (
            (low[1] / sy).floor() as i32 - 1,
            (high[1] / sy).floor() as i32 + 1,
        );
        (x0..=x1)
            .flat_map(|x| (y0..=y1).map(move |y| ChunkCoord::new(x, y, 0)))
            .filter(|&chunk| {
                let (min, max) = self.chunk_rect(chunk);
                curve.touches(min, max)
            })
            .collect()
    }

    /// A chunk's columns as `Curve::touches` takes them: from its lowest corner to its highest.
    fn chunk_rect(&self, chunk: ChunkCoord) -> ([f32; 2], [f32; 2]) {
        let [sx, sy] = self.size.map(|size| size as f32);
        let min = [chunk.x as f32 * sx, chunk.y as f32 * sy];
        (min, [min[0] + sx, min[1] + sy])
    }

    /// The chunks TableSites stage `index` holds differently with `facts`, whose sites are
    /// `footprints`: those of every row added, removed or changed, where it was and where it is.
    fn moved_sites(&self, index: usize, facts: &Facts, footprints: &[Footprint]) -> Stale {
        let (Some(old), Some(was)) = (&self.facts, self.footprints.get(&index)) else {
            return Stale::All;
        };
        let StageKind::TableSites { table, .. } = &self.pack.stages[index].kind else {
            unreachable!("called for TableSites stages")
        };
        let (before, after) = (
            old.table(table).expect("linked when loaded"),
            facts.table(table).expect("linked when loaded"),
        );
        let mut chunks = BTreeSet::new();
        for footprint in was.iter().chain(footprints) {
            if before.row(&footprint.row) != after.row(&footprint.row) {
                for x in footprint.min.0..footprint.max.0 {
                    for y in footprint.min.1..footprint.max.1 {
                        chunks.insert(ChunkCoord::new(x, y, 0));
                    }
                }
            }
        }
        Stale::Chunks(chunks)
    }

    /// The sites a TableSites stage's rows put down, checked: every position finite, every size a
    /// whole number from 1 to the stage's `max_size`, and no two sites within a chunk of each
    /// other.
    fn footprints_of(&self, stage: &Stage, facts: &Facts) -> Result<Arc<[Footprint]>, StageError> {
        let StageKind::TableSites {
            table,
            at,
            size,
            max_size,
            ..
        } = &stage.kind
        else {
            unreachable!("called for TableSites stages")
        };
        let rows = facts.table(table).expect("linked when loaded");
        let column = |name: &str| rows.column(name).expect("checked when loaded");
        let (x, y, side) = (column(&at.0), column(&at.1), column(size));
        let failed = |message: String| StageError::Table {
            table: table.clone(),
            message: format!("stage {:?}: {message}", stage.name),
        };
        let mut footprints: Vec<Footprint> = Vec::with_capacity(rows.rows.len());
        for row in &rows.rows {
            let (at, side) = ([row.values[x], row.values[y]], row.values[side]);
            if !at
                .iter()
                .all(|value| value.is_finite() && value.abs() <= MAX_COORDINATE)
            {
                return Err(failed(format!(
                    "row {:?} stands at {at:?}, beyond {MAX_COORDINATE} cells of the origin",
                    row.id.0
                )));
            }
            if side.fract() != 0.0 || !(1.0..=*max_size as f32).contains(&side) {
                return Err(failed(format!(
                    "row {:?} has a site of {side} chunks; 1 to {max_size} are allowed",
                    row.id.0
                )));
            }
            let chunk = (
                (at[0] / self.size[0] as f32).floor() as i32,
                (at[1] / self.size[1] as f32).floor() as i32,
            );
            let side = side as i32;
            let min = (chunk.0 - (side - 1) / 2, chunk.1 - (side - 1) / 2);
            let footprint = Footprint {
                row: row.id.clone(),
                min,
                max: (min.0 + side, min.1 + side),
            };
            // Sites of a Sites stage keep a chunk between them, which Flatten and Solve rely on.
            if let Some(other) = footprints.iter().find(|other| {
                other.min.0 <= footprint.max.0
                    && footprint.min.0 <= other.max.0
                    && other.min.1 <= footprint.max.1
                    && footprint.min.1 <= other.max.1
            }) {
                return Err(failed(format!(
                    "the sites of rows {:?} and {:?} come within a chunk of each other",
                    other.row.0, row.id.0
                )));
            }
            footprints.push(footprint);
        }
        Ok(Arc::from(footprints))
    }

    /// Focuses the runtime on the row `id` of `table`, which stages read through
    /// [`crate::stages::Expr::Row`], and drops every product that read another row of it,
    /// returning them as [`Runtime::set_facts`] does.
    ///
    /// # Errors
    /// [`StageError::NoFacts`] before [`Runtime::set_facts`], [`StageError::UnknownTable`] for a
    /// table the pack does not name, and [`StageError::Table`] for a row it does not hold.
    pub fn focus(
        &mut self,
        table: &str,
        id: RowId,
    ) -> Result<Vec<(String, ChunkCoord)>, StageError> {
        let facts = self.facts.as_ref().ok_or(StageError::NoFacts)?;
        let index = *self
            .pack
            .table_by_name
            .get(table)
            .ok_or_else(|| StageError::UnknownTable(table.to_owned()))?;
        let row = facts.tables()[index]
            .row(&id)
            .ok_or_else(|| StageError::Table {
                table: table.to_owned(),
                message: format!("it has no row {:?}", id.0),
            })?;
        if self.focused.get(&index) == Some(row) {
            return Ok(Vec::new());
        }
        self.focused.insert(index, row.clone());
        let stale = self
            .pack
            .stages
            .iter()
            .enumerate()
            .filter(|(_, stage)| {
                // A TableSites or TableCurves stage lists the table it draws, which a focused row
                // does not change; only `Row` expressions read the focused row.
                stage.tables.contains(&index)
                    && !matches!(
                        stage.kind,
                        StageKind::TableSites { .. } | StageKind::TableCurves { .. }
                    )
            })
            .map(|(reader, _)| (reader, Stale::All))
            .collect();
        self.invalidate(stale)
    }

    /// Gives the Painted and Wang stages that read painting `name` its pixels, and drops every
    /// product that read the painting given before, returning them as [`Runtime::set_facts`] does.
    ///
    /// # Errors
    /// [`StageError::Painting`] when the pixels do not fill the picture, for the first pixel whose
    /// colour the legend of a stage reading it does not know, and for a Wang stage's sheet that is
    /// not 4 tiles wide and a whole number of times 4 tiles high; the runtime keeps the painting it
    /// had.
    pub fn give_painting(
        &mut self,
        name: &str,
        painting: Painting,
    ) -> Result<Vec<(String, ChunkCoord)>, StageError> {
        let refused = |message: String| StageError::Painting {
            painting: name.to_owned(),
            message,
        };
        let size = painting.width as usize * painting.height as usize;
        if painting.pixels.len() != size {
            return Err(refused(format!(
                "{} pixels do not fill {} by {}",
                painting.pixels.len(),
                painting.width,
                painting.height
            )));
        }
        let readers: Vec<usize> = self
            .pack
            .stages
            .iter()
            .enumerate()
            .filter(|(_, stage)| match &stage.kind {
                StageKind::Painted { painting, .. } => painting == name,
                StageKind::Wang { tiles, by, .. } => {
                    tiles == name
                        || by
                            .iter()
                            .flat_map(|(_, cases)| cases)
                            .any(|(_, sheet)| sheet == name)
                }
                _ => false,
            })
            .map(|(index, _)| index)
            .collect();
        for &reader in &readers {
            let stage = &self.pack.stages[reader];
            let legend = match &stage.kind {
                StageKind::Painted { legend, .. } => legend,
                StageKind::Wang { legend, size, .. } => {
                    let side = 4 * size;
                    if painting.width != side
                        || painting.height == 0
                        || !painting.height.is_multiple_of(side)
                    {
                        return Err(refused(format!(
                            "{} by {} pixels is no sheet of stage {:?}'s tiles: {side} wide and a \
                             whole number of times {side} high",
                            painting.width, painting.height, stage.name
                        )));
                    }
                    legend
                }
                _ => unreachable!("only Painted and Wang stages read paintings"),
            };
            let unknown = painting
                .pixels
                .iter()
                .position(|&[r, g, b, _]| !legend.iter().any(|(colour, _)| *colour == [r, g, b]));
            if let Some(at) = unknown {
                let [r, g, b, _] = painting.pixels[at];
                let width = painting.width as usize;
                return Err(refused(format!(
                    "pixel ({}, {}) is ({r}, {g}, {b}), which stage {:?}'s legend does not name",
                    at % width,
                    at / width,
                    stage.name
                )));
            }
        }
        self.paintings.insert(name.to_owned(), painting);
        let stale = readers
            .into_iter()
            .map(|reader| (reader, Stale::All))
            .collect();
        self.invalidate(stale)
    }

    /// What became of every candidate of Scatter stage `stage` whose column lies in `chunk`, a
    /// group's first point for a group: whether it became a point, or which modifier rejected it,
    /// the first it failed in the order the modifiers run ([packs.md](packs.md#scatter)). It
    /// decides as generating does, from the inputs the runtime holds, so the chunk has to be
    /// generated, or at least what it reads.
    ///
    /// # Errors
    /// [`StageError::UnknownStage`] for a stage the pack does not name, [`StageError::Edit`] for
    /// one that is no Scatter stage, and what reading an input the runtime does not hold gives.
    pub fn scatter_report(
        &self,
        stage: &str,
        chunk: ChunkCoord,
    ) -> Result<Vec<Judgement>, StageError> {
        let index = self
            .pack
            .index(stage)
            .ok_or_else(|| StageError::UnknownStage(stage.to_owned()))?;
        if !matches!(self.pack.stages[index].kind, StageKind::Scatter { .. }) {
            return Err(StageError::Edit(format!("{stage:?} is no Scatter stage")));
        }
        let mut report = Vec::new();
        self.scatter(index, chunk, Some(&mut report))?;
        Ok(report)
    }

    /// Sets the pack's parameters named in `values`, which stages read through
    /// [`crate::stages::Expr::Param`]; the others keep theirs. Drops every product that read a
    /// parameter whose value changed, and what was generated from it, returning them as
    /// [`Runtime::request`] does.
    ///
    /// # Errors
    /// [`StageError::Param`] for a parameter the pack does not declare or a value outside its
    /// range, and then nothing changes.
    pub fn set_params(
        &mut self,
        values: &BTreeMap<String, f32>,
    ) -> Result<Vec<(String, ChunkCoord)>, StageError> {
        for (name, &value) in values {
            let param = self
                .pack
                .params
                .get(name)
                .ok_or_else(|| StageError::Param(format!("the pack declares no {name:?}")))?;
            let (low, high) = param.range;
            if !(low..=high).contains(&value) {
                return Err(StageError::Param(format!(
                    "{name:?} of {value}, outside its range from {low} to {high}"
                )));
            }
        }
        let changed: Vec<&String> = values
            .iter()
            .filter(|&(name, value)| self.params[name] != *value)
            .map(|(name, _)| name)
            .collect();
        let stale = self
            .pack
            .stages
            .iter()
            .enumerate()
            .filter(|(_, stage)| stage.params.iter().any(|read| changed.contains(&read)))
            .map(|(reader, _)| (reader, Stale::All))
            .collect();
        for (name, &value) in values {
            self.params.insert(name.clone(), value);
        }
        self.invalidate(stale)
    }

    /// The value of each of the pack's parameters, by name.
    #[must_use]
    pub const fn params(&self) -> &BTreeMap<String, f32> {
        &self.params
    }

    /// Drops what `stale` names and everything generated from it, returning the products as
    /// (stage, chunk). A chunk of a stage is stale when its reach covers a stale chunk of one of
    /// its inputs, and a town or a region goes with any stale chunk it covers; what is still asked
    /// for is generated again.
    ///
    /// # Errors
    /// What asking again for the current request returns ([`Runtime::request`]), when the change
    /// drops a computed region.
    fn invalidate(
        &mut self,
        mut stale: BTreeMap<usize, Stale>,
    ) -> Result<Vec<(String, ChunkCoord)>, StageError> {
        // Sampled region fields are few and cheap to compute again beside what generation holds.
        self.sampled_fields
            .get_mut()
            .expect("no sample panics holding the lock")
            .clear();
        // Inputs come first in `order`, so a stage's inputs are judged before it.
        for &index in &self.pack.order {
            if matches!(stale.get(&index), Some(Stale::All)) {
                continue;
            }
            let stage = &self.pack.stages[index];
            // A chunk asked for may already have a town or a region behind it, so those count
            // with the chunks held, and so does a region computed for chunks no longer asked for,
            // which a bounded world keeps.
            let candidates: BTreeSet<ChunkCoord> = self
                .needed
                .get(&index)
                .into_iter()
                .flatten()
                .copied()
                .chain(
                    self.products
                        .keys()
                        .filter(|(held, _)| *held == index)
                        .map(|&(_, chunk)| chunk),
                )
                .chain(self.computed_region_chunks(index))
                .collect();
            let mut chunks = match stale.remove(&index) {
                Some(Stale::Chunks(chunks)) => chunks,
                Some(Stale::All) => unreachable!("skipped above"),
                None => BTreeSet::new(),
            };
            let mut all = false;
            for &(input, reach) in &stage.inputs {
                match stale.get(&input) {
                    None => {}
                    Some(Stale::All) => all = true,
                    Some(Stale::Chunks(inputs)) => {
                        for &chunk in &candidates {
                            let (min, max) = self.needed_box(chunk, reach);
                            if self
                                .covering(stage.scale, input, min, max)
                                .iter()
                                .any(|covered| inputs.contains(covered))
                            {
                                chunks.insert(chunk);
                            }
                        }
                    }
                }
            }
            if all {
                stale.insert(index, Stale::All);
            } else if !chunks.is_empty() {
                stale.insert(index, Stale::Chunks(chunks));
            }
        }
        let is_stale = |stage: usize, chunk: ChunkCoord| match stale.get(&stage) {
            None => false,
            Some(Stale::All) => true,
            Some(Stale::Chunks(chunks)) => chunks.contains(&chunk),
        };
        let mut dropped = Vec::new();
        self.queued = None;
        self.products.retain(|&(stage, chunk), _| {
            let gone = is_stale(stage, chunk);
            if gone {
                dropped.push((self.pack.stages[stage].name.clone(), chunk));
            }
            !gone
        });
        let fresh = |stage: usize, site: &Site| match stale.get(&stage) {
            None => true,
            Some(Stale::All) => false,
            Some(Stale::Chunks(chunks)) => !chunks.iter().any(|&chunk| site.overlaps(chunk)),
        };
        self.solved
            .retain(|&(stage, _), (site, _)| fresh(stage, site));
        self.keep_solving(|stage, site| fresh(stage, site));
        self.assembled
            .retain(|&(stage, _), (site, _)| fresh(stage, site));
        let pack = Arc::clone(&self.pack);
        let computed = self.computed_regions();
        self.regions.retain(|&(stage, region), _| {
            let size = pack.stages[stage]
                .kind
                .job_region()
                .expect("only region jobs compute regions");
            match stale.get(&stage) {
                None => true,
                Some(Stale::All) => false,
                Some(Stale::Chunks(chunks)) => {
                    !chunks.iter().any(|&chunk| region_of(chunk, size) == region)
                }
            }
        });
        self.placed.retain(|&(stage, region), _| {
            let StageKind::Locations { region: size, .. } = pack.stages[stage].kind else {
                unreachable!("only Locations stages place locations")
            };
            match stale.get(&stage) {
                None => true,
                Some(Stale::All) => false,
                Some(Stale::Chunks(chunks)) => {
                    !chunks.iter().any(|&chunk| region_of(chunk, size) == region)
                }
            }
        });
        self.region_fields.retain(|&(stage, region), _| {
            let size = pack.stages[stage]
                .kind
                .field_region()
                .expect("only region field stages fill region fields");
            match stale.get(&stage) {
                None => true,
                Some(Stale::All) => false,
                Some(Stale::Chunks(chunks)) => {
                    !chunks.iter().any(|&chunk| region_of(chunk, size) == region)
                }
            }
        });
        let fresh_cave = |stage: usize, region: (i32, i32)| {
            let size = pack.cave_region(stage);
            match stale.get(&stage) {
                None => true,
                Some(Stale::All) => false,
                Some(Stale::Chunks(chunks)) => {
                    !chunks.iter().any(|&chunk| region_of(chunk, size) == region)
                }
            }
        };
        self.caves
            .retain(|&(stage, region), _| fresh_cave(stage, region));
        self.tunnels
            .retain(|&(stage, region), _| fresh_cave(stage, region));
        self.budgeted
            .retain(|&(stage, region), _| fresh_cave(stage, region));
        // A request leaves out the inputs of a region it found computed, so once a computed region
        // is dropped the inputs that compute it again have to be asked for again.
        if self.computed_regions() < computed && !self.focus.is_empty() {
            let (focus, targets) = (self.focus.clone(), self.targets.clone());
            for gone in self.ask(&focus, &targets)? {
                if !dropped.contains(&gone) {
                    dropped.push(gone);
                }
            }
        }
        Ok(dropped)
    }

    /// The first chunk of each region stage `index` has computed: a region job's curves, a
    /// Locations stage's places, a region field, or a cave's plan, tunnels or budgeted points.
    fn computed_region_chunks(&self, index: usize) -> Vec<ChunkCoord> {
        let first = |size: u32, region: (i32, i32)| {
            ChunkCoord::new(region.0 * size as i32, region.1 * size as i32, 0)
        };
        let of_stage = (index, (i32::MIN, i32::MIN))..=(index, (i32::MAX, i32::MAX));
        let kind = &self.pack.stages[index].kind;
        let mut chunks: Vec<ChunkCoord> = Vec::new();
        if let Some(size) = kind.job_region() {
            chunks.extend(
                self.regions
                    .range(of_stage.clone())
                    .map(|(&(_, region), _)| first(size, region)),
            );
        }
        if let StageKind::Locations { region: size, .. } = *kind {
            chunks.extend(
                self.placed
                    .range(of_stage.clone())
                    .map(|(&(_, region), _)| first(size, region)),
            );
        }
        if let Some(size) = kind.field_region() {
            chunks.extend(
                self.region_fields
                    .range(of_stage.clone())
                    .map(|(&(_, region), _)| first(size, region)),
            );
        }
        let caves: Vec<(i32, i32)> = self
            .caves
            .range(of_stage.clone())
            .map(|(&(_, region), _)| region)
            .chain(
                self.tunnels
                    .range(of_stage.clone())
                    .map(|(&(_, region), _)| region),
            )
            .chain(
                self.budgeted
                    .range(of_stage)
                    .map(|(&(_, region), _)| region),
            )
            .collect();
        if !caves.is_empty() {
            let size = self.pack.cave_region(index);
            chunks.extend(caves.into_iter().map(|region| first(size, region)));
        }
        chunks
    }

    /// How many regions the runtime holds computed, of every kind of region stage.
    fn computed_regions(&self) -> usize {
        self.regions.len()
            + self.placed.len()
            + self.region_fields.len()
            + self.caves.len()
            + self.tunnels.len()
            + self.budgeted.len()
    }

    /// Replaces the noise the pack names `name` with `noise`, a Godot `FastNoiseLite` resource's
    /// configuration say, for every expression that reads it.
    ///
    /// # Errors
    /// [`StageError::UnknownNoise`] if the pack names no such noise, and [`StageError::Noise`] if
    /// it cannot be sampled ([`NoiseConfig::check`]).
    pub fn with_noise(mut self, name: &str, noise: NoiseConfig) -> Result<Self, StageError> {
        noise.check().map_err(|message| StageError::Noise {
            name: name.to_owned(),
            message,
        })?;
        let known = self
            .noises
            .get_mut(name)
            .ok_or_else(|| StageError::UnknownNoise(name.to_owned()))?;
        *known = noise;
        Ok(self)
    }

    /// Gives the runtime the player's edits, replacing any it had, and drops every product the
    /// change reaches, returning them as [`Runtime::request`] does; the request generates them
    /// again, with the edits. Only the chunks whose edits changed, and what reads them within its
    /// reach, are dropped. On an error nothing changes.
    ///
    /// # Errors
    /// [`StageError::Edit`] if an edit raises a stage that is not a field or names a point of no
    /// Scatter stage of the pack.
    pub fn set_edits(&mut self, edits: &Edits) -> Result<Vec<(String, ChunkCoord)>, StageError> {
        let folded = self.fold(edits)?;
        let mut stale: BTreeMap<usize, BTreeSet<ChunkCoord>> = BTreeMap::new();
        let [sx, sy] = [i64::from(self.size[0]), i64::from(self.size[1])];
        let keys: BTreeSet<(usize, (i64, i64))> = self
            .edits
            .raised
            .keys()
            .chain(folded.raised.keys())
            .copied()
            .collect();
        for key in keys {
            if self.edits.raised.get(&key) != folded.raised.get(&key) {
                let (stage, (x, y)) = key;
                let chunk = ChunkCoord::new(
                    i32::try_from(x.div_euclid(sx)).expect("a chunk coordinate"),
                    i32::try_from(y.div_euclid(sy)).expect("a chunk coordinate"),
                    0,
                );
                stale.entry(stage).or_default().insert(chunk);
            }
        }
        let points: BTreeSet<InstanceId> = self
            .edits
            .stood
            .keys()
            .chain(folded.stood.keys())
            .copied()
            .collect();
        for id in points {
            let before = (self.edits.removed.contains(&id), self.edits.moved.get(&id));
            let after = (folded.removed.contains(&id), folded.moved.get(&id));
            if before != after {
                let at = folded.stood.get(&id).or_else(|| self.edits.stood.get(&id));
                let at = at.expect("a point edit knows where its point stood");
                let chunk = ChunkCoord::new(
                    (at[0] / sx as f32).floor() as i32,
                    (at[1] / sy as f32).floor() as i32,
                    0,
                );
                stale
                    .entry(
                        self.point_stage(id)
                            .expect("folded edits name a Scatter stage"),
                    )
                    .or_default()
                    .insert(chunk);
            }
        }
        // A chunk's voxels depend on the balls that reach it in order, so from the first ball that
        // differs on, every ball's chunks are stale, the old log's and the new one's.
        let same = self
            .edits
            .shaped
            .iter()
            .zip(&folded.shaped)
            .take_while(|(old, new)| old == new)
            .count();
        for &(stage, ball) in self.edits.shaped[same..]
            .iter()
            .chain(&folded.shaped[same..])
        {
            stale
                .entry(stage)
                .or_default()
                .extend(ball.chunks(self.pack.stages[stage].scale, self.size));
        }
        self.edits = folded;
        self.log = edits.clone();
        self.invalidate(
            stale
                .into_iter()
                .map(|(stage, chunks)| (stage, Stale::Chunks(chunks)))
                .collect(),
        )
    }

    /// The pack the runtime generates.
    pub(crate) fn pack(&self) -> &Pack {
        &self.pack
    }

    /// Columns per chunk along the lattice's x and y.
    pub(crate) const fn chunk_size(&self) -> [u32; 2] {
        self.size
    }

    /// What a save keeps of the world: the edits, less those of ephemeral stages, and every chunk
    /// of a frozen stage generated so far, with the Wave Forge version and the pack's digest. A
    /// runtime with a store keeps only the frozen chunks it holds in memory; the store has the
    /// rest.
    #[must_use]
    pub fn save(&self) -> Save {
        let ephemeral = |stage: usize| self.pack.stages[stage].persist == Persist::Ephemeral;
        let kept = |edit: &&Edit| match edit {
            Edit::Remove { point, .. } | Edit::Move { point, .. } => self
                .point_stage(InstanceId::from(*point))
                .is_ok_and(|stage| !ephemeral(stage)),
            Edit::Raise { stage, .. } | Edit::Dig { stage, .. } | Edit::Fill { stage, .. } => self
                .pack
                .index(stage)
                .is_some_and(|stage| !ephemeral(stage)),
        };
        Save {
            generator: env!("CARGO_PKG_VERSION").to_owned(),
            pack: self.pack.digest(),
            edits: Edits {
                log: self.log.log.iter().filter(kept).cloned().collect(),
            },
            frozen: self
                .frozen
                .iter()
                .map(|(&(stage, chunk), product)| FrozenChunk {
                    stage: self.pack.stages[stage].name.clone(),
                    chunk,
                    product: Product::clone(product),
                })
                .collect(),
        }
    }

    /// Brings a world back from `save`: its edits, and the chunks of the stages this pack
    /// freezes as they were first generated, even if the pack has changed since. A frozen chunk
    /// of a stage this pack does not freeze, or does not have, or that now makes another kind of
    /// product, is left out. Drops what the save changes and returns it as [`Runtime::request`]
    /// does. On an error nothing changes.
    ///
    /// # Errors
    /// [`StageError::Edit`] as [`Runtime::set_edits`], and [`StageError::Frozen`] for a frozen
    /// chunk of another chunk size than the runtime's.
    pub fn load(&mut self, save: &Save) -> Result<Vec<(String, ChunkCoord)>, StageError> {
        // A chunk of a stage that now makes another kind of product is left out, as one of a
        // stage the pack no longer freezes is; one that does not fit the runtime's chunks is the
        // game's mistake and refused before anything changes.
        let mut kept: Vec<(usize, &FrozenChunk)> = Vec::new();
        for frozen in &save.frozen {
            let Some(index) = self.pack.index(&frozen.stage).filter(|&index| {
                let stage = &self.pack.stages[index];
                stage.persist == Persist::Frozen && stage.kind.output() == frozen.product.output()
            }) else {
                continue;
            };
            if let Some(message) = frozen.product.misfit(frozen.chunk, self.size) {
                return Err(StageError::Frozen {
                    stage: frozen.stage.clone(),
                    chunk: frozen.chunk,
                    message,
                });
            }
            kept.push((index, frozen));
        }
        let mut dropped = self.set_edits(&save.edits)?;
        let mut stale: BTreeMap<usize, Stale> = BTreeMap::new();
        for (index, frozen) in kept {
            self.frozen
                .insert((index, frozen.chunk), Arc::new(frozen.product.clone()));
            match stale
                .entry(index)
                .or_insert_with(|| Stale::Chunks(BTreeSet::new()))
            {
                Stale::Chunks(chunks) => {
                    chunks.insert(frozen.chunk);
                }
                Stale::All => unreachable!("frozen chunks are staled one by one"),
            }
        }
        dropped.extend(self.invalidate(stale)?);
        Ok(dropped)
    }

    /// The edits of `log` as lookups, checked against the pack.
    fn fold(&self, edits: &Edits) -> Result<Folded, StageError> {
        let mut folded = Folded::default();
        for edit in &edits.log {
            match edit {
                Edit::Remove { point, at } => {
                    let id = InstanceId::from(*point);
                    self.point_stage(id)?;
                    folded.moved.remove(&id);
                    folded.removed.insert(id);
                    folded.stood.entry(id).or_insert(*at);
                }
                Edit::Move {
                    point,
                    from,
                    to,
                    turn,
                } => {
                    let id = InstanceId::from(*point);
                    self.point_stage(id)?;
                    folded.removed.remove(&id);
                    folded.moved.insert(id, (*to, *turn));
                    folded.stood.entry(id).or_insert(*from);
                }
                Edit::Raise { stage, column, by } => {
                    let index = self
                        .pack
                        .index(stage)
                        .filter(|&index| self.pack.stages[index].kind.output() == Output::Field)
                        .ok_or_else(|| {
                            StageError::Edit(format!("{stage:?} is no field stage to raise"))
                        })?;
                    if !(by.is_finite()
                        && [column.0, column.1]
                            .iter()
                            .all(|&c| c.unsigned_abs() <= MAX_COORDINATE as u64))
                    {
                        return Err(StageError::Edit(format!(
                            "a raise of {by} at {column:?}; a column lies within \
                             {MAX_COORDINATE} cells of the origin"
                        )));
                    }
                    *folded.raised.entry((index, *column)).or_default() += by;
                }
                Edit::Dig { stage, at, radius } | Edit::Fill { stage, at, radius } => {
                    let index = self
                        .pack
                        .index(stage)
                        .filter(|&index| self.pack.stages[index].kind.output() == Output::Volume)
                        .ok_or_else(|| {
                            StageError::Edit(format!("{stage:?} is no volume to dig or fill"))
                        })?;
                    let near = |a: &f32| a.is_finite() && a.abs() <= MAX_COORDINATE;
                    if !(*radius > 0.0 && *radius <= MAX_BRUSH_RADIUS && at.iter().all(near)) {
                        return Err(StageError::Edit(format!(
                            "a ball of radius {radius} at {at:?}; a radius is above 0 and at \
                             most {MAX_BRUSH_RADIUS} cells, within {MAX_COORDINATE} cells of the \
                             origin"
                        )));
                    }
                    let fill = matches!(edit, Edit::Fill { .. });
                    folded.shaped.push((
                        index,
                        Ball {
                            at: *at,
                            radius: *radius,
                            fill,
                        },
                    ));
                }
            }
        }
        Ok(folded)
    }

    /// The Scatter stage that placed the point `id`.
    fn point_stage(&self, id: InstanceId) -> Result<usize, StageError> {
        self.pack
            .stages
            .iter()
            .position(|stage| {
                matches!(
                    stage.kind,
                    StageKind::Scatter { .. }
                        | StageKind::Embed { .. }
                        | StageKind::Deposit { .. }
                        | StageKind::Spawn { .. }
                ) && point_stage_id(stage.salt) == id.stage()
            })
            .ok_or_else(|| StageError::Edit(format!("no point stage placed the point {id:?}")))
    }

    /// `product` of stage `index` with the player's edits applied: raises added to a field, and a
    /// Scatter stage's points removed or moved.
    fn edited(&self, index: usize, product: Product) -> Product {
        match product {
            Product::Field(mut field) => {
                let [sx, sy] = [i64::from(field.size[0]), i64::from(field.size[1])];
                let (x0, y0) = (i64::from(field.chunk.x) * sx, i64::from(field.chunk.y) * sy);
                // Raises are ordered by column x first, so only the chunk's x span is visited.
                for (&(_, (x, y)), by) in self
                    .edits
                    .raised
                    .range((index, (x0, i64::MIN))..=(index, (x0 + sx - 1, i64::MAX)))
                {
                    if (y0..y0 + sy).contains(&y) {
                        field.values[((y - y0) * sx + (x - x0)) as usize] += by;
                    }
                }
                Product::Field(field)
            }
            Product::Points(points) => Product::Points(
                points
                    .into_iter()
                    .filter(|point| !self.edits.removed.contains(&point.id))
                    .map(|mut point| {
                        if let Some(&(to, turn)) = self.edits.moved.get(&point.id) {
                            point.position = to;
                            point.turn = turn;
                        }
                        point
                    })
                    .collect(),
            ),
            Product::Volume(mut volume) => {
                let stage_scale = self.pack.stages[index].scale;
                let scale = stage_scale as f32;
                let [sx, sy, levels] = volume.size;
                for &(_, ball) in self.edits.shaped.iter().filter(|(stage, ball)| {
                    *stage == index && ball.reaches(volume.chunk, stage_scale, [sx, sy])
                }) {
                    for level in 0..levels {
                        let z = ((volume.bottom + level as i32) as f32 + 0.5) * scale;
                        for y in 0..sy {
                            for x in 0..sx {
                                let voxel = [
                                    ((volume.chunk.x * sx as i32 + x as i32) as f32 + 0.5) * scale,
                                    ((volume.chunk.y * sy as i32 + y as i32) as f32 + 0.5) * scale,
                                    z,
                                ];
                                let value =
                                    &mut volume.values[((level * sy + y) * sx + x) as usize];
                                *value = ball.shape(voxel, *value);
                            }
                        }
                    }
                }
                Product::Volume(volume)
            }
            other @ (Product::Categories(_)
            | Product::Sites(_)
            | Product::Tiles(_)
            | Product::Curves(_)
            | Product::Stamps(_)) => other,
        }
    }

    /// Generates on up to `threads` threads at once: in each step, the products of a stage whose
    /// inputs are ready are generated together, each on whichever thread is free. A stage's chunks
    /// of a step are shared out only when, by what its products have cost so far, they come to
    /// more than a few milliseconds, since starting a thread costs more than most products take; a
    /// stage that has made none yet is timed on its first chunk alone. A product is a function of
    /// what the runtime holds, so the threads change how soon a world is generated and never what
    /// it holds. A runtime starts with one, which leaves the other cores to the game; a world
    /// generated ahead of time, before play, can take them all.
    #[must_use]
    pub const fn with_threads(mut self, threads: NonZeroUsize) -> Self {
        self.threads = threads;
        self
    }

    /// Gives frozen stages a store for the chunks no request needs, so they leave memory without
    /// being lost: a chunk goes to the store when a request drops it and comes back from it when a
    /// request needs it again. Without one, a runtime keeps every frozen chunk it has generated.
    #[must_use]
    pub fn with_store(mut self, store: Box<dyn FrozenStore>) -> Self {
        self.store = Some(store);
        self
    }

    /// The frozen chunk of stage `index` at `chunk`, from memory or from the store, which it is
    /// kept in memory from then on; `None` if it has never been generated.
    fn frozen_product(
        &mut self,
        index: usize,
        chunk: ChunkCoord,
    ) -> Result<Option<Arc<Product>>, StageError> {
        if let Some(product) = self.frozen.get(&(index, chunk)) {
            return Ok(Some(Arc::clone(product)));
        }
        let Some(store) = &mut self.store else {
            return Ok(None);
        };
        let stage = &self.pack.stages[index].name;
        let Some(bytes) = store.fetch(stage, chunk)? else {
            return Ok(None);
        };
        let product = super::codec::decode(&bytes).map_err(|error| {
            StoreError(format!(
                "the store's chunk {chunk:?} of stage {stage:?} is not one Wave Forge kept: \
                     {error}"
            ))
        })?;
        // A stored chunk of a stage that now makes another kind of product is generated anew.
        if product.output() != self.pack.stages[index].kind.output() {
            return Ok(None);
        }
        if let Some(message) = product.misfit(chunk, self.size) {
            return Err(StageError::Frozen {
                stage: stage.clone(),
                chunk,
                message,
            });
        }
        let product = Arc::new(product);
        self.frozen.insert((index, chunk), Arc::clone(&product));
        Ok(Some(product))
    }

    /// Moves the frozen chunks no request needs to the store, if there is one.
    fn store_unneeded_frozen(&mut self) -> Result<(), StageError> {
        let Some(store) = &mut self.store else {
            return Ok(());
        };
        let unneeded: Vec<(usize, ChunkCoord)> = self
            .frozen
            .keys()
            .copied()
            .filter(|&(stage, chunk)| {
                !self
                    .needed
                    .get(&stage)
                    .is_some_and(|chunks| chunks.contains(&chunk))
            })
            .collect();
        for key in unneeded {
            let product = self
                .frozen
                .remove(&key)
                .expect("listed from the frozen chunks");
            store.keep(
                &self.pack.stages[key.0].name,
                key.1,
                super::codec::encode(&product),
            )?;
        }
        Ok(())
    }

    /// Gives Region stages that name `name` the job they run.
    #[must_use]
    pub fn with_region_job(mut self, name: &str, job: impl RegionJob + 'static) -> Self {
        self.region_jobs.insert(name.to_owned(), Box::new(job));
        self
    }

    /// Gives Solve stages the solver their towns are solved with.
    ///
    /// # Errors
    /// [`StageError::ChunkMismatch`] if the solver's chunks are not the runtime's.
    pub fn with_towns(mut self, towns: Box<dyn TownSolver>) -> Result<Self, StageError> {
        let shape = towns.chunk_shape();
        if [shape.x, shape.y] != self.size {
            return Err(StageError::ChunkMismatch {
                solver: [shape.x, shape.y],
                runtime: self.size,
            });
        }
        self.towns = Some(TownThread::spawn(towns));
        Ok(self)
    }

    /// Asks for the `targets` stages in the chunks around `focus`, replacing the previous request,
    /// and drops what the new request does not need, returning it as (stage, chunk).
    ///
    /// # Errors
    /// [`StageError::UnknownStage`] if no stage is named like one of `targets`.
    pub fn request(
        &mut self,
        focus: &[FocusPoint],
        targets: &[&str],
    ) -> Result<Vec<(String, ChunkCoord)>, StageError> {
        let targets: Vec<(&str, Option<u32>)> =
            targets.iter().map(|&target| (target, None)).collect();
        self.request_around(focus, &targets)
    }

    /// Asks for each of `targets` in the chunks within its own radius of every focus point, or the
    /// focus point's radius for a target given none: ground far out, locations nearer and clutter
    /// nearest, say. Otherwise as [`Runtime::request`].
    ///
    /// # Errors
    /// [`StageError::UnknownStage`] if no stage is named like one of `targets`.
    pub fn request_each(
        &mut self,
        focus: &[FocusPoint],
        targets: &[(&str, Option<u32>)],
    ) -> Result<Vec<(String, ChunkCoord)>, StageError> {
        self.request_around(focus, targets)
    }

    /// Each target within its own radius of every focus point, or the focus point's radius where
    /// it has none.
    fn request_around(
        &mut self,
        focus: &[FocusPoint],
        targets: &[(&str, Option<u32>)],
    ) -> Result<Vec<(String, ChunkCoord)>, StageError> {
        let targets = targets
            .iter()
            .map(|&(target, radius)| {
                self.pack
                    .index(target)
                    .map(|index| (index, radius))
                    .ok_or_else(|| StageError::UnknownStage(target.to_owned()))
            })
            .collect::<Result<Vec<(usize, Option<u32>)>, StageError>>()?;
        self.ask(focus, &targets)
    }

    /// Asks for each target, a stage's index with its own radius or none, around `focus`, and
    /// drops what the request does not need.
    fn ask(
        &mut self,
        focus: &[FocusPoint],
        targets: &[(usize, Option<u32>)],
    ) -> Result<Vec<(String, ChunkCoord)>, StageError> {
        // Focus points are in the WFC lattice's chunks; a coarser target's chunks cover several. A
        // target's chunk wholly outside the world's bound is never asked for.
        let mut needed: BTreeMap<usize, BTreeSet<ChunkCoord>> = targets
            .iter()
            .map(|&(target, radius)| {
                let scale = self.pack.stages[target].scale;
                let chunks = focus
                    .iter()
                    .flat_map(|focus| {
                        let radius = radius.unwrap_or(focus.radius) as i32;
                        chunks_around(focus.chunk, [radius, radius], scale)
                    })
                    .filter(|&chunk| self.within_bound(target, chunk))
                    .collect();
                (target, chunks)
            })
            .collect();
        // Consumers come after their inputs in `order`, so walking it backwards reaches a stage
        // only once everything that reads it has said which of its chunks it needs.
        for &index in self.pack.order.iter().rev() {
            let Some(chunks) = needed.get(&index).cloned() else {
                continue;
            };
            let scale = self.pack.stages[index].scale;
            for &(input, reach) in &self.pack.stages[index].inputs {
                // Every chunk of a region reads the same box, so the boxes are gathered first: a
                // region's chunks would otherwise list its whole region once each. A region the
                // stage has computed already is all its chunks read, so its inputs are not needed.
                let boxes: BTreeSet<([i64; 2], [i64; 2])> = chunks
                    .iter()
                    .filter(|&&chunk| {
                        !matches!(reach, Reach::Region { .. }) || !self.region_held(index, chunk)
                    })
                    .map(|&chunk| self.needed_box(chunk, reach))
                    .collect();
                let covered = needed.entry(input).or_default();
                for (min, max) in boxes {
                    covered.extend(self.covering(scale, input, min, max));
                }
            }
        }
        let mut dropped = Vec::new();
        self.products.retain(|&(stage, chunk), _| {
            let keep = needed
                .get(&stage)
                .is_some_and(|chunks| chunks.contains(&chunk));
            if !keep {
                dropped.push((self.pack.stages[stage].name.clone(), chunk));
            }
            keep
        });
        let pack = Arc::clone(&self.pack);
        let covered = |stage: usize, site: &Site| {
            needed
                .get(&stage)
                .is_some_and(|chunks| chunks.iter().any(|&chunk| site.overlaps(chunk)))
        };
        self.solved
            .retain(|&(stage, _), (site, _)| covered(stage, site));
        self.keep_solving(|stage, site| covered(stage, site));
        self.assembled
            .retain(|&(stage, _), (site, _)| covered(stage, site));
        // A bounded world has few regions, so it keeps every one it has computed, as a finite
        // world computes them once before streaming.
        let finite = pack.bound.is_some();
        self.regions.retain(|&(stage, region), _| {
            let size = pack.stages[stage]
                .kind
                .job_region()
                .expect("only region jobs compute regions");
            finite
                || needed.get(&stage).is_some_and(|chunks| {
                    chunks.iter().any(|&chunk| region_of(chunk, size) == region)
                })
        });
        self.placed.retain(|&(stage, region), _| {
            let StageKind::Locations { region: size, .. } = pack.stages[stage].kind else {
                unreachable!("only Locations stages place locations")
            };
            finite
                || needed.get(&stage).is_some_and(|chunks| {
                    chunks.iter().any(|&chunk| region_of(chunk, size) == region)
                })
        });
        self.region_fields.retain(|&(stage, region), _| {
            let size = pack.stages[stage]
                .kind
                .field_region()
                .expect("only region field stages fill region fields");
            finite
                || needed.get(&stage).is_some_and(|chunks| {
                    chunks.iter().any(|&chunk| region_of(chunk, size) == region)
                })
        });
        let needed_cave = |stage: usize, region: (i32, i32)| {
            let size = pack.cave_region(stage);
            finite
                || needed.get(&stage).is_some_and(|chunks| {
                    chunks.iter().any(|&chunk| region_of(chunk, size) == region)
                })
        };
        self.caves
            .retain(|&(stage, region), _| needed_cave(stage, region));
        self.tunnels
            .retain(|&(stage, region), _| needed_cave(stage, region));
        self.budgeted
            .retain(|&(stage, region), _| needed_cave(stage, region));
        self.needed = needed;
        self.queued = None;
        self.focus = focus.to_vec();
        self.targets = targets.to_vec();
        self.store_unneeded_frozen()?;
        Ok(dropped)
    }

    /// Asks for the `targets` stages in every chunk that meets the world's bound, replacing the
    /// previous request as [`Runtime::request`] does: how a finite world computes its regions,
    /// region jobs and location tables before play, which it then keeps.
    ///
    /// # Errors
    /// [`StageError::Unbounded`] if the pack has no bound, and [`StageError::UnknownStage`] as
    /// [`Runtime::request`].
    pub fn request_bound(
        &mut self,
        targets: &[&str],
    ) -> Result<Vec<(String, ChunkCoord)>, StageError> {
        let focus: Vec<FocusPoint> = self
            .bound_chunks()?
            .into_iter()
            .map(|chunk| FocusPoint::new(chunk, 0))
            .collect();
        self.request(&focus, targets)
    }

    /// Every chunk of the lattice any column of the pack's bound lies in, row by row from its
    /// lowest corner: the chunks a finite world is made of.
    ///
    /// # Errors
    /// [`StageError::Unbounded`] if the pack has no bound.
    pub fn bound_chunks(&self) -> Result<Vec<ChunkCoord>, StageError> {
        let bound = *self.pack.bound.as_ref().ok_or(StageError::Unbounded)?;
        let (low, high) = bound.extent();
        let [sx, sy] = self.size.map(|size| size as f32);
        let chunk = |at: f32, side: f32| (at / side).floor() as i32;
        Ok((chunk(low[1], sy)..=chunk(high[1], sy))
            .flat_map(|y| (chunk(low[0], sx)..=chunk(high[0], sx)).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let min = [x as f32 * sx, y as f32 * sy];
                bound.meets(min, [min[0] + sx, min[1] + sy])
            })
            .map(|(x, y)| ChunkCoord::new(x, y, 0))
            .collect())
    }

    /// Whether any column of `chunk` of stage `index` lies inside the world's bound; every chunk
    /// does without one.
    fn within_bound(&self, index: usize, chunk: ChunkCoord) -> bool {
        let Some(bound) = &self.pack.bound else {
            return true;
        };
        let scale = self.pack.stages[index].scale as f32;
        let [sx, sy] = self.size.map(|size| size as f32 * scale);
        let min = [chunk.x as f32 * sx, chunk.y as f32 * sy];
        bound.meets(min, [min[0] + sx, min[1] + sy])
    }

    /// Generates everything the request needs that is missing, inputs first and nearest first,
    /// and returns what it generated as (stage, chunk).
    ///
    /// # Errors
    /// A [`StageError`] from a stage, which is a bug in that stage.
    pub fn run_until_idle(&mut self) -> Result<Vec<(String, ChunkCoord)>, StageError> {
        let mut generated = self.step(usize::MAX)?;
        // Every other stage is generated; what is left waits for towns.
        while !self.solving.is_empty() {
            self.receive_towns(Duration::MAX)?;
            generated.extend(self.step(usize::MAX)?);
        }
        Ok(generated)
    }

    /// A digest of what decides the products this runtime generates: the pack, the seed, the
    /// chunks' columns, the facts, the edits, the parameters, the noises, the focused rows and the
    /// paintings. A world run keeps it with each chunk and generates a chunk again whose digest
    /// differs. The towns' rule sets and region jobs a game gives in code are not in it.
    pub(crate) fn content_digest(&self) -> u64 {
        let paintings =
            self.paintings
                .iter()
                .fold(0xCBF2_9CE4_8422_2325, |hash, (name, painting)| {
                    let hash = super::codec::fnv(hash, name.as_bytes());
                    let hash = super::codec::fnv(hash, &painting.width.to_le_bytes());
                    let hash = super::codec::fnv(hash, &painting.height.to_le_bytes());
                    painting
                        .pixels
                        .iter()
                        .fold(hash, |hash, pixel| super::codec::fnv(hash, pixel))
                });
        super::pack::digest(&format!(
            "{} {} {:?} {} {} {:?} {} {:?} {paintings}",
            self.pack.digest(),
            self.seed,
            self.size,
            self.facts.as_ref().map_or(0, Facts::digest),
            self.log.to_ron(),
            self.params,
            ron::to_string(&self.noises).expect("noises are plain data"),
            self.focused,
        ))
    }

    /// Whether everything the request needs is generated.
    #[must_use]
    pub fn is_idle(&self) -> bool {
        // A queue holds every needed chunk still missing, and a stage's generated chunks leave it,
        // so it is far shorter than the needed set a worker would otherwise scan every step.
        let held = |index: usize, chunk: &ChunkCoord| self.products.contains_key(&(index, *chunk));
        match &self.queued {
            Some(queued) => queued
                .iter()
                .all(|(&index, chunks)| chunks.iter().all(|chunk| held(index, chunk))),
            None => self
                .needed
                .iter()
                .all(|(&index, chunks)| chunks.iter().all(|chunk| held(index, chunk))),
        }
    }

    /// Generates at most `budget` of the missing products, stage by stage with inputs first and
    /// each stage's chunks nearest first, and returns them as (stage, chunk). A worker calls this
    /// between looking for new requests.
    ///
    /// # Errors
    /// A [`StageError`] from a stage, which is a bug in that stage.
    pub fn step(&mut self, budget: usize) -> Result<Vec<(String, ChunkCoord)>, StageError> {
        self.receive_towns(Duration::ZERO)?;
        let mut queued = match self.queued.take() {
            Some(queued) => queued,
            None => self.queue_missing(),
        };
        let mut generated = Vec::new();
        // A stage reading a Wfc stage waits until the planes it reads are back from the town
        // thread; without one, every input is generated before its readers.
        let waits_on_planes = self
            .pack
            .stages
            .iter()
            .any(|stage| matches!(stage.kind, StageKind::Wfc { .. }));
        for &index in &self.pack.order.clone() {
            if generated.len() >= budget {
                break;
            }
            let Some(queue) = queued.get_mut(&index) else {
                continue;
            };
            // From the nearest down, past the chunks that wait for their towns, which stay queued.
            // What generating a chunk needs done first, and a frozen chunk's product, are done
            // here one at a time; the products are then generated together.
            let mut batch: Vec<Pending> = Vec::new();
            let mut at = queue.len();
            while at > 0 && generated.len() + batch.len() < budget {
                at -= 1;
                let chunk = queue[at];
                if self.products.contains_key(&(index, chunk)) {
                    queue.remove(at);
                    // Every chunk batched so far lies above `at` in the queue.
                    for pending in &mut batch {
                        pending.at -= 1;
                    }
                    continue;
                }
                let started = Instant::now();
                let frozen = if self.pack.stages[index].persist == Persist::Frozen {
                    self.frozen_product(index, chunk)?
                } else {
                    None
                };
                if frozen.is_none() {
                    if waits_on_planes && !self.inputs_held(index, chunk) {
                        continue;
                    }
                    self.request_town_of(index, chunk)?;
                    self.request_plane_of(index, chunk)?;
                    if self.waits_for_town(index, chunk) {
                        continue;
                    }
                    self.assemble_of(index, chunk)?;
                    self.run_region_of(index, chunk)?;
                    self.place_locations_of(index, chunk)?;
                    self.plan_cave_of(index, chunk)?;
                }
                batch.push(Pending {
                    at,
                    chunk,
                    frozen,
                    ms: started.elapsed().as_secs_f64() * 1000.0,
                });
            }
            self.fill_region_fields(index, &mut batch)?;
            let mut made = self.generate_all(index, &batch).into_iter();
            for pending in &batch {
                let (product, ms) = if let Some(frozen) = &pending.frozen {
                    (Product::clone(frozen), 0.0)
                } else {
                    let (product, ms) =
                        made.next().expect("a product for every chunk not frozen")?;
                    if self.pack.stages[index].persist == Persist::Frozen {
                        self.frozen
                            .insert((index, pending.chunk), Arc::new(product.clone()));
                    }
                    (product, ms)
                };
                let product = self.edited(index, product);
                let ms = pending.ms + ms;
                let timing = &mut self.timings[index];
                timing.products += 1;
                timing.ms += ms;
                timing.slowest_ms = timing.slowest_ms.max(ms);
                self.products
                    .insert((index, pending.chunk), Arc::new(product));
                generated.push((self.pack.stages[index].name.clone(), pending.chunk));
            }
            // Nearest first is lowest last, so each removal leaves the positions still to go.
            for pending in &batch {
                queue.remove(pending.at);
            }
        }
        self.queued = Some(queued);
        Ok(generated)
    }

    /// The products of stage `index` at the chunks of `batch` that are not frozen, in the batch's
    /// order, each with the milliseconds it took, generated on up to [`Runtime::with_threads`]
    /// threads at once. A product is a function of what the runtime holds, so the threads change
    /// when each is done and never what it is.
    fn generate_all(&self, index: usize, batch: &[Pending]) -> Vec<Generated> {
        let chunks: Vec<ChunkCoord> = batch
            .iter()
            .filter(|pending| pending.frozen.is_none())
            .map(|pending| pending.chunk)
            .collect();
        let timed = |chunk: ChunkCoord| {
            let started = Instant::now();
            self.generate(index, chunk)
                .map(|product| (product, started.elapsed().as_secs_f64() * 1000.0))
        };
        // Starting a thread costs some tens of microseconds, more than most products take, so a
        // stage's chunks are shared out only when, by what its products have cost so far, they
        // come to more than a few milliseconds. A stage that has made none yet is timed on its
        // first chunk alone, so a first batch of costly products is shared out too.
        let timing = &self.timings[index];
        let mut generated: Vec<Generated> = Vec::with_capacity(chunks.len());
        let (each_ms, rest) = match (timing.products, chunks.split_first()) {
            (0, Some((&first, rest))) => {
                let first = timed(first);
                let each_ms = first.as_ref().map_or(0.0, |&(_, ms)| ms);
                generated.push(first);
                (each_ms, rest)
            }
            _ => (timing.ms / timing.products.max(1) as f64, &chunks[..]),
        };
        let threads = if each_ms * (rest.len() as f64) < PARALLEL_MS {
            1
        } else {
            self.threads.get().min(rest.len())
        };
        generated.extend(map_on_threads(threads, rest, |&chunk| timed(chunk)));
        generated
    }

    /// Each stage's needed chunks that are not generated yet, farthest from the focus first, so
    /// the nearest is last.
    fn queue_missing(&self) -> BTreeMap<usize, Vec<ChunkCoord>> {
        self.needed
            .iter()
            .map(|(&index, chunks)| {
                let scale = self.pack.stages[index].scale as i32;
                let mut missing: Vec<ChunkCoord> = chunks
                    .iter()
                    .copied()
                    .filter(|chunk| !self.products.contains_key(&(index, *chunk)))
                    .collect();
                // Cached: the key is a minimum over every focus point, and a world run's block has
                // thousands of them over millions of chunks.
                missing.sort_by_cached_key(|chunk| {
                    // Focus points are in the WFC lattice's chunks, so a coarse chunk is measured
                    // from its first one.
                    let first = ChunkCoord::new(chunk.x * scale, chunk.y * scale, 0);
                    let distance = self
                        .focus
                        .iter()
                        .map(|focus| focus.distance(first))
                        .min()
                        .unwrap_or(u32::MAX);
                    std::cmp::Reverse((distance, *chunk))
                });
                (index, missing)
            })
            .collect()
    }

    /// What each stage has cost since the runtime was made, in the order the pack lists them.
    #[must_use]
    pub fn timings(&self) -> Vec<(String, StageTiming)> {
        self.pack
            .stages
            .iter()
            .zip(&self.timings)
            .map(|(stage, timing)| (stage.name.clone(), *timing))
            .collect()
    }

    /// What `stage` holds for `chunk`, if it has been generated and is still needed.
    #[must_use]
    pub fn product(&self, stage: &str, chunk: ChunkCoord) -> Option<&Product> {
        self.shared(stage, chunk).map(Arc::as_ref)
    }

    /// A 64-bit hash of the product `stage` holds for `chunk`, over its every bit, if the chunk is
    /// generated: the same on every machine given the same seed, pack and edits, whatever order the
    /// chunks were generated in, so peers compare it to confirm they agree
    /// (docs/reference/packs.md, "Hashes").
    #[must_use]
    pub fn product_hash(&self, stage: &str, chunk: ChunkCoord) -> Option<u64> {
        self.product(stage, chunk).map(super::codec::hash)
    }

    /// A 64-bit hash of what `chunk` holds of each of `stages`, in that order, once it holds every
    /// one of them: [`Runtime::product_hash`] for a whole chunk.
    #[must_use]
    pub fn chunk_hash(&self, chunk: ChunkCoord, stages: &[&str]) -> Option<u64> {
        super::codec::chunk_hash(stages, |stage| self.product_hash(stage, chunk))
    }

    /// The same product, shared, so a worker can hand it to another thread without a copy.
    pub(crate) fn shared(&self, stage: &str, chunk: ChunkCoord) -> Option<&Arc<Product>> {
        let index = self.pack.index(stage)?;
        self.products.get(&(index, chunk))
    }

    /// The volume `stage` holds for `chunk`, if it is a Volume stage and the chunk is generated.
    #[must_use]
    pub fn volume(&self, stage: &str, chunk: ChunkCoord) -> Option<&Volume> {
        match self.product(stage, chunk)? {
            Product::Volume(volume) => Some(volume),
            Product::Field(_)
            | Product::Sites(_)
            | Product::Tiles(_)
            | Product::Points(_)
            | Product::Categories(_)
            | Product::Curves(_)
            | Product::Stamps(_) => None,
        }
    }

    /// The field `stage` holds for `chunk`, if it is a field stage and the chunk is generated.
    #[must_use]
    pub fn field(&self, stage: &str, chunk: ChunkCoord) -> Option<&Field> {
        match self.product(stage, chunk)? {
            Product::Field(field) => Some(field),
            Product::Sites(_)
            | Product::Tiles(_)
            | Product::Points(_)
            | Product::Categories(_)
            | Product::Curves(_)
            | Product::Volume(_)
            | Product::Stamps(_) => None,
        }
    }

    /// The categories `stage` holds for `chunk`, if it is a Rules stage and the chunk is
    /// generated.
    #[must_use]
    pub fn categories(&self, stage: &str, chunk: ChunkCoord) -> Option<&Categories> {
        match self.product(stage, chunk)? {
            Product::Categories(categories) => Some(categories),
            Product::Field(_)
            | Product::Sites(_)
            | Product::Tiles(_)
            | Product::Points(_)
            | Product::Curves(_)
            | Product::Volume(_)
            | Product::Stamps(_) => None,
        }
    }

    /// A stage's value at a point in WFC cells without generating any chunk: a field's value, or a
    /// category's index, at the column of the stage the point lies in. It equals what the chunk
    /// holding that column would hold. Only Field, Rules, Nearest, Painted, Wang, Blur, Delta, Horizon,
    /// Erode and Area stages, and Lakes, Droplets, Talus, Uplift, Glacier, Connected and Passages stages, whose
    /// inputs are too can be sampled; the pack's other kinds need neighbouring chunks. A Lakes,
    /// Droplets, Talus, Uplift, Glacier, Connected or Passages stage is computed over the whole region a sample
    /// lies in, once, from samples of its input. A runtime made only to sample
    /// never holds a product, so a game can keep one on any thread.
    ///
    /// # Errors
    /// [`StageError::UnknownStage`] for a stage the pack does not name, and
    /// [`StageError::NotSampled`] for a stage that is, or reads, one of the other kinds.
    pub fn sample(&self, stage: &str, at: [f32; 2]) -> Result<f32, StageError> {
        let index = self
            .pack
            .index(stage)
            .ok_or_else(|| StageError::UnknownStage(stage.to_owned()))?;
        let scale = self.pack.stages[index].scale as f32;
        let column = [
            (at[0] / scale).floor() as i64,
            (at[1] / scale).floor() as i64,
        ];
        self.sample_column(index, column, &Sampled::default())
    }

    /// The site of Sites stage `stage` nearest `at`, in cells on the lattice's plane, found without
    /// generating a chunk: a site's region, size and place are a hash of the world's seed and its
    /// region, and its levelled height is sampled as [`Runtime::sample`] samples. Distance is to
    /// the site's footprint, so a site `at` stands on is at no distance; of equally near sites the
    /// first found wins, searching rings of regions outward, each row by row. Regions up to
    /// `within` regions from `at`'s own are searched,
    /// and `None` is returned if none of them holds a site.
    ///
    /// # Errors
    /// [`StageError::UnknownStage`] and [`StageError::NotLocated`] for a stage that is not a
    /// Sites stage, and what sampling its height field can fail with.
    pub fn locate(
        &self,
        stage: &str,
        at: [f32; 2],
        within: u32,
    ) -> Result<Option<Site>, StageError> {
        let index = self
            .pack
            .index(stage)
            .ok_or_else(|| StageError::UnknownStage(stage.to_owned()))?;
        let StageKind::Sites {
            height,
            region,
            size,
            chance,
        } = &self.pack.stages[index].kind
        else {
            return Err(StageError::NotLocated(stage.to_owned()));
        };
        let salt = self.pack.stages[index].salt;
        let [sx, sy] = [self.size[0] as f32, self.size[1] as f32];
        let side = [*region as f32 * sx, *region as f32 * sy];
        let home = (
            (at[0] / side[0]).floor() as i32,
            (at[1] / side[1]).floor() as i32,
        );
        // How far `at` is from a site's footprint, whose chunks run from `min` up to `max`.
        let distance = |site: &Site| {
            let away = |low: f32, high: f32, x: f32| (low - x).max(x - high).max(0.0);
            let dx = away(site.min.0 as f32 * sx, site.max.0 as f32 * sx, at[0]);
            let dy = away(site.min.1 as f32 * sy, site.max.1 as f32 * sy, at[1]);
            libm::hypotf(dx, dy)
        };
        let height_index = self.pack.index(height).expect("linked when loaded");
        let memo = Sampled::default();
        let mut best: Option<(f32, Site)> = None;
        for ring in 0..=within as i32 {
            // Every site of a ring's regions is at least this far from `at`, which lies in the
            // ring's middle region.
            let nearest_possible = (ring - 1).max(0) as f32 * side[0].min(side[1]);
            if best
                .as_ref()
                .is_some_and(|(distance, _)| *distance < nearest_possible)
            {
                break;
            }
            for y in home.1 - ring..=home.1 + ring {
                for x in home.0 - ring..=home.0 + ring {
                    if (x - home.0).abs().max((y - home.1).abs()) != ring {
                        continue;
                    }
                    let site = self.site(salt, (x, y), *region, *size, *chance, |x, y| {
                        self.sample_column(height_index, [x, y], &memo)
                    })?;
                    if let Some(site) = site {
                        let found = distance(&site);
                        if best.as_ref().is_none_or(|(known, _)| found < *known) {
                            best = Some((found, site));
                        }
                    }
                }
            }
        }
        Ok(best.map(|(_, site)| site))
    }

    /// A stage's values over `size` of its own columns from `min`, row by row with x fastest,
    /// sampled as [`Runtime::sample`] samples them: a world map, one value per column of a coarse
    /// stage, for a game to read before play.
    ///
    /// # Errors
    /// As [`Runtime::sample`].
    pub fn atlas(
        &self,
        stage: &str,
        min: [i64; 2],
        size: [u32; 2],
    ) -> Result<Vec<f32>, StageError> {
        let index = self
            .pack
            .index(stage)
            .ok_or_else(|| StageError::UnknownStage(stage.to_owned()))?;
        let memo = Sampled::default();
        let stage = &self.pack.stages[index];
        // A stage over a square of its input reads the input once over the area and the radius,
        // not once per column of every square: the same sums in the same order, without a search
        // by name and column for each of them.
        let window = match &stage.kind {
            StageKind::Blur { input, radius } | StageKind::Delta { input, radius } => {
                let r = i64::from(*radius);
                let read = self.sampled_read(stage, &memo);
                let side = [i64::from(size[0]) + 2 * r, i64::from(size[1]) + 2 * r];
                Some(InputWindow::over(
                    input,
                    [min[0] - r, min[1] - r],
                    side,
                    &read,
                )?)
            }
            _ => None,
        };
        if let StageKind::Field(expr) = &stage.kind {
            return self.field_atlas(index, expr, min, size, &memo);
        }
        let mut values = Vec::with_capacity((size[0] * size[1]) as usize);
        for y in 0..i64::from(size[1]) {
            for x in 0..i64::from(size[0]) {
                let column = [min[0] + x, min[1] + y];
                values.push(match (&stage.kind, &window) {
                    (StageKind::Blur { radius, .. }, Some(window)) => {
                        blur(*radius, column, |x, y| Ok(window.within(x, y)))?
                            + self.raised_by(index, column)
                    }
                    (StageKind::Delta { radius, .. }, Some(window)) => {
                        delta(*radius, column, |x, y| Ok(window.within(x, y)))?
                            + self.raised_by(index, column)
                    }
                    _ => self.sample_column(index, column, &memo)?,
                });
            }
        }
        Ok(values)
    }

    /// An atlas of stage `index`, a Field of `expr`, as `sample_column` gives each column, in tiles
    /// of `ATLAS_TILE` columns a side, each with the terms of a wide Max that cannot win in it
    /// pruned.
    fn field_atlas(
        &self,
        index: usize,
        expr: &Expr,
        min: [i64; 2],
        size: [u32; 2],
        memo: &Sampled,
    ) -> Result<Vec<f32>, StageError> {
        let stage = &self.pack.stages[index];
        let read = self.sampled_read(stage, memo);
        let [width, depth] = [i64::from(size[0]), i64::from(size[1])];
        let mut values = vec![0.0; (size[0] * size[1]) as usize];
        for tile_y in (0..depth).step_by(ATLAS_TILE) {
            for tile_x in (0..width).step_by(ATLAS_TILE) {
                let last = [
                    (tile_x + ATLAS_TILE as i64).min(width) - 1,
                    (tile_y + ATLAS_TILE as i64).min(depth) - 1,
                ];
                let tile = pruned_over(
                    expr,
                    [min[0] + tile_x, min[1] + tile_y],
                    [min[0] + last[0], min[1] + last[1]],
                    stage.scale,
                );
                let tile = tile.as_ref().unwrap_or(expr);
                for y in tile_y..=last[1] {
                    for x in tile_x..=last[0] {
                        let column = [min[0] + x, min[1] + y];
                        values[(y * width + x) as usize] =
                            evaluate(tile, &self.place(index, column, &read))?
                                + self.raised_by(index, column);
                    }
                }
            }
        }
        Ok(values)
    }

    /// How much the player has raised stage `index`'s `column`.
    fn raised_by(&self, index: usize, column: [i64; 2]) -> f32 {
        self.edits
            .raised
            .get(&(index, (column[0], column[1])))
            .copied()
            .unwrap_or(0.0)
    }

    /// How `stage` reads its inputs when sampled: each input's value at one of `stage`'s columns, by
    /// its name ([`Self::sampled_input`]).
    fn sampled_read<'a>(
        &'a self,
        stage: &'a Stage,
        memo: &'a Sampled,
    ) -> impl Fn(&str, i64, i64) -> Result<f32, StageError> + 'a {
        move |name: &str, x: i64, y: i64| self.sampled_input(stage, name, memo)(x, y)
    }

    /// How `stage` reads its input `name` when sampled: the input's value at one of `stage`'s
    /// columns, brought to `stage`'s scale, each column computed and brought once for `memo`.
    fn sampled_input<'a>(
        &'a self,
        stage: &'a Stage,
        name: &str,
        memo: &'a Sampled,
    ) -> impl Fn(i64, i64) -> Result<f32, StageError> + 'a {
        let input = self.pack.index(name).expect("linked when loaded");
        let ratio = self.pack.stages[input].scale / stage.scale;
        let categorical = self.pack.stages[input].kind.output() == Output::Categories;
        move |x: i64, y: i64| {
            if ratio == 1 {
                return self.sample_column(input, [x, y], memo);
            }
            let key = (input, ratio, [x, y]);
            if let Some(&value) = memo.brought.borrow().get(&key) {
                return Ok(value);
            }
            let value = between(ratio, categorical, x, y, |x, y| {
                self.sample_column(input, [x, y], memo)
            })?;
            memo.brought.borrow_mut().insert(key, value);
            Ok(value)
        }
    }

    /// Stage `index`'s value at one of its columns, from its inputs' values sampled the same way,
    /// each column computed once per call.
    fn sample_column(
        &self,
        index: usize,
        column: [i64; 2],
        memo: &Sampled,
    ) -> Result<f32, StageError> {
        if let Some(&value) = memo.columns.borrow().get(&(index, column)) {
            return Ok(value);
        }
        let stage = &self.pack.stages[index];
        let read = self.sampled_read(stage, memo);
        let value = match &stage.kind {
            StageKind::Field(expr) => evaluate(expr, &self.place(index, column, &read))?,
            StageKind::Volume { .. }
            | StageKind::Carve { .. }
            | StageKind::Top { .. }
            | StageKind::Embed { .. }
            | StageKind::Aquifer { .. }
            | StageKind::Cave { .. }
            | StageKind::Tunnels { .. }
            | StageKind::Deposit { .. }
            | StageKind::Spawn { .. }
            | StageKind::Sites { .. }
            | StageKind::TableSites { .. }
            | StageKind::Locations { .. }
            | StageKind::TableCurves { .. }
            | StageKind::Apply { .. }
            | StageKind::Flatten { .. }
            | StageKind::Solve { .. }
            | StageKind::Scatter { .. }
            | StageKind::Assemble { .. }
            | StageKind::Region { .. }
            | StageKind::Rivers { .. }
            | StageKind::Network { .. }
            | StageKind::Wfc { .. } => {
                return Err(StageError::NotSampled(stage.name.clone()));
            }
            StageKind::Rules { .. }
            | StageKind::Nearest { .. }
            | StageKind::Painted { .. }
            | StageKind::Wang { .. } => f32::from(self.categorise(index, column, &read)?),
            StageKind::Blur { input, radius } => {
                blur(*radius, column, self.sampled_input(stage, input, memo))?
            }
            StageKind::Delta { input, radius } => {
                delta(*radius, column, self.sampled_input(stage, input, memo))?
            }
            StageKind::Horizon {
                input,
                reach,
                directions,
            } => horizon(input, *reach, *directions, stage.scale, column, &read)?,
            StageKind::Erode { input, .. } => eroded(
                self.seed,
                stage,
                column,
                self.sampled_input(stage, input, memo),
            )?,
            StageKind::Area { input, distance } => {
                f32::from(area(input, *distance, column, &read)?)
            }
            StageKind::Lakes { .. }
            | StageKind::Droplets { .. }
            | StageKind::Talus { .. }
            | StageKind::Glacier { .. }
            | StageKind::Uplift { .. }
            | StageKind::Connected { .. }
            | StageKind::Passages { .. } => {
                let size = stage.kind.field_region().expect("a region field stage");
                let [sx, sy] = [i64::from(self.size[0]), i64::from(self.size[1])];
                let side = [i64::from(size) * sx, i64::from(size) * sy];
                let region = (
                    column[0].div_euclid(side[0]) as i32,
                    column[1].div_euclid(side[1]) as i32,
                );
                let field = self.sampled_region_field(index, region)?;
                field[(column[1].rem_euclid(side[1]) * side[0] + column[0].rem_euclid(side[0]))
                    as usize]
            }
        };
        // A sample is what the chunk holds, raises included.
        let value = value + self.raised_by(index, column);
        memo.columns.borrow_mut().insert((index, column), value);
        Ok(value)
    }

    /// The sounds the terrain makes in `chunk` ([`crate::stages::PackFile::ambience`]), in an
    /// engine's world space with cells `cell_size`: emitters along the rivers, spaced by their
    /// radius and as loud as their flow ([`crate::ambience::river_emitters`]), and at the lakes'
    /// shores ([`crate::ambience::shore_emitters`]). Empty for a pack that declares none.
    ///
    /// Returns `None` until what they read has arrived: the curves of `chunk`, and the fields of
    /// `chunk` and of the chunks around it.
    #[must_use]
    pub fn ambience(&self, chunk: ChunkCoord, cell_size: [f32; 3]) -> Option<Vec<Emitter>> {
        chunk_ambience(
            self.pack.ambience(),
            chunk,
            self.size,
            |stage, at| self.curves(stage, at),
            |stage, at| self.field(stage, at),
            cell_size,
        )
    }

    /// Why each attempt at `region` of `stage`, a Region stage, was rejected before one was
    /// accepted, in the order they were made: empty if the first was, `None` if the region is not
    /// computed. A region is kept, and its log with it, while a chunk of it is needed, or for good in
    /// a bounded world.
    #[must_use]
    pub fn region_log(&self, stage: &str, region: (i32, i32)) -> Option<&[String]> {
        let index = self.pack.index(stage)?;
        self.regions
            .get(&(index, region))
            .map(|computed| computed.rejected.as_slice())
    }

    /// The curves `stage` holds for `chunk`: those of its region that pass through it, if it is a
    /// Region stage and the chunk is generated.
    #[must_use]
    pub fn curves(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Curve]> {
        match self.product(stage, chunk)? {
            Product::Curves(curves) => Some(curves),
            Product::Field(_)
            | Product::Categories(_)
            | Product::Sites(_)
            | Product::Tiles(_)
            | Product::Points(_)
            | Product::Volume(_)
            | Product::Stamps(_) => None,
        }
    }

    /// The pieces `stage` placed whose footprint overlaps `chunk`, if it is an Assemble stage and
    /// the chunk is generated.
    #[must_use]
    pub fn stamps(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Stamp]> {
        match self.product(stage, chunk)? {
            Product::Stamps(stamps) => Some(stamps),
            Product::Field(_)
            | Product::Volume(_)
            | Product::Categories(_)
            | Product::Sites(_)
            | Product::Tiles(_)
            | Product::Points(_)
            | Product::Curves(_) => None,
        }
    }

    /// The sites `stage` holds for `chunk`, if it is a sites stage and the chunk is generated.
    #[must_use]
    pub fn sites(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Site]> {
        match self.product(stage, chunk)? {
            Product::Sites(sites) => Some(sites),
            Product::Field(_)
            | Product::Tiles(_)
            | Product::Points(_)
            | Product::Categories(_)
            | Product::Curves(_)
            | Product::Volume(_)
            | Product::Stamps(_) => None,
        }
    }

    /// The town chunk `stage` holds for `chunk`: `None` if it is not a Solve stage, the chunk is
    /// not generated, or it lies outside every site.
    #[must_use]
    pub fn tiles(&self, stage: &str, chunk: ChunkCoord) -> Option<&TownChunk> {
        match self.product(stage, chunk)? {
            Product::Tiles(town) => town.as_ref(),
            Product::Field(_)
            | Product::Sites(_)
            | Product::Points(_)
            | Product::Categories(_)
            | Product::Curves(_)
            | Product::Volume(_)
            | Product::Stamps(_) => None,
        }
    }

    /// The points `stage` placed in `chunk`, if it is a Scatter stage and the chunk is generated.
    #[must_use]
    pub fn points(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Point]> {
        match self.product(stage, chunk)? {
            Product::Points(points) => Some(points),
            Product::Field(_)
            | Product::Sites(_)
            | Product::Tiles(_)
            | Product::Categories(_)
            | Product::Curves(_)
            | Product::Volume(_)
            | Product::Stamps(_) => None,
        }
    }

    /// The site of a Solve stage's chunk, if the chunk lies in one.
    fn site_of(&self, index: usize, chunk: ChunkCoord) -> Option<Site> {
        let (sites, reach) = self.pack.stages[index].inputs[0];
        self.inputs_within(index, chunk, sites, reach.cells(self.size))
            .find(|&(at, _)| at == chunk)
            .and_then(|(_, product)| product.sites().first().cloned())
    }

    /// Computes the region of Region stage `index` that `chunk` lies in, if it is not computed yet:
    /// the job's attempts in turn until one is accepted or the budget is spent.
    fn run_region_of(&mut self, index: usize, chunk: ChunkCoord) -> Result<(), StageError> {
        let stage = &self.pack.stages[index];
        let rivers;
        let paths;
        let (job, size, halo, budget): (&dyn RegionJob, &u32, &u32, &u32) = match &stage.kind {
            StageKind::Region {
                job,
                region,
                halo,
                budget,
                ..
            } => {
                let job = self
                    .region_jobs
                    .get(job)
                    .ok_or_else(|| StageError::NoRegionJob(stage.name.clone()))?;
                (job.as_ref(), region, halo, budget)
            }
            StageKind::Rivers {
                height,
                region,
                sources,
                width,
                step,
                through_lakes,
            } => {
                rivers = DownhillRivers {
                    height,
                    sources: *sources,
                    sea: self
                        .pack
                        .water()
                        .expect("a pack with rivers declares water")
                        .level,
                    lakes: self
                        .pack
                        .water()
                        .and_then(|water| water.lakes.as_deref())
                        .filter(|_| !*through_lakes)
                        .map(|lakes| {
                            let Some(StageKind::Lakes { height, .. }) = self.pack.kind(lakes)
                            else {
                                unreachable!(
                                    "the pack's water names a Lakes stage, checked when loaded"
                                )
                            };
                            (lakes, height.as_str())
                        }),
                    width: *width,
                    step: *step,
                };
                (&rivers, region, &0, &1)
            }
            StageKind::Network {
                height,
                region,
                width,
                climb,
                dry,
                ..
            } => {
                paths = SitePaths {
                    height,
                    width: *width,
                    climb: *climb,
                    dry: *dry,
                };
                (&paths, region, &0, &1)
            }
            _ => return Ok(()),
        };
        let region = region_of(chunk, *size);
        if self.regions.contains_key(&(index, region)) {
            return Ok(());
        }
        let [sx, sy] = [i64::from(self.size[0]), i64::from(self.size[1])];
        let (size, halo) = (i64::from(*size), i64::from(*halo));
        // The region and its halo, in the stage's own columns.
        let min = [
            (i64::from(region.0) * size - halo) * sx,
            (i64::from(region.1) * size - halo) * sy,
        ];
        let max = [
            (i64::from(region.0) * size + size + halo) * sx - 1,
            (i64::from(region.1) * size + size + halo) * sy - 1,
        ];
        let fields =
            |&&(input, _): &&(usize, Reach)| self.pack.stages[input].kind.output() == Output::Field;
        let views = stage
            .inputs
            .iter()
            .filter(fields)
            .map(|&(input, reach)| {
                // An input read a few cells beyond the region and its halo is viewed that far.
                let cells = match reach {
                    Reach::Region { cells, .. } => i64::from(cells),
                    _ => 0,
                };
                let (min, max) = (
                    [min[0] - cells, min[1] - cells],
                    [max[0] + cells, max[1] + cells],
                );
                let view = self.view_over(index, input, (min, max), (halo * sx + cells) as u32);
                (self.pack.stages[input].name.as_str(), view)
            })
            .collect();
        // A Network stage's sites: those whose centre lies in the region, once each.
        let mut sites: BTreeMap<SiteId, Site> = BTreeMap::new();
        for &(input, _) in &stage.inputs {
            if self.pack.stages[input].kind.output() != Output::Sites {
                continue;
            }
            for y in 0..size {
                for x in 0..size {
                    let at = ChunkCoord::new(
                        (i64::from(region.0) * size + x) as i32,
                        (i64::from(region.1) * size + y) as i32,
                        0,
                    );
                    let product = self
                        .products
                        .get(&(input, at))
                        .expect("a region job's inputs are generated over its region first");
                    for site in product.sites() {
                        sites.insert(site.id.clone(), site.clone());
                    }
                }
            }
        }
        let inside = |site: &Site| {
            let centre = |low: i32, high: i32| (i64::from(low) + i64::from(high)).div_euclid(2);
            region_of(
                ChunkCoord::new(
                    centre(site.min.0, site.max.0) as i32,
                    centre(site.min.1, site.max.1) as i32,
                    0,
                ),
                size as u32,
            ) == region
        };
        let mut input = RegionInput {
            region,
            size: size as u32,
            chunk: self.size,
            retry: 0,
            world: (self.seed as u32) ^ ((self.seed >> 32) as u32),
            salt: stage.salt,
            views,
            sites: sites.into_values().filter(|site| inside(site)).collect(),
        };
        let mut log = Vec::new();
        for retry in 0..*budget {
            input.retry = retry;
            match job.run(&input)? {
                Attempt::Accepted(curves) => {
                    // The job is the game's code, so its curves are checked once here rather than
                    // trusted by every stage that draws them.
                    for curve in &curves {
                        let finite = curve
                            .points
                            .iter()
                            .flatten()
                            .chain(&curve.values)
                            .chain(&curve.heights)
                            .all(|value| value.is_finite());
                        let message = if curve.values.len() != curve.points.len() {
                            format!(
                                "it has {} values for {} points",
                                curve.values.len(),
                                curve.points.len()
                            )
                        } else if !curve.heights.is_empty()
                            && curve.heights.len() != curve.points.len()
                        {
                            format!(
                                "it has {} heights for {} points",
                                curve.heights.len(),
                                curve.points.len()
                            )
                        } else if !finite {
                            "its points, values and heights are not all finite".to_owned()
                        } else {
                            continue;
                        };
                        return Err(StageError::Curve {
                            stage: stage.name.clone(),
                            curve: curve.id.clone(),
                            message,
                        });
                    }
                    self.regions.insert(
                        (index, region),
                        ComputedRegion {
                            curves: Arc::from(curves),
                            rejected: log,
                        },
                    );
                    return Ok(());
                }
                Attempt::Rejected(reason) => log.push(reason),
            }
        }
        Err(StageError::RegionRejected {
            stage: stage.name.clone(),
            region,
            log,
        })
    }

    /// Computes the fields of the regions the chunks of `batch` lie in for a stage computed a region
    /// at a time, stage `index`, that are not computed yet: a Lakes stage's water, or a Droplets
    /// stage's worn ground. Regions never read each other, so they are computed on up to
    /// [`Runtime::with_threads`] threads at once. Each one's time goes to its first chunk.
    fn fill_region_fields(
        &mut self,
        index: usize,
        batch: &mut [Pending],
    ) -> Result<(), StageError> {
        let kind = &self.pack.stages[index].kind;
        // A Wfc stage's regions come from the town thread.
        let (Some(size), false) = (kind.field_region(), matches!(kind, StageKind::Wfc { .. }))
        else {
            return Ok(());
        };
        let mut missing: Vec<(usize, (i32, i32))> = Vec::new();
        for (at, pending) in batch.iter().enumerate() {
            let region = region_of(pending.chunk, size);
            if pending.frozen.is_none()
                && !self.region_fields.contains_key(&(index, region))
                && missing.iter().all(|&(_, known)| known != region)
            {
                missing.push((at, region));
            }
        }
        let filled = map_on_threads(self.threads.get(), &missing, |&(_, region)| {
            let started = Instant::now();
            self.fill_region_field(index, region)
                .map(|field| (field, started.elapsed().as_secs_f64() * 1000.0))
        });
        for ((at, region), filled) in missing.into_iter().zip(filled) {
            let (field, ms) = filled?;
            batch[at].ms += ms;
            self.region_fields.insert((index, region), Arc::from(field));
        }
        Ok(())
    }

    /// The field of stage `index` over `region`, from the fields it reads there.
    fn fill_region_field(&self, index: usize, region: (i32, i32)) -> Result<Vec<f32>, StageError> {
        let stage = &self.pack.stages[index];
        let (
            Some(size),
            StageKind::Lakes { height, .. }
            | StageKind::Droplets { height, .. }
            | StageKind::Talus { height, .. }
            | StageKind::Glacier { height, .. }
            | StageKind::Uplift { height, .. }
            | StageKind::Connected { input: height, .. }
            | StageKind::Passages { open: height, .. },
        ) = (stage.kind.field_region(), &stage.kind)
        else {
            unreachable!("only stages computed a region at a time have a region's field");
        };
        let [sx, sy] = [i64::from(self.size[0]), i64::from(self.size[1])];
        let side = i64::from(size);
        let min = [
            i64::from(region.0) * side * sx,
            i64::from(region.1) * side * sy,
        ];
        let (width, depth) = (side * sx, side * sy);
        let over_region = |name: &str| -> Result<Vec<f32>, StageError> {
            let input = self.pack.index(name).expect("linked when loaded");
            let view = self.view_over(
                index,
                input,
                (min, [min[0] + width - 1, min[1] + depth - 1]),
                0,
            );
            let mut values = Vec::with_capacity((width * depth) as usize);
            for y in 0..depth {
                for x in 0..width {
                    values.push(view.get(min[0] + x, min[1] + y)?);
                }
            }
            Ok(values)
        };
        let heights = over_region(height)?;
        let second = stage.kind.second_region_input().map(over_region);
        let second = second.transpose()?;
        Ok(self.region_field(index, region, &heights, second.as_deref()))
    }

    /// The field of stage `index`, computed a region at a time, over `region` from `heights`, its
    /// input's values over the region's columns row by row, and `second`, those of the field it reads
    /// beside it ([`StageKind::second_region_input`]).
    fn region_field(
        &self,
        index: usize,
        region: (i32, i32),
        heights: &[f32],
        second: Option<&[f32]>,
    ) -> Vec<f32> {
        let stage = &self.pack.stages[index];
        let size = stage.kind.field_region().expect("a region field stage");
        let columns = [
            (size * self.size[0]) as usize,
            (size * self.size[1]) as usize,
        ];
        match stage.kind {
            StageKind::Lakes { min_columns, .. } => {
                let sea = self
                    .pack
                    .water()
                    .expect("a pack with lakes declares water")
                    .level;
                lake_surface(heights, columns, sea, min_columns)
            }
            StageKind::Droplets {
                droplets,
                lifetime,
                radius,
                capacity,
                erosion,
                deposition,
                fade,
                gives,
                ..
            } => {
                let settings = Droplets {
                    per_column: droplets,
                    lifetime,
                    radius,
                    capacity,
                    erosion,
                    deposition,
                    fade,
                };
                let world = (self.seed as u32) ^ ((self.seed >> 32) as u32);
                let drained = drain(heights, columns, stage.scale as f32, &settings, |droplet| {
                    region_draw(world, stage.salt, region, droplet)
                });
                match gives {
                    DropletsGive::Height => drained.worn,
                    DropletsGive::Flow => drained.flow,
                }
            }
            StageKind::Talus {
                slope,
                passes,
                rate,
                fade,
                ..
            } => slump(
                heights,
                columns,
                stage.scale as f32,
                &Talus {
                    slope,
                    passes,
                    rate,
                    fade,
                },
            ),
            StageKind::Uplift {
                wear,
                source,
                steps,
                ..
            } => {
                let world = (self.seed as u32) ^ ((self.seed >> 32) as u32);
                let sea = self
                    .pack
                    .water()
                    .map_or(f32::NEG_INFINITY, |water| water.level);
                let settings = Uplift {
                    wear,
                    source,
                    steps,
                };
                raise(
                    heights,
                    columns,
                    stage.scale as f32,
                    sea,
                    &settings,
                    second,
                    |at, step| {
                        // Three hashed words make eight numbers of twelve bits each.
                        let index = step
                            .wrapping_mul(heights.len() as u32)
                            .wrapping_add(at as u32);
                        let [a, b, c] = region_draw(world, stage.salt, region, index);
                        let spare = (a >> 24) << 4 | (b >> 28);
                        let last = ((b >> 24) & 0xF) << 8 | (c >> 24);
                        [a, a >> 12, b, b >> 12, c, c >> 12, spare, last]
                            .map(|bits| f64::from(bits & 0xFFF) / 4095.0)
                    },
                )
            }
            StageKind::Glacier {
                metres,
                snowline,
                depth,
                width,
                fade,
                ..
            } => glaciate(
                heights,
                columns,
                stage.scale as f32,
                &Glacier {
                    metres,
                    snowline,
                    depth,
                    width,
                    fade,
                },
            ),
            // A category's index is a small whole number, read as a field's value.
            StageKind::Connected { .. } => connected(
                &heights
                    .iter()
                    .map(|&category| category as u8)
                    .collect::<Vec<u8>>(),
                columns,
            ),
            StageKind::Passages { above, .. } => {
                // A stair is dug to as a crossing is, then marked.
                let stairs = self.stairs(index, region);
                let mut crossings = self.crossings(index, region);
                crossings.extend(stairs.iter().map(|&(column, _)| column));
                let mut field = passages(heights, columns, above, &crossings);
                for (column, value) in stairs {
                    field[column] = value;
                }
                field
            }
            _ => unreachable!(
                "only Lakes, Droplets, Talus, Uplift, Glacier, Connected and Passages stages compute a region's field"
            ),
        }
    }

    /// The columns of `region` where Passages stage `index` crosses its edges, by their index in
    /// the region row by row: one on each edge, where the edge's hash puts it, which the region
    /// across the edge computes too. An edge whose neighbour lies wholly outside the world's bound
    /// has none, since no passage leads out of the world.
    fn crossings(&self, index: usize, region: (i32, i32)) -> Vec<usize> {
        // Which value of an edge's hash a Passages stage's crossing takes.
        const CROSSING: u32 = 0x7061_7373;
        let stage = &self.pack.stages[index];
        let size = stage.kind.field_region().expect("a region field stage");
        let [width, depth] = [
            (size * self.size[0]) as usize,
            (size * self.size[1]) as usize,
        ];
        let world = (self.seed as u32) ^ ((self.seed >> 32) as u32);
        let cells = [
            width as f32 * stage.scale as f32,
            depth as f32 * stage.scale as f32,
        ];
        let inside = |(x, y): (i32, i32)| {
            self.pack.bound().is_none_or(|bound| {
                let min = [x as f32 * cells[0], y as f32 * cells[1]];
                bound.meets(min, [min[0] + cells[0], min[1] + cells[1]])
            })
        };
        let (x, y) = region;
        [
            (Edge::West, (x - 1, y)),
            (Edge::East, (x + 1, y)),
            (Edge::South, (x, y - 1)),
            (Edge::North, (x, y + 1)),
        ]
        .into_iter()
        .filter(|&(_, neighbour)| inside(neighbour))
        .map(|(edge, _)| {
            let hash = edge_hash(world, stage.salt, region, edge, CROSSING) as usize;
            match edge {
                Edge::West => hash % depth * width,
                Edge::East => hash % depth * width + width - 1,
                Edge::South => hash % width,
                Edge::North => (depth - 1) * width + hash % width,
            }
        })
        .collect()
    }

    /// The columns of `region` where Passages stage `index` has its stairs, by their index in the
    /// region row by row, each with its value: 2 for the stair up and 3 for the stair down. The
    /// shaft between level `l` and the level below lies where a hash of the world, the region and
    /// `l` puts it, so both levels find it. An even shaft lies in the region's west half and an odd
    /// one in its east half, so a level's two stairs never share a column.
    fn stairs(&self, index: usize, region: (i32, i32)) -> Vec<(usize, f32)> {
        // Which hash a shaft's column comes from.
        const SHAFT: u32 = 0x7368_6166;
        let stage = &self.pack.stages[index];
        let StageKind::Passages {
            stairs: Some(Stairs { level, levels }),
            ..
        } = stage.kind
        else {
            return Vec::new();
        };
        let size = stage.kind.field_region().expect("a region field stage");
        let [width, depth] = [
            (size * self.size[0]) as usize,
            (size * self.size[1]) as usize,
        ];
        let world = (self.seed as u32) ^ ((self.seed >> 32) as u32);
        let west = width / 2;
        let column = |shaft: u32| {
            let [x, y, _] = pcg3d([
                world ^ SHAFT,
                (region.0 as u32) ^ shaft.wrapping_mul(0x9E37_79B9),
                region.1 as u32,
            ]);
            let (start, span) = if shaft.is_multiple_of(2) {
                (0, west)
            } else {
                (west, width - west)
            };
            y as usize % depth * width + start + x as usize % span
        };
        let mut out = Vec::new();
        if level > 0 {
            out.push((column(level - 1), 2.0));
        }
        if level + 1 < levels {
            out.push((column(level), 3.0));
        }
        out
    }

    /// The field of stage `index`, computed a region at a time, over `region`, for sampling: the
    /// one generation computed if it is held, or else one computed from samples of the stage's
    /// input, which equal what its chunks hold, and kept for later samples.
    fn sampled_region_field(
        &self,
        index: usize,
        region: (i32, i32),
    ) -> Result<Arc<[f32]>, StageError> {
        if let Some(field) = self.region_fields.get(&(index, region)) {
            return Ok(Arc::clone(field));
        }
        let held = self
            .sampled_fields
            .lock()
            .expect("no sample panics holding the lock")
            .iter()
            .find(|(key, _)| *key == (index, region))
            .map(|(_, field)| Arc::clone(field));
        if let Some(field) = held {
            return Ok(field);
        }
        let stage = &self.pack.stages[index];
        let (
            Some(size),
            StageKind::Lakes { height, .. }
            | StageKind::Droplets { height, .. }
            | StageKind::Talus { height, .. }
            | StageKind::Glacier { height, .. }
            | StageKind::Uplift { height, .. }
            | StageKind::Connected { input: height, .. }
            | StageKind::Passages { open: height, .. },
        ) = (stage.kind.field_region(), &stage.kind)
        else {
            unreachable!("only region field stages are sampled a region at a time")
        };
        let [sx, sy] = [i64::from(self.size[0]), i64::from(self.size[1])];
        let side = i64::from(size);
        let min = [
            i64::from(region.0) * side * sx,
            i64::from(region.1) * side * sy,
        ];
        let over_region = |name: &str| -> Result<Vec<f32>, StageError> {
            let mut values = Vec::with_capacity((side * sx * side * sy) as usize);
            for y in 0..side * sy {
                // A memo a row long: the region's whole input memoised at once would hold every
                // column of every stage it reads.
                let memo = Sampled::default();
                let read = self.sampled_input(stage, name, &memo);
                for x in 0..side * sx {
                    values.push(read(min[0] + x, min[1] + y)?);
                }
            }
            Ok(values)
        };
        let heights = over_region(height)?;
        let second = stage.kind.second_region_input().map(over_region);
        let second = second.transpose()?;
        let field: Arc<[f32]> =
            Arc::from(self.region_field(index, region, &heights, second.as_deref()));
        {
            let mut sampled = self
                .sampled_fields
                .lock()
                .expect("no sample panics holding the lock");
            if sampled.len() == SAMPLED_REGIONS {
                sampled.pop_front();
            }
            sampled.push_back(((index, region), Arc::clone(&field)));
        }
        Ok(field)
    }

    /// Plans the cave level of Cave stage `index`, or of the Cave stage a Tunnels stage `index`
    /// joins, in the region `chunk` lies in, and finds that Tunnels stage's tunnels there, unless
    /// they are planned and found already.
    fn plan_cave_of(&mut self, index: usize, chunk: ChunkCoord) -> Result<(), StageError> {
        let cave = match &self.pack.stages[index].kind {
            StageKind::Cave { .. } => index,
            StageKind::Tunnels { cave, .. }
            | StageKind::Deposit { cave, .. }
            | StageKind::Spawn { cave, .. } => self.pack.index(cave).expect("linked when loaded"),
            _ => return Ok(()),
        };
        let stage = &self.pack.stages[cave];
        let StageKind::Cave {
            region: side,
            depth,
            patterns,
            count,
            apart,
            rooms,
            tries,
            rerolls,
        } = &stage.kind
        else {
            unreachable!("matched above")
        };
        let region = region_of(chunk, *side);
        let [sx, sy] = self.size.map(i64::from);
        let side = i64::from(*side);
        let low = [
            i64::from(region.0) * side * sx,
            i64::from(region.1) * side * sy,
        ];
        let high = [low[0] + side * sx - 1, low[1] + side * sy - 1];
        let world = (self.seed as u32) ^ ((self.seed >> 32) as u32);
        if let std::collections::btree_map::Entry::Vacant(vacant) = self.caves.entry((cave, region))
        {
            let rules = CaveRules {
                depth: *depth,
                patterns,
                count: *count,
                apart: *apart,
                rooms,
                tries: *tries,
                rerolls: *rerolls,
            };
            let [stream, ..] = pcg3d([world ^ stage.salt, region.0 as u32, region.1 as u32]);
            let plan = caves::plan(&rules, low, high, stream).map_err(|log| {
                StageError::RegionRejected {
                    stage: stage.name.clone(),
                    region,
                    log,
                }
            })?;
            vacant.insert(Arc::new(plan));
        }
        if index == cave
            || self.tunnels.contains_key(&(index, region))
            || self.budgeted.contains_key(&(index, region))
        {
            return Ok(());
        }
        match &self.pack.stages[index].kind {
            StageKind::Deposit { .. } => {
                let points = self.deposit(index, cave, region, (low, high))?;
                self.budgeted.insert((index, region), Arc::from(points));
                return Ok(());
            }
            StageKind::Spawn { .. } => {
                let points = self.spawn(index, cave, region);
                self.budgeted.insert((index, region), Arc::from(points));
                return Ok(());
            }
            _ => {}
        }
        let tunnels = &self.pack.stages[index];
        let StageKind::Tunnels {
            noise,
            radius,
            step,
            wander,
            ..
        } = &tunnels.kind
        else {
            unreachable!("matched above")
        };
        let plan = &self.caves[&(cave, region)];
        let noise = &self.noises[noise];
        let tallest = rooms.iter().map(|room| room.size.2).max().unwrap_or(0) as f32;
        // The region's columns, from a cell under the lowest floor to one over the highest ceiling.
        let (from, to) = (
            [low[0] as f32, low[1] as f32, depth.0 - 1.0],
            [
                (high[0] + 1) as f32,
                (high[1] + 1) as f32,
                depth.1 + tallest + 1.0,
            ],
        );
        // Noise at a point in cells, with the height as Godot's y, as a volume reads it.
        let cost = |at: [f32; 3]| {
            1.0 + wander * ((noise.sample_3d(at[0], at[2], at[1]) + 1.0) / 2.0).clamp(0.0, 1.0)
        };
        let curves: Vec<Curve> = plan
            .links
            .iter()
            .enumerate()
            .map(|(link, &(a, b))| {
                let path = caves::tunnel(
                    plan.rooms[a].centre(rooms),
                    plan.rooms[b].centre(rooms),
                    from,
                    to,
                    *step as f32,
                    cost,
                );
                let [hash, ..] = pcg3d([
                    world ^ tunnels.salt,
                    region.0 as u32,
                    (region.1 as u32) ^ (link as u32).wrapping_mul(0x9E37_79B9),
                ]);
                let width = radius.0 + (radius.1 - radius.0) * unit(hash);
                Curve {
                    id: CurveId::Region {
                        region,
                        index: link as u32,
                    },
                    points: path.iter().map(|p| [p[0], p[1]]).collect(),
                    values: vec![width; path.len()],
                    heights: path.iter().map(|p| p[2]).collect(),
                }
            })
            .collect();
        self.tunnels.insert((index, region), Arc::from(curves));
        Ok(())
    }

    /// The points of Deposit stage `index` in `region` of Cave stage `cave`, whose columns run
    /// from `area.0` to `area.1`, both included: exactly its total, or an error saying how many
    /// its tries placed.
    fn deposit(
        &self,
        index: usize,
        cave: usize,
        region: (i32, i32),
        area: ([i64; 2], [i64; 2]),
    ) -> Result<Vec<Point>, StageError> {
        let stage = &self.pack.stages[index];
        let StageKind::Deposit {
            kind,
            volume,
            total,
            depth,
            apart,
            tries,
            ..
        } = &stage.kind
        else {
            unreachable!("called for Deposit stages")
        };
        let StageKind::Cave { rooms, .. } = &self.pack.stages[cave].kind else {
            unreachable!("a Deposit stage reads a Cave stage")
        };
        let plan = &self.caves[&(cave, region)];
        let volume = self.pack.index(volume).expect("linked when loaded");
        let [sx, sy] = self.size.map(i64::from);
        let (low, high) = area;
        // The volume's value at the voxel whose centre is `at`, if it lies in the region and the
        // volume's levels.
        let value = |at: [f32; 3]| {
            let column = [at[0].floor() as i64, at[1].floor() as i64];
            if (0..2).any(|axis| !(low[axis]..=high[axis]).contains(&column[axis])) {
                return None;
            }
            let chunk = ChunkCoord::new(
                column[0].div_euclid(sx) as i32,
                column[1].div_euclid(sy) as i32,
                0,
            );
            let Some(Product::Volume(rock)) = self.products.get(&(volume, chunk)).map(Arc::as_ref)
            else {
                unreachable!("a Deposit stage's volume is generated over its region first")
            };
            let level = at[2].floor() as i64 - i64::from(rock.bottom);
            (0..i64::from(rock.size[2])).contains(&level).then(|| {
                rock.get(
                    column[0].rem_euclid(sx) as u32,
                    column[1].rem_euclid(sy) as u32,
                    level as u32,
                )
            })
        };
        let boxes: Vec<([f32; 3], [f32; 3])> = plan
            .rooms
            .iter()
            .map(|placed| {
                let (w, d, h) = rooms[placed.room].size;
                (
                    [placed.min[0] as f32, placed.min[1] as f32, placed.floor],
                    [
                        (placed.min[0] + i64::from(w)) as f32,
                        (placed.min[1] + i64::from(d)) as f32,
                        placed.floor + h as f32,
                    ],
                )
            })
            .collect();
        let world = (self.seed as u32) ^ ((self.seed >> 32) as u32);
        let [stream, ..] = pcg3d([world ^ stage.salt, region.0 as u32, region.1 as u32]);
        let point_stage = point_stage_id(stage.salt);
        let kind: Arc<str> = Arc::from(kind.as_str());
        let reach = *depth as f32;
        let mut kept: Vec<Point> = Vec::with_capacity(*total as usize);
        for try_ in 0..*tries {
            if kept.len() == *total as usize {
                break;
            }
            let [pick, a, b] = pcg3d([stream, try_, 0xD095]);
            let [c, turn, _] = pcg3d([a, b, try_]);
            // A voxel centre in the room's box grown by the shell's depth on every side.
            let (min, max) = boxes[pick as usize % boxes.len()];
            let at: [f32; 3] = std::array::from_fn(|axis| {
                let span = max[axis] - min[axis] + 2.0 * reach;
                let along = [unit(a), unit(b), unit(c)][axis];
                (min[axis] - reach + span * along).floor() + 0.5
            });
            let in_shell = box_distance(at, min, max) < reach
                && boxes
                    .iter()
                    .all(|&(low, high)| box_distance(at, low, high) > 0.0);
            let apart_from_kept = kept.iter().all(|point| {
                (0..3)
                    .map(|axis| (point.position[axis] - at[axis]).powi(2))
                    .sum::<f32>()
                    .sqrt()
                    >= *apart
            });
            if !(in_shell && apart_from_kept && value(at).is_some_and(|value| value > 0.0)) {
                continue;
            }
            let column = [at[0].floor() as i64, at[1].floor() as i64];
            let owner = ChunkCoord::new(
                column[0].div_euclid(sx) as i32,
                column[1].div_euclid(sy) as i32,
                0,
            );
            let cell = (column[1].rem_euclid(sy) * sx + column[0].rem_euclid(sx)) as u32;
            kept.push(Point {
                id: InstanceId::new(owner, point_stage, cell, kept.len() as u16),
                kind: Arc::clone(&kind),
                position: at,
                turn: unit(turn),
                scale: 1.0,
                up: [0.0, 0.0, 1.0],
                variant: 0,
                random: 0.0,
                stretch: 1.0,
                appearance: [0.0; MAX_APPEARANCE],
            });
        }
        if kept.len() < *total as usize {
            return Err(StageError::RegionRejected {
                stage: stage.name.clone(),
                region,
                log: vec![format!(
                    "{tries} tries placed {} of its {total} points",
                    kept.len()
                )],
            });
        }
        Ok(kept)
    }

    /// The points of Spawn stage `index` in `region` of Cave stage `cave`: each room's, drawn
    /// until its budget affords no kind.
    fn spawn(&self, index: usize, cave: usize, region: (i32, i32)) -> Vec<Point> {
        let stage = &self.pack.stages[index];
        let StageKind::Spawn { budget, kinds, .. } = &stage.kind else {
            unreachable!("called for Spawn stages")
        };
        let StageKind::Cave { rooms, .. } = &self.pack.stages[cave].kind else {
            unreachable!("a Spawn stage reads a Cave stage")
        };
        let plan = &self.caves[&(cave, region)];
        let [sx, sy] = self.size.map(i64::from);
        let world = (self.seed as u32) ^ ((self.seed >> 32) as u32);
        let [stream, ..] = pcg3d([world ^ stage.salt, region.0 as u32, region.1 as u32]);
        let point_stage = point_stage_id(stage.salt);
        let names: Vec<Arc<str>> = kinds
            .iter()
            .map(|kind| Arc::from(kind.kind.as_str()))
            .collect();
        let mut points = Vec::new();
        for (room_index, placed) in plan.rooms.iter().enumerate() {
            let (w, d, _) = rooms[placed.room].size;
            let mut left = *budget;
            for draw in 0.. {
                let affordable: Vec<usize> = (0..kinds.len())
                    .filter(|&k| kinds[k].cost <= left)
                    .collect();
                if affordable.is_empty() {
                    break;
                }
                let [pick, x, y] = pcg3d([stream, room_index as u32, draw]);
                let total: u32 = affordable.iter().map(|&k| kinds[k].weight).sum();
                let mut rest = pick % total;
                let chosen = *affordable
                    .iter()
                    .find(|&&k| {
                        let here = rest < kinds[k].weight;
                        rest = rest.saturating_sub(kinds[k].weight);
                        here
                    })
                    .expect("a draw below the total weight falls on a kind");
                left -= kinds[chosen].cost;
                let at = [
                    placed.min[0] as f32 + w as f32 * unit(x),
                    placed.min[1] as f32 + d as f32 * unit(y),
                    placed.floor,
                ];
                let column = [at[0].floor() as i64, at[1].floor() as i64];
                let owner = ChunkCoord::new(
                    column[0].div_euclid(sx) as i32,
                    column[1].div_euclid(sy) as i32,
                    0,
                );
                let cell = (column[1].rem_euclid(sy) * sx + column[0].rem_euclid(sx)) as u32;
                points.push(Point {
                    id: InstanceId::new(owner, point_stage, cell, points.len() as u16),
                    kind: Arc::clone(&names[chosen]),
                    position: at,
                    turn: unit(pick.rotate_left(16)),
                    scale: 1.0,
                    up: [0.0, 0.0, 1.0],
                    variant: 0,
                    random: 0.0,
                    stretch: 1.0,
                    appearance: [0.0; MAX_APPEARANCE],
                });
            }
        }
        points
    }

    /// Places the location table of Locations stage `index` in the region `chunk` lies in, if it
    /// is not placed yet: the kinds in order of priority, each trying its footprints in turn.
    fn place_locations_of(&mut self, index: usize, chunk: ChunkCoord) -> Result<(), StageError> {
        let stage = &self.pack.stages[index];
        let StageKind::Locations {
            region: size,
            kinds,
            ..
        } = &stage.kind
        else {
            return Ok(());
        };
        let region = region_of(chunk, *size);
        if self.placed.contains_key(&(index, region)) {
            return Ok(());
        }
        let [sx, sy] = [i64::from(self.size[0]), i64::from(self.size[1])];
        // Every footprint lies inside the region, and so does its centre, which the views of
        // the region's inputs cover with the cells its conditions read around it.
        let views: BTreeMap<usize, FieldView<'_>> = stage
            .inputs
            .iter()
            .map(|&(input, reach)| {
                let area = self.needed_box(chunk, reach);
                (
                    input,
                    self.view_over(index, input, area, reach.cells(self.size)[0]),
                )
            })
            .collect();
        let read = |name: &str, x: i64, y: i64| {
            views[&self.pack.index(name).expect("linked when loaded")].get(x, y)
        };
        let StageKind::Locations { height, .. } = &stage.kind else {
            unreachable!("matched above")
        };
        let heights = &views[&self.pack.index(height).expect("linked when loaded")];
        let world = (self.seed as u32) ^ ((self.seed >> 32) as u32);
        let mut order: Vec<&LocationKind> = kinds.iter().collect();
        order.sort_by(|a, b| {
            b.priority
                .cmp(&a.priority)
                .then_with(|| a.name.cmp(&b.name))
        });
        let mut sites: Vec<Site> = Vec::new();
        let mut log = Vec::with_capacity(order.len());
        for kind in order {
            let name: Arc<str> = Arc::from(kind.name.as_str());
            let stream = world ^ stage.salt ^ salt(&kind.name);
            let (mut kept, mut crowded, mut near, mut unmet) = (0, 0, 0, 0);
            for attempt in 0..kind.tries {
                if kept == kind.quota {
                    break;
                }
                let [place, ..] = pcg3d([
                    stream,
                    region.0 as u32,
                    (region.1 as u32) ^ attempt.wrapping_mul(0x9E37_79B9),
                ]);
                let room = size - kind.size - 1;
                let offset = (1 + place % room, 1 + (place >> 16) % room);
                let at = (
                    region.0 * *size as i32 + offset.0 as i32,
                    region.1 * *size as i32 + offset.1 as i32,
                );
                let footprint = (at, (at.0 + kind.size as i32, at.1 + kind.size as i32));
                if sites.iter().any(|site| {
                    site.min.0 <= footprint.1.0
                        && footprint.0.0 <= site.max.0
                        && site.min.1 <= footprint.1.1
                        && footprint.0.1 <= site.max.1
                }) {
                    crowded += 1;
                    continue;
                }
                let centre = |min: (i32, i32), max: (i32, i32)| {
                    (
                        (i64::from(min.0) + i64::from(max.0)) * sx / 2,
                        (i64::from(min.1) + i64::from(max.1)) * sy / 2,
                    )
                };
                let here = centre(footprint.0, footprint.1);
                if sites.iter().any(|site| {
                    site.kind.as_deref() == Some(kind.name.as_str()) && {
                        let there = centre(site.min, site.max);
                        libm::hypotf((here.0 - there.0) as f32, (here.1 - there.1) as f32)
                            < kind.apart
                    }
                }) {
                    near += 1;
                    continue;
                }
                let place = self.place(index, here.into(), &read);
                let mut meets = true;
                for condition in &kind.when {
                    if !holds(condition, &place)? {
                        meets = false;
                        break;
                    }
                }
                if !meets {
                    unmet += 1;
                    continue;
                }
                sites.push(Site {
                    id: SiteId::Location {
                        region,
                        index: sites.len() as u32,
                    },
                    kind: Some(Arc::clone(&name)),
                    min: footprint.0,
                    max: footprint.1,
                    height: self
                        .footprint_height(footprint.0, footprint.1, |x, y| heights.get(x, y))?,
                });
                kept += 1;
            }
            log.push(format!(
                "{}: placed {kept} of {}; refused {crowded} crowded, {near} near its kind, {unmet} \
                 failing its conditions",
                kind.name, kind.quota
            ));
        }
        self.placed
            .insert((index, region), Arc::new(Placed { sites, log }));
        Ok(())
    }

    /// What a Locations stage placed in the region `chunk` lies in and why it refused the rest:
    /// a line per kind, in the order they were placed, if the region is placed and still needed.
    #[must_use]
    pub fn location_log(&self, stage: &str, chunk: ChunkCoord) -> Option<&[String]> {
        let index = self.pack.index(stage)?;
        let StageKind::Locations { region, .. } = self.pack.stages[index].kind else {
            return None;
        };
        let placed = self.placed.get(&(index, region_of(chunk, region)))?;
        Some(&placed.log)
    }

    /// The rule set Solve stage `index` solves the town on `site` with: its `rules`, or the one
    /// its `by` chooses by a names column of the site's row.
    fn town_rules(&self, index: usize, site: &Site) -> &str {
        let stage = &self.pack.stages[index];
        let StageKind::Solve { rules, by, .. } = &stage.kind else {
            unreachable!("only a Solve stage solves towns")
        };
        match (&site.id, by) {
            (SiteId::Row(row), Some((column, cases))) => {
                let name = self.name_in_row(stage.inputs[0].0, row, column);
                cases
                    .iter()
                    .find(|(case, _)| *case == name)
                    .map_or(rules, |(_, rules)| rules)
            }
            _ => rules,
        }
    }

    /// Asks the town thread for the town of `chunk`'s site for Solve stage `index`, unless it is
    /// solved or asked for already, or the chunk lies in no site.
    fn request_town_of(&mut self, index: usize, chunk: ChunkCoord) -> Result<(), StageError> {
        let stage = &self.pack.stages[index];
        let StageKind::Solve {
            bottom, top, mask, ..
        } = &stage.kind
        else {
            return Ok(());
        };
        let Some(site) = self.site_of(index, chunk) else {
            return Ok(());
        };
        let key = (index, site.id.clone());
        if self.solved.contains_key(&key) || self.solving.contains_key(&key) {
            return Ok(());
        }
        let rules = self.town_rules(index, &site).to_owned();
        let towns = self
            .towns
            .as_ref()
            .ok_or_else(|| StageError::NoTownSolver(stage.name.clone()))?;
        // The site's columns the mask leaves out, from the town's lowest corner.
        let outside = match mask {
            Some(mask) => {
                let [sx, sy] = self.size.map(i64::from);
                let (x0, y0) = (i64::from(site.min.0) * sx, i64::from(site.min.1) * sy);
                let (x1, y1) = (i64::from(site.max.0) * sx, i64::from(site.max.1) * sy);
                let mut columns = Vec::new();
                for y in y0..y1 {
                    for x in x0..x1 {
                        let centre = [x as f32 + 0.5, y as f32 + 0.5];
                        if self.sample(&mask.field, centre)? <= mask.above {
                            columns.push(((x - x0) as u32, (y - y0) as u32));
                        }
                    }
                }
                Some(Masked {
                    columns,
                    tiles: mask.outside.clone(),
                    ground: mask.ground.clone(),
                })
            }
            None => None,
        };
        let [high, low, _] = site_hash(self.seed, stage.salt, &site.id);
        self.ticket += 1;
        towns.send(Job {
            key: TownKey {
                stage: index,
                site: site.id.clone(),
                ticket: self.ticket,
            },
            rules: vec![rules],
            seed: (u64::from(high) << 32) | u64::from(low),
            size: (
                (site.max.0 - site.min.0) as u32,
                (site.max.1 - site.min.1) as u32,
            ),
            bottom: bottom.clone(),
            top: top.clone(),
            outside,
            flat: false,
        });
        self.solving
            .insert((index, site.id.clone()), (self.ticket, site));
        Ok(())
    }

    /// Keeps the towns being solved whose stage and site `keep` holds to, and tells the town
    /// thread to skip the others.
    fn keep_solving(&mut self, keep: impl Fn(usize, &Site) -> bool) {
        let mut forgotten: Vec<u64> = Vec::new();
        self.solving.retain(|&(stage, _), (ticket, site)| {
            let kept = keep(stage, site);
            if !kept {
                forgotten.push(*ticket);
            }
            kept
        });
        if let Some(towns) = &self.towns {
            towns.forget(forgotten);
        }
    }

    /// Whether `chunk` of stage `index` lies in a site whose town is not back from the town
    /// thread yet.
    fn waits_for_town(&self, index: usize, chunk: ChunkCoord) -> bool {
        match &self.pack.stages[index].kind {
            StageKind::Solve { .. } => self
                .site_of(index, chunk)
                .is_some_and(|site| !self.solved.contains_key(&(index, site.id))),
            StageKind::Wfc { region, .. } => !self
                .region_fields
                .contains_key(&(index, region_of(chunk, *region))),
            _ => false,
        }
    }

    /// Whether every chunk of every input that `chunk` of stage `index` reads is generated, as
    /// [`Runtime::request`] counts them needed.
    fn inputs_held(&self, index: usize, chunk: ChunkCoord) -> bool {
        let scale = self.pack.stages[index].scale;
        self.pack.stages[index]
            .inputs
            .iter()
            .all(|&(input, reach)| {
                (matches!(reach, Reach::Region { .. }) && self.region_held(index, chunk)) || {
                    let (min, max) = self.needed_box(chunk, reach);
                    self.covering(scale, input, min, max)
                        .iter()
                        .all(|&at| self.products.contains_key(&(input, at)))
                }
            })
    }

    /// Asks the town thread for the plane of the region `chunk` lies in for Wfc stage `index`,
    /// unless it is held or asked for already.
    fn request_plane_of(&mut self, index: usize, chunk: ChunkCoord) -> Result<(), StageError> {
        let stage = &self.pack.stages[index];
        let StageKind::Wfc { region, .. } = &stage.kind else {
            return Ok(());
        };
        let at = region_of(chunk, *region);
        let id = SiteId::Region(at.0, at.1);
        if self.region_fields.contains_key(&(index, at))
            || self.solving.contains_key(&(index, id.clone()))
        {
            return Ok(());
        }
        let towns = self
            .towns
            .as_ref()
            .ok_or_else(|| StageError::NoTownSolver(stage.name.clone()))?;
        let side = *region as i32;
        let site = Site {
            id: id.clone(),
            kind: None,
            min: (at.0 * side, at.1 * side),
            max: (at.0 * side + side, at.1 * side + side),
            height: 0.0,
        };
        let [high, low, _] = site_hash(self.seed, stage.salt, &id);
        self.ticket += 1;
        towns.send(Job {
            key: TownKey {
                stage: index,
                site: id.clone(),
                ticket: self.ticket,
            },
            rules: self.plane_rules(index),
            seed: (u64::from(high) << 32) | u64::from(low),
            size: (*region, *region),
            bottom: None,
            top: None,
            outside: None,
            flat: true,
        });
        self.solving.insert((index, id), (self.ticket, site));
        Ok(())
    }

    /// The rule sets Wfc stage `index` solves each region with, in the order the town thread
    /// solves them: its `rules`, then each other one its `by` names, once each.
    fn plane_rules(&self, index: usize) -> Vec<String> {
        let StageKind::Wfc { rules, by, .. } = &self.pack.stages[index].kind else {
            unreachable!("only Wfc stages solve planes")
        };
        let mut all = vec![rules.clone()];
        for (_, rules) in by.iter().flat_map(|(_, cases)| cases) {
            if !all.contains(rules) {
                all.push(rules.clone());
            }
        }
        all
    }

    /// The categories of Wfc stage `index` over `region`, row by row with x fastest, from its
    /// planes, one per rule set as [`Runtime::plane_rules`] lists them: each column takes the
    /// lowest layer's tile of the plane its `by` category chooses, and the category that tile's
    /// template value stands for in the stage's legend.
    fn plane_categories(&self, index: usize, region: (i32, i32), planes: &[Solved]) -> Vec<f32> {
        let StageKind::Wfc {
            by,
            legend,
            otherwise,
            region: size,
            ..
        } = &self.pack.stages[index].kind
        else {
            unreachable!("only Wfc stages solve planes")
        };
        let names = &self.categories[index];
        let category = |name: &str| {
            f32::from(
                u8::try_from(
                    names
                        .iter()
                        .position(|known| **known == *name)
                        .expect("listed"),
                )
                .expect("at most 256 categories"),
            )
        };
        let by_tile: Vec<Vec<f32>> = planes
            .iter()
            .map(|plane| {
                plane
                    .values
                    .iter()
                    .map(|value| {
                        let name = value
                            .and_then(|value| legend.iter().find(|(known, _)| *known == value))
                            .map_or(otherwise.as_str(), |(_, name)| name.as_str());
                        category(name)
                    })
                    .collect()
            })
            .collect();
        let [sx, sy] = self.size.map(|size| size as usize);
        let side = *size as usize;
        let (width, depth) = (side * sx, side * sy);
        let min = [
            i64::from(region.0) * width as i64,
            i64::from(region.1) * depth as i64,
        ];
        // Which plane each column takes, by its category in `by`'s stage.
        let rules = self.plane_rules(index);
        let chosen: Option<(FieldView<'_>, Vec<usize>)> = by.as_ref().map(|(input, cases)| {
            let input = self.pack.index(input).expect("linked when loaded");
            let view = self.view_over(
                index,
                input,
                (min, [min[0] + width as i64 - 1, min[1] + depth as i64 - 1]),
                0,
            );
            let slots = self.categories[input]
                .iter()
                .map(|name| {
                    let named = cases
                        .iter()
                        .find(|(case, _)| case == name)
                        .map(|(_, rules)| rules);
                    named.map_or(0, |named| {
                        rules
                            .iter()
                            .position(|known| known == named)
                            .expect("listed")
                    })
                })
                .collect();
            (view, slots)
        });
        let mut field = vec![0.0; width * depth];
        for y in 0..depth {
            for x in 0..width {
                let slot = match &chosen {
                    Some((view, slots)) => {
                        let category = view
                            .get(min[0] + x as i64, min[1] + y as i64)
                            .expect("a column of the region");
                        slots[category as usize]
                    }
                    None => 0,
                };
                let plane = &planes[slot].town;
                let chunk = &plane.chunks[(y / sy) * side + x / sx];
                field[y * width + x] = by_tile[slot][usize::from(chunk[(y % sy) * sx + x % sx])];
            }
        }
        field
    }

    /// Takes the towns the town thread has solved, waiting up to `wait` for the first, and keeps
    /// those still asked for. A Solve stage's time includes the towns it solved.
    fn receive_towns(&mut self, wait: Duration) -> Result<(), StageError> {
        let Some(towns) = &self.towns else {
            return Ok(());
        };
        let done = towns
            .take(wait)
            .map_err(|Stopped| StageError::TownsStopped)?;
        for Done { key, town, ms } in done {
            let at = (key.stage, key.site.clone());
            if self
                .solving
                .get(&at)
                .is_none_or(|&(ticket, _)| ticket != key.ticket)
            {
                continue;
            }
            let (_, site) = self.solving.remove(&at).expect("looked up above");
            let town = town.map_err(|error| StageError::Town {
                stage: self.pack.stages[key.stage].name.clone(),
                site: key.site,
                message: error.to_string(),
            })?;
            let timing = &mut self.timings[at.0];
            timing.ms += ms;
            timing.slowest_ms = timing.slowest_ms.max(ms);
            if let StageKind::Wfc { region, .. } = self.pack.stages[at.0].kind {
                let region = region_of(ChunkCoord::new(site.min.0, site.min.1, 0), region);
                let field = self.plane_categories(at.0, region, &town);
                self.region_fields.insert((at.0, region), Arc::from(field));
            } else {
                let Solved { town, .. } = town
                    .into_iter()
                    .next()
                    .expect("a town's job has one rule set");
                self.solved.insert(at, (site, Arc::new(town)));
            }
        }
        Ok(())
    }

    /// Waits up to `wait` for a town the runtime asked its town thread for, when stepping has
    /// nothing else left to do; a worker calls this rather than stepping again at once.
    ///
    /// # Errors
    /// [`StageError::Town`] if the town could not be solved, and [`StageError::TownsStopped`] if
    /// the town thread stopped.
    pub fn wait_for_towns(&mut self, wait: Duration) -> Result<(), StageError> {
        self.receive_towns(wait)
    }

    /// The site of an Assemble stage's chunk, if the chunk lies in one of the kinds it grows on.
    fn assembly_site(&self, index: usize, chunk: ChunkCoord) -> Option<Site> {
        let StageKind::Assemble { kinds, .. } = &self.pack.stages[index].kind else {
            unreachable!("only an Assemble stage's chunks lie in assemblies")
        };
        self.site_of(index, chunk).filter(|site| {
            kinds.is_empty()
                || site
                    .kind
                    .as_deref()
                    .is_some_and(|kind| kinds.iter().any(|known| known == kind))
        })
    }

    /// Grows the assembly of `chunk`'s site for Assemble stage `index`, unless it is grown already
    /// or the chunk lies in no site it grows on.
    fn assemble_of(&mut self, index: usize, chunk: ChunkCoord) -> Result<(), StageError> {
        let stage = &self.pack.stages[index];
        let StageKind::Assemble {
            start,
            pieces,
            max,
            min,
            tries,
            rerolls,
            lift,
            ..
        } = &stage.kind
        else {
            return Ok(());
        };
        let Some(site) = self.assembly_site(index, chunk) else {
            return Ok(());
        };
        if self.assembled.contains_key(&(index, site.id.clone())) {
            return Ok(());
        }
        let growth = Growth {
            pieces,
            start: pieces
                .iter()
                .position(|piece| piece.name == *start)
                .expect("checked when loaded"),
            max: *max,
            min: *min,
            tries: *tries,
            rerolls: *rerolls,
        };
        let [sx, sy] = [i64::from(self.size[0]), i64::from(self.size[1])];
        let [high, low, _] = site_hash(self.seed, stage.salt, &site.id);
        let placed = growth
            .grow(
                [i64::from(site.min.0) * sx, i64::from(site.min.1) * sy],
                [i64::from(site.max.0) * sx, i64::from(site.max.1) * sy],
                [high, low],
            )
            .ok_or_else(|| StageError::Assemble {
                stage: stage.name.clone(),
                site: site.id.clone(),
                min: *min,
            })?;
        let id_stage = point_stage_id(stage.salt);
        let stamps: Arc<[Stamp]> = placed
            .iter()
            .enumerate()
            .map(|(slot, placed)| {
                let [x, y, level] = placed.min;
                let [width, depth, _] = placed.size.map(i64::from);
                let centre = (x + width / 2, y + depth / 2);
                let owner = ChunkCoord::new(
                    i32::try_from(centre.0.div_euclid(sx)).expect("a chunk coordinate"),
                    i32::try_from(centre.1.div_euclid(sy)).expect("a chunk coordinate"),
                    0,
                );
                let cell = (centre.1.rem_euclid(sy) * sx + centre.0.rem_euclid(sx)) as u32;
                Stamp {
                    id: InstanceId::new(owner, id_stage, cell, slot as u16),
                    site: site.id.clone(),
                    piece: Arc::from(pieces[placed.piece].name.as_str()),
                    position: [
                        x as f32 + width as f32 / 2.0,
                        y as f32 + depth as f32 / 2.0,
                        site.height + lift + level as f32,
                    ],
                    turn: f32::from(placed.turn) / 4.0,
                    min: [x, y],
                    max: [x + width, y + depth],
                }
            })
            .collect();
        self.assembled
            .insert((index, site.id.clone()), (site, stamps));
        Ok(())
    }

    /// The name a TableSites stage's row holds in a names column of its table.
    fn name_in_row(&self, sites: usize, row: &RowId, column: &str) -> &str {
        let StageKind::TableSites { table, .. } = &self.pack.stages[sites].kind else {
            unreachable!(
                "a Solve stage chooses by a column only over TableSites, checked when loaded"
            )
        };
        let Some(TableKind::Given { columns }) = self.pack.table(table) else {
            unreachable!("checked when loaded")
        };
        let Some((_, Column::Names(names))) = columns.iter().find(|(name, _)| name == column)
        else {
            unreachable!("checked when loaded")
        };
        let rows = self
            .facts
            .as_ref()
            .and_then(|facts| facts.table(table))
            .expect("a site of a table's row was placed from the facts");
        let value = rows.row(row).expect("a site's row is in its table").values
            [rows.column(column).expect("checked when loaded")];
        &names[value as usize]
    }

    /// How many chunks the runtime holds, over all stages.
    #[must_use]
    pub fn held(&self) -> usize {
        self.products.len()
    }

    /// Whether stage `index` holds the result of the region `chunk` lies in, which every chunk of
    /// it is cut from: a Lakes stage's water, a location table, a region job's curves, or a Deposit
    /// stage's points. A Sites stage keeps none, since each chunk finds its region's site itself.
    fn region_held(&self, index: usize, chunk: ChunkCoord) -> bool {
        let key = |size: u32| (index, region_of(chunk, size));
        match &self.pack.stages[index].kind {
            StageKind::Lakes { region, .. }
            | StageKind::Droplets { region, .. }
            | StageKind::Talus { region, .. }
            | StageKind::Glacier { region, .. }
            | StageKind::Uplift { region, .. }
            | StageKind::Connected { region, .. }
            | StageKind::Passages { region, .. }
            | StageKind::Wfc { region, .. } => self.region_fields.contains_key(&key(*region)),
            StageKind::Locations { region, .. } => self.placed.contains_key(&key(*region)),
            StageKind::Region { region, .. }
            | StageKind::Rivers { region, .. }
            | StageKind::Network { region, .. } => self.regions.contains_key(&key(*region)),
            StageKind::Deposit { .. } => self
                .budgeted
                .contains_key(&key(self.pack.cave_region(index))),
            _ => false,
        }
    }

    /// The columns of an input a stage's `chunk` reads at `reach`, in the stage's own columns, from
    /// the lowest corner to the highest, both included: for a region's reach, the region `chunk`
    /// lies in, grown by its halo and cells; for any other, the columns within the reach of the
    /// chunk's.
    fn needed_box(&self, chunk: ChunkCoord, reach: Reach) -> ([i64; 2], [i64; 2]) {
        let Reach::Region { size, halo, cells } = reach else {
            return self.reader_box(chunk, reach.cells(self.size));
        };
        let region = region_of(chunk, size);
        let span = |axis: usize, at: i32| {
            let columns = i64::from(self.size[axis]);
            let (size, halo, cells) = (i64::from(size), i64::from(halo), i64::from(cells));
            (
                (i64::from(at) * size - halo) * columns - cells,
                ((i64::from(at) + 1) * size + halo) * columns - 1 + cells,
            )
        };
        let (x0, x1) = span(0, region.0);
        let (y0, y1) = span(1, region.1);
        ([x0, y0], [x1, y1])
    }

    /// The columns within `reach` columns of `chunk`'s, in the chunk's own stage's columns, from
    /// the lowest corner to the highest, both included.
    fn reader_box(&self, chunk: ChunkCoord, reach: [u32; 2]) -> ([i64; 2], [i64; 2]) {
        let span = |axis: usize, at: i32| {
            let size = i64::from(self.size[axis]);
            let reach = i64::from(reach[axis]);
            (
                i64::from(at) * size - reach,
                (i64::from(at) + 1) * size - 1 + reach,
            )
        };
        let (x0, x1) = span(0, chunk.x);
        let (y0, y1) = span(1, chunk.y);
        ([x0, y0], [x1, y1])
    }

    /// The chunks of `input` that hold the columns `min..=max` of a stage of `scale`, and the
    /// column around them that an input coarser than the reader is read between.
    fn covering(&self, scale: u32, input: usize, min: [i64; 2], max: [i64; 2]) -> Vec<ChunkCoord> {
        let coarser = self.pack.stages[input].scale;
        let (scale, coarser) = (i64::from(scale), i64::from(coarser));
        let between = if coarser > scale { coarser } else { 0 };
        let span = |axis: usize| {
            let cells = i64::from(self.size[axis]) * coarser;
            let low = (min[axis] * scale - between).div_euclid(cells);
            let high = ((max[axis] + 1) * scale - 1 + between).div_euclid(cells);
            (
                i32::try_from(low).expect("a chunk"),
                i32::try_from(high).expect("a chunk"),
            )
        };
        let ((x0, x1), (y0, y1)) = (span(0), span(1));
        (x0..=x1)
            .flat_map(|x| (y0..=y1).map(move |y| ChunkCoord::new(x, y, 0)))
            .collect()
    }

    /// The products of `input` within `reach` of `chunk` of stage `reader`.
    fn inputs_within(
        &self,
        reader: usize,
        chunk: ChunkCoord,
        input: usize,
        reach: [u32; 2],
    ) -> impl Iterator<Item = (ChunkCoord, &Product)> {
        let (min, max) = self.reader_box(chunk, reach);
        self.covering(self.pack.stages[reader].scale, input, min, max)
            .into_iter()
            .map(move |at| {
                let product = self
                    .products
                    .get(&(input, at))
                    .expect("inputs are generated before the stages that read them");
                (at, product.as_ref())
            })
    }

    /// Stage `stage`'s view of `input` over its own columns `min..=max`.
    fn view_over(
        &self,
        stage: usize,
        input: usize,
        (min, max): ([i64; 2], [i64; 2]),
        reach: u32,
    ) -> FieldView<'_> {
        let scale = self.pack.stages[stage].scale;
        let chunks = self
            .covering(scale, input, min, max)
            .into_iter()
            .map(|at| {
                let product = self
                    .products
                    .get(&(input, at))
                    .expect("inputs are generated before the stages that read them");
                ((at.x, at.y), product.as_ref())
            })
            .collect();
        FieldView {
            stage: &self.pack.stages[stage].name,
            input: &self.pack.stages[input].name,
            reach,
            size: self.size,
            min,
            max,
            ratio: self.pack.stages[input].scale / scale,
            chunks,
        }
    }

    fn view(&self, stage: usize, chunk: ChunkCoord, input: usize, reach: Reach) -> FieldView<'_> {
        let reach = reach.cells(self.size);
        self.view_over(stage, input, self.reader_box(chunk, reach), reach[0])
    }

    /// Every footprint of `input`, a sites stage or an Assemble stage, within `reach` of `chunk`,
    /// once each.
    fn levelled_near(
        &self,
        index: usize,
        chunk: ChunkCoord,
        input: usize,
        reach: Reach,
    ) -> Vec<Levelled> {
        let mut footprints: BTreeMap<LevelledId, Levelled> = BTreeMap::new();
        for (_, product) in self.inputs_within(index, chunk, input, reach.cells(self.size)) {
            footprints.extend(product.levelled(self.size));
        }
        footprints.into_values().collect()
    }

    fn generate(&self, index: usize, chunk: ChunkCoord) -> Result<Product, StageError> {
        let stage = &self.pack.stages[index];
        if let StageKind::Solve { .. } = &stage.kind {
            return Ok(Product::Tiles(self.site_of(index, chunk).map(|site| {
                let (_, town) = &self.solved[&(index, site.id.clone())];
                let (x, y) = (chunk.x - site.min.0, chunk.y - site.min.1);
                TownChunk {
                    site: site.id.clone(),
                    height: site.height,
                    rules: Arc::from(self.town_rules(index, &site)),
                    tiles: Arc::clone(&town.chunks[(y as u32 * town.size.0 + x as u32) as usize]),
                }
            })));
        }
        if let StageKind::Assemble { .. } = &stage.kind {
            let [sx, sy] = [i64::from(self.size[0]), i64::from(self.size[1])];
            let (x0, y0) = (i64::from(chunk.x) * sx, i64::from(chunk.y) * sy);
            let overlaps = |stamp: &&Stamp| {
                stamp.min[0] < x0 + sx
                    && x0 < stamp.max[0]
                    && stamp.min[1] < y0 + sy
                    && y0 < stamp.max[1]
            };
            return Ok(Product::Stamps(
                self.assembly_site(index, chunk)
                    .map(|site| {
                        let (_, stamps) = &self.assembled[&(index, site.id)];
                        stamps.iter().filter(overlaps).cloned().collect()
                    })
                    .unwrap_or_default(),
            ));
        }
        if let Some(size) = stage.kind.field_region() {
            let region = region_of(chunk, size);
            let surface = &self.region_fields[&(index, region)];
            let [sx, sy] = self.size;
            let side = (size * sx) as usize;
            // The chunk's columns in the region's rows.
            let (ox, oy) = (
                ((chunk.x - region.0 * size as i32) as u32 * sx) as usize,
                ((chunk.y - region.1 * size as i32) as u32 * sy) as usize,
            );
            let values = (0..sy as usize)
                .flat_map(|y| (0..sx as usize).map(move |x| (x, y)))
                .map(|(x, y)| surface[(oy + y) * side + ox + x]);
            if let StageKind::Wfc { .. } = stage.kind {
                return Ok(Product::Categories(Categories {
                    chunk,
                    size: self.size,
                    values: values.map(|category| category as u8).collect(),
                }));
            }
            return Ok(Product::Field(Field {
                chunk,
                size: self.size,
                values: values.collect(),
            }));
        }
        if let StageKind::Cave { region, rooms, .. } = &stage.kind {
            let region = region_of(chunk, *region);
            let plan = &self.caves[&(index, region)];
            let [sx, sy] = self.size.map(i64::from);
            let (low, high) = (
                [i64::from(chunk.x) * sx, i64::from(chunk.y) * sy],
                [i64::from(chunk.x) * sx + sx, i64::from(chunk.y) * sy + sy],
            );
            let id_stage = point_stage_id(stage.salt);
            return Ok(Product::Stamps(
                plan.rooms
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, placed)| {
                        let room = &rooms[placed.room];
                        let [width, depth] = [i64::from(room.size.0), i64::from(room.size.1)];
                        let max = [placed.min[0] + width, placed.min[1] + depth];
                        let overlaps = placed.min[0] < high[0]
                            && low[0] < max[0]
                            && placed.min[1] < high[1]
                            && low[1] < max[1];
                        if !overlaps {
                            return None;
                        }
                        let centre = (placed.min[0] + width / 2, placed.min[1] + depth / 2);
                        let owner = ChunkCoord::new(
                            i32::try_from(centre.0.div_euclid(sx)).expect("a chunk coordinate"),
                            i32::try_from(centre.1.div_euclid(sy)).expect("a chunk coordinate"),
                            0,
                        );
                        let cell = (centre.1.rem_euclid(sy) * sx + centre.0.rem_euclid(sx)) as u32;
                        Some(Stamp {
                            id: InstanceId::new(owner, id_stage, cell, slot as u16),
                            site: SiteId::Region(region.0, region.1),
                            piece: Arc::from(room.name.as_str()),
                            position: [
                                placed.min[0] as f32 + width as f32 / 2.0,
                                placed.min[1] as f32 + depth as f32 / 2.0,
                                placed.floor,
                            ],
                            turn: 0.0,
                            min: placed.min,
                            max,
                        })
                    })
                    .collect(),
            ));
        }
        if let StageKind::Deposit { .. } | StageKind::Spawn { .. } = &stage.kind {
            let region = region_of(chunk, self.pack.cave_region(index));
            let [sx, sy] = self.size.map(i64::from);
            let column = |point: &Point| {
                [
                    point.position[0].floor() as i64,
                    point.position[1].floor() as i64,
                ]
            };
            return Ok(Product::Points(
                self.budgeted[&(index, region)]
                    .iter()
                    .filter(|point| {
                        let [x, y] = column(point);
                        x.div_euclid(sx) == i64::from(chunk.x)
                            && y.div_euclid(sy) == i64::from(chunk.y)
                    })
                    .cloned()
                    .collect(),
            ));
        }
        if let StageKind::Tunnels { cave, .. } = &stage.kind {
            let cave = self.pack.index(cave).expect("linked when loaded");
            let StageKind::Cave { region, .. } = self.pack.stages[cave].kind else {
                unreachable!("a Tunnels stage joins a Cave stage's rooms")
            };
            let (min, max) = self.chunk_rect(chunk);
            return Ok(Product::Curves(
                self.tunnels[&(index, region_of(chunk, region))]
                    .iter()
                    .filter(|curve| curve.touches(min, max))
                    .cloned()
                    .collect(),
            ));
        }
        if let StageKind::Locations { region, .. } = &stage.kind {
            let placed = &self.placed[&(index, region_of(chunk, *region))];
            return Ok(Product::Sites(
                placed
                    .sites
                    .iter()
                    .filter(|site| site.overlaps(chunk))
                    .cloned()
                    .collect(),
            ));
        }
        if let StageKind::TableSites { .. } = &stage.kind {
            let (height, reach) = stage.inputs[0];
            let view = self.view(index, chunk, height, reach);
            let mut sites = Vec::new();
            let footprints = self.footprints.get(&index).ok_or(StageError::NoFacts)?;
            for footprint in footprints.iter() {
                let site = Site {
                    id: SiteId::Row(footprint.row.clone()),
                    kind: None,
                    min: footprint.min,
                    max: footprint.max,
                    height: 0.0,
                };
                if site.overlaps(chunk) {
                    sites.push(Site {
                        height: self.footprint_height(site.min, site.max, |x, y| view.get(x, y))?,
                        ..site
                    });
                }
            }
            return Ok(Product::Sites(sites));
        }
        if let StageKind::Sites {
            region,
            size,
            chance,
            ..
        } = &stage.kind
        {
            let (height, reach) = stage.inputs[0];
            let view = self.view_over(
                index,
                height,
                self.needed_box(chunk, reach),
                reach.cells(self.size)[0],
            );
            let owner = (
                chunk.x.div_euclid(*region as i32),
                chunk.y.div_euclid(*region as i32),
            );
            let site = self.site(stage.salt, owner, *region, *size, *chance, |x, y| {
                view.get(x, y)
            })?;
            return Ok(Product::Sites(
                site.filter(|site| site.overlaps(chunk))
                    .into_iter()
                    .collect(),
            ));
        }
        if let StageKind::Scatter { .. } = &stage.kind {
            return self.scatter(index, chunk, None).map(Product::Points);
        }
        if let StageKind::Embed { .. } = &stage.kind {
            return self.embed(index, chunk).map(Product::Points);
        }
        if let Some(region) = stage.kind.job_region() {
            let curves = &self.regions[&(index, region_of(chunk, region))].curves;
            let (min, max) = self.chunk_rect(chunk);
            return Ok(Product::Curves(
                curves
                    .iter()
                    .filter(|curve| curve.touches(min, max))
                    .cloned()
                    .collect(),
            ));
        }
        if let StageKind::TableCurves { table, .. } = &stage.kind {
            let rows = self
                .facts
                .as_ref()
                .ok_or(StageError::NoFacts)?
                .table(table)
                .expect("linked when loaded");
            let (min, max) = self.chunk_rect(chunk);
            return Ok(Product::Curves(
                rows.rows
                    .iter()
                    .map(|row| self.table_curve(index, rows, row))
                    .filter(|curve| curve.touches(min, max))
                    .collect(),
            ));
        }
        if let StageKind::Apply { .. } = &stage.kind {
            return self.apply(index, chunk).map(Product::Field);
        }
        if let StageKind::Carve { .. } = &stage.kind {
            return self.carve(index, chunk).map(Product::Volume);
        }
        if let StageKind::Top { .. } = &stage.kind {
            let (volume, _) = stage.inputs[0];
            let Some(Product::Volume(volume)) =
                self.products.get(&(volume, chunk)).map(Arc::as_ref)
            else {
                unreachable!("inputs are generated before the stages that read them")
            };
            return Ok(Product::Field(top(volume, stage.scale)));
        }
        let views: BTreeMap<usize, FieldView<'_>> = stage
            .inputs
            .iter()
            .filter(|&&(input, _)| {
                matches!(
                    self.pack.stages[input].kind.output(),
                    Output::Field | Output::Categories
                )
            })
            .map(|&(input, reach)| (input, self.view(index, chunk, input, reach)))
            .collect();
        let read = |name: &str, x: i64, y: i64| {
            views[&self.pack.index(name).expect("linked when loaded")].get(x, y)
        };
        if let StageKind::Volume {
            density,
            bottom,
            top,
            materials: kinds,
        } = &stage.kind
        {
            // A voxel reads its inputs at its own column, the same at every level of it: each is
            // read once for the chunk's columns, and what lies beyond them through the views.
            let columns = views
                .keys()
                .map(|&input| {
                    InputWindow::read(&self.pack.stages[input].name, chunk, self.size, 0, &read)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let read = |name: &str, x: i64, y: i64| match columns
                .iter()
                .find(|window| window.input == name)
                .and_then(|window| window.get(x, y))
            {
                Some(value) => Ok(value),
                None => read(name, x, y),
            };
            let [sx, sy] = self.size;
            let levels = top.abs_diff(*bottom);
            let names = &self.categories[index];
            let mut values = Vec::with_capacity((sx * sy * levels) as usize);
            let mut materials = Vec::new();
            for level in *bottom..*top {
                // The voxel's centre in WFC cells, as a column's is.
                let height = (level as f32 + 0.5) * stage.scale as f32;
                for y in 0..sy {
                    for x in 0..sx {
                        let column = [
                            i64::from(chunk.x) * i64::from(sx) + i64::from(x),
                            i64::from(chunk.y) * i64::from(sy) + i64::from(y),
                        ];
                        let place = ColumnPlace {
                            height: Some(height),
                            ..self.place(index, column, &read)
                        };
                        values.push(evaluate(density, &place)?);
                        if let Some(kinds) = kinds {
                            materials.push(first_rule(
                                &kinds.rules,
                                &kinds.otherwise,
                                names,
                                &place,
                            )?);
                        }
                    }
                }
            }
            return Ok(Product::Volume(Volume {
                chunk,
                size: [sx, sy, levels],
                bottom: *bottom,
                values,
                materials,
            }));
        }
        if let StageKind::Aquifer {
            volume,
            cell,
            level,
            materials: kinds,
            barrier,
        } = &stage.kind
        {
            let rock_index = self.pack.index(volume).expect("linked when loaded");
            let Some(Product::Volume(rock)) =
                self.products.get(&(rock_index, chunk)).map(Arc::as_ref)
            else {
                unreachable!("inputs are generated before the stages that read them")
            };
            let world = (self.seed as u32) ^ ((self.seed >> 32) as u32);
            let names = &self.categories[index];
            let [sx, sy, levels] = rock.size;
            let mut values = Vec::with_capacity(rock.values.len());
            let mut materials = Vec::new();
            for step in 0..levels {
                let z = (rock.bottom + step as i32) as f32 + 0.5;
                for y in 0..sy {
                    for x in 0..sx {
                        let column = [
                            i64::from(chunk.x) * i64::from(sx) + i64::from(x),
                            i64::from(chunk.y) * i64::from(sy) + i64::from(y),
                        ];
                        let pools = pools(world ^ stage.salt, *cell, *level, column, z);
                        let pool = pools[0].level;
                        let mut value = (pool - z).min(-rock.get(x, y, step));
                        if let Some(half) = barrier {
                            value = value.min(-barrier_value(&pools, *half, z));
                        }
                        values.push(value);
                        if let Some(kinds) = kinds {
                            let place = ColumnPlace {
                                height: Some(pool),
                                ..self.place(index, column, &read)
                            };
                            materials.push(first_rule(
                                &kinds.rules,
                                &kinds.otherwise,
                                names,
                                &place,
                            )?);
                        }
                    }
                }
            }
            return Ok(Product::Volume(Volume {
                chunk,
                size: rock.size,
                bottom: rock.bottom,
                values,
                materials,
            }));
        }
        if let StageKind::Rules { .. }
        | StageKind::Area { .. }
        | StageKind::Nearest { .. }
        | StageKind::Painted { .. }
        | StageKind::Wang { .. } = &stage.kind
        {
            let [sx, sy] = self.size;
            let mut values = Vec::with_capacity((sx * sy) as usize);
            for y in 0..sy {
                for x in 0..sx {
                    let column = [
                        i64::from(chunk.x) * i64::from(sx) + i64::from(x),
                        i64::from(chunk.y) * i64::from(sy) + i64::from(y),
                    ];
                    values.push(match &stage.kind {
                        StageKind::Area { input, distance } => {
                            area(input, *distance, column, &read)?
                        }
                        _ => self.categorise(index, column, &read)?,
                    });
                }
            }
            return Ok(Product::Categories(Categories {
                chunk,
                size: self.size,
                values,
            }));
        }
        let near: Vec<Levelled> = match &stage.kind {
            StageKind::Flatten { .. } => {
                let (sites, reach) = stage.inputs[1];
                self.levelled_near(index, chunk, sites, reach)
            }
            _ => Vec::new(),
        };
        let [sx, sy] = self.size;
        // The inputs the stage reads around each column, read once for the chunk.
        let around: Vec<(&str, i64)> = match &stage.kind {
            StageKind::Field(expr) => {
                let mut blends: BTreeMap<usize, i64> = BTreeMap::new();
                expr.visit(&mut |inner| {
                    if let Expr::Match { input, blend, .. } = inner {
                        let input = self.pack.index(input).expect("linked when loaded");
                        let reach = blends.entry(input).or_default();
                        *reach = (*reach).max(i64::from(*blend));
                    }
                });
                blends
                    .into_iter()
                    .map(|(input, reach)| (self.pack.stages[input].name.as_str(), reach))
                    .collect()
            }
            StageKind::Blur { input, radius } | StageKind::Delta { input, radius } => {
                vec![(input.as_str(), i64::from(*radius))]
            }
            StageKind::Erode { input, smooth, .. } => vec![(input.as_str(), i64::from(*smooth))],
            _ => Vec::new(),
        };
        let windows = around
            .into_iter()
            .map(|(input, reach)| InputWindow::read(input, chunk, self.size, reach, &read))
            .collect::<Result<Vec<_>, _>>()?;
        // A stage reading one input around each column reads it from that input's window.
        let windowed = |x: i64, y: i64| Ok(windows[0].within(x, y));
        let first = [
            i64::from(chunk.x) * i64::from(sx),
            i64::from(chunk.y) * i64::from(sy),
        ];
        // A wide Max's terms that cannot win anywhere in the chunk are not evaluated.
        let pruned = match &stage.kind {
            StageKind::Field(expr) => pruned_over(
                expr,
                first,
                [first[0] + i64::from(sx) - 1, first[1] + i64::from(sy) - 1],
                stage.scale,
            ),
            _ => None,
        };
        let mut values = Vec::with_capacity((sx * sy) as usize);
        for y in 0..sy {
            for x in 0..sx {
                let column = [
                    i64::from(chunk.x) * i64::from(sx) + i64::from(x),
                    i64::from(chunk.y) * i64::from(sy) + i64::from(y),
                ];
                let value = match &stage.kind {
                    StageKind::Field(expr) => evaluate(
                        pruned.as_ref().unwrap_or(expr),
                        &ColumnPlace {
                            windows: &windows,
                            ..self.place(index, column, &read)
                        },
                    )?,
                    StageKind::Blur { radius, .. } => blur(*radius, column, windowed)?,
                    StageKind::Delta { radius, .. } => delta(*radius, column, windowed)?,
                    StageKind::Horizon {
                        input,
                        reach,
                        directions,
                    } => horizon(input, *reach, *directions, stage.scale, column, &read)?,
                    StageKind::Erode { .. } => eroded(self.seed, stage, column, windowed)?,
                    StageKind::Flatten { height, blend, .. } => {
                        let view = &views[&self.pack.index(height).expect("linked when loaded")];
                        let base = view.get(column[0], column[1])?;
                        let nearest = near
                            .iter()
                            .map(|footprint| (footprint.distance(column[0], column[1]), footprint))
                            .min_by(|a, b| a.0.total_cmp(&b.0));
                        match nearest {
                            Some((0.0, footprint)) => footprint.height,
                            Some((distance, footprint)) if distance < *blend as f32 => {
                                let t = distance / *blend as f32;
                                let t = t * t * (3.0 - 2.0 * t);
                                footprint.height + (base - footprint.height) * t
                            }
                            _ => base,
                        }
                    }
                    StageKind::Sites { .. }
                    | StageKind::Nearest { .. }
                    | StageKind::Painted { .. }
                    | StageKind::Wang { .. }
                    | StageKind::Volume { .. }
                    | StageKind::Carve { .. }
                    | StageKind::Top { .. }
                    | StageKind::Embed { .. }
                    | StageKind::Aquifer { .. }
                    | StageKind::Cave { .. }
                    | StageKind::Tunnels { .. }
                    | StageKind::Deposit { .. }
                    | StageKind::Spawn { .. }
                    | StageKind::Area { .. }
                    | StageKind::TableSites { .. }
                    | StageKind::Locations { .. }
                    | StageKind::TableCurves { .. }
                    | StageKind::Apply { .. }
                    | StageKind::Solve { .. }
                    | StageKind::Scatter { .. }
                    | StageKind::Assemble { .. }
                    | StageKind::Rules { .. }
                    | StageKind::Region { .. }
                    | StageKind::Rivers { .. }
                    | StageKind::Network { .. }
                    | StageKind::Lakes { .. }
                    | StageKind::Droplets { .. }
                    | StageKind::Talus { .. }
                    | StageKind::Glacier { .. }
                    | StageKind::Uplift { .. }
                    | StageKind::Connected { .. }
                    | StageKind::Passages { .. }
                    | StageKind::Wfc { .. } => {
                        unreachable!("handled above")
                    }
                };
                values.push(value);
            }
        }
        Ok(Product::Field(Field {
            chunk,
            size: self.size,
            values,
        }))
    }

    /// Carve stage `index`'s volume for `chunk`: its input volume there with its levelled sites'
    /// slabs filled and the air above them emptied, then each voxel less than a cell outside a
    /// tunnel or room, or inside one, lowered to how far outside the nearest it is.
    fn carve(&self, index: usize, chunk: ChunkCoord) -> Result<Volume, StageError> {
        let stage = &self.pack.stages[index];
        let StageKind::Carve {
            volume,
            tunnels,
            rooms,
            level,
            barriers,
        } = &stage.kind
        else {
            unreachable!("called for Carve stages")
        };
        let input = |name: &str| -> (usize, Reach) {
            let at = self.pack.index(name).expect("linked when loaded");
            let (_, reach) = stage
                .inputs
                .iter()
                .find(|(input, _)| *input == at)
                .expect("read when the pack loads");
            (at, *reach)
        };
        let product = |at: usize| {
            self.products
                .get(&(at, chunk))
                .expect("inputs are generated before the stages that read them")
                .as_ref()
        };
        let Product::Volume(base) = product(input(volume).0) else {
            unreachable!("inputs are type checked when the pack loads")
        };
        let mut carved = base.clone();
        // Every tunnel within reach once, in the order of their ids.
        let mut curves: BTreeMap<CurveId, &Curve> = BTreeMap::new();
        let heights = if let Some(tunnels) = tunnels {
            let (at, reach) = input(&tunnels.curves);
            for (_, product) in self.inputs_within(index, chunk, at, reach.cells(self.size)) {
                let Product::Curves(near) = product else {
                    unreachable!("inputs are type checked when the pack loads")
                };
                for curve in near {
                    let wrong = |message: String| StageError::Curve {
                        stage: stage.name.clone(),
                        curve: curve.id.clone(),
                        message,
                    };
                    if curve.heights.is_empty() && tunnels.height.is_none() {
                        return Err(wrong(
                            "it lies on the ground plane, and its tunnels name no height field"
                                .to_owned(),
                        ));
                    }
                    if !curve.heights.is_empty() && curve.heights.len() != curve.points.len() {
                        return Err(wrong(format!(
                            "{} heights for {} points",
                            curve.heights.len(),
                            curve.points.len()
                        )));
                    }
                    if let Some(wide) = curve
                        .values
                        .iter()
                        .find(|&&r| !(0.0..=tunnels.max_radius as f32).contains(&r))
                    {
                        return Err(StageError::Curve {
                            stage: stage.name.clone(),
                            curve: curve.id.clone(),
                            message: format!(
                                "a radius of {wide}; 0 to {} are allowed",
                                tunnels.max_radius
                            ),
                        });
                    }
                    curves.insert(curve.id.clone(), curve);
                }
            }
            let ground = tunnels.height.as_ref().map(|height| {
                let (at, reach) = input(height);
                self.view(index, chunk, at, reach)
            });
            Some((ground, tunnels.depth))
        } else {
            None
        };
        // Each room within reach once, by id, as a box from its lowest corner to its highest, in
        // cells.
        let mut boxes: BTreeMap<InstanceId, ([f32; 3], [f32; 3])> = BTreeMap::new();
        if let Some(rooms) = rooms {
            let (at, reach) = input(rooms);
            // Each room's height, by its name.
            let heights: BTreeMap<&str, u32> = match &self.pack.stages[at].kind {
                StageKind::Assemble { pieces, .. } => pieces
                    .iter()
                    .map(|piece| (piece.name.as_str(), piece.size.2))
                    .collect(),
                StageKind::Cave { rooms, .. } => rooms
                    .iter()
                    .map(|room| (room.name.as_str(), room.size.2))
                    .collect(),
                _ => unreachable!("inputs are type checked when the pack loads"),
            };
            let stamps = self
                .inputs_within(index, chunk, at, reach.cells(self.size))
                .flat_map(|(_, product)| match product {
                    Product::Stamps(stamps) => stamps.iter(),
                    _ => unreachable!("inputs are type checked when the pack loads"),
                });
            for stamp in stamps {
                let height = heights[&*stamp.piece];
                let floor = stamp.position[2];
                boxes.insert(
                    stamp.id,
                    (
                        [stamp.min[0] as f32, stamp.min[1] as f32, floor],
                        [
                            stamp.max[0] as f32,
                            stamp.max[1] as f32,
                            floor + height as f32,
                        ],
                    ),
                );
            }
        }
        // Each levelled site's slab to fill and the open air above it, as boxes in cells.
        let mut slabs: Vec<([f32; 3], [f32; 3])> = Vec::new();
        let mut air: Vec<([f32; 3], [f32; 3])> = Vec::new();
        if let Some(level) = level {
            let (at, reach) = input(&level.sites);
            for footprint in self.levelled_near(index, chunk, at, reach) {
                let (min, max) = (
                    [footprint.min[0] as f32, footprint.min[1] as f32],
                    [footprint.max[0] as f32, footprint.max[1] as f32],
                );
                let floor = footprint.height;
                slabs.push((
                    [min[0], min[1], floor - level.depth as f32],
                    [max[0], max[1], floor],
                ));
                air.push((
                    [min[0], min[1], floor],
                    [max[0], max[1], floor + level.clear as f32],
                ));
            }
        }
        // The pools whose barriers are filled: the Aquifer stage's hash stream, cells, levels and
        // barrier.
        let walls = barriers.as_ref().map(|name| {
            let aquifer = &self.pack.stages[self.pack.index(name).expect("linked when loaded")];
            let StageKind::Aquifer {
                cell,
                level,
                barrier: Some(half),
                ..
            } = &aquifer.kind
            else {
                unreachable!("checked when the pack loads")
            };
            let world = (self.seed as u32) ^ ((self.seed >> 32) as u32);
            (world ^ aquifer.salt, *cell, *level, *half)
        });
        let [sx, sy, levels] = carved.size;
        for level in 0..levels {
            let z = (carved.bottom + level as i32) as f32 + 0.5;
            for y in 0..sy {
                for x in 0..sx {
                    let column = [
                        i64::from(chunk.x) * i64::from(sx) + i64::from(x),
                        i64::from(chunk.y) * i64::from(sy) + i64::from(y),
                    ];
                    let at = [column[0] as f32 + 0.5, column[1] as f32 + 0.5, z];
                    let value = &mut carved.values[((level * sy + y) * sx + x) as usize];
                    // Sites are levelled first, so a tunnel or room still cuts through a site's
                    // slab; each only within a cell of its box.
                    for (low, high) in &slabs {
                        let outside = box_distance(at, *low, *high);
                        if outside < CARVE_MARGIN {
                            *value = value.max(-outside);
                        }
                    }
                    for (low, high) in &air {
                        let outside = box_distance(at, *low, *high);
                        if outside < CARVE_MARGIN {
                            *value = value.min(outside);
                        }
                    }
                    // Only within a cell of a wall, which is all a surface there reads, so a voxel
                    // reads what is within reach of its column.
                    let mut outside = CARVE_MARGIN;
                    if let Some((ground, depth)) = &heights {
                        for curve in curves.values() {
                            let distance = if curve.heights.is_empty() {
                                let ground = ground.as_ref().expect("checked for every curve");
                                tunnel_distance(curve, at, ground, *depth)?
                            } else {
                                tube_distance(curve, at, *depth)
                            };
                            outside = outside.min(distance);
                        }
                    }
                    for (low, high) in boxes.values() {
                        outside = outside.min(box_distance(at, *low, *high));
                    }
                    if outside < CARVE_MARGIN {
                        *value = value.min(outside);
                    }
                    if let Some((stream, cell, levels, half)) = walls {
                        let pools = pools(stream, cell, levels, column, z);
                        *value = value.max(barrier_value(&pools, half, z));
                    }
                }
            }
        }
        Ok(carved)
    }

    /// Apply stage `index`'s field for `chunk`: its height with the curves near each column drawn
    /// in.
    fn apply(&self, index: usize, chunk: ChunkCoord) -> Result<Field, StageError> {
        let stage = &self.pack.stages[index];
        let StageKind::Apply {
            max_radius,
            blend,
            profile,
            ..
        } = &stage.kind
        else {
            unreachable!("called for Apply stages")
        };
        let (height, reach) = stage.inputs[0];
        let heights = self.view(index, chunk, height, reach);
        let (input, reach) = stage.inputs[1];
        // Every curve within reach once, in the order of their ids, so a tie always goes the same
        // way.
        let mut curves: BTreeMap<CurveId, &Curve> = BTreeMap::new();
        for (_, product) in self.inputs_within(index, chunk, input, reach.cells(self.size)) {
            let Product::Curves(near) = product else {
                unreachable!("inputs are type checked when the pack loads")
            };
            for curve in near {
                if let Some(wide) = curve
                    .values
                    .iter()
                    .find(|&&r| !(0.0..=*max_radius as f32).contains(&r))
                {
                    return Err(StageError::Curve {
                        stage: stage.name.clone(),
                        curve: curve.id.clone(),
                        message: format!("a radius of {wide}; 0 to {max_radius} are allowed"),
                    });
                }
                curves.insert(curve.id.clone(), curve);
            }
        }
        let blend = *blend as f32;
        let [sx, sy] = self.size;
        let mut values = Vec::with_capacity((sx * sy) as usize);
        for y in 0..sy {
            for x in 0..sx {
                let column = [
                    i64::from(chunk.x) * i64::from(sx) + i64::from(x),
                    i64::from(chunk.y) * i64::from(sy) + i64::from(y),
                ];
                let base = heights.get(column[0], column[1])?;
                let at = [column[0] as f32 + 0.5, column[1] as f32 + 0.5];
                // The curve that weighs most here, and the point of its centre line nearest.
                let mut best: Option<(f32, [f32; 2])> = None;
                for curve in curves.values() {
                    for (i, pair) in curve.points.windows(2).enumerate() {
                        let (a, b) = (pair[0], pair[1]);
                        let along = [b[0] - a[0], b[1] - a[1]];
                        let length = along[0] * along[0] + along[1] * along[1];
                        let t = if length == 0.0 {
                            0.0
                        } else {
                            (((at[0] - a[0]) * along[0] + (at[1] - a[1]) * along[1]) / length)
                                .clamp(0.0, 1.0)
                        };
                        let nearest = [a[0] + along[0] * t, a[1] + along[1] * t];
                        let distance = libm::hypotf(at[0] - nearest[0], at[1] - nearest[1]);
                        let radius = curve.values[i] + (curve.values[i + 1] - curve.values[i]) * t;
                        let weight = if distance <= radius {
                            1.0
                        } else if distance < radius + blend {
                            let s = (distance - radius) / blend;
                            1.0 - s * s * (3.0 - 2.0 * s)
                        } else {
                            continue;
                        };
                        if best.is_none_or(|(known, _)| weight > known) {
                            best = Some((weight, nearest));
                        }
                    }
                }
                values.push(match best {
                    None => base,
                    Some((weight, nearest)) => {
                        let centre =
                            heights.get(nearest[0].floor() as i64, nearest[1].floor() as i64)?;
                        let target = match profile {
                            Profile::Level => centre,
                            Profile::Carve(depth) => centre - depth,
                        };
                        base + (target - base) * weight
                    }
                });
            }
        }
        Ok(Field {
            chunk,
            size: self.size,
            values,
        })
    }

    /// Embed stage `index`'s points in `chunk`: each block's candidates whose column lies in the
    /// chunk, kept where the volume is solid at their height and the stage's conditions hold.
    fn embed(&self, index: usize, chunk: ChunkCoord) -> Result<Vec<Point>, StageError> {
        let stage = &self.pack.stages[index];
        let StageKind::Embed {
            kind,
            volume,
            spacing,
            count,
            between,
            when,
        } = &stage.kind
        else {
            unreachable!("called for Embed stages")
        };
        let volume_index = self.pack.index(volume).expect("linked when loaded");
        let Some(Product::Volume(rock)) =
            self.products.get(&(volume_index, chunk)).map(Arc::as_ref)
        else {
            unreachable!("inputs are generated before the stages that read them")
        };
        let views: BTreeMap<usize, FieldView<'_>> = stage
            .inputs
            .iter()
            .filter(|&&(input, _)| {
                matches!(
                    self.pack.stages[input].kind.output(),
                    Output::Field | Output::Categories
                )
            })
            .map(|&(input, reach)| (input, self.view(index, chunk, input, reach)))
            .collect();
        let read = |name: &str, x: i64, y: i64| {
            views[&self.pack.index(name).expect("linked when loaded")].get(x, y)
        };
        let world = (self.seed as u32) ^ ((self.seed >> 32) as u32);
        let spacing = i64::from(*spacing);
        let [sx, sy] = [i64::from(self.size[0]), i64::from(self.size[1])];
        let (x0, y0) = (i64::from(chunk.x) * sx, i64::from(chunk.y) * sy);
        let blocks = |low: i64, high: i64| low.div_euclid(spacing)..=high.div_euclid(spacing);
        let point_stage = point_stage_id(stage.salt);
        let kind: Arc<str> = Arc::from(kind.as_str());
        let mut points = Vec::new();
        for by in blocks(y0, y0 + sy - 1) {
            for bx in blocks(x0, x0 + sx - 1) {
                let many = count.0
                    + pcg3d([world ^ stage.salt ^ COUNT_STREAM, bx as u32, by as u32])[0]
                        % (count.1 - count.0 + 1);
                for slot in 0..many {
                    let [place, depth, turn] = pcg3d([
                        world ^ stage.salt,
                        bx as u32,
                        (by as u32) ^ 0x5bd1_e995 ^ slot.wrapping_mul(0x9E37_79B9),
                    ]);
                    let column = [
                        bx * spacing + i64::from(place) % spacing,
                        by * spacing + i64::from(place >> 16) % spacing,
                    ];
                    let (x, y) = (column[0] - x0, column[1] - y0);
                    if !((0..sx).contains(&x) && (0..sy).contains(&y)) {
                        continue;
                    }
                    let z = between.0 + (between.1 - between.0) * unit(depth);
                    if value_at(rock, x as u32, y as u32, z) <= 0.0 {
                        continue;
                    }
                    let place = ColumnPlace {
                        height: Some(z),
                        ..self.place(index, column, &read)
                    };
                    let mut holds_all = true;
                    for condition in when {
                        if !holds(condition, &place)? {
                            holds_all = false;
                            break;
                        }
                    }
                    if !holds_all {
                        continue;
                    }
                    let fraction = (
                        f32::from((turn & 0xFF) as u8) / 256.0,
                        f32::from(((turn >> 8) & 0xFF) as u8) / 256.0,
                    );
                    let cell = (y * sx + x) as u32;
                    points.push(Point {
                        id: InstanceId::new(chunk, point_stage, cell, slot as u16),
                        kind: Arc::clone(&kind),
                        position: [
                            column[0] as f32 + fraction.0,
                            column[1] as f32 + fraction.1,
                            z,
                        ],
                        turn: unit(turn.rotate_left(16)),
                        scale: 1.0,
                        up: [0.0, 0.0, 1.0],
                        variant: 0,
                        random: 0.0,
                        stretch: 1.0,
                        appearance: [0.0; MAX_APPEARANCE],
                    });
                }
            }
        }
        Ok(points)
    }

    /// The points of Scatter stage `index` whose column lies in `chunk`.
    ///
    /// Every block of `spacing` columns has `count` candidates, each at a hashed column, with a
    /// hashed priority. A candidate passes its own tests (chance, height, slope, conditions,
    /// water, sites) from what lies at and around its column, and is kept if it passes and no
    /// candidate that also passes, of higher priority, lies closer than `apart`. A kept candidate
    /// is the first point of its group; the others scatter around it and each passes the same tests
    /// at its own column. Everything a decision reads is within the stage's reach, so a chunk's
    /// points are the same whatever else has been generated.
    fn scatter(
        &self,
        index: usize,
        chunk: ChunkCoord,
        mut report: Option<&mut Vec<Judgement>>,
    ) -> Result<Vec<Point>, StageError> {
        let stage = &self.pack.stages[index];
        let StageKind::Scatter {
            kind,
            kinds,
            variants,
            height,
            spacing,
            count,
            group,
            chance,
            density,
            between,
            max_slope,
            when,
            water,
            avoid,
            block,
            apart,
            scale,
            clump,
            stretch,
            tilt,
            align,
            appearance,
        } = &stage.kind
        else {
            unreachable!("called for Scatter stages")
        };
        let views: BTreeMap<usize, FieldView<'_>> = stage
            .inputs
            .iter()
            .filter(|&&(input, _)| {
                matches!(
                    self.pack.stages[input].kind.output(),
                    Output::Field | Output::Categories
                )
            })
            .map(|&(input, reach)| (input, self.view(index, chunk, input, reach)))
            .collect();
        let read = |name: &str, x: i64, y: i64| {
            views[&self.pack.index(name).expect("linked when loaded")].get(x, y)
        };
        let heights = &views[&self.pack.index(height).expect("linked when loaded")];
        let avoided = match avoid {
            Some((name, _)) => {
                let input = self.pack.index(name).expect("linked when loaded");
                let (_, reach) = *stage
                    .inputs
                    .iter()
                    .find(|&&(known, _)| known == input)
                    .expect("linked when loaded");
                self.levelled_near(index, chunk, input, reach)
            }
            None => Vec::new(),
        };
        let margin = avoid.as_ref().map_or(0, |(_, margin)| *margin);
        // Every point of a blocking stage within reach, with the clearance kept from it.
        let mut blockers: Vec<([f32; 2], f32)> = Vec::new();
        for (name, clearance) in block {
            let input = self.pack.index(name).expect("linked when loaded");
            let (_, reach) = *stage
                .inputs
                .iter()
                .find(|&&(known, _)| known == input)
                .expect("linked when loaded");
            for (_, product) in self.inputs_within(index, chunk, input, reach.cells(self.size)) {
                let Product::Points(points) = product else {
                    unreachable!("inputs are type checked when the pack loads")
                };
                blockers.extend(
                    points
                        .iter()
                        .map(|point| ([point.position[0], point.position[1]], *clearance)),
                );
            }
        }
        let world = (self.seed as u32) ^ ((self.seed >> 32) as u32);
        let spacing = i64::from(*spacing);
        let threshold = (f64::from(*chance) * 4_294_967_296.0) as u64;
        let [sx, sy] = [i64::from(self.size[0]), i64::from(self.size[1])];
        let (x0, y0) = (i64::from(chunk.x) * sx, i64::from(chunk.y) * sy);
        let apart = i64::from(*apart);
        let radius = group.map_or(0.0, |group| group.radius);
        // Candidates up to a group's radius beyond the chunk can have points in it, and those are
        // crowded by candidates up to `apart` further out.
        let reach = apart + radius.ceil() as i64;
        let blocks = |low: i64, high: i64| low.div_euclid(spacing)..=high.div_euclid(spacing);
        let mut candidates: Vec<Candidate> = Vec::new();
        for by in blocks(y0 - reach, y0 + sy - 1 + reach) {
            for bx in blocks(x0 - reach, x0 + sx - 1 + reach) {
                let many = count.0
                    + pcg3d([world ^ stage.salt ^ COUNT_STREAM, bx as u32, by as u32])[0]
                        % (count.1 - count.0 + 1);
                for slot in 0..many {
                    let [place, rank, turn] = pcg3d([
                        world ^ stage.salt,
                        bx as u32,
                        (by as u32) ^ 0x5bd1_e995 ^ slot.wrapping_mul(0x9E37_79B9),
                    ]);
                    let column = (
                        bx * spacing + i64::from(place) % spacing,
                        by * spacing + i64::from(place >> 16) % spacing,
                    );
                    let near = (x0 - reach..=x0 + sx - 1 + reach).contains(&column.0)
                        && (y0 - reach..=y0 + sy - 1 + reach).contains(&column.1);
                    if !near {
                        continue;
                    }
                    let fraction = (
                        f32::from((rank & 0xFF) as u8) / 256.0,
                        f32::from(((rank >> 8) & 0xFF) as u8) / 256.0,
                    );
                    // Existence has a hash of its own: drawn from `turn`, every candidate that
                    // exists would turn by less than `chance` of a full turn.
                    let chance = pcg3d([
                        world ^ stage.salt ^ CHANCE_STREAM,
                        bx as u32,
                        (by as u32) ^ 0x5bd1_e995 ^ slot.wrapping_mul(0x9E37_79B9),
                    ])[0];
                    candidates.push(Candidate {
                        column,
                        at: (column.0 as f32 + fraction.0, column.1 as f32 + fraction.1),
                        priority: (rank, bx, by, slot),
                        slot,
                        turn: unit(turn),
                        exists: u64::from(chance) < threshold,
                    });
                }
            }
        }
        // The ground's steeper rise per column there, along x or y; read only by a stage with
        // `max_slope`, whose height reaches the neighbours.
        let slope = |x: i64, y: i64| -> Result<f32, StageError> {
            let along_x = (heights.get(x + 1, y)? - heights.get(x - 1, y)?).abs() / 2.0;
            let along_y = (heights.get(x, y + 1)? - heights.get(x, y - 1)?).abs() / 2.0;
            Ok(along_x.max(along_y))
        };
        // The water's level there; read only by a stage with `water`, in a pack with water.
        let water_level = |x: i64, y: i64| -> Result<f32, StageError> {
            let pack_water = self
                .pack
                .water()
                .expect("a Scatter stage with water is in a pack with water");
            // A lake raises the water above the sea where it lies.
            Ok(match &pack_water.lakes {
                Some(lakes) => pack_water.level.max(read(lakes, x, y)?),
                None => pack_water.level,
            })
        };
        // The density field's value there, 0 to 1; read only by a stage with `density`.
        let density_at = |x: i64, y: i64| -> Result<Option<f32>, StageError> {
            density
                .as_ref()
                .map(|name| read(name, x, y).map(|value| value.clamp(0.0, 1.0)))
                .transpose()
        };
        // The height of a point standing at `at` in `column`, on the ground or on the water if it
        // floats, if it passes the stage's tests there.
        let passes =
            |column: (i64, i64), at: (f32, f32)| -> Result<Result<f32, Rejection>, StageError> {
                let (x, y) = column;
                // Kept as often as the density there, by a hash of the column compared as an
                // integer, so the same on every machine.
                if let Some(value) = density_at(x, y)? {
                    let hash = pcg3d([world ^ stage.salt ^ DENSITY_STREAM, x as u32, y as u32])[0];
                    if u64::from(hash) >= (f64::from(value) * 4_294_967_296.0) as u64 {
                        return Ok(Err(Rejection::Density));
                    }
                }
                let here = heights.get(x, y)?;
                if between.is_some_and(|(low, high)| !(low..=high).contains(&here)) {
                    return Ok(Err(Rejection::Height));
                }
                if let Some(limit) = max_slope
                    && slope(x, y)? > *limit
                {
                    return Ok(Err(Rejection::Slope));
                }
                let place = self.place(index, [x, y], &read);
                for (number, condition) in when.iter().enumerate() {
                    if !holds(condition, &place)? {
                        return Ok(Err(Rejection::Condition(number)));
                    }
                }
                let mut standing = here;
                if let Some(water) = water {
                    let level = water_level(x, y)?;
                    if !(water.depth.0..=water.depth.1).contains(&(level - here)) {
                        return Ok(Err(Rejection::Water));
                    }
                    if water.float {
                        standing = standing.max(level);
                    }
                }
                if avoided
                    .iter()
                    .any(|footprint| footprint.distance(x, y) < margin as f32)
                {
                    return Ok(Err(Rejection::Sites));
                }
                if blockers.iter().any(|&(point, clearance)| {
                    libm::hypotf(point[0] - at.0, point[1] - at.1) < clearance
                }) {
                    return Ok(Err(Rejection::Blocked));
                }
                Ok(Ok(standing))
            };
        let mut heights_of: Vec<Result<f32, Rejection>> = Vec::with_capacity(candidates.len());
        for candidate in &candidates {
            heights_of.push(if candidate.exists {
                passes(candidate.column, candidate.at)?
            } else {
                Err(Rejection::Chance)
            });
        }
        let point_stage = point_stage_id(stage.salt);
        // The kinds to draw from, each with its weight and its number of variants.
        let choices: Vec<(Arc<str>, f32, u32)> = if kinds.is_empty() {
            vec![(Arc::from(kind.as_str()), 1.0, *variants)]
        } else {
            kinds
                .iter()
                .map(|choice| {
                    (
                        Arc::from(choice.kind.as_str()),
                        choice.weight,
                        choice.variants,
                    )
                })
                .collect()
        };
        let total_weight: f32 = choices.iter().map(|choice| choice.1).sum();
        let inside = |(x, y): (i64, i64)| (x0..x0 + sx).contains(&x) && (y0..y0 + sy).contains(&y);
        let mut points = Vec::new();
        for (i, candidate) in candidates.iter().enumerate() {
            let verdict = heights_of[i].and_then(|height| {
                let crowded = candidates.iter().enumerate().any(|(j, other)| {
                    j != i
                        && heights_of[j].is_ok()
                        && other.priority > candidate.priority
                        && ((other.at.0 - candidate.at.0).powi(2)
                            + (other.at.1 - candidate.at.1).powi(2))
                        .sqrt()
                            < apart as f32
                });
                if crowded {
                    Err(Rejection::Spacing)
                } else {
                    Ok(height)
                }
            });
            if let Some(report) = report.as_deref_mut()
                && inside(candidate.column)
            {
                let (x, y) = candidate.column;
                let here = heights.get(x, y)?;
                let place = self.place(index, [x, y], &read);
                let mut conditions = Vec::with_capacity(when.len());
                for condition in when {
                    conditions.push((
                        evaluate(condition.tested(), &place)?,
                        holds(condition, &place)?,
                    ));
                }
                report.push(Judgement {
                    at: [candidate.at.0, candidate.at.1],
                    verdict: verdict.map(|_| ()),
                    readings: Readings {
                        density: density_at(x, y)?,
                        height: here,
                        slope: max_slope.map(|_| slope(x, y)).transpose()?,
                        conditions,
                        water_depth: water
                            .as_ref()
                            .map(|_| water_level(x, y).map(|level| level - here))
                            .transpose()?,
                    },
                });
            }
            let Ok(anchor_height) = verdict else {
                continue;
            };
            let (column, stream) = (
                candidate.column,
                [candidate.column.0 as u32, candidate.column.1 as u32],
            );
            let members = group.map_or(1, |group| {
                group.size.0
                    + pcg3d([world ^ stage.salt ^ GROUP_STREAM, stream[0], stream[1]])[0]
                        % (group.size.1 - group.size.0 + 1)
            });
            // Ids name the candidate's own column, so a member standing in the next chunk still
            // has an id no other point shares.
            let owner = ChunkCoord::new(
                i32::try_from(column.0.div_euclid(sx)).expect("a chunk coordinate"),
                i32::try_from(column.1.div_euclid(sy)).expect("a chunk coordinate"),
                0,
            );
            let cell = (column.1.rem_euclid(sy) * sx + column.0.rem_euclid(sx)) as u32;
            // A candidate's group is of one kind, drawn by weight.
            let mut left = unit(pcg3d([world ^ stage.salt ^ KIND_STREAM, stream[0], stream[1]])[0])
                * total_weight;
            // A candidate's group shares one clump factor of its size.
            let clump_factor = clump.0
                + (clump.1 - clump.0)
                    * unit(pcg3d([world ^ stage.salt ^ CLUMP_STREAM, stream[0], stream[1]])[0]);
            let (kind, _, kind_variants) = choices
                .iter()
                .find(|choice| {
                    let here = left < choice.1;
                    left -= choice.1;
                    here
                })
                .unwrap_or_else(|| choices.last().expect("a Scatter stage has a kind"));
            for member in 0..members {
                let slot = candidate.slot * MAX_SCATTER_SLOTS + member;
                let key = stream[1] ^ slot.wrapping_mul(0x2545_F491);
                let [angle, distance, turn] =
                    pcg3d([world ^ stage.salt ^ GROUP_STREAM, stream[0], key]);
                let (at, turn) = if member == 0 {
                    (candidate.at, candidate.turn)
                } else {
                    let (sin, cos) = sin_cos(unit(angle) * std::f32::consts::TAU);
                    let away = radius * unit(distance).sqrt();
                    (
                        (candidate.at.0 + cos * away, candidate.at.1 + sin * away),
                        unit(turn),
                    )
                };
                let standing = (at.0.floor() as i64, at.1.floor() as i64);
                if !inside(standing) {
                    continue;
                }
                let z = if member == 0 {
                    anchor_height
                } else {
                    match passes(standing, at)? {
                        Ok(z) => z,
                        Err(_) => continue,
                    }
                };
                let [size, lean, aligned] =
                    pcg3d([world ^ stage.salt ^ LOOK_STREAM, stream[0], key]);
                let up = if unit(aligned) < *align {
                    let (x, y) = standing;
                    let along_x = (heights.get(x + 1, y)? - heights.get(x - 1, y)?) / 2.0;
                    let along_y = (heights.get(x, y + 1)? - heights.get(x, y - 1)?) / 2.0;
                    let length = (along_x * along_x + along_y * along_y + 1.0).sqrt();
                    [-along_x / length, -along_y / length, 1.0 / length]
                } else {
                    let degrees = tilt.0 + (tilt.1 - tilt.0) * unit(lean);
                    let (sin, cos) = sin_cos(degrees.to_radians());
                    let (towards_y, towards_x) =
                        sin_cos(unit(lean.rotate_left(16)) * std::f32::consts::TAU);
                    [sin * towards_x, sin * towards_y, cos]
                };
                let [variant, random, tall] =
                    pcg3d([world ^ stage.salt ^ VARIETY_STREAM, stream[0], key]);
                let mut looks = [0.0; MAX_APPEARANCE];
                for (look, name) in looks.iter_mut().zip(appearance) {
                    *look = read(name, standing.0, standing.1)?;
                }
                points.push(Point {
                    id: InstanceId::new(owner, point_stage, cell, slot as u16),
                    kind: Arc::clone(kind),
                    position: [at.0, at.1, z],
                    turn,
                    scale: (scale.0 + (scale.1 - scale.0) * unit(size)) * clump_factor,
                    up,
                    variant: (variant % kind_variants) as u8,
                    random: unit(random),
                    stretch: stretch.0 + (stretch.1 - stretch.0) * unit(tall),
                    appearance: looks,
                });
            }
        }
        Ok(points)
    }

    /// The site of `owner`'s region, if it has one, from the stage's own hash stream: whether it
    /// exists, its size and where it sits inside the region, one chunk in from every edge, and its
    /// height from `height` over its footprint's centre and inner corners.
    fn site(
        &self,
        salt: u32,
        owner: (i32, i32),
        region: u32,
        size: (u32, u32),
        chance: f32,
        height: impl Fn(i64, i64) -> Result<f32, StageError>,
    ) -> Result<Option<Site>, StageError> {
        let world = (self.seed as u32) ^ ((self.seed >> 32) as u32);
        let [exists, dims, place] = pcg3d([world ^ salt, owner.0 as u32, owner.1 as u32]);
        // Existence is an integer comparison, so it is the same on every machine.
        if u64::from(exists) >= (f64::from(chance) * 4_294_967_296.0) as u64 {
            return Ok(None);
        }
        let sizes = size.1 - size.0 + 1;
        let (w, h) = (size.0 + dims % sizes, size.0 + (dims >> 16) % sizes);
        let (ox, oy) = (
            1 + place % (region - w - 1),
            1 + (place >> 16) % (region - h - 1),
        );
        let min = (
            owner.0 * region as i32 + ox as i32,
            owner.1 * region as i32 + oy as i32,
        );
        let max = (min.0 + w as i32, min.1 + h as i32);
        Ok(Some(Site {
            id: SiteId::Region(owner.0, owner.1),
            kind: None,
            min,
            max,
            height: self.footprint_height(min, max, height)?,
        }))
    }

    /// The height a site over the chunks `min..max` is levelled to: the mean of `height` at its
    /// footprint's centre and inner corners.
    fn footprint_height(
        &self,
        min: (i32, i32),
        max: (i32, i32),
        height: impl Fn(i64, i64) -> Result<f32, StageError>,
    ) -> Result<f32, StageError> {
        let [sx, sy] = [i64::from(self.size[0]), i64::from(self.size[1])];
        let (x0, y0) = (i64::from(min.0) * sx, i64::from(min.1) * sy);
        let (x1, y1) = (i64::from(max.0) * sx - 1, i64::from(max.1) * sy - 1);
        let samples = [
            ((x0 + x1) / 2, (y0 + y1) / 2),
            (x0 + 1, y0 + 1),
            (x1 - 1, y0 + 1),
            (x0 + 1, y1 - 1),
            (x1 - 1, y1 - 1),
        ];
        let mut sum = 0.0;
        for (x, y) in samples {
            sum += height(x, y)?;
        }
        Ok(sum / samples.len() as f32)
    }

    /// Where stage `index`'s expressions are evaluated at `column`, reading inputs through `read`.
    fn place<'p, 'r>(
        &'p self,
        index: usize,
        column: [i64; 2],
        read: &'p Read<'r>,
    ) -> ColumnPlace<'p, 'r> {
        let stage = &self.pack.stages[index];
        ColumnPlace {
            runtime: self,
            salt: stage.salt,
            scale: stage.scale,
            column,
            height: None,
            read,
            windows: &[],
        }
    }
}

/// One column of a stage, where its expressions' leaves read noise, inputs and the position; in
/// a Volume stage, one voxel of the column, at `height` in cells.
struct ColumnPlace<'p, 'r> {
    runtime: &'p Runtime,
    salt: u32,
    scale: u32,
    column: [i64; 2],
    height: Option<f32>,
    read: &'p Read<'r>,
    /// The inputs a `Match` blends over, read once for the column's chunk; a `Match` whose input
    /// has no window here reads its categories itself.
    windows: &'p [InputWindow<'p>],
}

/// One input's values over a chunk and as far around it as a stage reads it from each column, read
/// once for the chunk: the windows a stage reads from neighbouring columns overlap almost whole,
/// and a value looked up here costs no search by name and chunk.
struct InputWindow<'n> {
    input: &'n str,
    /// The window's first column, in columns of the reading stage.
    min: [i64; 2],
    side: [i64; 2],
    values: Vec<f32>,
}

impl<'n> InputWindow<'n> {
    /// `input`'s values over `chunk` of `size` columns and `reach` columns around it, read through
    /// `read`.
    fn read(
        input: &'n str,
        chunk: ChunkCoord,
        size: [u32; 2],
        reach: i64,
        read: &Read<'_>,
    ) -> Result<Self, StageError> {
        let [sx, sy] = size.map(i64::from);
        let min = [
            i64::from(chunk.x) * sx - reach,
            i64::from(chunk.y) * sy - reach,
        ];
        Self::over(input, min, [sx + 2 * reach, sy + 2 * reach], read)
    }

    /// `input`'s values over the `side` columns from `min`, read through `read`.
    fn over(
        input: &'n str,
        min: [i64; 2],
        side: [i64; 2],
        read: &Read<'_>,
    ) -> Result<Self, StageError> {
        let mut values = Vec::with_capacity((side[0] * side[1]) as usize);
        for y in 0..side[1] {
            for x in 0..side[0] {
                values.push(read(input, min[0] + x, min[1] + y)?);
            }
        }
        Ok(Self {
            input,
            min,
            side,
            values,
        })
    }

    /// The value at the world column `x`, `y`, if the window holds it.
    fn get(&self, x: i64, y: i64) -> Option<f32> {
        let (i, j) = (x - self.min[0], y - self.min[1]);
        ((0..self.side[0]).contains(&i) && (0..self.side[1]).contains(&j))
            .then(|| self.values[(j * self.side[0] + i) as usize])
    }

    /// The value at the world column `x`, `y`, which a stage reads only within the reach it was
    /// read into the window for.
    fn within(&self, x: i64, y: i64) -> f32 {
        self.get(x, y).unwrap_or_else(|| {
            panic!(
                "{} read at ({x}, {y}), outside the window it was read into",
                self.input
            )
        })
    }
}

/// A column's centre along one axis in WFC cells, so a formula means the same at every scale: what
/// `X` and `Y` read.
fn centre(column: i64, scale: u32) -> f32 {
    (column as f32 + 0.5) * scale as f32
}

/// `expr` pruned for the columns from `min` to `max`, ends included, of a stage at `scale`, if any
/// term can be dropped there: what a Field evaluates over a chunk or an atlas tile.
fn pruned_over(expr: &Expr, min: [i64; 2], max: [i64; 2], scale: u32) -> Option<Expr> {
    pruned(
        expr,
        [centre(min[0], scale), centre(max[0], scale)],
        [centre(min[1], scale), centre(max[1], scale)],
    )
}

impl Leaves for ColumnPlace<'_, '_> {
    fn leaf(&self, expr: &Expr) -> Result<f32, StageError> {
        let (column, read, pack) = (self.column, self.read, &self.runtime.pack);
        let centre = [centre(column[0], self.scale), centre(column[1], self.scale)];
        Ok(match expr {
            Expr::Noise {
                frequency,
                octaves,
                name,
            } => {
                let stream = name.as_deref().map_or(self.salt, noise_stream);
                value_noise(self.runtime.seed, stream, *frequency, *octaves, centre)
            }
            // In a volume, the noise is Godot's in 3D at the voxel, whose height is Godot's y.
            Expr::FastNoise(name) => match self.height {
                Some(height) => self.runtime.noises[name].sample_3d(centre[0], height, centre[1]),
                None => self.runtime.noises[name].sample(centre[0], centre[1]),
            },
            Expr::Input(name) => read(name, column[0], column[1])?,
            Expr::X => centre[0],
            Expr::Y => centre[1],
            Expr::Z => self
                .height
                .expect("only a Volume stage reads Z, checked when loaded"),
            Expr::Distance((x, y)) => libm::hypotf(centre[0] - x, centre[1] - y),
            Expr::Angle((x, y)) => {
                let turn = libm::atan2f(centre[1] - y, centre[0] - x) / std::f32::consts::TAU;
                turn.rem_euclid(1.0)
            }
            Expr::Is(stage, names) => {
                let index = pack.index(stage).expect("linked when loaded");
                let known = &self.runtime.categories[index];
                let here = read(stage, column[0], column[1])? as usize;
                f32::from(u8::from(names.iter().any(|name| *name == known[here])))
            }
            Expr::Match {
                input: stage,
                cases,
                otherwise,
                blend,
            } => {
                let index = pack.index(stage).expect("linked when loaded");
                let names = &self.runtime.categories[index];
                let reach = i64::from(*blend);
                let window = self.windows.iter().find(|window| window.input == stage);
                // A tent in each direction, so a category's weight falls off smoothly with its
                // distance from the column and the blend moves by a small step per column. The
                // categories are kept in the order the window first meets them, the order the blend
                // sums them in.
                let mut weight_of = [0.0_f32; MAX_CATEGORIES];
                let mut order = [0_u8; MAX_CATEGORIES];
                let mut seen = 0;
                for dy in -reach..=reach {
                    for dx in -reach..=reach {
                        let weight = ((reach + 1 - dx.abs()) * (reach + 1 - dy.abs())) as f32;
                        let (x, y) = (column[0] + dx, column[1] + dy);
                        let category = match window {
                            Some(window) => window.within(x, y),
                            None => read(stage, x, y)?,
                        } as u8;
                        if weight_of[usize::from(category)] == 0.0 {
                            order[seen] = category;
                            seen += 1;
                        }
                        weight_of[usize::from(category)] += weight;
                    }
                }
                let weights = order[..seen]
                    .iter()
                    .map(|&category| (usize::from(category), weight_of[usize::from(category)]));
                let total: f32 = weights.clone().map(|(_, weight)| weight).sum();
                let mut blended = 0.0;
                for (category, weight) in weights {
                    let case = cases
                        .iter()
                        .find(|(name, _)| *name == names[category])
                        .map_or_else(|| otherwise.as_ref(), |(_, expr)| expr);
                    blended += weight / total * evaluate(case, self)?;
                }
                blended
            }
            Expr::Param(name) => self.runtime.params[name],
            Expr::Row(table, column) => {
                let index = pack.table_by_name[table];
                let row = self
                    .runtime
                    .focused
                    .get(&index)
                    .ok_or_else(|| StageError::NoFocus(table.clone()))?;
                row.values[pack.tables[index]
                    .column(column)
                    .expect("checked when loaded")]
            }
            Expr::Parent(_) | Expr::Random(..) | Expr::Index | Expr::Count | Expr::Share(_) => {
                unreachable!("a stage's expressions are checked when loaded")
            }
            Expr::Constant(_)
            | Expr::Add(..)
            | Expr::Sub(..)
            | Expr::Mul(..)
            | Expr::Min(..)
            | Expr::Max(..)
            | Expr::Abs(_)
            | Expr::Pow(..)
            | Expr::Floor(_)
            | Expr::Sin(_)
            | Expr::Clamp(..)
            | Expr::Smoothstep(..)
            | Expr::Remap(..)
            | Expr::Curve(..)
            | Expr::Select { .. } => unreachable!("evaluate combines these itself"),
        })
    }
}

impl Runtime {
    /// The category Rules or Nearest stage `index` gives `column`: the first rule whose conditions
    /// all hold, or its fallback; or the biome nearest the column's climate.
    fn categorise(
        &self,
        index: usize,
        column: [i64; 2],
        read: &Read<'_>,
    ) -> Result<u8, StageError> {
        let stage = &self.pack.stages[index];
        let place = self.place(index, column, read);
        match &stage.kind {
            StageKind::Rules { rules, otherwise } => {
                first_rule(rules, otherwise, &self.categories[index], &place)
            }
            StageKind::Nearest { climate, biomes } => {
                let here: Vec<f32> = climate
                    .iter()
                    .map(|expr| evaluate(expr, &place))
                    .collect::<Result<_, _>>()?;
                let distance = |point: &[f32]| -> f32 {
                    point
                        .iter()
                        .zip(&here)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum()
                };
                let mut nearest = 0;
                for (i, biome) in biomes.iter().enumerate().skip(1) {
                    if distance(&biome.point) < distance(&biomes[nearest].point) {
                        nearest = i;
                    }
                }
                Ok(nearest as u8)
            }
            StageKind::Painted {
                painting,
                origin,
                cell,
                legend,
                otherwise,
            } => {
                let index_of = |name: &str| {
                    self.categories[index]
                        .iter()
                        .position(|known| known == name)
                        .expect("every category is named") as u8
                };
                let picture = self
                    .paintings
                    .get(painting)
                    .ok_or_else(|| StageError::NoPainting(painting.clone()))?;
                // The pixel holding the column's centre, the picture's x and y along the world's.
                let scale = stage.scale as f32;
                let at = |axis: usize, from: f32| {
                    (((column[axis] as f32 + 0.5) * scale - from) / cell).floor()
                };
                let (px, py) = (at(0, origin.0), at(1, origin.1));
                let (width, height) = (picture.width as f32, picture.height as f32);
                if !(0.0..width).contains(&px) || !(0.0..height).contains(&py) {
                    return Ok(index_of(otherwise));
                }
                let [r, g, b, _] =
                    picture.pixels[py as usize * picture.width as usize + px as usize];
                let (_, name) = legend
                    .iter()
                    .find(|(colour, _)| *colour == [r, g, b])
                    .expect("a painting's colours are checked when it is given");
                Ok(index_of(name))
            }
            StageKind::Wang {
                tiles,
                size,
                legend,
                by,
            } => {
                // Which hash an edge's colour and a tile's variant come from.
                const EDGE: u32 = 0x7761_6E67;
                const VARIANT: u32 = 0x7661_7269;
                let sheet_name = match by {
                    Some((input, cases)) => {
                        let at = read(input, column[0], column[1])? as usize;
                        let input_index = self.pack.index(input).expect("checked when loaded");
                        let category = &self.categories[input_index][at];
                        cases
                            .iter()
                            .find(|(name, _)| name == category)
                            .map_or(tiles, |(_, sheet)| sheet)
                    }
                    None => tiles,
                };
                let sheet = self
                    .paintings
                    .get(sheet_name)
                    .ok_or_else(|| StageError::NoPainting(sheet_name.clone()))?;
                let side = i64::from(*size);
                let tile = (
                    column[0].div_euclid(side) as i32,
                    column[1].div_euclid(side) as i32,
                );
                let world = (self.seed as u32) ^ ((self.seed >> 32) as u32);
                let colour = |edge: Edge| edge_hash(world, stage.salt, tile, edge, EDGE) & 1;
                // A slot's edges, a bit each: its top (towards -y) first, then its right, bottom
                // and left, a set bit for the second colour.
                let slot = colour(Edge::South)
                    | colour(Edge::East) << 1
                    | colour(Edge::North) << 2
                    | colour(Edge::West) << 3;
                let block = 4 * size;
                let variants = sheet.height / block;
                let [variant, ..] =
                    pcg3d([world ^ stage.salt ^ VARIANT, tile.0 as u32, tile.1 as u32]);
                let x = (slot % 4) * size + column[0].rem_euclid(side) as u32;
                let y = (variant % variants) * block
                    + (slot / 4) * size
                    + column[1].rem_euclid(side) as u32;
                let [r, g, b, _] = sheet.pixels[(y * sheet.width + x) as usize];
                let (_, name) = legend
                    .iter()
                    .find(|(colour, _)| *colour == [r, g, b])
                    .expect("a painting's colours are checked when it is given");
                Ok(self.categories[index]
                    .iter()
                    .position(|known| known == name)
                    .expect("every category is named") as u8)
            }
            _ => unreachable!("only Rules, Nearest, Painted and Wang stages categorise"),
        }
    }
}

/// The index among `names` of the category of the first of `rules` whose conditions all hold at
/// `place`, or of `otherwise`.
fn first_rule(
    rules: &[Rule],
    otherwise: &str,
    names: &[String],
    place: &impl Leaves,
) -> Result<u8, StageError> {
    let index_of = |name: &str| {
        names
            .iter()
            .position(|known| *known == name)
            .expect("every category is named") as u8
    };
    for rule in rules {
        let mut all = true;
        for condition in &rule.when {
            if !holds(condition, place)? {
                all = false;
                break;
            }
        }
        if all {
            return Ok(index_of(&rule.category));
        }
    }
    Ok(index_of(otherwise))
}

/// The top of `volume` in each of its columns, in cells: where its values cross zero going up
/// from its highest solid voxel, or its bottom for a column without one. `scale` is its stage's.
fn top(volume: &Volume, scale: u32) -> Field {
    let [sx, sy, levels] = volume.size;
    let scale = scale as f32;
    let mut values = Vec::with_capacity((sx * sy) as usize);
    for y in 0..sy {
        for x in 0..sx {
            let solid = (0..levels)
                .rev()
                .find(|&level| volume.get(x, y, level) > 0.0);
            values.push(match solid {
                None => volume.bottom as f32 * scale,
                Some(level) => {
                    let centre = (volume.bottom + level as i32) as f32 + 0.5;
                    let below = volume.get(x, y, level);
                    let above = if level + 1 < levels {
                        volume.get(x, y, level + 1)
                    } else {
                        // Solid to the top: the surface is the volume's top.
                        -below
                    };
                    (centre + below / (below - above)) * scale
                }
            });
        }
    }
    Field {
        chunk: volume.chunk,
        size: [sx, sy],
        values,
    }
}

/// `volume`'s value at height `z` in cells in the column `x`, `y` of its chunk, at scale 1: between
/// the voxels whose centres lie below and above it, as a surface drawn from it runs; the lowest or
/// highest voxel's own beyond them.
fn value_at(volume: &Volume, x: u32, y: u32, z: f32) -> f32 {
    let levels = volume.size[2];
    let along = z - volume.bottom as f32 - 0.5;
    let below = along.floor();
    let t = along - below;
    let clamp = |level: f32| level.clamp(0.0, (levels - 1) as f32) as u32;
    let (low, high) = (
        volume.get(x, y, clamp(below)),
        volume.get(x, y, clamp(below + 1.0)),
    );
    low + (high - low) * t
}

/// One of an Aquifer stage's pools near a voxel: its centre, the squared distance to it, and its
/// level.
#[derive(Clone, Copy)]
struct Pool {
    centre: [f32; 3],
    distance: f32,
    level: f32,
}

/// The two pools nearest the voxel at height `z` in `column`, the nearest first, of an Aquifer
/// stage whose cells are `cell.0` columns wide and `cell.1` cells tall with levels in `level`:
/// each cell's centre at a hashed place in it and its level hashed from `level.0` up to `level.1`
/// on `stream`, the nearest among the voxel's own cell and the 26 around it.
fn pools(stream: u32, cell: (u32, u32), level: (f32, f32), column: [i64; 2], z: f32) -> [Pool; 2] {
    let (wide, tall) = (i64::from(cell.0), i64::from(cell.1));
    let at = [column[0] as f32 + 0.5, column[1] as f32 + 0.5, z];
    let home = [
        column[0].div_euclid(wide),
        column[1].div_euclid(wide),
        (z.floor() as i64).div_euclid(tall),
    ];
    let far = Pool {
        centre: at,
        distance: f32::INFINITY,
        level: 0.0,
    };
    let mut nearest = [far, far];
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let [cx, cy, cz] = [home[0] + dx, home[1] + dy, home[2] + dz];
                let [a, b, c] = pcg3d([
                    stream ^ (cz as u32).wrapping_mul(0x9E37_79B9),
                    cx as u32,
                    cy as u32,
                ]);
                let centre = [
                    (cx * wide) as f32 + unit(a) * wide as f32,
                    (cy * wide) as f32 + unit(b) * wide as f32,
                    (cz * tall) as f32 + unit(c) * tall as f32,
                ];
                let distance: f32 = (0..3).map(|i| (centre[i] - at[i]).powi(2)).sum();
                if distance < nearest[1].distance {
                    let [height, ..] = pcg3d([a, b, c]);
                    let pool = Pool {
                        centre,
                        distance,
                        level: level.0 + (level.1 - level.0) * unit(height),
                    };
                    if distance < nearest[0].distance {
                        nearest = [pool, nearest[0]];
                    } else {
                        nearest[1] = pool;
                    }
                }
            }
        }
    }
    nearest
}

/// How deep the voxel at height `z` lies inside the barrier between its two nearest pools, in
/// cells, below zero outside it: a barrier stands within `half` cells of the plane halfway between
/// two pools of different levels, below the higher level, so it walls off the face where they
/// would meet and its top is the higher pool's surface.
fn barrier_value(pools: &[Pool; 2], half: f32, z: f32) -> f32 {
    let [near, next] = pools;
    if near.level == next.level {
        return -half;
    }
    let apart = (0..3)
        .map(|i| (next.centre[i] - near.centre[i]).powi(2))
        .sum::<f32>()
        .sqrt();
    // The squared distances to the two centres differ by twice their separation times the
    // voxel's distance from the plane halfway between them.
    let from_plane = (next.distance - near.distance) / (2.0 * apart);
    (half - from_plane).min(near.level.max(next.level) - z)
}

/// The side, in columns, of the tiles over which an atlas of a Field prunes a wide Max: small enough
/// that most terms of a Max of ridges or blobs fall away, large enough that pruning costs little
/// beside evaluating the tile's columns.
const ATLAS_TILE: usize = 16;

/// What a call that samples stages has computed so far, so it computes nothing twice.
#[derive(Default)]
struct Sampled {
    /// The values of stages at their own columns, by the stage's index.
    columns: RefCell<FxHashMap<(usize, [i64; 2]), f32>>,
    /// The values of coarser stages at the columns of the finer ones that read them.
    brought: RefCell<FxHashMap<Brought, f32>>,
}

/// A coarser stage's index, how many of the finer stage's columns one of its own spans, and the
/// finer stage's column it is read at.
type Brought = (usize, u32, [i64; 2]);

/// How many region fields computed for sampling a runtime keeps, the latest first to stay: enough for
/// a history sampling the regions around a spot, bounded for one sampling a whole unbounded map.
const SAMPLED_REGIONS: usize = 8;

/// The widest a TableCurves row's curve may reach along either axis, in cells: the chunks it is
/// drawn in are found over its extent.
pub const MAX_CURVE_EXTENT: f32 = 8192.0;

/// How far outside a tunnel or room, in cells, a Carve stage still lowers a voxel.
const CARVE_MARGIN: f32 = 1.0;

/// How far `at` is outside the tunnel around `curve`, in cells, negative inside, or
/// [`CARVE_MARGIN`] if it is at least that far: the tunnel's radius is the curve's value, and its
/// centre runs `depth` below `heights` at the nearest point of the centre line on the ground plane.
fn tunnel_distance(
    curve: &Curve,
    at: [f32; 3],
    heights: &FieldView<'_>,
    depth: f32,
) -> Result<f32, StageError> {
    let mut nearest_outside = CARVE_MARGIN;
    for (i, pair) in curve.points.windows(2).enumerate() {
        let (a, b) = (pair[0], pair[1]);
        let along = [b[0] - a[0], b[1] - a[1]];
        let length = along[0] * along[0] + along[1] * along[1];
        let t = if length == 0.0 {
            0.0
        } else {
            (((at[0] - a[0]) * along[0] + (at[1] - a[1]) * along[1]) / length).clamp(0.0, 1.0)
        };
        let nearest = [a[0] + along[0] * t, a[1] + along[1] * t];
        let radius = curve.values[i] + (curve.values[i + 1] - curve.values[i]) * t;
        let across = libm::hypotf(at[0] - nearest[0], at[1] - nearest[1]);
        if across - radius >= nearest_outside {
            continue;
        }
        let centre = heights.get(nearest[0].floor() as i64, nearest[1].floor() as i64)? - depth;
        let outside = libm::hypotf(across, at[2] - centre) - radius;
        nearest_outside = nearest_outside.min(outside);
    }
    Ok(nearest_outside)
}

/// How far `at` is outside the tube around `curve`, a curve with heights, in cells, negative
/// inside, or [`CARVE_MARGIN`] if it is at least that far: the tube's radius is the curve's value,
/// and its centre runs `depth` below the curve's heights.
fn tube_distance(curve: &Curve, at: [f32; 3], depth: f32) -> f32 {
    let mut nearest_outside = CARVE_MARGIN;
    for i in 0..curve.points.len().saturating_sub(1) {
        let point = |i: usize| {
            [
                curve.points[i][0],
                curve.points[i][1],
                curve.heights[i] - depth,
            ]
        };
        let (a, b) = (point(i), point(i + 1));
        let along: [f32; 3] = std::array::from_fn(|axis| b[axis] - a[axis]);
        let length: f32 = along.iter().map(|d| d * d).sum();
        let t = if length == 0.0 {
            0.0
        } else {
            ((0..3)
                .map(|axis| (at[axis] - a[axis]) * along[axis])
                .sum::<f32>()
                / length)
                .clamp(0.0, 1.0)
        };
        let radius = curve.values[i] + (curve.values[i + 1] - curve.values[i]) * t;
        let across = (0..3)
            .map(|axis| (at[axis] - a[axis] - along[axis] * t).powi(2))
            .sum::<f32>()
            .sqrt();
        nearest_outside = nearest_outside.min(across - radius);
    }
    nearest_outside
}

/// How far `at` is outside the box from `low` to `high`, negative inside.
fn box_distance(at: [f32; 3], low: [f32; 3], high: [f32; 3]) -> f32 {
    let beyond: [f32; 3] = std::array::from_fn(|axis| {
        let (centre, half) = (
            (low[axis] + high[axis]) / 2.0,
            (high[axis] - low[axis]) / 2.0,
        );
        (at[axis] - centre).abs() - half
    });
    let outside = beyond
        .iter()
        .map(|b| b.max(0.0) * b.max(0.0))
        .sum::<f32>()
        .sqrt();
    let inside = beyond[0].max(beyond[1]).max(beyond[2]).min(0.0);
    outside + inside
}

/// The average of the input `value` reads over the square of `radius` columns around `column`.
fn blur(
    radius: u32,
    column: [i64; 2],
    value: impl Fn(i64, i64) -> Result<f32, StageError>,
) -> Result<f32, StageError> {
    let r = i64::from(radius);
    let mut sum = 0.0_f32;
    for dy in -r..=r {
        for dx in -r..=r {
            sum += value(column[0] + dx, column[1] + dy)?;
        }
    }
    Ok(sum / ((2 * r + 1) * (2 * r + 1)) as f32)
}

/// The input `value` reads at `column` with the gullies of `stage`, an Erode stage, cut into it.
fn eroded(
    seed: u64,
    stage: &Stage,
    column: [i64; 2],
    value: impl Fn(i64, i64) -> Result<f32, StageError>,
) -> Result<f32, StageError> {
    let StageKind::Erode {
        spacing,
        octaves,
        depth,
        gain,
        slope,
        smooth,
        ref name,
        ..
    } = stage.kind
    else {
        unreachable!("only an Erode stage erodes")
    };
    let erosion = Erosion {
        spacing,
        octaves,
        depth,
        gain,
        slope,
    };
    let base = value(column[0], column[1])?;
    let fitted = fitted_slope(column, smooth, value)?;
    // Columns of a coarser stage span `scale` cells: the slope and the position are in cells.
    let scale = stage.scale as f32;
    let at = [
        (column[0] as f32 + 0.5) * scale,
        (column[1] as f32 + 0.5) * scale,
    ];
    let slope = [fitted[0] / scale, fitted[1] / scale];
    let stream = name.as_deref().map_or(stage.salt, noise_stream);
    Ok(base + erode(seed, stream, &erosion, at, slope))
}

/// The highest value of the input `value` reads less its lowest over the square of `radius`
/// columns around `column`.
fn delta(
    radius: u32,
    column: [i64; 2],
    value: impl Fn(i64, i64) -> Result<f32, StageError>,
) -> Result<f32, StageError> {
    let r = i64::from(radius);
    let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
    for dy in -r..=r {
        for dx in -r..=r {
            let value = value(column[0] + dx, column[1] + dy)?;
            low = low.min(value);
            high = high.max(value);
        }
    }
    Ok(high - low)
}

/// How much of the sky `input` hides from `column`, 0 to 1: in each of `directions` directions,
/// the steepest rise of `input` over the columns out to `reach` columns along it, as the sine of
/// its angle above the horizontal, averaged. A column of a stage at `scale` spans that many cells,
/// and the angles are taken in cells.
fn horizon(
    input: &str,
    reach: u32,
    directions: u32,
    scale: u32,
    column: [i64; 2],
    read: &Read<'_>,
) -> Result<f32, StageError> {
    let here = read(input, column[0], column[1])?;
    let mut hidden = 0.0_f32;
    for direction in 0..directions {
        let angle = std::f32::consts::TAU * (direction as f32 + 0.5) / directions as f32;
        let (along_x, along_y) = (libm::cosf(angle), libm::sinf(angle));
        // The steepest rise's tangent, never below the horizontal.
        let mut steepest = 0.0_f32;
        for step in 1..=reach {
            let offset = [
                (along_x * step as f32).round() as i64,
                (along_y * step as f32).round() as i64,
            ];
            let rise = read(input, column[0] + offset[0], column[1] + offset[1])? - here;
            let distance = libm::hypotf(offset[0] as f32, offset[1] as f32) * scale as f32;
            steepest = steepest.max(rise / distance);
        }
        hidden += steepest / libm::hypotf(steepest, 1.0);
    }
    Ok(hidden / directions as f32)
}

/// 1, `edge`, where one of the eight columns `distance` columns from `column` along the axes and
/// the diagonals has another category of `input` than `column`; 0, `median`, where none has.
fn area(input: &str, distance: u32, column: [i64; 2], read: &Read<'_>) -> Result<u8, StageError> {
    let d = i64::from(distance);
    let here = read(input, column[0], column[1])?;
    for (dx, dy) in [
        (-d, -d),
        (0, -d),
        (d, -d),
        (-d, 0),
        (d, 0),
        (-d, d),
        (0, d),
        (d, d),
    ] {
        if read(input, column[0] + dx, column[1] + dy)? != here {
            return Ok(1);
        }
    }
    Ok(0)
}

/// A reading stage's column `x`, `y` in an input `ratio` times coarser, from the input's own
/// columns through `at`: the input's value itself at the same scale, the column it lies in for a
/// category, and linearly between the four columns around its centre for a field.
fn between(
    ratio: u32,
    categorical: bool,
    x: i64,
    y: i64,
    at: impl Fn(i64, i64) -> Result<f32, StageError>,
) -> Result<f32, StageError> {
    if ratio == 1 {
        return at(x, y);
    }
    let ratio = i64::from(ratio);
    if categorical {
        return at(x.div_euclid(ratio), y.div_euclid(ratio));
    }
    let place = |column: i64| (column as f64 + 0.5) / ratio as f64 - 0.5;
    let (u, v) = (place(x), place(y));
    let (i, j) = (u.floor() as i64, v.floor() as i64);
    let (s, t) = ((u - i as f64) as f32, (v - j as f64) as f32);
    let bottom = at(i, j)? + (at(i + 1, j)? - at(i, j)?) * s;
    let top = at(i, j + 1)? + (at(i + 1, j + 1)? - at(i, j + 1)?) * s;
    Ok(bottom + (top - bottom) * t)
}

/// The stream of a named noise: the same wherever the name appears, and apart from any stage's
/// own stream, whose salt is the stage's name alone.
fn noise_stream(name: &str) -> u32 {
    salt(name) ^ 0x6E6F_6973
}

/// Why a Scatter stage's candidate did not become a point ([`Runtime::scatter_report`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Rejection {
    /// It did not exist: its hash fell outside the stage's `chance`.
    Chance,
    /// Its column's hash fell above the stage's `density` there.
    Density,
    /// The ground's height lay outside `between`.
    Height,
    /// The ground was steeper than `max_slope`.
    Slope,
    /// The condition of `when` at this place in the list did not hold.
    Condition(usize),
    /// The water over the ground lay outside the stage's `water` depth.
    Water,
    /// It stood within `avoid`'s margin of a site or piece.
    Sites,
    /// It stood within a clearance of a point of a stage in `block`.
    Blocked,
    /// It passed, but a candidate of higher priority that also passed lay closer than `apart`.
    Spacing,
}

/// What became of one of a Scatter stage's candidates: where it stood in cells along the lattice's
/// x and y, whether it became a point or why not, and what the stage's modifiers read there
/// ([`Runtime::scatter_report`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Judgement {
    /// Where the candidate stood, in cells along the lattice's x and y.
    pub at: [f32; 2],
    /// `Ok` if it became a point, or why it did not.
    pub verdict: Result<(), Rejection>,
    /// What the stage's modifiers read there.
    pub readings: Readings,
}

/// What a Scatter stage's modifiers read at a candidate's column, each the stage has, whatever
/// became of the candidate: what a viewer shows to say why ([`Judgement`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Readings {
    /// The density field's value, 0 to 1, for a stage with `density`.
    pub density: Option<f32>,
    /// The ground's height, in cells.
    pub height: f32,
    /// The ground's steeper rise per column, along x or y, for a stage with `max_slope`.
    pub slope: Option<f32>,
    /// Each condition of `when`, in order: the value it tests, its left side, and whether it held.
    pub conditions: Vec<(f32, bool)>,
    /// How deep the water lay over the ground, for a stage with `water`.
    pub water_depth: Option<f32>,
}

/// One Scatter candidate: its column, where in it the point stands, its priority (a hash, with the
/// block and the candidate's place in it breaking ties), that place, its turn, and whether the
/// chance test lets it exist at all.
struct Candidate {
    column: (i64, i64),
    at: (f32, f32),
    priority: (u32, i64, i64, u32),
    slot: u32,
    turn: f32,
    exists: bool,
}

/// Mixed into a Scatter stage's stream for whether a candidate exists at all.
const CHANCE_STREAM: u32 = 0x6368_6E63;
/// Mixed into a Scatter stage's stream for how many candidates a block has.
const COUNT_STREAM: u32 = 0x636E_7473;
/// Mixed into a Scatter stage's stream for a group's size and its members' places.
const GROUP_STREAM: u32 = 0x6772_7570;
/// Mixed into a Scatter stage's stream for a point's scale, tilt and alignment.
const LOOK_STREAM: u32 = 0x6C6F_6F6B;
/// Mixed into a Scatter stage's stream for a candidate's kind.
const KIND_STREAM: u32 = 0x6B69_6E64;
/// Mixed into a Scatter stage's stream for a point's variant, random and stretch.
const VARIETY_STREAM: u32 = 0x7661_7279;
/// Mixed into a Scatter stage's stream for whether a column passes its density.
const DENSITY_STREAM: u32 = 0x6465_6E73;
/// Mixed into a Scatter stage's stream for a group's clump factor.
const CLUMP_STREAM: u32 = 0x636C_756D;

/// The sine and cosine of `angle` in radians, the same on every platform: a point's place, turn
/// and lean come from them, and spacing decides by where points stand.
fn sin_cos(angle: f32) -> (f32, f32) {
    (libm::sinf(angle), libm::cosf(angle))
}

/// A hash as a number from 0 up to but not including 1.
pub(crate) fn unit(hash: u32) -> f32 {
    (hash >> 8) as f32 / (1u32 << 24) as f32
}

/// A random number in 0..1 for one lattice point of one octave, from the world seed and the
/// stage's salt: a named stream, so no other stage or octave shares it.
pub(crate) fn lattice(seed: u64, salt: u32, octave: u32, x: i64, y: i64) -> f32 {
    let world = (seed as u32) ^ ((seed >> 32) as u32);
    let [a, ..] = pcg3d([world ^ salt, x as u32, y as u32]);
    let [b, ..] = pcg3d([
        a ^ octave.wrapping_mul(0x9E37_79B9),
        (x >> 32) as u32,
        (y >> 32) as u32,
    ]);
    (b >> 8) as f32 / (1u32 << 24) as f32
}

/// Fractal value noise at a point in WFC cells, in 0..1: every point depends on its position alone,
/// so chunks meet without seams and every scale samples the same noise.
fn value_noise(seed: u64, salt: u32, frequency: f32, octaves: u32, at: [f32; 2]) -> f32 {
    let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
    let mut sum = 0.0;
    let mut weight = 1.0;
    let mut total = 0.0;
    let mut scale = frequency;
    for octave in 0..octaves {
        let fx = at[0] * scale;
        let fy = at[1] * scale;
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = (smooth(fx - x0), smooth(fy - y0));
        let (ix, iy) = (x0 as i64, y0 as i64);
        let corner = |dx: i64, dy: i64| lattice(seed, salt, octave, ix + dx, iy + dy);
        let bottom = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * tx;
        let top = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * tx;
        sum += (bottom + (top - bottom) * ty) * weight;
        total += weight;
        weight *= 0.5;
        scale *= 2.0;
    }
    sum / total
}

/// The hash a Solve or Assemble stage seeds a site's town or assembly from: the world's seed, the
/// stage's salt and the site's id, so a site grows the same whichever chunk asks for it.
fn site_hash(seed: u64, salt: u32, id: &SiteId) -> [u32; 3] {
    let world = (seed as u32) ^ ((seed >> 32) as u32);
    match id {
        SiteId::Region(x, y) => pcg3d([world ^ salt, *x as u32, *y as u32]),
        SiteId::Location { region, index } => pcg3d([
            world ^ salt ^ 0x6C6F_6361,
            region.0 as u32,
            (region.1 as u32) ^ index.wrapping_mul(0x9E37_79B9),
        ]),
        SiteId::Row(row) => {
            let hash = row
                .0
                .iter()
                .fold(world ^ salt ^ 0x524F_5753, |hash, &part| {
                    pcg3d([hash, part as u32, (part >> 32) as u32])[0]
                });
            pcg3d([hash, row.0.len() as u32, 0])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runtime(pack: &str) -> Runtime {
        Runtime::new(
            Arc::new(Pack::parse(pack).expect("a valid pack")),
            7,
            [8, 8],
        )
    }

    const PACK: &str = r#"(
        version: 1,
        stages: [
            (name: "rough", kind: Field(Noise(frequency: 0.2, octaves: 3))),
            (name: "smooth", kind: Blur(input: "rough", radius: 3)),
            (name: "height", kind: Field(Mul(Input("smooth"), Constant(8.0)))),
        ],
    )"#;

    #[test]
    fn a_stage_is_generated_only_after_every_input_chunk_within_its_reach() {
        let mut runtime = runtime(PACK);
        runtime
            .request(&[FocusPoint::new(ChunkCoord::new(0, 0, 0), 0)], &["height"])
            .expect("a stage");

        let generated = runtime.run_until_idle().expect("the stages run");

        // A blur of 3 columns around one chunk of 8 reaches into all eight neighbours.
        let rough = generated
            .iter()
            .filter(|(stage, _)| stage == "rough")
            .count();
        assert_eq!(rough, 9);
        let first_smooth = generated.iter().position(|(stage, _)| stage == "smooth");
        let last_rough = generated.iter().rposition(|(stage, _)| stage == "rough");
        assert!(last_rough < first_smooth);
    }

    #[test]
    fn a_blurred_field_is_the_mean_of_its_input_around_each_column() {
        let mut runtime = runtime(PACK);
        runtime
            .request(&[FocusPoint::new(ChunkCoord::new(0, 0, 0), 0)], &["smooth"])
            .expect("a stage");
        runtime.run_until_idle().expect("the stages run");

        let rough = |x: i64, y: i64| {
            let chunk = ChunkCoord::new(x.div_euclid(8) as i32, y.div_euclid(8) as i32, 0);
            runtime
                .field("rough", chunk)
                .expect("generated")
                .get(x.rem_euclid(8) as u32, y.rem_euclid(8) as u32)
        };
        let mut sum = 0.0_f32;
        for dy in -3..=3 {
            for dx in -3..=3 {
                sum += rough(dx, dy);
            }
        }

        let smooth = runtime
            .field("smooth", ChunkCoord::new(0, 0, 0))
            .expect("generated");
        assert_eq!(smooth.get(0, 0), sum / 49.0);
    }

    #[test]
    fn a_read_beyond_the_reach_is_an_error_naming_the_stage() {
        let field = Product::Field(Field {
            chunk: ChunkCoord::new(0, 0, 0),
            size: [4, 4],
            values: vec![0.0; 16],
        });
        let view = FieldView {
            stage: "reader",
            input: "source",
            reach: 1,
            size: [4, 4],
            min: [-1, -1],
            max: [4, 4],
            ratio: 1,
            chunks: BTreeMap::from([((0, 0), &field)]),
        };

        let result = view.get(6, 0);

        assert_eq!(
            result,
            Err(StageError::OutOfReach {
                stage: "reader".to_owned(),
                input: "source".to_owned(),
                reach: 1,
                needed: 3
            })
        );
    }

    #[test]
    fn what_a_new_request_does_not_need_is_dropped() {
        let mut runtime = runtime(PACK);
        runtime
            .request(&[FocusPoint::new(ChunkCoord::new(0, 0, 0), 0)], &["height"])
            .expect("a stage");
        runtime.run_until_idle().expect("the stages run");

        runtime
            .request(
                &[FocusPoint::new(ChunkCoord::new(10, 0, 0), 0)],
                &["height"],
            )
            .expect("a stage");

        assert_eq!(runtime.held(), 0);
    }

    #[test]
    fn noise_stays_in_the_unit_interval() {
        let values: Vec<f32> = (0..2000)
            .map(|i| {
                let at = [(i * 7 - 5000) as f32 + 0.5, (i * 13 - 9000) as f32 + 0.5];
                value_noise(3, 11, 0.37, 4, at)
            })
            .collect();

        assert!(values.iter().all(|v| (0.0..1.0).contains(v)), "{values:?}");
    }
}
