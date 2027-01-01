//! A far ground whose resolution falls with distance (docs/reference/packs.md, "Far ground"): the
//! chunks of several coarse height stages, each coarser than the one before it, drawn as one
//! surface.
//!
//! The levels are a quadtree over the stages' chunks (CDLOD, Strugar, "Continuous Distance-Dependent
//! Level of Detail for Rendering Heightmaps", 2009): a chunk is drawn whole, or split into the
//! chunks of the next finer level that cover it, never in part. A finer level's vertices each know
//! the height and the normal the coarser level has there ([`far_ground_coarser`]), and an engine
//! moves them there as they near the distance the level ends at. By then the two are one surface, so
//! nothing pops as a chunk splits, and no crack opens beside a chunk that is not split.

use crate::far_ground::{CoarseHeights, FarGround, unit};
use crate::stages::Field;
use std::collections::BTreeSet;
use wfc_core::ChunkCoord;

/// One level of a far ground.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FarLevel {
    /// The scale of its height stage.
    pub scale: u32,
    /// How far it is drawn, in chunks of the WFC lattice from the followed one along the farther
    /// axis.
    pub reach: u32,
}

/// The levels a far ground of coarse stages gets, finest first, from each stage's scale and the
/// radius it is generated within, in lattice chunks. A level ends where the chunks beside its last
/// ones have not all arrived; the last level reaches as far as it is generated but for them.
///
/// # Errors
/// If a scale is not a whole multiple of the one before it, or a level does not reach more than one
/// of its own chunks further than the one before it, which leaves no room to pass from one to the
/// next.
pub fn far_levels(stages: &[(u32, u32)]) -> Result<Vec<FarLevel>, String> {
    let mut levels: Vec<FarLevel> = Vec::with_capacity(stages.len());
    for (index, &(scale, radius)) in stages.iter().enumerate() {
        let coarser = stages.get(index + 1).map_or(0, |&(scale, _)| scale);
        let reach = radius.saturating_sub(coarser + scale);
        if let Some(finer) = levels.last() {
            if scale <= finer.scale || !scale.is_multiple_of(finer.scale) {
                return Err(format!(
                    "a level of scale {scale} cannot follow one of scale {}: each has to be a whole multiple of the one before it",
                    finer.scale
                ));
            }
            if reach <= finer.reach + scale {
                return Err(format!(
                    "the level of scale {scale} needs a radius of at least {} chunks, not {radius}",
                    finer.reach + scale + coarser + scale + 1
                ));
            }
        }
        levels.push(FarLevel { scale, reach });
    }
    Ok(levels)
}

/// Where each of `levels` but the last moves onto the next, as distances from the followed position
/// along the farther axis, in lattice chunks: from where its vertices start to move to where they
/// have arrived, its reach. A level starts beyond the first chunks past the finer level's reach, so
/// that it lies still where the finer one ends on it, and the finest beyond `near`, how far the near
/// ground beside it is drawn. The two are at least a chunk apart.
#[must_use]
pub fn far_morphs(near: u32, levels: &[FarLevel]) -> Vec<[f32; 2]> {
    let ends = std::iter::once(near + 1).chain(levels.windows(2).map(|p| p[0].reach + p[1].scale));
    levels
        .iter()
        .zip(ends)
        .take(levels.len().saturating_sub(1))
        .map(|(level, still)| {
            let end = level.reach as f32;
            [(MORPH_FROM * end).max(still as f32).min(end - 1.0), end]
        })
        .collect()
}

/// The share of a level's reach its vertices lie still within.
const MORPH_FROM: f32 = 0.7;

/// The chunks each of `levels` draws around the lattice chunk `focus`, by level, from the finest,
/// which come first in `levels`. Every chunk within the last level's reach is drawn once: by the
/// finest level whose reach its parent meets and whose chunks over that parent are all `built`, so
/// a coarse chunk stays until everything that takes its place is there.
///
/// # Panics
/// If a level's scale is not a whole multiple of the one before it, greater than it, or its reach
/// is less.
#[must_use]
pub fn far_chunks_drawn(
    focus: ChunkCoord,
    levels: &[FarLevel],
    built: impl Fn(usize, ChunkCoord) -> bool,
) -> Vec<BTreeSet<ChunkCoord>> {
    for pair in levels.windows(2) {
        assert!(
            pair[1].scale > pair[0].scale && pair[1].scale.is_multiple_of(pair[0].scale),
            "a level of scale {} after one of {}",
            pair[1].scale,
            pair[0].scale
        );
        assert!(
            pair[1].reach >= pair[0].reach,
            "a level that reaches {} after one that reaches {}",
            pair[1].reach,
            pair[0].reach
        );
    }
    let mut drawn = vec![BTreeSet::new(); levels.len()];
    let Some(last) = levels.last() else {
        return drawn;
    };
    let (scale, reach) = (last.scale as i32, last.reach as i32);
    let mut open: Vec<(usize, ChunkCoord)> = Vec::new();
    for y in (focus.y - reach).div_euclid(scale)..=(focus.y + reach).div_euclid(scale) {
        for x in (focus.x - reach).div_euclid(scale)..=(focus.x + reach).div_euclid(scale) {
            open.push((levels.len() - 1, ChunkCoord::new(x, y, focus.z)));
        }
    }
    while let Some((level, chunk)) = open.pop() {
        if level > 0 && distance(focus, chunk, levels[level].scale) <= levels[level - 1].reach {
            let split = (levels[level].scale / levels[level - 1].scale) as i32;
            let finer: Vec<ChunkCoord> = (0..split)
                .flat_map(|dy| (0..split).map(move |dx| (dx, dy)))
                .map(|(dx, dy)| {
                    ChunkCoord::new(chunk.x * split + dx, chunk.y * split + dy, chunk.z)
                })
                .collect();
            if finer.iter().all(|&chunk| built(level - 1, chunk)) {
                open.extend(finer.into_iter().map(|chunk| (level - 1, chunk)));
                continue;
            }
        }
        if built(level, chunk) {
            drawn[level].insert(chunk);
        }
    }
    drawn
}

/// How many lattice chunks lie between `focus` and the nearest of those the coarse `chunk` at
/// `scale` covers, along the farther axis, counting it: 0 over `focus` itself.
fn distance(focus: ChunkCoord, chunk: ChunkCoord, scale: u32) -> u32 {
    let scale = scale as i32;
    let along = |focus: i32, chunk: i32| {
        let first = chunk * scale;
        (first - focus).max(focus - (first + scale - 1)).max(0) as u32
    };
    along(focus.x, chunk.x).max(along(focus.y, chunk.y))
}

/// The far ground of the coarse `chunk` of a level beyond the finest, which meets no near ground: a
/// vertex for every column of the height stage at `scale` whose chunks `field` looks up, with cells
/// `cell_size` along the engine's x, y and z.
///
/// Returns `None` until the field of `chunk` and of all eight chunks around it have arrived.
///
/// # Panics
/// If the fields do not all have one size, or if that size is not square.
#[must_use]
pub fn far_level_ground<'a>(
    chunk: ChunkCoord,
    scale: u32,
    field: impl Fn(ChunkCoord) -> Option<&'a Field>,
    cell_size: [f32; 3],
) -> Option<FarGround> {
    let coarse = CoarseHeights::around(chunk, scale, field)?;
    let side = coarse.size[0] + 1;
    let (positions, normals) = coarse.grid(side, i64::from(scale), cell_size);
    let indices = (0..side - 1)
        .flat_map(|j| (0..side - 1).map(move |i| j * side + i))
        .flat_map(|corner| {
            let (right, below) = (corner + 1, corner + side);
            [corner, below, right, right, below, below + 1]
        })
        .collect();
    Some(FarGround {
        chunk,
        positions,
        normals,
        indices,
    })
}

/// The height and then the unit normal the next coarser level has at each vertex of `far`, a far
/// ground of a stage at `scale`: those of the triangle of its [`far_level_ground`] over the vertex. `field` looks
/// the chunks of its height stage up, at `coarser_scale`.
///
/// Returns `None` until the field of the coarser chunk over `far` and of all eight chunks around it
/// have arrived.
///
/// # Panics
/// If `coarser_scale` is not a whole multiple of `scale`.
#[must_use]
pub fn far_ground_coarser<'a>(
    far: &FarGround,
    scale: u32,
    coarser_scale: u32,
    field: impl Fn(ChunkCoord) -> Option<&'a Field>,
    cell_size: [f32; 3],
) -> Option<Vec<[f32; 4]>> {
    assert!(
        coarser_scale.is_multiple_of(scale),
        "a level of scale {coarser_scale} after one of {scale}"
    );
    let split = (coarser_scale / scale) as i32;
    let parent = ChunkCoord::new(
        far.chunk.x.div_euclid(split),
        far.chunk.y.div_euclid(split),
        far.chunk.z,
    );
    let coarse = CoarseHeights::around(parent, coarser_scale, field)?;
    let columns = coarse.size[0];
    let side = columns + 1;
    let (positions, normals) = coarse.grid(side, i64::from(coarser_scale), cell_size);
    // Where `far`'s corner lies in the coarser chunk, in its squares.
    let corner = [
        far.chunk.x - parent.x * split,
        far.chunk.y - parent.y * split,
    ]
    .map(|chunks| chunks as f32 * columns as f32 / split as f32);
    let place = |at: f32, cell: f32, corner: f32| {
        let squares = (at / cell - 0.5) / coarser_scale as f32 + corner;
        let square = squares.floor().clamp(0.0, (columns - 1) as f32);
        (square as u32, squares - square)
    };
    let coarser = far.positions.iter().map(|&[x, _, z]| {
        let ((i, s), (j, t)) = (
            place(x, cell_size[0], corner[0]),
            place(z, cell_size[2], corner[1]),
        );
        let first = (j * side + i) as usize;
        let (right, below, across) = (first + 1, first + side as usize, first + side as usize + 1);
        // The square's two triangles share the edge from its right corner to the one below.
        let weights = if s + t <= 1.0 {
            [(first, 1.0 - s - t), (right, s), (below, t)]
        } else {
            [(across, s + t - 1.0), (below, 1.0 - s), (right, 1.0 - t)]
        };
        let mixed = |of: &dyn Fn(usize) -> f32| -> f32 {
            weights
                .iter()
                .map(|&(vertex, weight)| weight * of(vertex))
                .sum()
        };
        let [nx, ny, nz] = unit([0, 1, 2].map(|axis| mixed(&|vertex| normals[vertex][axis])));
        [mixed(&|vertex| positions[vertex][1]), nx, ny, nz]
    });
    Some(coarser.collect())
}

/// The skirt that hangs below a far ground's `edges`, where it meets one drawn apart from it: towards
/// lower x, higher x, lower y and higher y, in the lattice's axes. The surfaces meet there, but not to
/// the last bit: each is drawn from a corner of its own, and a finer level has vertices along a coarser
/// one's edges. A pixel between the two may then show what is behind them.
///
/// `side` is how many vertices the far ground's grid has each way, `vertices` how many it has in all
/// and `indices` its triangles. Nothing hangs where no triangle reaches the edge, such as beside or
/// under near ground, where a skirt could stand above that ground. Returns the grid vertex each vertex
/// of the skirt hangs below, which follow the far ground's own, and the skirt's triangles, facing both
/// ways.
#[must_use]
pub fn far_skirt(
    side: u32,
    vertices: u32,
    indices: &[u32],
    edges: [bool; 4],
) -> (Vec<u32>, Vec<u32>) {
    // The sides of triangles between two vertices of the grid's outline, the lower vertex first.
    let outer = |vertex: u32| {
        let (i, j) = (vertex % side, vertex / side);
        j < side && (i == 0 || i == side - 1 || j == 0 || j == side - 1)
    };
    let drawn: BTreeSet<(u32, u32)> = indices
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
        .filter(|&(a, b)| outer(a) && outer(b))
        .map(|(a, b)| (a.min(b), a.max(b)))
        .collect();
    let (mut hung, mut skirt) = (Vec::new(), Vec::new());
    let last = side - 1;
    for (edge, _) in edges.iter().enumerate().filter(|&(_, &open)| open) {
        for k in 0..side {
            let top = match edge {
                0 => k * side,
                1 => k * side + last,
                2 => k,
                _ => last * side + k,
            };
            let low = vertices + hung.len() as u32;
            if let (Some(&before), true) = (hung.last(), k > 0)
                && drawn.contains(&(before, top))
            {
                skirt.extend([before, top, low - 1, top, low, low - 1]);
                skirt.extend([before, low - 1, top, top, low - 1, low]);
            }
            hung.push(top);
        }
    }
    (hung, skirt)
}
