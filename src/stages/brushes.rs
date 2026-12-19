//! Brushes: a stroke painted along a path becomes the edits it makes.
//!
//! An editor's brush, or a player's tool, drags along a path; [`stroke`] turns the brush and the
//! path into the [`Edit`]s to add to the log, in the library so every engine paints the same way
//! (docs/architecture/engine-integration.md, "One model, three workflows"). A stroke reads the
//! world as the runtime holds it, edits included, and changes nothing itself: the caller appends the
//! edits and gives the runtime the log, and an editor undoes a stroke by taking them out again.

use super::edits::{Edit, PointId};
use super::pack::{Output, Pack, StageKind};
use super::runtime::{Painting, Point, Runtime, StageError};
use serde::{Deserialize, Serialize};
use wfc_core::ChunkCoord;

/// What a stroke does along its path. Distances are in cells, along the lattice's x and y for the
/// field brushes and in 3D for the volume brushes.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub enum Brush {
    /// Raises a field stage along the stroke, or lowers it with a negative `strength`: each column
    /// of the stage whose centre lies within `radius` of the path gains `strength` times how near
    /// it lies, 1 on the path and falling smoothly to 0 at the radius.
    Raise {
        /// The field stage raised.
        stage: String,
        /// How far from the path a column is raised, in cells.
        radius: f32,
        /// What a column on the path gains; negative lowers it.
        strength: f32,
    },
    /// Moves each column of a field stage within `radius` of the path toward the average of the
    /// nine columns around it, by `strength`, from 0 to 1, times how near it lies. The stage has to
    /// be one a sample reads without chunks ([`Runtime::sample`]).
    Smooth {
        /// The field stage smoothed.
        stage: String,
        /// How far from the path a column is smoothed, in cells.
        radius: f32,
        /// How far a column on the path moves toward the average, from 0 to 1.
        strength: f32,
    },
    /// Digs balls of `radius` out of a Volume or Carve stage along the path, half a radius apart,
    /// so the stroke leaves a tunnel as wide as the brush.
    Dig {
        /// The Volume or Carve stage dug.
        stage: String,
        /// Each ball's radius, in cells.
        radius: f32,
    },
    /// Fills balls into a volume along the path, as [`Brush::Dig`] digs them.
    Fill {
        /// The volume stage filled.
        stage: String,
        /// Each ball's radius, in cells.
        radius: f32,
    },
    /// Removes every point of the point stages `stages` standing within `radius` of the path on
    /// the ground plane, of the chunks the runtime holds.
    Remove {
        /// The point stages whose points are removed.
        stages: Vec<String>,
        /// How far from the path a point is removed, in cells on the ground plane.
        radius: f32,
    },
}

/// What a stroke reads of the world it paints on. A [`Runtime`] is one; an engine that keeps the
/// products it was sent apart from the runtime it samples with gives both through a canvas of its
/// own.
pub trait Canvas {
    /// The pack the world is generated from.
    fn pack(&self) -> &Pack;
    /// Columns per chunk along the lattice's x and y.
    fn chunk_size(&self) -> [u32; 2];
    /// A field stage's value at a point in cells, edits included, as [`Runtime::sample`] gives it.
    ///
    /// # Errors
    /// As [`Runtime::sample`].
    fn sample(&self, stage: &str, at: [f32; 2]) -> Result<f32, StageError>;
    /// A point stage's points in a chunk the world holds, if it holds that chunk.
    fn points(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Point]>;
}

impl Canvas for Runtime {
    fn pack(&self) -> &Pack {
        Self::pack(self)
    }

    fn chunk_size(&self) -> [u32; 2] {
        Self::chunk_size(self)
    }

    fn sample(&self, stage: &str, at: [f32; 2]) -> Result<f32, StageError> {
        Self::sample(self, stage, at)
    }

    fn points(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Point]> {
        Self::points(self, stage, chunk)
    }
}

/// The farthest from the origin a stroke's point may lie, in cells: where a cell's position in an
/// `f32` is still exact.
pub const MAX_COORDINATE: f32 = 16_777_216.0;

/// The longest stroke, in cells: every column within its radius of the path is visited.
pub const MAX_STROKE: f32 = 4096.0;

/// The widest brush, in cells.
pub const MAX_BRUSH_RADIUS: f32 = 256.0;

/// The edits a stroke of `brush` along `path` makes in the world `runtime` holds: points in cells,
/// along the lattice's x and y and up, in the order they were painted. A path of one point is a
/// dab.
///
/// # Errors
/// [`StageError::Edit`] for a path without points, with a point that is not finite or lies beyond
/// [`MAX_COORDINATE`] cells, or longer than [`MAX_STROKE`] cells; a radius that is not positive or
/// beyond [`MAX_BRUSH_RADIUS`]; a strength out of range, or a stage that is not of the kind the
/// brush paints; and what [`Runtime::sample`] gives for a smoothed stage it cannot sample.
pub fn stroke(
    runtime: &impl Canvas,
    brush: &Brush,
    path: &[[f32; 3]],
) -> Result<Vec<Edit>, StageError> {
    let wrong = |message: String| Err(StageError::Edit(message));
    if path.is_empty() {
        return wrong("a stroke without a path".to_owned());
    }
    if let Some(point) = path.iter().find(|point| {
        !point
            .iter()
            .all(|c| c.is_finite() && c.abs() <= MAX_COORDINATE)
    }) {
        return wrong(format!(
            "a stroke through {point:?}; points lie within {MAX_COORDINATE} cells of the origin"
        ));
    }
    let length: f32 = path
        .windows(2)
        .map(|pair| {
            (0..3)
                .map(|i| (pair[1][i] - pair[0][i]).powi(2))
                .sum::<f32>()
                .sqrt()
        })
        .sum();
    if length > MAX_STROKE {
        return wrong(format!(
            "a stroke {length} cells long; at most {MAX_STROKE} are allowed"
        ));
    }
    let radius = match brush {
        Brush::Raise { radius, .. }
        | Brush::Smooth { radius, .. }
        | Brush::Dig { radius, .. }
        | Brush::Fill { radius, .. }
        | Brush::Remove { radius, .. } => *radius,
    };
    if !(radius.is_finite() && radius > 0.0 && radius <= MAX_BRUSH_RADIUS) {
        return wrong(format!(
            "a brush of radius {radius}; above 0 and at most {MAX_BRUSH_RADIUS} cells are allowed"
        ));
    }
    match brush {
        Brush::Raise {
            stage, strength, ..
        } => {
            if !strength.is_finite() {
                return wrong(format!("a strength of {strength}"));
            }
            let scale = field_scale(runtime, stage)?;
            Ok(columns_near(path, radius, scale)
                .map(|(column, weight)| Edit::Raise {
                    stage: stage.clone(),
                    column,
                    by: strength * weight,
                })
                .collect())
        }
        Brush::Smooth {
            stage, strength, ..
        } => {
            if !(0.0..=1.0).contains(strength) {
                return wrong(format!("a strength of {strength}; 0 to 1 are allowed"));
            }
            let scale = field_scale(runtime, stage)?;
            let value = |(x, y): (i64, i64)| {
                let centre = |c: i64| (c as f32 + 0.5) * scale as f32;
                runtime.sample(stage, [centre(x), centre(y)])
            };
            let mut edits = Vec::new();
            for (column, weight) in columns_near(path, radius, scale) {
                let mut sum = 0.0;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        sum += value((column.0 + dx, column.1 + dy))?;
                    }
                }
                let by = (sum / 9.0 - value(column)?) * strength * weight;
                edits.push(Edit::Raise {
                    stage: stage.clone(),
                    column,
                    by,
                });
            }
            Ok(edits)
        }
        Brush::Dig { stage, .. } | Brush::Fill { stage, .. } => {
            if runtime.pack().kind(stage).map(StageKind::output) != Some(Output::Volume) {
                return wrong(format!("{stage:?} is no volume to dig or fill"));
            }
            Ok(along(path, radius / 2.0)
                .into_iter()
                .map(|at| match brush {
                    Brush::Dig { .. } => Edit::Dig {
                        stage: stage.clone(),
                        at,
                        radius,
                    },
                    _ => Edit::Fill {
                        stage: stage.clone(),
                        at,
                        radius,
                    },
                })
                .collect())
        }
        Brush::Remove { stages, .. } => {
            let mut edits = Vec::new();
            for stage in stages {
                if runtime.pack().kind(stage).map(StageKind::output) != Some(Output::Points) {
                    return wrong(format!("{stage:?} places no points to remove"));
                }
                for chunk in chunks_near(runtime.chunk_size(), path, radius) {
                    for point in runtime.points(stage, chunk).unwrap_or_default() {
                        let at = [point.position[0], point.position[1]];
                        if distance_to_path(path, at) < radius {
                            edits.push(Edit::Remove {
                                point: PointId::from(point.id),
                                at,
                            });
                        }
                    }
                }
            }
            Ok(edits)
        }
    }
}

/// The scale of the field stage `stage`, which a field brush paints.
fn field_scale(runtime: &impl Canvas, stage: &str) -> Result<u32, StageError> {
    match runtime.pack().kind(stage).map(StageKind::output) {
        Some(Output::Field) => Ok(runtime.pack().scale(stage).expect("a stage of the pack")),
        _ => Err(StageError::Edit(format!("{stage:?} is no field to paint"))),
    }
}

/// Every column of a stage at `scale` whose centre lies within `radius` cells of `path` on the
/// ground plane, with how near it lies: 1 on the path, falling smoothly to 0 at the radius.
fn columns_near(
    path: &[[f32; 3]],
    radius: f32,
    scale: u32,
) -> impl Iterator<Item = ((i64, i64), f32)> + '_ {
    let scale = scale as f32;
    let span = |axis: usize| {
        let low = path.iter().map(|p| p[axis]).fold(f32::INFINITY, f32::min) - radius;
        let high = path
            .iter()
            .map(|p| p[axis])
            .fold(f32::NEG_INFINITY, f32::max)
            + radius;
        (low / scale).floor() as i64..=(high / scale).floor() as i64
    };
    let (xs, ys) = (span(0), span(1));
    ys.flat_map(move |y| xs.clone().map(move |x| (x, y)))
        .filter_map(move |(x, y)| {
            let centre = [(x as f32 + 0.5) * scale, (y as f32 + 0.5) * scale];
            let t = distance_to_path(path, centre) / radius;
            (t < 1.0).then_some(((x, y), 1.0 - t * t * (3.0 - 2.0 * t)))
        })
}

/// How far `at` lies from `path` on the ground plane.
fn distance_to_path(path: &[[f32; 3]], at: [f32; 2]) -> f32 {
    let to_point = |p: [f32; 3]| libm::hypotf(at[0] - p[0], at[1] - p[1]);
    let mut nearest = to_point(path[0]);
    for pair in path.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let along = [b[0] - a[0], b[1] - a[1]];
        let length = along[0] * along[0] + along[1] * along[1];
        if length == 0.0 {
            continue;
        }
        let t = (((at[0] - a[0]) * along[0] + (at[1] - a[1]) * along[1]) / length).clamp(0.0, 1.0);
        nearest = nearest.min(libm::hypotf(
            at[0] - a[0] - along[0] * t,
            at[1] - a[1] - along[1] * t,
        ));
    }
    nearest
}

/// Points along `path` in 3D no more than `step` apart: its first point, then as many evenly
/// spaced points along each segment as that takes, its last point included.
fn along(path: &[[f32; 3]], step: f32) -> Vec<[f32; 3]> {
    let mut points = vec![path[0]];
    for pair in path.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let length = (0..3).map(|i| (b[i] - a[i]).powi(2)).sum::<f32>().sqrt();
        let steps = (length / step).ceil().max(1.0) as u32;
        for i in 1..=steps {
            let t = i as f32 / steps as f32;
            points.push(std::array::from_fn(|axis| {
                a[axis] + (b[axis] - a[axis]) * t
            }));
        }
    }
    points
}

/// The chunks, of `size` columns, holding any column within `radius` of `path`'s bounding box on
/// the ground plane.
fn chunks_near(size: [u32; 2], path: &[[f32; 3]], radius: f32) -> Vec<ChunkCoord> {
    let span = |axis: usize| {
        let low = path.iter().map(|p| p[axis]).fold(f32::INFINITY, f32::min) - radius;
        let high = path
            .iter()
            .map(|p| p[axis])
            .fold(f32::NEG_INFINITY, f32::max)
            + radius;
        let side = size[axis] as f32;
        (low / side).floor() as i32..=(high / side).floor() as i32
    };
    let (xs, ys) = (span(0), span(1));
    ys.flat_map(|y| xs.clone().map(move |x| ChunkCoord::new(x, y, 0)))
        .collect()
}

impl Painting {
    /// Paints `colour` on every pixel whose centre lies within `radius` pixels of `path`, a stroke
    /// through points in pixels, pixel (x, y) covering x to x + 1 and y to y + 1: an editor's round
    /// hard brush on a map a Painted stage reads. A painted pixel takes the colour whole, so a map
    /// keeps to its legend's colours; a path of one point paints a disc, and what lies beyond the
    /// picture is left out.
    pub fn paint_stroke(&mut self, path: &[[f32; 2]], radius: f32, colour: [u8; 4]) {
        let segments = path.windows(2).map(|pair| (pair[0], pair[1]));
        if self.width == 0 || self.height == 0 {
            return;
        }
        let dab = (path.len() == 1).then(|| (path[0], path[0]));
        for (a, b) in segments.chain(dab) {
            if a.iter().chain(&b).any(|value| !value.is_finite()) {
                continue;
            }
            // The pixels whose centres the segment's reach can cover, within the picture; the
            // distance below decides each.
            let span = |axis: usize, size: u32| {
                let low = (a[axis].min(b[axis]) - radius - 0.5).floor().max(0.0);
                let high = (a[axis].max(b[axis]) + radius - 0.5)
                    .ceil()
                    .min(size as f32 - 1.0);
                low as u32..=high as u32
            };
            for y in span(1, self.height) {
                for x in span(0, self.width) {
                    let centre = [x as f32 + 0.5, y as f32 + 0.5];
                    if distance_to_segment(centre, a, b) <= radius {
                        self.pixels[(y * self.width + x) as usize] = colour;
                    }
                }
            }
        }
    }
}

/// How far `point` lies from the segment from `a` to `b`.
fn distance_to_segment(point: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let along = [b[0] - a[0], b[1] - a[1]];
    let length = along[0] * along[0] + along[1] * along[1];
    let t = if length == 0.0 {
        0.0
    } else {
        (((point[0] - a[0]) * along[0] + (point[1] - a[1]) * along[1]) / length).clamp(0.0, 1.0)
    };
    let nearest = [a[0] + t * along[0], a[1] + t * along[1]];
    ((point[0] - nearest[0]).powi(2) + (point[1] - nearest[1]).powi(2)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn points_along_a_path_are_no_further_apart_than_the_step_and_reach_its_end() {
        let path = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 3.0, 4.0]];

        let points = along(&path, 1.5);

        assert!(points.windows(2).all(|pair| {
            (0..3)
                .map(|i| (pair[1][i] - pair[0][i]).powi(2))
                .sum::<f32>()
                .sqrt()
                <= 1.5 + 1e-5
        }));
        assert_eq!(points.last(), Some(&[10.0, 3.0, 4.0]));
    }
}
