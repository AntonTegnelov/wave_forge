//! A surface's triangles as concave shapes small enough to build a few a frame.
//!
//! The physics server builds a concave shape whole, on Godot's thread, and a cave chunk's thousands
//! of triangles take it many milliseconds (docs/research/measurements.md, E100), so a chunk's body is
//! given its surface a piece at a time.

use godot::builtin::{PackedVector3Array, Vector3};

/// The most triangles a piece holds: about a millisecond to build on the development machine.
const PIECE: usize = 512;

/// A triangle's corners, in Godot's winding.
pub(crate) type Triangle = [Vector3; 3];

/// `triangles` in compact pieces of at most [`PIECE`], halved across their longest side until they
/// are. A body sliding over a piece's edge can catch on it, as it can where two chunks meet, and
/// compact pieces have the least edge.
pub(crate) fn pieces(mut triangles: Vec<Triangle>) -> Vec<Vec<Triangle>> {
    if triangles.len() <= PIECE {
        return if triangles.is_empty() {
            Vec::new()
        } else {
            vec![triangles]
        };
    }
    let middle = |[a, b, c]: &Triangle| *a + *b + *c;
    let (mut low, mut high) = (Vector3::INF, -Vector3::INF);
    for triangle in &triangles {
        low = low.coord_min(middle(triangle));
        high = high.coord_max(middle(triangle));
    }
    let axis = (high - low)
        .max_axis()
        .unwrap_or(godot::builtin::Vector3Axis::X);
    let half = triangles.len() / 2;
    triangles.select_nth_unstable_by(half, |a, b| middle(a)[axis].total_cmp(&middle(b)[axis]));
    let rest = triangles.split_off(half);
    let mut split = pieces(triangles);
    split.extend(pieces(rest));
    split
}

/// A piece as the faces a concave polygon shape takes.
pub(crate) fn faces(piece: &[Triangle]) -> PackedVector3Array {
    piece.iter().flatten().copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A strip of triangles along x, one at each whole number.
    fn strip(count: usize) -> Vec<Triangle> {
        (0..count)
            .map(|at| {
                let x = at as f32;
                [
                    Vector3::new(x, 0.0, 0.0),
                    Vector3::new(x, 0.0, 1.0),
                    Vector3::new(x + 1.0, 0.0, 0.0),
                ]
            })
            .collect()
    }

    #[test]
    fn every_triangle_is_in_one_piece_and_no_piece_is_too_large() {
        let surface = strip(4061);

        let split = pieces(surface.clone());

        assert!(split.iter().all(|piece| piece.len() <= PIECE));
        let mut held: Vec<Triangle> = split.into_iter().flatten().collect();
        held.sort_by(|a, b| a[0].x.total_cmp(&b[0].x));
        assert_eq!(held, surface);
    }

    #[test]
    fn pieces_are_compact() {
        for piece in pieces(strip(4000)) {
            let along = |pick: fn(f32, f32) -> f32, from| {
                piece.iter().map(|triangle| triangle[0].x).fold(from, pick)
            };
            let span = along(f32::max, f32::NEG_INFINITY) - along(f32::min, f32::INFINITY);
            assert!(span < PIECE as f32, "a piece spans {span}");
        }
    }

    #[test]
    fn a_surface_without_triangles_has_no_pieces() {
        assert!(pieces(Vec::new()).is_empty());
    }
}
