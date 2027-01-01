//! A far ground of several levels: every lattice chunk within the last level's reach is under one
//! chunk of one level, a coarse chunk stays until all that take its place are built, and a level's
//! vertices moved to where the next coarser one has them lie on its surface, so the two meet without a
//! crack where a level ends.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use wave_forge::stages::{Pack, Runtime};
use wave_forge::{
    ChunkCoord, FarGround, FarLevel, FocusPoint, far_chunks_drawn, far_ground, far_ground_coarser,
    far_level_ground, far_levels, far_morphs, far_skirt,
};

const LEVELS: [FarLevel; 3] = [
    FarLevel {
        scale: 8,
        reach: 20,
    },
    FarLevel {
        scale: 16,
        reach: 50,
    },
    FarLevel {
        scale: 64,
        reach: 200,
    },
];

/// How many of the drawn chunks cover the lattice chunk at `x`, `y`.
fn covering(drawn: &[BTreeSet<ChunkCoord>], x: i32, y: i32) -> usize {
    LEVELS
        .iter()
        .zip(drawn)
        .filter(|(level, chunks)| {
            let scale = level.scale as i32;
            chunks.contains(&ChunkCoord::new(
                x.div_euclid(scale),
                y.div_euclid(scale),
                0,
            ))
        })
        .count()
}

#[test]
fn every_place_in_reach_is_drawn_once_and_finest_within_each_levels_reach() {
    for focus in [(0, 0), (-7, 31), (1003, -517)] {
        let focus = ChunkCoord::new(focus.0, focus.1, 0);

        let drawn = far_chunks_drawn(focus, &LEVELS, |_, _| true);

        let last = LEVELS[2].reach as i32;
        for y in (-last..=last).step_by(3) {
            for x in (-last..=last).step_by(3) {
                let at = (focus.x + x, focus.y + y);
                assert_eq!(covering(&drawn, at.0, at.1), 1, "{at:?} around {focus:?}");
                let away = x.abs().max(y.abs()) as u32;
                for (index, level) in LEVELS.iter().enumerate().skip(1) {
                    let scale = level.scale as i32;
                    let chunk = ChunkCoord::new(at.0.div_euclid(scale), at.1.div_euclid(scale), 0);
                    assert!(
                        away > LEVELS[index - 1].reach || !drawn[index].contains(&chunk),
                        "{at:?} is drawn at scale {scale}, {away} chunks from {focus:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_coarse_chunk_stays_until_every_chunk_that_takes_its_place_is_built() {
    let focus = ChunkCoord::new(5, 5, 0);
    let late = ChunkCoord::new(1, 1, 0);

    let drawn = far_chunks_drawn(focus, &LEVELS, |level, chunk| (level, chunk) != (0, late));

    // The late chunk's parent of scale 16 is drawn whole, and none of its four chunks is.
    let parent = ChunkCoord::new(0, 0, 0);
    assert!(drawn[1].contains(&parent));
    for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        assert!(!drawn[0].contains(&ChunkCoord::new(x, y, 0)));
    }
    for y in 0..32 {
        for x in 0..32 {
            assert_eq!(covering(&drawn, x, y), 1, "({x}, {y})");
        }
    }
}

const PACK: &str = r#"(
    version: 1,
    stages: [
        (name: "far8", scale: 8, kind: Field(Mul(Noise(frequency: 0.004, octaves: 4), Constant(40.0)))),
        (name: "far16", scale: 16, kind: Field(Mul(Noise(frequency: 0.004, octaves: 4), Constant(40.0)))),
        (name: "far64", scale: 64, kind: Field(Mul(Noise(frequency: 0.004, octaves: 4), Constant(40.0)))),
    ],
)"#;
const STAGES: [&str; 3] = ["far8", "far16", "far64"];
const CELL: [f32; 3] = [2.0, 1.0, 2.0];
const COLUMNS: i32 = 8;

fn runtime() -> Runtime {
    let pack = Arc::new(Pack::parse(PACK).expect("a valid pack"));
    let mut runtime = Runtime::new(pack, 3, [8, 8]);
    runtime
        .request_each(
            &[FocusPoint::new(ChunkCoord::new(0, 0, 0), 0)],
            &[
                ("far8", Some(40)),
                ("far16", Some(80)),
                ("far64", Some(200)),
            ],
        )
        .expect("the stages");
    runtime.run_until_idle().expect("the stages run");
    runtime
}

/// The far ground of a chunk of a level, and what the next coarser level has at its vertices.
fn level_ground(runtime: &Runtime, level: usize, chunk: ChunkCoord) -> (FarGround, Vec<[f32; 4]>) {
    let scale = LEVELS[level].scale;
    let field = |at| runtime.field(STAGES[level], at);
    let far = if level == 0 {
        far_ground(chunk, scale, field, CELL, |_| None)
    } else {
        far_level_ground(chunk, scale, field, CELL)
    }
    .expect("the fields around it");
    let coarser = far_ground_coarser(
        &far,
        scale,
        LEVELS[level + 1].scale,
        |at| runtime.field(STAGES[level + 1], at),
        CELL,
    )
    .expect("the coarser fields around it");
    (far, coarser)
}

/// A far ground's vertices in the world's ground plane, in half cells, which are whole numbers, by
/// their position.
fn vertices(far: &FarGround, scale: u32) -> BTreeMap<(i64, i64), usize> {
    let corner = [far.chunk.x, far.chunk.y].map(|at| f64::from(at * scale as i32 * COLUMNS));
    far.positions
        .iter()
        .enumerate()
        .map(|(vertex, &[x, _, z])| {
            let at = |along: f32, cell: f32, corner: f64| {
                (2.0 * (f64::from(along) / f64::from(cell) + corner)).round() as i64
            };
            (
                (at(x, CELL[0], corner[0]), at(z, CELL[2], corner[1])),
                vertex,
            )
        })
        .collect()
}

#[test]
fn a_levels_vertices_move_onto_the_next_coarser_levels_surface() {
    let runtime = runtime();

    for (level, chunk) in [
        (0, ChunkCoord::new(0, 0, 0)),
        (0, ChunkCoord::new(-1, 1, 0)),
        (1, ChunkCoord::new(-2, 3, 0)),
    ] {
        let (far, coarser) = level_ground(&runtime, level, chunk);

        // The coarser chunk over it, whose vertices that the finer level shares give their height.
        let next = LEVELS[level + 1].scale;
        let split = (next / LEVELS[level].scale) as i32;
        let parent = ChunkCoord::new(chunk.x.div_euclid(split), chunk.y.div_euclid(split), 0);
        let above = far_level_ground(
            parent,
            next,
            |at| runtime.field(STAGES[level + 1], at),
            CELL,
        )
        .expect("the coarser chunk");
        let shared = vertices(&above, next);
        let mut met = 0;
        let mut moved = 0;
        for (at, vertex) in vertices(&far, LEVELS[level].scale) {
            let height = coarser[vertex][0];
            moved += usize::from((height - far.positions[vertex][1]).abs() > 1e-3);
            if let Some(&over) = shared.get(&at) {
                met += 1;
                assert!(
                    (height - above.positions[over][1]).abs() < 1e-3,
                    "{at:?}: {height}, the coarser level's {}",
                    above.positions[over][1]
                );
            }
        }
        assert!(met >= 4, "only {met} vertices of the two levels meet");
        assert!(moved > 0, "the two levels are one already");
    }
}

#[test]
fn along_the_coarser_levels_edges_the_finer_level_lies_straight_between_its_vertices() {
    let runtime = runtime();
    let chunk = ChunkCoord::new(0, 0, 0);

    let (far, coarser) = level_ground(&runtime, 1, chunk);

    // Along the shared edge at z = 0 the coarser level has a vertex every fourth of the finer's.
    let vertices = vertices(&far, LEVELS[1].scale);
    let along: Vec<f32> = vertices
        .iter()
        .filter(|&(&(_, z), _)| z == 1)
        .map(|(_, &vertex)| coarser[vertex][0])
        .collect();
    assert_eq!(along.len(), COLUMNS as usize + 1);
    for ends in along.windows(5).step_by(4) {
        for (step, height) in ends.iter().enumerate() {
            let straight = ends[0] + (ends[4] - ends[0]) * step as f32 / 4.0;
            assert!((height - straight).abs() < 1e-3, "{height}, not {straight}");
        }
    }
}

#[test]
fn a_level_ends_where_its_neighbours_arrived_and_moves_only_past_the_finer_one() {
    let levels = far_levels(&[(8, 44), (16, 130), (64, 264)]).expect("levels that fit");

    let morphs = far_morphs(6, &levels);

    assert_eq!(levels, LEVELS);
    assert_eq!(morphs.len(), 2, "the last level moves onto nothing");
    for (index, [start, end]) in morphs.into_iter().enumerate() {
        assert_eq!(end, levels[index].reach as f32);
        assert!(start < end);
        if index > 0 {
            assert!(start >= (levels[index - 1].reach + levels[index].scale) as f32);
        }
    }
}

/// A level whose vertices had no distance to move over would jump, and an engine would divide by it.
#[test]
fn every_accepted_level_moves_over_some_distance() {
    for near in [0, 6, 40] {
        for radius in 40..200 {
            let Ok(levels) = far_levels(&[(8, 44), (16, radius), (64, 600)]) else {
                continue;
            };

            for [from, to] in far_morphs(near, &levels) {
                assert!(
                    to - from >= 1.0,
                    "{from} to {to}, near {near}, radius {radius}"
                );
            }
        }
    }
}

#[test]
fn levels_that_leave_no_room_between_them_or_do_not_divide_are_refused() {
    let short = far_levels(&[(8, 44), (16, 40)]).expect_err("the second reaches no further");
    let uneven = far_levels(&[(8, 44), (20, 300)]).expect_err("20 is no multiple of 8");

    assert!(short.contains("scale 16"), "{short}");
    assert!(uneven.contains("whole multiple"), "{uneven}");
}

/// The triangles of a grid of 3 by 3 vertices, square by square.
const SURFACE: [u32; 24] = [
    0, 3, 1, 1, 3, 4, 1, 4, 2, 2, 4, 5, 3, 6, 4, 4, 6, 7, 4, 7, 5, 5, 7, 8,
];

/// Near ground takes the place of a square, and a skirt there could stand above it.
#[test]
fn no_skirt_hangs_where_the_surface_is_left_out() {
    // All but the last square, which the edge towards higher x has its second half from.
    let (_, indices) = far_skirt(3, 9, &SURFACE[..18], [false, true, false, false]);

    assert_eq!(indices.len(), 2 * 6, "one square facing both ways");
    let tops: BTreeSet<u32> = indices.iter().copied().filter(|&at| at < 9).collect();
    assert_eq!(tops, BTreeSet::from([2, 5]));
}

#[test]
fn a_skirt_hangs_below_every_square_of_an_open_edge_and_no_other() {
    // A grid of 3 by 3 vertices with a vertex of its own beside it, its edge towards higher x open.
    let (hung, indices) = far_skirt(3, 10, &SURFACE, [false, true, false, false]);

    assert_eq!(hung, [2, 5, 8], "a vertex below each of the edge's");
    assert_eq!(indices.len(), 2 * 2 * 6, "two squares facing both ways");
    let tops: BTreeSet<u32> = indices.iter().copied().filter(|&at| at < 10).collect();
    let lows: BTreeSet<u32> = indices.iter().copied().filter(|&at| at >= 10).collect();
    assert_eq!(tops, BTreeSet::from([2, 5, 8]));
    assert_eq!(lows, BTreeSet::from([10, 11, 12]));
}
