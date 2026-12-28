//! A solve's frames (`wfc-solve-video`) on the real solver: each frame is the state the full solve
//! passed through, and the last is the solved chunk.

use std::sync::Arc;
use wave_forge::{BlockSolver, SolverConfig, WgpuBackend};
use wfc_core::{ChunkShape, Prior, Ruleset};
use wfc_devtools::city::{self, city_prior};
use wfc_devtools::solve_frames::{Frame, FrameCell, solve_frames};

const SEED: u32 = 11;
const ATTEMPTS: u32 = 64;

fn city() -> (Ruleset, Prior, ChunkShape) {
    let city = city::city();
    let shape = ChunkShape::cube(8);
    let ruleset = Ruleset::from_modules(&city.modules).expect("the city rule set compiles");
    let prior = city_prior(&city, shape.z);
    (ruleset, prior, shape)
}

fn frames_of(stride: u32) -> Vec<Frame> {
    let (ruleset, prior, shape) = city();
    let backend = WgpuBackend::from_env().expect("a compute device");
    let mut solver = BlockSolver::new(backend, Arc::new(ruleset.clone()), SolverConfig::default())
        .expect("a solver");
    solve_frames(&mut solver, &ruleset, shape, &prior, SEED, stride, ATTEMPTS)
        .expect("the city chunk solves")
}

#[test]
fn the_frames_start_undecided_and_end_on_the_chunk_solved_whole() {
    let frames = frames_of(4);

    let undecided = |frame: &Frame| {
        frame
            .iter()
            .filter(|cell| matches!(cell, FrameCell::Open(_)))
            .count()
    };
    assert!(frames.len() > 2, "{} frames", frames.len());
    assert!(undecided(&frames[0]) > 0);
    assert_eq!(undecided(frames.last().expect("frames")), 0);
    let whole = frames_of(u32::MAX);
    assert_eq!(
        whole.len(),
        1,
        "a budget past the solve's end solves it in one frame"
    );
    assert_eq!(frames.last(), whole.last());
}

#[test]
fn a_longer_stride_gives_every_nth_frame_of_a_shorter_one() {
    let every = frames_of(1);

    let third = frames_of(3);

    assert_eq!(third.len(), every.len().div_ceil(3));
    for (index, frame) in third.iter().enumerate() {
        let step = (3 * (index + 1)).min(every.len());
        assert_eq!(frame, &every[step - 1], "the frame after {step} steps");
    }
}
