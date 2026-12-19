//! A solve's rounds as frames, for watching the solver work (`wfc-solve-video`).
//!
//! A region's work is counted only in what the region and its seed decide (`RegionStats::work`),
//! so a solve stopped after `n` steps holds exactly the state the full solve passed through at
//! step `n`. Each frame solves the region again with a step budget one stride larger, on the real
//! solver, and keeps where it stopped. That costs a solve per frame, which a chunk of a few hundred
//! cells affords, and needs nothing from the solver beyond its budget.

use anyhow::{Result, bail};
use wfc_core::{
    ChunkCoord, ChunkShape, ChunkStore, Prior, Region, RegionBatch, RegionStatus, Ruleset,
    SolveBudget, Solver, WorldExtent, region_init,
};

/// A chunk's cells at one point of its solve, x fastest, then y, then z: a cell's tile once it is
/// decided, `None` while several remain.
pub type Frame = Vec<Option<u32>>;

/// The frames of solving one chunk of `shape` alone under `ruleset`, starting from `prior`, with
/// `seed`: the state after every `stride` steps of work, then the solved chunk last. Contradictions
/// within `max_attempts` are undone as the solver undoes them, so a later frame can hold fewer
/// decided cells than an earlier one.
///
/// # Errors
/// If the solver fails, `stride` is zero, or the chunk ends in anything but solved: exhausted, or
/// past the solver's own step limit.
pub fn solve_frames(
    solver: &mut impl Solver,
    ruleset: &Ruleset,
    shape: ChunkShape,
    prior: &Prior,
    seed: u32,
    stride: u32,
    max_attempts: u32,
) -> Result<Vec<Frame>> {
    if stride == 0 {
        bail!("a stride of zero steps never advances");
    }
    let extent = WorldExtent::new(shape)
        .with_x(0..1)
        .with_y(0..1)
        .with_z(0..1);
    let region = Region::new(ChunkCoord::new(0, 0, 0), shape.region([0, 0, 0]));
    let init = region_init(&ChunkStore::new(extent), prior, ruleset, &region, false);
    let mut frames = Vec::new();
    let mut round = 0u32;
    loop {
        round += 1;
        let job = solver.start(RegionBatch {
            region: region.shape(),
            ids: vec![0],
            seeds: vec![seed],
            init: init.clone(),
            budget: Some(SolveBudget {
                max_attempts,
                max_steps: stride.saturating_mul(round),
            }),
            portfolio: false,
        })?;
        let result = solver.wait(job)?;
        let domains = result.region(0, region.shape().cells());
        frames.push(
            (0..domains.cells())
                .map(|cell| {
                    let mask = domains.mask(cell);
                    (mask.count() == 1).then(|| mask.iter().next().expect("one tile"))
                })
                .collect(),
        );
        match result.statuses[0] {
            RegionStatus::Solved => return Ok(frames),
            RegionStatus::StepCap if stride.checked_mul(round + 1).is_some() => {}
            status => bail!("the chunk ended {status:?} after {} frames", frames.len()),
        }
    }
}
