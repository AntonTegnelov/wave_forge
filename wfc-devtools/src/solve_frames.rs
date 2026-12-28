//! A solve's rounds as frames, for watching the solver work (`wfc-solve-video`, and the screen
//! saver through [`crate::city_film`]).
//!
//! A region's work is counted only in what the region and its seed decide (`RegionStats::work`),
//! so a solve stopped after `n` steps holds exactly the state the full solve passed through at
//! step `n`. Each frame solves the region again with a step budget one stride larger, on the real
//! solver, and keeps where it stopped. That costs a solve per frame, which a region of a few
//! hundred cells affords, and needs nothing from the solver beyond its budget.

use anyhow::{Result, bail};
use wfc_core::{
    ChunkCoord, ChunkShape, ChunkStore, Domains, Prior, Region, RegionBatch, RegionStatus, Ruleset,
    SolveBudget, Solver, WorldExtent, region_init,
};

/// One cell at one point of a solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameCell {
    /// The cell is decided and holds this tile.
    Tile(u32),
    /// The cell still has this many tiles open: none when the solve has just met a contradiction.
    Open(u32),
}

/// A region's cells at one point of its solve, x fastest, then y, then z.
pub type Frame = Vec<FrameCell>;

fn frame_of(domains: &Domains) -> Frame {
    (0..domains.cells())
        .map(|cell| {
            let mask = domains.mask(cell);
            match mask.count() {
                1 => FrameCell::Tile(mask.iter().next().expect("one tile")),
                open => FrameCell::Open(open),
            }
        })
        .collect()
}

/// The frames of solving `batch`, which holds one region: the state after every `stride` steps of
/// work within `budget`, then where the solve ended, each handed to `sink` as it is made. Returns
/// how the region ended; [`RegionStatus::StepCap`] means the budget ran out.
///
/// # Errors
/// If the solver fails, `stride` is zero, or `sink` refuses a frame.
pub fn region_frames(
    solver: &mut impl Solver,
    batch: &RegionBatch,
    budget: SolveBudget,
    stride: u32,
    mut sink: impl FnMut(Frame) -> Result<()>,
) -> Result<RegionStatus> {
    if stride == 0 {
        bail!("a stride of zero steps never advances");
    }
    let mut max_steps = 0u32;
    loop {
        max_steps = max_steps.saturating_add(stride).min(budget.max_steps);
        let job = solver.start(RegionBatch {
            budget: Some(SolveBudget {
                max_steps,
                ..budget
            }),
            ..batch.clone()
        })?;
        let result = solver.wait(job)?;
        sink(frame_of(&result.region(0, batch.region.cells())))?;
        let status = result.statuses[0];
        if status != RegionStatus::StepCap || max_steps == budget.max_steps {
            return Ok(status);
        }
    }
}

/// The frames of solving one chunk of `shape` alone under `ruleset`, starting from `prior`, with
/// `seed`, the solved chunk last. Contradictions within `max_attempts` are undone as the solver
/// undoes them, so a later frame can hold fewer decided cells than an earlier one.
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
    let extent = WorldExtent::new(shape)
        .with_x(0..1)
        .with_y(0..1)
        .with_z(0..1);
    let region = Region::new(ChunkCoord::new(0, 0, 0), shape.region([0, 0, 0]));
    let batch = RegionBatch {
        region: region.shape(),
        ids: vec![0],
        seeds: vec![seed],
        init: region_init(&ChunkStore::new(extent), prior, ruleset, &region, false),
        budget: None,
        portfolio: false,
    };
    let budget = SolveBudget {
        max_attempts,
        max_steps: u32::MAX,
    };
    let mut frames = Vec::new();
    let status = region_frames(solver, &batch, budget, stride, |frame| {
        frames.push(frame);
        Ok(())
    })?;
    if status != RegionStatus::Solved {
        bail!("the chunk ended {status:?} after {} frames", frames.len());
    }
    Ok(frames)
}
