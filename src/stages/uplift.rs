//! The Uplift stage's simulation: ground that rises while rivers wear it, so a range stands between
//! valleys that branch as a drainage does.
//!
//! Rivers wear their bed in proportion to its slope and to the square root of the ground they drain
//! (the stream power law), while the ground rises: `dh/dt = u - k sqrt(A) dh/dx`. Every step finds
//! the column each column's water runs to and gathers the ground drained, from the top down, then
//! solves the wear from the outlets up, each column from the new height of the one it runs to, which
//! holds at any step length (Braun and Willett, "A very efficient O(n), implicit and parallel method
//! to solve the stream power equation", 2013; Cordonnier and others, "Large Scale Terrain Generation
//! from Tectonic Uplift and Fluvial Erosion", 2016). A hillside wears as if it drained a little more
//! ground than it does, so ridges stand no steeper than that lets them and small gullies die out.
//!
//! The ground rises to its input over the steps. The region's edge and the sea floor are where
//! water leaves, and rise unworn, so the field meets its input along every region border and
//! regions never read each other. Columns are taken in a fixed order, and what is random is hashed
//! from the world's seed, so a region is the same on every run.

use super::glacier::{downhill_neighbour, filled};

/// How an Uplift stage wears its region, as its pack declares it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Uplift {
    /// How strongly rivers wear against the rise: a river draining `A` cells of ground settles to a
    /// slope of the ground's whole rise over `wear * sqrt(A)`.
    pub wear: f32,
    /// Cells of ground every column wears as if it drained beyond those it does: the size of a
    /// hillside before its water gathers into a channel.
    pub source: f32,
    /// Steps of the rise.
    pub steps: u32,
}

/// `input`, `size[0]` columns by `size[1]` rows, x fastest, in cells, with columns `cell` cells wide
/// and the sea at `sea`, as ground raised to it from the region's lowest height while rivers wore
/// it: the input where water leaves the region, and at most the input everywhere. `draw` gives eight
/// numbers from 0 to 1 for a column and a step, which weigh the ways its water can run. `softness`
/// is how many times `uplift`'s wear each column wears, 1 without it and 0 for less than none.
#[must_use]
pub fn raise(
    input: &[f32],
    size: [usize; 2],
    cell: f32,
    sea: f32,
    uplift: &Uplift,
    softness: Option<&[f32]>,
    draw: impl Fn(usize, u32) -> [f64; 8],
) -> Vec<f32> {
    let [width, depth] = size;
    assert_eq!(input.len(), width * depth, "a height per column");
    let (cell, sea) = (f64::from(cell), f64::from(sea));
    let lowest = f64::from(input.iter().copied().fold(f32::INFINITY, f32::min));
    let rise: Vec<f64> = input
        .iter()
        .map(|&height| (f64::from(height) - lowest) / f64::from(uplift.steps))
        .collect();
    let outlet: Vec<bool> = (0..input.len())
        .map(|at| {
            let (x, y) = (at % width, at / width);
            x == 0 || y == 0 || x == width - 1 || y == depth - 1 || f64::from(input[at]) <= sea
        })
        .collect();
    // Open sea and flat land around a range: whole regions with nothing for rivers to wear.
    if rise
        .iter()
        .zip(&outlet)
        .all(|(&rise, &outlet)| outlet || rise == 0.0)
    {
        return input.to_vec();
    }
    let wear = f64::from(uplift.wear) / f64::from(uplift.steps);
    let source = f64::from(uplift.source);
    let mut ground: Vec<f64> = vec![lowest; input.len()];
    for step in 0..uplift.steps {
        for (height, rise) in ground.iter_mut().zip(&rise) {
            *height += rise;
        }
        let surface = filled(&ground, size, |at| outlet[at]);
        let mut downhill: Vec<usize> = (0..ground.len()).collect();
        downhill.sort_unstable_by(|&a, &b| surface[b].total_cmp(&surface[a]).then(a.cmp(&b)));
        let toward: Vec<(usize, f64)> = (0..ground.len())
            .map(|at| downhill_neighbour(&surface, size, at, draw(at, step)))
            .collect();
        let mut drained = vec![cell * cell; ground.len()];
        for &at in downhill.iter().filter(|&&at| !outlet[at]) {
            drained[toward[at].0] += drained[at];
        }
        for &at in downhill.iter().rev().filter(|&&at| !outlet[at]) {
            let (next, distance) = toward[at];
            // Rivers wear no deeper than the sea they run into.
            let below = ground[next].max(sea);
            if ground[at] > below {
                let run = distance * cell;
                let soft = softness.map_or(1.0, |softness| f64::from(softness[at].max(0.0)));
                let pull = soft * wear * (drained[at] + source).sqrt() / run;
                ground[at] = (ground[at] + pull * below) / (1.0 + pull);
            }
        }
    }
    ground
        .iter()
        .zip(input)
        .zip(&outlet)
        .map(|((&worn, &input), &outlet)| {
            if outlet {
                input
            } else {
                (worn as f32).min(input)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIDE: usize = 65;
    const UPLIFT: Uplift = Uplift {
        wear: 4.0,
        source: 4.0,
        steps: 40,
    };

    /// A dome of 40 cells in the middle of a region, falling to 0 at its edge.
    fn dome() -> Vec<f32> {
        let half = (SIDE / 2) as f32;
        (0..SIDE * SIDE)
            .map(|at| {
                let (x, y) = ((at % SIDE) as f32 - half, (at / SIDE) as f32 - half);
                40.0 * (1.0 - (x * x + y * y).sqrt() / half).max(0.0)
            })
            .collect()
    }

    /// Eight numbers for a column and a step, spread by a multiplicative hash.
    fn draw(at: usize, step: u32) -> [f64; 8] {
        std::array::from_fn(|k| {
            let mixed =
                ((at * 64 + step as usize * 8 + k) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            (mixed >> 40) as f64 / f64::from(1 << 24)
        })
    }

    #[test]
    fn the_more_ground_a_valley_drains_the_gentler_it_falls() {
        let raised = raise(
            &dome(),
            [SIDE, SIDE],
            1.0,
            f32::NEG_INFINITY,
            &UPLIFT,
            None,
            draw,
        );

        // The steepest way down from each column, for the columns that drain least and most.
        let ground: Vec<f64> = raised.iter().map(|&h| f64::from(h)).collect();
        let mut order: Vec<usize> = (0..ground.len()).collect();
        order.sort_by(|&a, &b| ground[b].total_cmp(&ground[a]));
        let mut drained = vec![1usize; ground.len()];
        let mut falls = Vec::new();
        for at in order {
            let (next, distance) = downhill_neighbour(&ground, [SIDE, SIDE], at, [1.0; 8]);
            if next != at {
                drained[next] += drained[at];
                falls.push((drained[at], (ground[at] - ground[next]) / distance));
            }
        }
        let mean = |of: &dyn Fn(usize) -> bool| {
            let falls: Vec<f64> = falls
                .iter()
                .filter(|(area, _)| of(*area))
                .map(|f| f.1)
                .collect();
            assert!(falls.len() > 10, "{} columns", falls.len());
            falls.iter().sum::<f64>() / falls.len() as f64
        };
        let (hillside, river) = (mean(&|area| area < 4), mean(&|area| area > 40));
        assert!(
            river < 0.5 * hillside,
            "a river falls {river}, a hillside {hillside}"
        );
    }

    #[test]
    fn soft_rock_is_worn_lower_than_hard_rock_beside_it() {
        // The dome is the same on both halves, so only the rock tells them apart.
        let softness: Vec<f32> = (0..SIDE * SIDE)
            .map(|at| if at % SIDE < SIDE / 2 { 4.0 } else { 0.25 })
            .collect();

        let raised = raise(
            &dome(),
            [SIDE, SIDE],
            1.0,
            f32::NEG_INFINITY,
            &UPLIFT,
            Some(&softness),
            draw,
        );

        let mean = |columns: std::ops::Range<usize>| {
            let of = columns.len() * SIDE;
            let sum: f32 = (0..SIDE)
                .flat_map(|y| columns.clone().map(move |x| y * SIDE + x))
                .map(|at| raised[at])
                .sum();
            sum / of as f32
        };
        let (soft, hard) = (mean(0..SIDE / 2), mean(SIDE / 2 + 1..SIDE));
        assert!(2.0 * soft < hard, "soft rock at {soft}, hard at {hard}");
    }

    #[test]
    fn rivers_wear_no_deeper_than_the_sea_they_run_into() {
        let input: Vec<f32> = dome().iter().map(|height| height - 10.0).collect();

        let raised = raise(&input, [SIDE, SIDE], 1.0, 0.0, &UPLIFT, None, draw);

        for (at, (&height, &before)) in raised.iter().zip(&input).enumerate() {
            assert!(
                height >= before.min(0.0),
                "column {at} at {height} from {before}"
            );
        }
    }
}
