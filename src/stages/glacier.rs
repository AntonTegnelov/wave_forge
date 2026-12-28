//! The Glacier stage's simulation: ground worn by valley glaciers, as a range is over its ice ages.
//!
//! Snow gathers above the snowline and melts below it, and the ice runs down the ground to where it
//! has all melted (a balance flux, Budd and Warner, 1996, with the mass balance of Cordonnier and
//! others, "Forming Terrains by Glacial Erosion", 2023). What the ice leaves is taken from measured
//! landforms rather than from its flow: a glacier's thickness grows as the 0.36 power of the
//! snowfield that feeds it (Bahr, Meier and Peckham, "The physical basis of glacier volume-area
//! scaling", 1997), the troughs it wears are as much wider as they are deeper, and their sections
//! are close to parabolas, flatter in the floor (Svensson, "Is the cross-section of a glacial valley
//! a parabola?", 1959; Harbor and Wheeler, 1992). So every column that carries ice wears a trough of
//! its glacier's depth and width, and the ground becomes the lowest of them all, rounded where a
//! trough's side meets the slope above it.
//!
//! The landforms of a glaciated range follow. A valley the ice fills becomes a trough with a broad
//! floor; the bowl round a glacier's first column is a cirque; the crest where two of them cut back
//! into one another is an arete, and where three do, a horn; and a tributary, whose ice is thinner,
//! wears less deep than the glacier it joins and is left hanging above it.
//!
//! Every pass works in a fixed order, so a region is the same on every run. The change fades in from
//! the region's edges, as a Droplets stage's does, so regions never read each other.

use super::droplets::fade_to;

/// How a Glacier stage wears its region, as its pack declares it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glacier {
    /// Metres a cell spans, along the ground and in height.
    pub metres: f32,
    /// The height, in cells, above which more snow falls in a year than melts.
    pub snowline: f32,
    /// How deep, in cells, a glacier fed by a square kilometre of snow wears.
    pub depth: f32,
    /// How wide, in cells, the trough of a glacier fed by a square kilometre of snow is.
    pub width: f32,
    /// Columns from the region's edge over which the change fades in.
    pub fade: u32,
}

/// Metres above the snowline by which a column gathers all the snow it can, and below it by which it
/// melts as much; ice melts faster the lower it reaches, up to `MOST_MELT` times that.
const FULL_SNOW: f64 = 200.0;
const MOST_MELT: f64 = 3.0;
/// The power of the snowfield's area a glacier's depth and width grow by.
const AREA_POWER: f64 = 0.36;
/// The snowfield, in square kilometres of full snow, under which ice stays a snow patch and wears
/// nothing: about the smallest a cirque glacier has.
const LEAST_SNOWFIELD: f64 = 0.3;
/// The slope a trough's sides keep once its floor, which rises by the cube of the distance from its
/// middle, has grown as steep.
const WALL: f64 = 1.2;
/// How far a trough's sides rise half its width from its middle, in depths of the trough; a trough
/// deep for its width reaches `WALL` before that and rises less.
const SIDE_RISE: f64 = 1.5;
/// The steepest a trough's floor falls along its glacier: where the ground falls more steeply the
/// trough comes down it in steps, as a glacier's does.
const STEEPEST_FLOOR: f64 = 0.4;
/// Rounds of smoothing along a glacier, each over the columns beside each other on its way down: ice
/// evens out the steps of its bed, the corners it runs round and the jump in its size where another
/// glacier joins it.
const EVENING: u32 = 200;

/// The eight neighbours of a column and how far each lies, in columns.
pub(super) const NEIGHBOURS: [([isize; 2], f64); 8] = [
    ([-1, 0], 1.0),
    ([1, 0], 1.0),
    ([0, -1], 1.0),
    ([0, 1], 1.0),
    ([-1, -1], std::f64::consts::SQRT_2),
    ([1, -1], std::f64::consts::SQRT_2),
    ([-1, 1], std::f64::consts::SQRT_2),
    ([1, 1], std::f64::consts::SQRT_2),
];

/// `heights`, `size[0]` columns by `size[1]` rows, x fastest, in cells, worn by `glacier`'s ice with
/// columns `cell` cells wide, faded into the input from the region's edges.
#[must_use]
pub fn glaciate(heights: &[f32], size: [usize; 2], cell: f32, glacier: &Glacier) -> Vec<f32> {
    let [width, depth] = size;
    assert_eq!(heights.len(), width * depth, "a height per column");
    let metres = f64::from(glacier.metres);
    let dx = f64::from(cell) * metres;
    let bed: Vec<f64> = heights.iter().map(|&h| f64::from(h) * metres).collect();
    let ice = glaciers(&bed, size, dx, f64::from(glacier.snowline) * metres);
    // How much a glacier outgrows one fed by a square kilometre of snow, in depth and in width.
    let growth: Vec<f64> = ice
        .snow
        .iter()
        .map(|&snow| libm::pow(snow, AREA_POWER))
        .collect();
    let growth = evened(&growth, &ice);
    let ground = evened(&bed, &ice);
    // The glacier's middle, evened too: a run of columns zigzags where ice would run straight.
    let place = |axis: fn(usize, usize) -> usize| -> Vec<f64> {
        let places: Vec<f64> = (0..bed.len())
            .map(|column| axis(column, width) as f64 * dx)
            .collect();
        evened(&places, &ice)
    };
    let (east, south) = (
        place(|column, width| column % width),
        place(|column, width| column / width),
    );
    let summit = bed.iter().copied().fold(f64::MIN, f64::max);
    // Heights within which a trough's side and the slope above it wear into one another, a quarter of
    // it off the edge where they meet: ice and frost leave a shoulder there, not an edge.
    let shoulder = f64::from(glacier.depth) * metres;
    let mut troughs = vec![f64::INFINITY; bed.len()];
    for column in (0..bed.len()).filter(|&column| ice.snow[column] > 0.0) {
        let deep = f64::from(glacier.depth) * metres * growth[column];
        let half = 0.5 * f64::from(glacier.width) * metres * growth[column];
        let floor = ground[column].min(bed[column]) - deep;
        // The way the glacier runs here, and how much its floor falls each metre along it.
        let (above, below) = (ice.from[column], ice.toward[column]);
        let run = [east[below] - east[above], south[below] - south[above]];
        let length = (run[0] * run[0] + run[1] * run[1]).sqrt();
        let (way, fall) = if length > 0.0 {
            let fall = (ground[above] - ground[below]) / length;
            (
                run.map(|along| along / length),
                fall.clamp(0.0, STEEPEST_FLOOR),
            )
        } else {
            ([0.0; 2], 0.0)
        };
        // The section rises `rise * distance^3` as far as `bend`, then at `WALL`.
        let rise = SIDE_RISE * deep / (half * half * half);
        let bend = (WALL / (3.0 * rise)).sqrt();
        let at_bend = WALL * bend / 3.0;
        // Beyond this the trough stands clear of the highest ground.
        let rest = (summit + shoulder - floor).max(0.0) + WALL * bend - at_bend;
        let reach = rest / (WALL - STEEPEST_FLOOR);
        let columns = |middle: f64, count: usize| {
            let first = ((middle - reach) / dx).floor().max(0.0) as usize;
            let last = ((middle + reach) / dx).ceil() as usize;
            first..=last.min(count - 1)
        };
        for y in columns(south[column], depth) {
            for x in columns(east[column], width) {
                let away = [x as f64 * dx - east[column], y as f64 * dx - south[column]];
                let along = away[0] * way[0] + away[1] * way[1];
                let floor = floor - along * fall;
                let there = y * width + x;
                if floor >= troughs[there].min(bed[there] + shoulder) {
                    continue;
                }
                let distance = (away[0] * away[0] + away[1] * away[1]).sqrt();
                let section = if distance < bend {
                    rise * distance * distance * distance
                } else {
                    at_bend + (distance - bend) * WALL
                };
                troughs[there] = troughs[there].min(floor + section);
            }
        }
    }
    let worn: Vec<f32> = bed
        .iter()
        .zip(&troughs)
        .zip(heights)
        .map(|((&ground, &trough), &input)| {
            // The lower of the two, and lower still where they are close to one height.
            let close = (shoulder - (ground - trough).abs()).max(0.0);
            let height = ground.min(trough) - close * close / (4.0 * shoulder);
            ((height / metres) as f32).min(input)
        })
        .collect();
    fade_to(heights, &worn, size, glacier.fade)
}

/// The glaciers on a region: what each column's ice amounts to and where it runs.
struct Ice {
    /// The snow feeding the ice at each column, less what has melted on the way, in square
    /// kilometres of full snow; 0 where no glacier is.
    snow: Vec<f64>,
    /// The column each column's ice runs to, itself where the ice ends.
    toward: Vec<usize>,
    /// The column of the largest glacier running into each column, itself where a glacier begins.
    from: Vec<usize>,
}

/// The glaciers `bed`, in metres, holds with the snowline at `snowline`: ice gathers from the highest
/// column down and runs the steepest way over the bed with its hollows filled. Columns are taken
/// highest first, ties by index, so the ice is the same on every run.
fn glaciers(bed: &[f64], size: [usize; 2], dx: f64, snowline: f64) -> Ice {
    let [width, depth] = size;
    let surface = filled(bed, size, |column| {
        let (x, y) = (column % width, column / width);
        x == 0 || y == 0 || x == width - 1 || y == depth - 1
    });
    let mut downhill: Vec<usize> = (0..bed.len()).collect();
    downhill.sort_unstable_by(|&a, &b| surface[b].total_cmp(&surface[a]).then(a.cmp(&b)));
    let mut snow = vec![0.0f64; bed.len()];
    let mut most = vec![0.0f64; bed.len()];
    let mut glacier = vec![false; bed.len()];
    let mut toward: Vec<usize> = (0..bed.len()).collect();
    let mut from = toward.clone();
    let area = dx * dx / 1e6;
    for &column in &downhill {
        let balance = ((surface[column] - snowline) / FULL_SNOW).clamp(-MOST_MELT, 1.0);
        snow[column] = (snow[column] + balance * area).max(0.0);
        glacier[column] |= snow[column] >= LEAST_SNOWFIELD;
        if snow[column] == 0.0 {
            continue;
        }
        let (next, _) = downhill_neighbour(&surface, size, column, [1.0; 8]);
        if next == column {
            continue;
        }
        toward[column] = next;
        snow[next] += snow[column];
        glacier[next] |= glacier[column];
        if glacier[column] && snow[column] > most[next] {
            (most[next], from[next]) = (snow[column], column);
        }
    }
    for (snow, glacier) in snow.iter_mut().zip(glacier) {
        if !glacier {
            *snow = 0.0;
        }
    }
    Ice { snow, toward, from }
}

/// `values` evened out along each glacier, from where it begins to where it ends or joins a larger
/// one: a tributary keeps its own depth and bed up to where they meet.
fn evened(values: &[f64], ice: &Ice) -> Vec<f64> {
    let beside = |column: usize| -> [usize; 2] {
        let (above, below) = (ice.from[column], ice.toward[column]);
        let joins = ice.from[below] != column || ice.snow[below] == 0.0;
        [
            if ice.snow[above] > 0.0 { above } else { column },
            if joins { column } else { below },
        ]
    };
    let glaciers: Vec<(usize, [usize; 2])> = (0..values.len())
        .filter(|&column| ice.snow[column] > 0.0)
        .map(|column| (column, beside(column)))
        .collect();
    let mut values = values.to_vec();
    let mut next = values.clone();
    for _ in 0..EVENING {
        for &(column, [above, below]) in &glaciers {
            next[column] = 0.25 * values[above] + 0.5 * values[column] + 0.25 * values[below];
        }
        std::mem::swap(&mut values, &mut next);
    }
    values
}

/// `surface` with every hollow filled to where it spills toward the columns `outlet` says water
/// leaves at, the region's edge among them, rising a little away from them so that every other
/// column has a lower neighbour (priority flood, Barnes and others, 2014). Columns are taken lowest
/// first, ties by index, so the filling is the same on every run.
pub(super) fn filled(
    surface: &[f64],
    size: [usize; 2],
    outlet: impl Fn(usize) -> bool,
) -> Vec<f64> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    /// A height with the total order `f64::total_cmp` gives, for the heap.
    #[derive(PartialEq)]
    struct Height(f64);
    impl Eq for Height {}
    impl PartialOrd for Height {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Height {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.0.total_cmp(&other.0)
        }
    }

    let [width, depth] = size;
    let mut out = surface.to_vec();
    let mut done = vec![false; surface.len()];
    let mut open = BinaryHeap::new();
    for column in (0..surface.len()).filter(|&column| outlet(column)) {
        done[column] = true;
        open.push(Reverse((Height(out[column]), column)));
    }
    while let Some(Reverse((Height(height), column))) = open.pop() {
        let (x, y) = (column % width, column / width);
        for &([ox, oy], _) in &NEIGHBOURS {
            let (nx, ny) = (x as isize + ox, y as isize + oy);
            if nx < 0 || ny < 0 || nx >= width as isize || ny >= depth as isize {
                continue;
            }
            let there = ny as usize * width + nx as usize;
            if done[there] {
                continue;
            }
            done[there] = true;
            // A thousandth of a unit a column toward the outlet keeps the filled surface draining.
            out[there] = out[there].max(height + 1e-3);
            open.push(Reverse((Height(out[there]), there)));
        }
    }
    out
}

/// The neighbour of `at` what runs down it runs to over `surface`, and how many columns away it is: the
/// steepest way down with each neighbour's fall weighed by `draw`, 0 to 1. Drawn at random, water over
/// a smooth hillside spreads the way it slopes and not the way the grid runs (Fairfield and Leymarie,
/// "Drainage networks from grid digital elevation models", 1991).
pub(super) fn downhill_neighbour(
    surface: &[f64],
    [width, depth]: [usize; 2],
    at: usize,
    draw: [f64; 8],
) -> (usize, f64) {
    let (x, y) = (at % width, at / width);
    let mut best = (at, 1.0);
    let mut fall = 0.0;
    for (k, &([ox, oy], distance)) in NEIGHBOURS.iter().enumerate() {
        let (Some(nx), Some(ny)) = (x.checked_add_signed(ox), y.checked_add_signed(oy)) else {
            continue;
        };
        if nx >= width || ny >= depth {
            continue;
        }
        let there = ny * width + nx;
        let steepness = (surface[at] - surface[there]) / distance * (0.5 + 0.5 * draw[k]);
        if steepness > fall {
            (best, fall) = ((there, distance), steepness);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: [usize; 2] = [128, 96];
    /// Rows of the main valley's floor, and columns of its tributary's.
    const MAIN: usize = 64;
    const TRIBUTARY: usize = 64;

    /// Columns of 60 m: a valley falling along +x at row `MAIN` from 1 600 m to 640 m between walls
    /// of 1 in 3, and a tributary falling along +y into it at column `TRIBUTARY`, where the two
    /// floors meet at one height.
    fn valleys() -> Vec<f32> {
        (0..SIZE[0] * SIZE[1])
            .map(|at| {
                let (x, y) = ((at % SIZE[0]) as f32, (at / SIZE[0]) as f32);
                let main = |x: f32| 1_600.0 - 7.5 * x;
                let valley = main(x) + 20.0 * (y - MAIN as f32).abs();
                let tributary = main(TRIBUTARY as f32)
                    + 8.0 * (MAIN as f32 - y).max(0.0)
                    + 20.0 * (x - TRIBUTARY as f32).abs();
                let ground = if y < MAIN as f32 {
                    valley.min(tributary)
                } else {
                    valley
                };
                ground / 60.0
            })
            .collect()
    }

    const GLACIER: Glacier = Glacier {
        metres: 60.0,
        snowline: 1_200.0 / 60.0,
        depth: 150.0 / 60.0,
        width: 600.0 / 60.0,
        fade: 4,
    };

    /// The lowest height in metres of a row or a column of columns.
    fn lowest(heights: &[f32], columns: impl Iterator<Item = [usize; 2]>) -> f32 {
        columns
            .map(|[x, y]| heights[y * SIZE[0] + x] * 60.0)
            .fold(f32::MAX, f32::min)
    }

    #[test]
    fn ground_below_the_snowline_is_left_as_it_was() {
        let warm = Glacier {
            snowline: 9_000.0 / 60.0,
            ..GLACIER
        };

        assert_eq!(glaciate(&valleys(), SIZE, 1.0, &warm), valleys());
    }

    #[test]
    fn a_v_shaped_valley_becomes_a_trough_with_a_broad_floor_and_steep_sides() {
        let worn = glaciate(&valleys(), SIZE, 1.0, &GLACIER);

        let across = |heights: &[f32]| -> Vec<f32> {
            (0..SIZE[1])
                .map(|y| heights[y * SIZE[0] + 40] * 60.0)
                .collect()
        };
        let (before, after) = (across(&valleys()), across(&worn));
        // Columns within 15 m of the lowest, and the steepest step from one column to the next.
        let floor = |heights: &[f32]| {
            let lowest = heights.iter().copied().fold(f32::MAX, f32::min);
            heights
                .iter()
                .filter(|&&height| height <= lowest + 15.0)
                .count()
        };
        let side = |heights: &[f32]| {
            heights
                .windows(2)
                .map(|pair| (pair[1] - pair[0]).abs())
                .fold(0.0, f32::max)
        };
        assert_eq!(floor(&before), 1);
        assert!(floor(&after) >= 5, "a floor {} columns wide", floor(&after));
        assert!(
            side(&after) > 2.0 * side(&before),
            "sides of {} m",
            side(&after)
        );
    }

    #[test]
    fn a_troughs_side_rounds_into_the_slope_above_it() {
        let worn = glaciate(&valleys(), SIZE, 1.0, &GLACIER);

        // Up the main valley's lower side, whose slope above the trough is even: how much less the
        // ground rises to the next column than it rose from the one before.
        let side: Vec<f32> = (MAIN..SIZE[1] - 8)
            .map(|y| worn[y * SIZE[0] + 40] * 60.0)
            .collect();
        let bend = side
            .windows(3)
            .map(|h| (h[1] - h[0]) - (h[2] - h[1]))
            .fold(0.0, f32::max);
        let (wall, slope) = (WALL as f32 * 60.0, 20.0);
        assert!(
            bend < 0.5 * (wall - slope),
            "the ground bends by {bend} m from one column to the next"
        );
    }

    #[test]
    fn a_tributary_is_left_hanging_above_the_glacier_it_joins() {
        let worn = glaciate(&valleys(), SIZE, 1.0, &GLACIER);

        // How far the tributary's floor stands above the main valley's where they meet, and how far
        // it does twenty columns up, beyond the main trough, whose sides are about fifteen away.
        let main =
            |heights: &[f32]| lowest(heights, (MAIN - 3..=MAIN + 3).map(|y| [TRIBUTARY + 4, y]));
        let up = |heights: &[f32]| {
            lowest(
                heights,
                (TRIBUTARY - 4..=TRIBUTARY + 4).map(|x| [x, MAIN - 20]),
            )
        };
        let (before, after) = (up(&valleys()) - main(&valleys()), up(&worn) - main(&worn));
        assert!(
            after > before + 100.0,
            "{after} m above, {before} m before the ice"
        );
    }

    #[test]
    fn the_ice_wears_only_down() {
        let worn = glaciate(&valleys(), SIZE, 1.0, &GLACIER);

        for (column, (after, before)) in worn.iter().zip(&valleys()).enumerate() {
            assert!(
                after <= before,
                "column {column} rose from {before} to {after}"
            );
        }
    }
}
