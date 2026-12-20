//! The Glacier stage's simulation: ground worn by valley glaciers, as a range is during an ice age.
//!
//! Snow gathers above the equilibrium line and melts below it (the mass balance of Cordonnier and
//! others, "Forming Terrains by Glacial Erosion", 2023: `min(p_max, β (s − E))`). Each column passes
//! on the balance flux of everything above it that has not melted (Budd and Warner, 1996), routed
//! down the ice surface to all its lower neighbours, hollows filled to where they spill. Each
//! column's thickness is the one whose flow carries that flux, by the flow law of Budd and others
//! (1979) that Oerlemans' glacier models use: a depth-averaged speed of `f_d H τ³ + f_s τ³ / H`
//! under the driving stress `τ = ρ g H α`, the slope `α` taken over a coupling length of a few ice
//! thicknesses (stress-gradient coupling, Kamb and Echelmeyer, 1986).
//!
//! Shallow-ice flow alone slides fastest where the ice is thickest, at a V-shaped valley's apex,
//! and only deepens the V (Seddik and others, 2009). In a real valley the ice's surface is nearly
//! level from wall to wall and the walls drag on it, so it slides slowest at a tight apex and
//! fastest partway up the sides, which widens the valley into a U (Harbor, 1992). The stage spreads
//! each glacier's surface and speed across its valley within the coupling length, and slows the
//! ice where its bed lies deep below the bed around it.
//!
//! The bed wears by abrasion, as the 2.02 power of the sliding speed (Herman and others, 2015), and
//! by quarrying, in proportion to the speed and to how steeply the bed falls away under the flowing
//! ice (Egholm and others, 2012), which wears cirque headwalls and steps. How deep the ice wears is
//! the pack's: the fastest-wearing tenth of the ice wears the epoch's share of `depth`.
//! Glaciology's rates, stepped over epochs of thousands of years, would wear kilometres where ice
//! races down a steep valley before it could settle into what it wore.
//!
//! The ice age runs in epochs, its snowline falling from the summits to the pack's snowline: in each
//! the ice settles over the bed as it stands, then wears it. The first glaciers are small ones at
//! the heads of valleys, which wear cirques, and the last fill the valleys, which wear troughs, as
//! the many glaciations that shaped a real range have done. Every pass works from the field as it
//! stands, in a fixed order, so a region is the same on every run. The change fades in from the
//! region's edges, as a Droplets stage's does, so regions never read each other.

use super::droplets::fade_to;

/// How a Glacier stage wears its region, as its pack declares it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glacier {
    /// Metres a cell spans, across and up: the ice's flow depends on its size.
    pub metres: f32,
    /// The equilibrium line: the height, in cells, above which snow gathers into ice.
    pub snowline: f32,
    /// How deep, in cells, the ice wears the ground where it slides as fast as its fastest tenth
    /// does.
    pub depth: f32,
    /// How many times the ice settles over the bed as the bed wears.
    pub epochs: u32,
    /// Columns from the region's edge over which the change fades in.
    pub fade: u32,
}

/// Seconds in a year: the flow law's constants are per second.
const YEAR_S: f64 = 31_556_926.0;
/// The density of ice, kg/m³, times gravity, m/s².
const RHO_G: f64 = 910.0 * 9.81;
/// The deformation constant of Budd's flow law, Pa⁻³ s⁻¹, per year.
const F_DEFORM: f64 = 1.9e-24 * YEAR_S;
/// The sliding constant of Budd's flow law, Pa⁻³ m² s⁻¹, per year.
const F_SLIDE: f64 = 5.7e-20 * YEAR_S;
/// How fast the mass balance grows with height above the equilibrium line, per year.
const BALANCE_GRADIENT: f64 = 0.01;
/// The most snow a year adds, metres of ice.
const MOST_ACCUMULATION: f64 = 2.0;
/// Abrasion wears the bed `ABRASION u^ABRASION_POWER` metres a year under ice sliding `u` metres a
/// year (Herman and others, "Erosion by an Alpine glacier", Science, 2015), the constant the
/// geometric mean of the range Cordonnier and others use.
const ABRASION: f64 = 3.8e-7;
const ABRASION_POWER: f64 = 2.02;
/// Quarrying wears the bed `QUARRYING u Q` metres a year, `Q` the share of the bed's lee it plucks
/// (Egholm and others, 2012, as Cordonnier and others use it, the constant the geometric mean of
/// their range): it outweighs abrasion under ice slower than a few hundred metres a year, the
/// small glaciers that wear cirques back into the summits.
const QUARRYING: f64 = 9.1e-5;
/// The most a column wears in an epoch, against the epoch's share of `depth`: the cap keeps a
/// column the ice races over from wearing a shaft in one epoch, before the ice has settled into it.
const MOST_WEAR: f64 = 1.5;
/// The gentlest ice surface the flow law is solved on: a flat surface would need infinite ice.
const LEAST_SLOPE: f64 = 0.02;
/// The thickest ice the flow law is solved for, metres.
const THICKEST: f64 = 2_000.0;
/// Rounds of routing and thickness that settle the ice over a bed.
const ROUNDS: u32 = 24;
/// The coupling length over which the walls' drag spreads the core's speed, in ice thicknesses.
const COUPLING: f64 = 4.0;
/// The share of the ice's mean thickness at its margins over which it shears from a standstill.
const MARGIN: f64 = 0.5;
/// How far below its mean over the coupling length the bed lies, as a share of that length, where
/// the walls' drag halves the ice's speed.
const DRAG: f64 = 0.1;
/// The longest coupling length, in columns.
const MOST_REACH: usize = 64;

/// The eight neighbours of a column and how far each lies, in columns.
const NEIGHBOURS: [([isize; 2], f64); 8] = [
    ([-1, 0], 1.0),
    ([1, 0], 1.0),
    ([0, -1], 1.0),
    ([0, 1], 1.0),
    ([-1, -1], std::f64::consts::SQRT_2),
    ([1, -1], std::f64::consts::SQRT_2),
    ([-1, 1], std::f64::consts::SQRT_2),
    ([1, 1], std::f64::consts::SQRT_2),
];

/// What a region's ice age leaves: the worn ground and the ice at its last epoch, in cells.
#[derive(Clone, Debug, PartialEq)]
pub struct Glaciated {
    /// The ground the ice wore, faded into the input from the region's edges.
    pub worn: Vec<f32>,
    /// How thick the ice stood over each column in the last epoch.
    pub ice: Vec<f32>,
}

/// `heights`, `size[0]` columns by `size[1]` rows, x fastest, in cells, worn by `glacier`'s ice
/// with columns `cell` cells wide.
#[must_use]
pub fn glaciate(heights: &[f32], size: [usize; 2], cell: f32, glacier: &Glacier) -> Glaciated {
    let [width, depth] = size;
    assert_eq!(heights.len(), width * depth, "a height per column");
    let metres = f64::from(glacier.metres);
    let dx = f64::from(cell) * metres;
    let lowest = f64::from(glacier.snowline) * metres;
    let mut bed: Vec<f64> = heights.iter().map(|&h| f64::from(h) * metres).collect();
    let mut ice = vec![0.0f64; bed.len()];
    let epoch_depth = f64::from(glacier.depth) * metres / f64::from(glacier.epochs);
    for epoch in 0..glacier.epochs {
        // The ice age advances: the snowline falls from the summits to its lowest over the
        // epochs, so the first glaciers are small ones at the heads of valleys, which wear
        // cirques, and the last fill the valleys, which wear troughs.
        let summit = bed.iter().copied().fold(f64::MIN, f64::max);
        let advance = f64::from(epoch + 1) / f64::from(glacier.epochs);
        let snowline = summit + (lowest - summit).min(0.0) * advance;
        // How high ice that reaches a hollow of the bed fills it: to where it spills.
        let spill = filled(&bed, size);
        let mut flux = vec![0.0f64; bed.len()];
        for _ in 0..ROUNDS {
            let surface = filled(
                &bed.iter()
                    .zip(&ice)
                    .map(|(b, h)| b + h)
                    .collect::<Vec<f64>>(),
                size,
            );
            flux = balance_flux(&surface, size, dx, snowline);
            let reach = coupling_reach(&ice, dx);
            let slope = coupled(&surface_slope(&surface, size, dx), &ice, size, reach);
            for (column, thickness) in ice.iter_mut().enumerate() {
                let settled = if flux[column] > 0.0 {
                    thickness_for(flux[column] / dx, slope[column]).max(spill[column] - bed[column])
                } else {
                    0.0
                };
                *thickness = 0.5 * (*thickness + settled);
            }
        }
        let (across, sliding) =
            across_valleys(&bed, &ice, &flux, size, dx, coupling_reach(&ice, dx));
        ice = across;
        let lee = lee_share(&bed, &ice, size, dx);
        let wear: Vec<f64> = sliding
            .iter()
            .zip(&lee)
            .map(|(&u, &q)| ABRASION * libm::pow(u, ABRASION_POWER) + QUARRYING * u * q)
            .collect();
        let fastest = fastest_tenth(&wear, &ice);
        if fastest > 0.0 {
            for (height, rate) in bed.iter_mut().zip(&wear) {
                *height -= epoch_depth * (rate / fastest).min(MOST_WEAR);
            }
        }
    }
    let worn: Vec<f32> = bed.iter().map(|&b| (b / metres) as f32).collect();
    Glaciated {
        worn: fade_to(heights, &worn, size, glacier.fade),
        ice: ice.iter().map(|&h| (h / metres) as f32).collect(),
    }
}

/// `surface` with every hollow filled to where it spills over the region's edge, rising a little
/// toward its outlet so that every column but the edge's has a lower neighbour (priority flood,
/// Barnes and others, 2014). Columns are taken lowest first, ties by index, so the filling is the
/// same on every run.
fn filled(surface: &[f64], size: [usize; 2]) -> Vec<f64> {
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
    for y in 0..depth {
        for x in 0..width {
            if x == 0 || y == 0 || x == width - 1 || y == depth - 1 {
                let column = y * width + x;
                done[column] = true;
                open.push(Reverse((Height(out[column]), column)));
            }
        }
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
            // A millimetre a column toward the outlet keeps the filled surface draining.
            out[there] = out[there].max(height + 1e-3);
            open.push(Reverse((Height(out[there]), there)));
        }
    }
    out
}

/// The ice each column passes downhill a year, m³: the snow gathered above it, less what melted,
/// routed over `surface` to every lower neighbour by how steeply it lies below (multiple flow
/// directions, Quinn and others, 1991), so ice spreads across a valley as it fills it. Columns are
/// taken from the highest down, ties by index, so the routing is the same on every run.
fn balance_flux(surface: &[f64], size: [usize; 2], dx: f64, snowline: f64) -> Vec<f64> {
    let [width, depth] = size;
    let mut order: Vec<usize> = (0..surface.len()).collect();
    order.sort_by(|&a, &b| surface[b].total_cmp(&surface[a]).then(a.cmp(&b)));
    let mut inflow = vec![0.0f64; surface.len()];
    let mut through = vec![0.0f64; surface.len()];
    for column in order {
        let balance = (BALANCE_GRADIENT * (surface[column] - snowline)).min(MOST_ACCUMULATION);
        let out = inflow[column] + balance * dx * dx;
        if out <= 0.0 {
            continue;
        }
        through[column] = out;
        let (x, y) = (column % width, column / width);
        let mut weights = [0.0f64; 8];
        let mut total = 0.0;
        for (k, &([ox, oy], distance)) in NEIGHBOURS.iter().enumerate() {
            let (nx, ny) = (x as isize + ox, y as isize + oy);
            if nx < 0 || ny < 0 || nx >= width as isize || ny >= depth as isize {
                continue;
            }
            let drop = surface[column] - surface[ny as usize * width + nx as usize];
            if drop > 0.0 {
                weights[k] = libm::pow(drop / (distance * dx), 1.1) * distance;
                total += weights[k];
            }
        }
        // A column lower than its neighbours holds its ice; the next round thickens it until it
        // spills.
        if total <= 0.0 {
            continue;
        }
        for (k, &([ox, oy], _)) in NEIGHBOURS.iter().enumerate() {
            if weights[k] > 0.0 {
                let there = (y as isize + oy) as usize * width + (x as isize + ox) as usize;
                inflow[there] += out * weights[k] / total;
            }
        }
    }
    through
}

/// How steeply `surface` falls at each column, metres a metre, from the columns either side.
fn surface_slope(surface: &[f64], size: [usize; 2], dx: f64) -> Vec<f64> {
    let [width, depth] = size;
    let at = |x: usize, y: usize| surface[y * width + x];
    let mut slope = vec![0.0f64; surface.len()];
    for y in 0..depth {
        for x in 0..width {
            let (west, east) = (x.saturating_sub(1), (x + 1).min(width - 1));
            let (north, south) = (y.saturating_sub(1), (y + 1).min(depth - 1));
            let along = (at(east, y) - at(west, y)) / (dx * (east - west).max(1) as f64);
            let across = (at(x, south) - at(x, north)) / (dx * (south - north).max(1) as f64);
            slope[y * width + x] = (along * along + across * across).sqrt();
        }
    }
    slope
}

/// The ice thickness, metres, whose flow down `slope` carries `flux` square metres a year across
/// a metre: the root of `(ρ g α)³ (f_d H⁵ + f_s H³) = flux`, found by halving.
fn thickness_for(flux: f64, slope: f64) -> f64 {
    if flux <= 0.0 {
        return 0.0;
    }
    let stress = RHO_G * slope.max(LEAST_SLOPE);
    let carried = |h: f64| stress * stress * stress * (F_DEFORM * h.powi(5) + F_SLIDE * h.powi(3));
    let (mut low, mut high) = (0.0f64, THICKEST);
    if carried(high) <= flux {
        return high;
    }
    for _ in 0..40 {
        let middle = 0.5 * (low + high);
        if carried(middle) < flux {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

/// The share of each ice-covered column's bed that quarrying plucks, `Q = (erf(d / 0.4) + 1) / 2`
/// for a bed falling `d` metres a metre along the ice's flow, which runs down the ice surface: all
/// of a step or a headwall the ice flows down, half of a flat bed, none of a bed the ice climbs.
fn lee_share(bed: &[f64], ice: &[f64], size: [usize; 2], dx: f64) -> Vec<f64> {
    let [width, depth] = size;
    let gradient = |field: &dyn Fn(usize) -> f64, x: usize, y: usize| {
        let (west, east) = (x.saturating_sub(1), (x + 1).min(width - 1));
        let (north, south) = (y.saturating_sub(1), (y + 1).min(depth - 1));
        let gx = (field(y * width + east) - field(y * width + west))
            / (dx * (east - west).max(1) as f64);
        let gy = (field(south * width + x) - field(north * width + x))
            / (dx * (south - north).max(1) as f64);
        [gx, gy]
    };
    let surface = |i: usize| bed[i] + ice[i];
    let ground = |i: usize| bed[i];
    (0..bed.len())
        .map(|i| {
            if ice[i] <= 0.0 {
                return 0.0;
            }
            let (x, y) = (i % width, i / width);
            let [sx, sy] = gradient(&surface, x, y);
            let fall = (sx * sx + sy * sy).sqrt();
            if fall == 0.0 {
                return 0.5;
            }
            let [bx, by] = gradient(&ground, x, y);
            // The ice flows down the surface; the bed falls along that by ∇z·∇s / |∇s|.
            let drop = (bx * sx + by * sy) / fall;
            0.5 * (libm::erf(drop / 0.4) + 1.0)
        })
        .collect()
}

/// The wear the fastest-wearing tenth of the ice-covered columns reaches: the 90th percentile of
/// `wear` over the columns `ice` covers, 0 with no ice.
fn fastest_tenth(wear: &[f64], ice: &[f64]) -> f64 {
    let mut covered: Vec<f64> = wear
        .iter()
        .zip(ice)
        .filter(|&(_, &h)| h > 0.0)
        .map(|(&a, _)| a)
        .collect();
    if covered.is_empty() {
        return 0.0;
    }
    covered.sort_by(f64::total_cmp);
    covered[covered.len() * 9 / 10]
}

/// How fast the ice slides over each column, metres a year: its mean speed, its flux across a
/// metre over its thickness. A temperate valley glacier slides over meltwater for much of its
/// speed, and its mean speed is greatest near the equilibrium line, where it carries the most ice
/// for its thickness. Ice filling a basin is thicker than its flux needs, so it moves slower
/// there.
fn sliding_speed(ice: &[f64], flux: &[f64], dx: f64) -> Vec<f64> {
    ice.iter()
        .zip(flux)
        .map(|(&h, &through)| if h > 0.0 { through / dx / h } else { 0.0 })
        .collect()
}

/// The coupling length, in columns: ice transmits stress over a few times its thickness
/// (stress-gradient coupling, Kamb and Echelmeyer, 1986), `COUPLING` times the thickness of the
/// thickest tenth of the ice, from a column to `MOST_REACH`. Small glaciers at the heads of valleys
/// couple over a short length and a valley glacier over a long one.
fn coupling_reach(ice: &[f64], dx: f64) -> usize {
    let mut thick: Vec<f64> = ice.iter().copied().filter(|&h| h > 0.0).collect();
    if thick.is_empty() {
        return 1;
    }
    thick.sort_by(f64::total_cmp);
    let thickest = thick[thick.len() * 9 / 10];
    ((COUPLING * thickest / dx).round() as usize).clamp(1, MOST_REACH)
}

/// `value` averaged over the ice-covered columns within `reach` columns of each ice-covered column:
/// a glacier's driving slope is its surface's slope over the coupling length. Columns without ice
/// keep their own value.
fn coupled(value: &[f64], ice: &[f64], size: [usize; 2], reach: usize) -> Vec<f64> {
    let covered: Vec<f64> = ice
        .iter()
        .map(|&h| if h > 0.0 { 1.0 } else { 0.0 })
        .collect();
    let weighted: Vec<f64> = value.iter().zip(&covered).map(|(v, c)| v * c).collect();
    let sum = smoothed(&weighted, size, reach);
    let cover = smoothed(&covered, size, reach);
    (0..value.len())
        .map(|i| {
            if covered[i] > 0.0 {
                sum[i] / cover[i]
            } else {
                value[i]
            }
        })
        .collect()
}

/// The ice spread across its valleys, and how fast it slides there. A valley glacier's surface is
/// nearly level from wall to wall, and its walls' drag spreads its core's speed across it: each
/// column takes the mean ice surface and speed of the ice within the coupling length, `reach`
/// columns, weighted by the ice each column carries, and its ice is that surface less its own bed,
/// so the margin is where the surface meets the walls. It fades out where few columns around carry
/// ice, so it ends where the ice ends. The ice moves as a plug, shearing over its thinnest ice at
/// the margins, and walls close on both sides slow it: in a V-shaped valley the ice is slowest at
/// the apex and fastest partway up the sides, so the valley wears wider until its floor is flat,
/// then deeper, into a U (Harbor, 1992; Seddik and others, "Numerical simulation of the evolution
/// of glacial valley cross sections", 2009). How tight a valley is the stage takes from how far its
/// bed lies below the bed's mean over the coupling length.
fn across_valleys(
    bed: &[f64],
    ice: &[f64],
    flux: &[f64],
    size: [usize; 2],
    dx: f64,
    reach: usize,
) -> (Vec<f64>, Vec<f64>) {
    let speed = sliding_speed(ice, flux, dx);
    let count = bed.len();
    let carried: Vec<f64> = (0..count)
        .map(|i| if ice[i] > 0.0 { flux[i] } else { 0.0 })
        .collect();
    let covered: Vec<f64> = ice
        .iter()
        .map(|&h| if h > 0.0 { 1.0 } else { 0.0 })
        .collect();
    let of = |value: &dyn Fn(usize) -> f64| {
        smoothed(
            &(0..count)
                .map(|i| carried[i] * value(i))
                .collect::<Vec<f64>>(),
            size,
            reach,
        )
    };
    let weight = smoothed(&carried, size, reach);
    let surface = of(&|i| bed[i] + ice[i]);
    let fast = of(&|i| speed[i]);
    let thick = of(&|i| ice[i]);
    let all = smoothed(&vec![1.0f64; count], size, reach);
    let share = smoothed(&covered, size, reach);
    let bed_mean = smoothed(bed, size, reach);
    let reach_m = reach as f64 * dx;
    let mut across = vec![0.0f64; count];
    let mut sliding = vec![0.0f64; count];
    for i in 0..count {
        if weight[i] <= 0.0 {
            continue;
        }
        let presence = (2.0 * share[i] / all[i]).min(1.0);
        across[i] = (surface[i] / weight[i] - bed[i]).max(0.0)
            * presence
            * presence
            * (3.0 - 2.0 * presence);
        let mean_ice = thick[i] / weight[i];
        if across[i] > 0.0 && mean_ice > 0.0 {
            let margin = (across[i] / (MARGIN * mean_ice)).min(1.0).sqrt();
            let tightness = (bed_mean[i] / all[i] - bed[i]).max(0.0);
            let drag = 1.0 / (1.0 + tightness / (DRAG * reach_m));
            sliding[i] = fast[i] / weight[i] * margin * drag;
        }
    }
    (across, sliding)
}

/// `field` summed over about `radius` columns around each column with weights falling off as a
/// Gaussian's do: three passes of a box half as wide, so no square edge shows in what it spreads.
fn smoothed(field: &[f64], size: [usize; 2], radius: usize) -> Vec<f64> {
    let half = (radius / 2).max(1);
    let once = box_blur(field, size, half);
    let twice = box_blur(&once, size, half);
    box_blur(&twice, size, half)
}

/// The sum of `field` over the square of `radius` columns around each column, cut at the edges,
/// from running sums along the rows and then the columns.
fn box_blur(field: &[f64], size: [usize; 2], radius: usize) -> Vec<f64> {
    let [width, depth] = size;
    let mut rows = vec![0.0f64; field.len()];
    let mut running = vec![0.0f64; width.max(depth) + 1];
    for y in 0..depth {
        for x in 0..width {
            running[x + 1] = running[x] + field[y * width + x];
        }
        for x in 0..width {
            let (from, to) = (x.saturating_sub(radius), (x + radius).min(width - 1));
            rows[y * width + x] = running[to + 1] - running[from];
        }
    }
    let mut out = vec![0.0f64; field.len()];
    for x in 0..width {
        for y in 0..depth {
            running[y + 1] = running[y] + rows[y * width + x];
        }
        for y in 0..depth {
            let (from, to) = (y.saturating_sub(radius), (y + radius).min(depth - 1));
            out[y * width + x] = running[to + 1] - running[from];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A valley running down +x between two ridges, V-shaped across: 128 columns of 60 m by 64,
    /// its floor falling from 1 600 m to 400 m and its walls rising 20 m a column.
    fn v_valley() -> (Vec<f32>, [usize; 2]) {
        let size = [128, 64];
        let mut heights = Vec::new();
        for y in 0..size[1] {
            for x in 0..size[0] {
                let along = 1_600.0 - 1_200.0 * x as f32 / size[0] as f32;
                let across = (y as f32 - 32.0).abs() * 20.0;
                heights.push((along + across) / 60.0);
            }
        }
        (heights, size)
    }

    const GLACIER: Glacier = Glacier {
        metres: 60.0,
        snowline: 1_300.0 / 60.0,
        depth: 300.0 / 60.0,
        epochs: 8,
        fade: 4,
    };

    /// Columns across the valley at `x` whose bed lies within `within` metres of its lowest.
    fn floor_width(heights: &[f32], size: [usize; 2], x: usize, within: f32) -> usize {
        let across: Vec<f32> = (0..size[1])
            .map(|y| heights[y * size[0] + x] * 60.0)
            .collect();
        let lowest = across.iter().copied().fold(f32::MAX, f32::min);
        across.iter().filter(|&&h| h <= lowest + within).count()
    }

    #[test]
    fn ground_below_the_snowline_is_left_as_it_was() {
        let (heights, size) = v_valley();
        let warm = Glacier {
            snowline: 3_000.0 / 60.0,
            ..GLACIER
        };

        let glaciated = glaciate(&heights, size, 1.0, &warm);

        assert_eq!(glaciated.worn, heights);
        assert!(glaciated.ice.iter().all(|&h| h == 0.0));
    }

    #[test]
    fn the_ice_widens_a_v_shaped_valley_into_a_trough() {
        let (heights, size) = v_valley();

        let worn = glaciate(&heights, size, 1.0, &GLACIER).worn;

        // The V's floor is one column within 15 m of its lowest; the trough's is several.
        assert_eq!(floor_width(&heights, size, 16, 15.0), 1);
        let trough = floor_width(&worn, size, 16, 15.0);
        assert!(trough >= 4, "a floor {trough} columns wide");
    }

    #[test]
    fn the_ice_wears_only_down_and_only_where_it_reaches() {
        let (heights, size) = v_valley();

        let glaciated = glaciate(&heights, size, 1.0, &GLACIER);

        for (column, (&before, &after)) in heights.iter().zip(&glaciated.worn).enumerate() {
            assert!(
                after <= before,
                "column {column} rose from {before} to {after}"
            );
        }
        // The ridge tops at the valley's foot, far below the snowline, stay as they were.
        assert_eq!(glaciated.worn[size[0] - 8], heights[size[0] - 8]);
    }
}
