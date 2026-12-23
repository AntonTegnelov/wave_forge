//! Presets and their parameters (docs/product/user-stories.md, N2): a pack's parameters change
//! what reads them and nothing else, and every value in each preset's ranges gives a sound world,
//! swept over a grid of values: at two seeds for the islands, hills and forests, the canyon desert,
//! the archipelago and the cave level, and at one for the mountains, whose rivers and ice wear a
//! whole region at a time, and the small city, whose city the reference solver solves, which make
//! each world of them slow to generate.

use std::collections::BTreeMap;
use std::sync::Arc;
use wave_forge::loader::{RuleFile, parse_rule_file};
use wave_forge::stages::{Pack, PackError, Runtime, Site, StageError};
use wave_forge::towns::WfcTowns;
use wave_forge::{ChunkCoord, ChunkShape, FocusPoint};
use wfc_core::reference::ReferenceSolver;

const SIZE: [u32; 2] = [8, 8];

/// The preset `examples/presets/<name>.world.ron`.
fn preset(name: &str) -> Arc<Pack> {
    let text = std::fs::read_to_string(format!(
        "{}/examples/presets/{name}.world.ron",
        env!("CARGO_MANIFEST_DIR")
    ))
    .expect("the preset");
    Arc::new(Pack::parse(&text).expect("a valid pack"))
}

fn islands() -> Arc<Pack> {
    preset("islands")
}

fn area() -> Vec<ChunkCoord> {
    (-4..4)
        .flat_map(|y| (-4..4).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect()
}

fn generate(runtime: &mut Runtime, stages: &[&str]) {
    let focus: Vec<FocusPoint> = area().iter().map(|&c| FocusPoint::new(c, 0)).collect();
    runtime.request(&focus, stages).expect("the stages");
    runtime.run_until_idle().expect("the stages run");
}

fn params(values: [(&str, f32); 3]) -> BTreeMap<String, f32> {
    values
        .iter()
        .map(|&(name, value)| (name.to_owned(), value))
        .collect()
}

/// The share of the area's columns above the water, and how many trees stand in it, checking on
/// the way that every height is finite and every tree stands on grass above the water.
fn survey(runtime: &Runtime, pack: &Pack) -> (f32, usize) {
    let names = pack.kind("surface").expect("a surface stage").categories();
    let grass = names
        .iter()
        .position(|&name| name == "grass")
        .expect("grass") as u8;
    let (mut land, mut columns, mut trees) = (0, 0, 0);
    for chunk in area() {
        let height = runtime.field("height", chunk).expect("generated");
        for &value in &height.values {
            assert!(
                value.is_finite() && value.abs() < 40.0,
                "a height of {value}"
            );
            land += usize::from(value > 0.0);
            columns += 1;
        }
        let surface = runtime.categories("surface", chunk).expect("generated");
        for tree in runtime.points("trees", chunk).expect("generated") {
            assert!(tree.position[2] > 1.2, "a tree at {:?}", tree.position);
            let [x, y] = [tree.position[0], tree.position[1]].map(|at| at.floor() as i64);
            let local =
                [x - i64::from(chunk.x) * 8, y - i64::from(chunk.y) * 8].map(|at| at as u32);
            assert_eq!(
                surface.get(local[0], local[1]),
                grass,
                "a tree off the grass at {:?}",
                tree.position
            );
            trees += 1;
        }
    }
    (land as f32 / columns as f32, trees)
}

#[test]
fn every_value_in_the_islands_ranges_gives_a_sound_world() {
    let pack = islands();
    let grid = [0.0, 0.5, 1.0];

    for seed in [1, 2] {
        for land in grid {
            for roughness in grid {
                for trees in grid {
                    let mut runtime = Runtime::new(Arc::clone(&pack), seed, SIZE);
                    let values =
                        params([("land", land), ("roughness", roughness), ("trees", trees)]);
                    runtime.set_params(&values).expect("values in range");

                    generate(&mut runtime, &["height", "surface", "trees"]);

                    let (share, count) = survey(&runtime, &pack);
                    let at =
                        format!("seed {seed}, land {land}, roughness {roughness}, trees {trees}");
                    // Some sea and some land for every amount between the ends.
                    if land == 0.5 {
                        assert!((0.1..0.9).contains(&share), "{share} land at {at}");
                    }
                    if trees == 0.0 {
                        assert_eq!(count, 0, "trees at {at}");
                    }
                    if trees == 1.0 && share > 0.2 {
                        assert!(count > 20, "only {count} trees at {at}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_islands_rise_from_shelves_over_coastal_plains_with_scree_and_wet_lines_where_they_drain() {
    // A square of 24 by 24 chunks around the origin, 192 cells a side: several islands.
    let pack = islands();
    let mut runtime = Runtime::new(Arc::clone(&pack), 3, SIZE);
    let chunks: Vec<ChunkCoord> = (-12..12)
        .flat_map(|y| (-12..12).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect();
    let focus: Vec<FocusPoint> = chunks.iter().map(|&c| FocusPoint::new(c, 0)).collect();
    runtime
        .request(&focus, &["height", "surface", "wet"])
        .expect("the stages");
    runtime.run_until_idle().expect("the stages run");
    let scree = pack
        .kind("surface")
        .expect("a surface stage")
        .categories()
        .iter()
        .position(|&name| name == "scree")
        .expect("scree") as u8;

    let (mut sea, mut shelf, mut land, mut plain, mut scree_columns, mut wet_inland) =
        (0, 0, 0, 0, 0, 0);
    for &chunk in &chunks {
        let height = runtime.field("height", chunk).expect("generated");
        let wet = runtime.field("wet", chunk).expect("generated");
        let surface = runtime.categories("surface", chunk).expect("generated");
        for y in 1..7 {
            for x in 1..7 {
                let h = height.get(x, y);
                let across = (height.get(x + 1, y) - height.get(x - 1, y)).abs();
                let along = (height.get(x, y + 1) - height.get(x, y - 1)).abs();
                let flat = across.max(along) < 0.2;
                if h < 0.0 {
                    sea += 1;
                    shelf += usize::from(h > -1.5);
                } else {
                    land += 1;
                    // Low, flat land above the beach.
                    plain += usize::from(flat && (1.2..3.0).contains(&h));
                    // Wet above the beach, where the land drains.
                    wet_inland += usize::from(h > 1.2 && wet.get(x, y) > 0.5);
                }
                scree_columns += usize::from(surface.get(x, y) == scree);
            }
        }
    }
    let (shelves, plains) = (
        shelf as f32 / sea.max(1) as f32,
        plain as f32 / land.max(1) as f32,
    );
    println!(
        "{shelves} of the sea on shelves, {plains} of the land on coastal plains, {scree_columns} columns of scree, {wet_inland} wet inland"
    );

    assert!(shelves > 0.1, "only {shelves} of the sea on shelves");
    assert!(plains > 0.1, "only {plains} of the land on coastal plains");
    assert!(scree_columns > 0, "no scree below the spines");
    assert!(wet_inland > 20, "only {wet_inland} wet columns inland");
}

#[test]
fn more_land_makes_more_land_and_more_trees_more_trees() {
    let pack = islands();
    let survey_at = |land: f32, trees: f32| {
        let mut runtime = Runtime::new(Arc::clone(&pack), 3, SIZE);
        runtime
            .set_params(&params([
                ("land", land),
                ("roughness", 0.4),
                ("trees", trees),
            ]))
            .expect("values in range");
        generate(&mut runtime, &["height", "surface", "trees"]);
        survey(&runtime, &pack)
    };

    let lands: Vec<f32> = [0.0, 0.25, 0.5, 0.75, 1.0]
        .iter()
        .map(|&land| survey_at(land, 0.5).0)
        .collect();
    let trees: Vec<usize> = [0.0, 0.5, 1.0]
        .iter()
        .map(|&trees| survey_at(0.6, trees).1)
        .collect();

    assert!(lands.windows(2).all(|pair| pair[0] < pair[1]), "{lands:?}");
    assert!(lands[0] < 0.1 && lands[4] > 0.9, "{lands:?}");
    assert!(trees.windows(2).all(|pair| pair[0] < pair[1]), "{trees:?}");
}

#[test]
fn a_changed_parameter_drops_only_what_reads_it() {
    let mut runtime = Runtime::new(islands(), 4, SIZE);
    generate(&mut runtime, &["height", "trees"]);
    let height = runtime
        .field("height", ChunkCoord::new(0, 0, 0))
        .expect("generated")
        .clone();

    let dropped = runtime
        .set_params(&params([
            ("land", 0.45),
            ("roughness", 0.4),
            ("trees", 0.9),
        ]))
        .expect("values in range");

    // The trees and the thicket they thin by read the tree density; nothing else does.
    assert!(
        dropped
            .iter()
            .all(|(stage, _)| stage == "trees" || stage == "thicket"),
        "{dropped:?}"
    );
    assert!(!dropped.is_empty());
    assert_eq!(
        runtime.field("height", ChunkCoord::new(0, 0, 0)),
        Some(&height)
    );
}

#[test]
fn a_parameter_undeclared_or_out_of_range_is_refused() {
    let mut runtime = Runtime::new(islands(), 4, SIZE);
    let one = |name: &str, value: f32| BTreeMap::from([(name.to_owned(), value)]);

    let results = [
        runtime.set_params(&one("mountains", 0.5)),
        runtime.set_params(&one("land", 1.5)),
    ];
    let undeclared =
        Pack::parse(r#"(version: 1, stages: [(name: "height", kind: Field(Param("land")))])"#);
    let default_outside = Pack::parse(
        r#"(version: 1, params: {"land": (default: 2.0, range: (0.0, 1.0))}, stages: [])"#,
    );

    for result in results {
        assert!(matches!(result, Err(StageError::Param(_))), "{result:?}");
    }
    assert!(
        matches!(&undeclared, Err(PackError::Invalid { stage, .. }) if stage == "height"),
        "{undeclared:?}"
    );
    assert!(
        matches!(default_outside, Err(PackError::Param { .. })),
        "{default_outside:?}"
    );
}

/// The hills' relief over the area (its highest column less its lowest), how many trees stand in
/// it, and the largest grass cover, checking on the way that every height is finite and above the
/// ground's zero, every tree stands in the woods and every cover is between 0 and 1.
fn survey_hills(runtime: &Runtime, pack: &Pack) -> (f32, usize, f32) {
    let names = pack.kind("surface").expect("a surface stage").categories();
    let woods = names
        .iter()
        .position(|&name| name == "forest_floor")
        .expect("woods") as u8;
    let (mut low, mut high, mut trees, mut cover) = (f32::MAX, f32::MIN, 0, 0.0_f32);
    for chunk in area() {
        let height = runtime.field("height", chunk).expect("generated");
        for &value in &height.values {
            assert!(
                value.is_finite() && (0.0..30.0).contains(&value),
                "a height of {value}"
            );
            low = low.min(value);
            high = high.max(value);
        }
        for &value in &runtime.field("cover", chunk).expect("generated").values {
            assert!((0.0..=1.0).contains(&value), "a cover of {value}");
            cover = cover.max(value);
        }
        let surface = runtime.categories("surface", chunk).expect("generated");
        for tree in runtime.points("trees", chunk).expect("generated") {
            let [x, y] = [tree.position[0], tree.position[1]].map(|at| at.floor() as i64);
            let local =
                [x - i64::from(chunk.x) * 8, y - i64::from(chunk.y) * 8].map(|at| at as u32);
            assert_eq!(
                surface.get(local[0], local[1]),
                woods,
                "a tree out of the woods at {:?}",
                tree.position
            );
            trees += 1;
        }
    }
    (high - low, trees, cover)
}

#[test]
fn every_value_in_the_hills_ranges_gives_a_sound_world() {
    let pack = preset("hills");
    let grid = [0.0, 0.5, 1.0];

    for seed in [1, 2] {
        for hills in grid {
            for forest in grid {
                for meadows in grid {
                    let mut runtime = Runtime::new(Arc::clone(&pack), seed, SIZE);
                    let values =
                        params([("hills", hills), ("forest", forest), ("meadows", meadows)]);
                    runtime.set_params(&values).expect("values in range");

                    generate(&mut runtime, &["height", "surface", "cover", "trees"]);

                    let (relief, trees, cover) = survey_hills(&runtime, &pack);
                    let at =
                        format!("seed {seed}, hills {hills}, forest {forest}, meadows {meadows}");
                    assert!(relief > 1.0, "a flat world of relief {relief} at {at}");
                    if forest == 0.0 {
                        assert_eq!(trees, 0, "trees at {at}");
                    }
                    if forest == 1.0 {
                        assert!(trees > 20, "only {trees} trees at {at}");
                    }
                    if meadows == 0.0 {
                        assert_eq!(cover, 0.0, "grass at {at}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_hills_lie_on_flat_floors_under_ridges_with_scree_and_wet_lines_where_they_drain() {
    // A square of 24 by 24 chunks around the origin, 192 cells a side: several ridges and floors.
    let pack = preset("hills");
    let mut runtime = Runtime::new(Arc::clone(&pack), 3, SIZE);
    let chunks: Vec<ChunkCoord> = (-12..12)
        .flat_map(|y| (-12..12).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect();
    let focus: Vec<FocusPoint> = chunks.iter().map(|&c| FocusPoint::new(c, 0)).collect();
    runtime
        .request(&focus, &["height", "surface", "wet"])
        .expect("the stages");
    runtime.run_until_idle().expect("the stages run");
    let scree = pack
        .kind("surface")
        .expect("a surface stage")
        .categories()
        .iter()
        .position(|&name| name == "scree")
        .expect("scree") as u8;

    let (mut heights, mut flat, mut scree_columns, mut wet_heights) =
        (Vec::new(), 0, 0, Vec::new());
    for &chunk in &chunks {
        let height = runtime.field("height", chunk).expect("generated");
        let wet = runtime.field("wet", chunk).expect("generated");
        let surface = runtime.categories("surface", chunk).expect("generated");
        for y in 1..7 {
            for x in 1..7 {
                let h = height.get(x, y);
                let across = (height.get(x + 1, y) - height.get(x - 1, y)).abs();
                let along = (height.get(x, y + 1) - height.get(x, y - 1)).abs();
                // Less than a twentieth of a cell's rise per cell either way.
                flat += usize::from(across.max(along) < 0.1);
                scree_columns += usize::from(surface.get(x, y) == scree);
                if wet.get(x, y) > 0.5 {
                    wet_heights.push(h);
                }
                heights.push(h);
            }
        }
    }
    heights.sort_by(f32::total_cmp);
    let (low, median, high) = (
        heights[0],
        heights[heights.len() / 2],
        heights[heights.len() - 1],
    );
    let wet_mean = wet_heights.iter().sum::<f32>() / wet_heights.len().max(1) as f32;

    let floors = flat as f32 / heights.len() as f32;
    println!(
        "relief {low} to {high}, {floors} of the land flat, {scree_columns} columns of scree, {} wet at a mean height of {wet_mean} against a median of {median}",
        wet_heights.len()
    );
    assert!(high - low > 8.0, "relief {low} to {high}");
    assert!(floors > 0.15, "only {floors} of the land on flat floors");
    assert!(scree_columns > 0, "no scree below the outcrops");
    assert!(
        !wet_heights.is_empty() && wet_mean < median,
        "{} wet columns at a mean height of {wet_mean}, the land's median {median}",
        wet_heights.len()
    );
}

#[test]
fn more_hills_make_taller_hills_and_more_forest_more_trees() {
    let pack = preset("hills");
    let survey_at = |hills: f32, forest: f32| {
        let mut runtime = Runtime::new(Arc::clone(&pack), 3, SIZE);
        runtime
            .set_params(&params([
                ("hills", hills),
                ("forest", forest),
                ("meadows", 0.6),
            ]))
            .expect("values in range");
        generate(&mut runtime, &["height", "surface", "cover", "trees"]);
        survey_hills(&runtime, &pack)
    };

    let reliefs: Vec<f32> = [0.0, 0.5, 1.0]
        .iter()
        .map(|&hills| survey_at(hills, 0.45).0)
        .collect();
    let trees: Vec<usize> = [0.0, 0.5, 1.0]
        .iter()
        .map(|&forest| survey_at(0.5, forest).1)
        .collect();

    assert!(
        reliefs.windows(2).all(|pair| pair[0] < pair[1]),
        "{reliefs:?}"
    );
    assert!(trees.windows(2).all(|pair| pair[0] < pair[1]), "{trees:?}");
}

/// The canyon desert's sand share of the area, how many cacti stand in it, its relief, and the
/// share of its columns on level ground, checking on the way that every height is finite and above
/// the ground's zero and every cactus stands on sand.
fn survey_canyon(runtime: &Runtime, pack: &Pack) -> (f32, usize, f32, f32) {
    let names = pack.kind("surface").expect("a surface stage").categories();
    let sand = names.iter().position(|&name| name == "sand").expect("sand") as u8;
    let (mut sands, mut level, mut columns, mut cacti) = (0, 0, 0, 0);
    let (mut low, mut high) = (f32::MAX, f32::MIN);
    for chunk in area() {
        let height = runtime.field("height", chunk).expect("generated");
        for &value in &height.values {
            assert!(
                value.is_finite() && (0.0..20.0).contains(&value),
                "a height of {value}"
            );
            low = low.min(value);
            high = high.max(value);
        }
        for &value in &runtime.field("steep", chunk).expect("generated").values {
            level += usize::from(value < 0.3);
            columns += 1;
        }
        let surface = runtime.categories("surface", chunk).expect("generated");
        sands += (0..8)
            .flat_map(|y| (0..8).map(move |x| (x, y)))
            .filter(|&(x, y)| surface.get(x, y) == sand)
            .count();
        for cactus in runtime.points("cacti", chunk).expect("generated") {
            let [x, y] = [cactus.position[0], cactus.position[1]].map(|at| at.floor() as i64);
            let local =
                [x - i64::from(chunk.x) * 8, y - i64::from(chunk.y) * 8].map(|at| at as u32);
            assert_eq!(
                surface.get(local[0], local[1]),
                sand,
                "a cactus off the sand at {:?}",
                cactus.position
            );
            cacti += 1;
        }
    }
    let columns = columns as f32;
    (
        sands as f32 / columns,
        cacti,
        high - low,
        level as f32 / columns,
    )
}

#[test]
fn every_value_in_the_canyon_ranges_gives_a_sound_world() {
    let pack = preset("canyon");
    let grid = [0.0, 0.5, 1.0];

    for seed in [1, 2] {
        for canyons in grid {
            for strata in grid {
                for cacti in grid {
                    let mut runtime = Runtime::new(Arc::clone(&pack), seed, SIZE);
                    let values =
                        params([("canyons", canyons), ("strata", strata), ("cacti", cacti)]);
                    runtime.set_params(&values).expect("values in range");

                    generate(&mut runtime, &["height", "surface", "cacti"]);

                    let (sand, count, relief, level) = survey_canyon(&runtime, &pack);
                    let at =
                        format!("seed {seed}, canyons {canyons}, strata {strata}, cacti {cacti}");
                    assert!(relief > 8.0, "a flat world of relief {relief} at {at}");
                    assert!((0.05..0.95).contains(&sand), "{sand} sand at {at}");
                    assert!(level > 0.1, "only {level} of the ground level at {at}");
                    if cacti == 0.0 {
                        assert_eq!(count, 0, "cacti at {at}");
                    }
                    if cacti == 1.0 {
                        assert!(count > 20, "only {count} cacti at {at}");
                    }
                }
            }
        }
    }
}

#[test]
fn dry_washes_run_across_the_canyons_floors_where_the_desert_drains() {
    // A square of 24 by 24 chunks around the origin, 192 cells a side.
    let pack = preset("canyon");
    let mut runtime = Runtime::new(Arc::clone(&pack), 3, SIZE);
    let chunks: Vec<ChunkCoord> = (-12..12)
        .flat_map(|y| (-12..12).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect();
    let focus: Vec<FocusPoint> = chunks.iter().map(|&c| FocusPoint::new(c, 0)).collect();
    runtime.request(&focus, &["surface"]).expect("the stages");
    runtime.run_until_idle().expect("the stages run");
    let names = pack.kind("surface").expect("a surface stage").categories();
    let index = |name: &str| names.iter().position(|&n| n == name).expect(name) as u8;
    let (wash, sand) = (index("wash"), index("sand"));

    let (mut washes, mut floor) = (0, 0);
    for &chunk in &chunks {
        for &category in &runtime
            .categories("surface", chunk)
            .expect("generated")
            .values
        {
            washes += usize::from(category == wash);
            floor += usize::from(category == wash || category == sand);
        }
    }

    let share = washes as f32 / floor.max(1) as f32;
    println!("{share} of the canyons' floors in washes");
    // Lines through the floors, not sheets over them.
    assert!(
        (0.01..0.2).contains(&share),
        "{share} of the floors in washes"
    );
}

#[test]
fn wider_canyons_more_strata_and_more_cacti_each_make_more_of_theirs() {
    let pack = preset("canyon");
    let survey_at = |canyons: f32, strata: f32, cacti: f32| {
        let mut runtime = Runtime::new(Arc::clone(&pack), 3, SIZE);
        runtime
            .set_params(&params([
                ("canyons", canyons),
                ("strata", strata),
                ("cacti", cacti),
            ]))
            .expect("values in range");
        generate(&mut runtime, &["height", "surface", "cacti"]);
        survey_canyon(&runtime, &pack)
    };
    let amounts = [0.0, 0.5, 1.0];

    let sands: Vec<f32> = amounts.iter().map(|&a| survey_at(a, 0.7, 0.5).0).collect();
    let levels: Vec<f32> = amounts.iter().map(|&a| survey_at(0.4, a, 0.5).3).collect();
    let cacti: Vec<usize> = amounts.iter().map(|&a| survey_at(0.4, 0.7, a).1).collect();

    assert!(sands.windows(2).all(|pair| pair[0] < pair[1]), "{sands:?}");
    assert!(
        levels.windows(2).all(|pair| pair[0] < pair[1]),
        "{levels:?}"
    );
    assert!(cacti.windows(2).all(|pair| pair[0] < pair[1]), "{cacti:?}");
}

/// What the mountains hold in one of their regions.
struct Mountains {
    /// The height a hundredth of the region's world map stands above, in cells: its summits, not one
    /// spire that a river happened to leave.
    summit: f32,
    /// The world map's mean height, in cells.
    mean: f32,
    /// The trees around the region's middle.
    trees: usize,
}

/// Generates the mountains of the region at the origin with `values` and surveys them: the range over
/// the region's whole world map, wherever in it the massifs stand, and the ground around its middle,
/// checking there that every height is finite and within the preset's reach and every tree stands on
/// forest floor above the lakes.
fn survey_mountains(runtime: &mut Runtime, pack: &Pack, values: [(&str, f32); 3]) -> Mountains {
    runtime
        .set_params(&params(values))
        .expect("values in range");
    let middle: Vec<ChunkCoord> = (48..64)
        .flat_map(|y| (48..64).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect();
    let focus: Vec<FocusPoint> = middle.iter().map(|&c| FocusPoint::new(c, 0)).collect();
    runtime
        .request(&focus, &["height", "surface", "trees"])
        .expect("the stages");
    runtime.run_until_idle().expect("the stages run");
    let names = pack.kind("surface").expect("a surface stage").categories();
    let floor = names
        .iter()
        .position(|&name| name == "forest_floor")
        .expect("a forest floor") as u8;
    let mut trees = 0;
    for &chunk in &middle {
        for &value in &runtime.field("height", chunk).expect("generated").values {
            assert!(
                value.is_finite() && (-30.0..260.0).contains(&value),
                "a height of {value}"
            );
        }
        let surface = runtime.categories("surface", chunk).expect("generated");
        for tree in runtime.points("trees", chunk).expect("generated") {
            assert!(tree.position[2] > 0.0, "a tree at {:?}", tree.position);
            let [x, y] = [tree.position[0], tree.position[1]].map(|at| at.floor() as i64);
            let local =
                [x - i64::from(chunk.x) * 8, y - i64::from(chunk.y) * 8].map(|at| at as u32);
            assert_eq!(
                surface.get(local[0], local[1]),
                floor,
                "a tree off the forest floor at {:?}",
                tree.position
            );
            trees += 1;
        }
    }
    // The region's 16 by 16 chunks of the world map, each over 8 by 8 of the lattice's.
    let region: Vec<ChunkCoord> = (0..16)
        .flat_map(|y| (0..16).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect();
    let focus: Vec<FocusPoint> = region
        .iter()
        .map(|&at| FocusPoint::new(ChunkCoord::new(at.x * 8, at.y * 8, 0), 0))
        .collect();
    runtime
        .request(&focus, &["far_height"])
        .expect("the stages");
    runtime.run_until_idle().expect("the stages run");
    let mut heights: Vec<f32> = region
        .iter()
        .flat_map(|&chunk| {
            let field = runtime.field("far_height", chunk).expect("generated");
            field.values.iter().copied()
        })
        .collect();
    heights.sort_by(f32::total_cmp);
    Mountains {
        summit: heights[heights.len() * 99 / 100],
        mean: heights.iter().sum::<f32>() / heights.len() as f32,
        trees,
    }
}

/// The rivers and the ice of a region leave its border as it was, so ground that rose there would
/// stand unworn in a straight line.
#[test]
fn no_massif_stands_on_the_border_between_two_regions() {
    let pack = preset("mountains");
    // Four regions of 16 chunks of the world map meet at the origin, whose chunks span 8 of the
    // lattice's.
    let crossing: Vec<(ChunkCoord, bool)> = (-16..16)
        .flat_map(|along| [(0, along, true), (along, 0, false)])
        .map(|(x, y, on_x)| (ChunkCoord::new(x, y, 0), on_x))
        .collect();
    let focus: Vec<FocusPoint> = crossing
        .iter()
        .map(|&(at, _)| FocusPoint::new(ChunkCoord::new(at.x * 8, at.y * 8, 0), 0))
        .collect();
    for seed in [1, 2, 3] {
        let mut runtime = Runtime::new(Arc::clone(&pack), seed, SIZE);
        runtime
            .set_params(&BTreeMap::from([("peaks".to_owned(), 1.0)]))
            .expect("a value in range");

        runtime
            .request(&focus, &["far_height"])
            .expect("the stages");
        runtime.run_until_idle().expect("the stages run");

        for &(chunk, on_x) in &crossing {
            let field = runtime.field("far_height", chunk).expect("generated");
            for k in 0..SIZE[0] {
                let height = if on_x {
                    field.get(0, k)
                } else {
                    field.get(k, 0)
                };
                assert!(
                    height < 10.0,
                    "{height} cells high on a border, in {chunk:?} with seed {seed}"
                );
            }
        }
    }
}

#[test]
fn every_value_in_the_mountains_ranges_gives_a_sound_world_and_makes_more_of_its_own() {
    let pack = preset("mountains");
    // One runtime for the sweep: a changed parameter wears again only what reads it.
    let mut runtime = Runtime::new(Arc::clone(&pack), 1, SIZE);
    let grid = [0.0, 0.5, 1.0];

    let mut surveyed = BTreeMap::new();
    for (i, peaks) in grid.into_iter().enumerate() {
        for (j, ice) in grid.into_iter().enumerate() {
            for (k, forest) in grid.into_iter().enumerate() {
                let values = [("peaks", peaks), ("ice", ice), ("forest", forest)];
                let survey = survey_mountains(&mut runtime, &pack, values);
                println!(
                    "peaks {peaks}, ice {ice}, forest {forest}: summit {}, mean {}, {} trees",
                    survey.summit, survey.mean, survey.trees
                );
                surveyed.insert([i, j, k], survey);
            }
        }
    }

    for (&[i, j, k], survey) in &surveyed {
        let at = [i, j, k].map(|step| grid[step]);
        assert!(
            survey.summit > 40.0,
            "a summit of {} at {at:?}",
            survey.summit
        );
        // Taller peaks rise higher, more ice wears more of the range away, and woods hold trees.
        if let Some(taller) = surveyed.get(&[i + 1, j, k]) {
            assert!(taller.summit > survey.summit, "no taller than at {at:?}");
        }
        if let Some(icier) = surveyed.get(&[i, j + 1, k]) {
            assert!(icier.mean < survey.mean, "no more worn than at {at:?}");
        }
        if let Some(wooded) = surveyed.get(&[i, j, k + 1]) {
            assert!(wooded.trees > survey.trees, "no more trees than at {at:?}");
        }
        if k == 0 {
            assert_eq!(survey.trees, 0, "trees at {at:?}");
        }
    }
}

/// The archipelago's land share of the area, the share under a reef's shallow water, and how many
/// palms stand in it, checking on the way that every height is finite and every palm stands on land
/// above the waves.
fn survey_archipelago(runtime: &Runtime) -> (f32, f32, usize) {
    let (mut land, mut shallow, mut columns, mut palms) = (0, 0, 0, 0);
    for chunk in area() {
        let height = runtime.field("height", chunk).expect("generated");
        for &value in &height.values {
            assert!(
                value.is_finite() && (-8.5..10.0).contains(&value),
                "a height of {value}"
            );
            land += usize::from(value > 0.0);
            shallow += usize::from((-1.0..0.0).contains(&value));
            columns += 1;
        }
        for palm in runtime.points("palms", chunk).expect("generated") {
            assert!(
                palm.position[2] >= 0.3,
                "a palm in the waves at {:?}",
                palm.position
            );
            palms += 1;
        }
    }
    let columns = columns as f32;
    (land as f32 / columns, shallow as f32 / columns, palms)
}

#[test]
fn every_value_in_the_archipelago_ranges_gives_a_sound_world() {
    let pack = preset("archipelago");
    let grid = [0.0, 0.5, 1.0];

    for seed in [1, 2] {
        for islands in grid {
            for reefs in grid {
                for palms in grid {
                    let mut runtime = Runtime::new(Arc::clone(&pack), seed, SIZE);
                    let values = params([("islands", islands), ("reefs", reefs), ("palms", palms)]);
                    runtime.set_params(&values).expect("values in range");

                    generate(&mut runtime, &["height", "surface", "cover", "palms"]);

                    let (land, _, palm_count) = survey_archipelago(&runtime);
                    let at =
                        format!("seed {seed}, islands {islands}, reefs {reefs}, palms {palms}");
                    assert!(
                        (0.0..0.7).contains(&land) && land > 0.0,
                        "{land} land at {at}"
                    );
                    if palms == 0.0 {
                        assert_eq!(palm_count, 0, "palms at {at}");
                    }
                    if palms == 1.0 && islands >= 0.5 {
                        assert!(palm_count > 15, "only {palm_count} palms at {at}");
                    }
                }
            }
        }
    }
}

#[test]
fn larger_islands_wider_reefs_and_more_palms_each_make_more_of_theirs() {
    let pack = preset("archipelago");
    let survey_at = |islands: f32, reefs: f32, palms: f32| {
        let mut runtime = Runtime::new(Arc::clone(&pack), 3, SIZE);
        runtime
            .set_params(&params([
                ("islands", islands),
                ("reefs", reefs),
                ("palms", palms),
            ]))
            .expect("values in range");
        generate(&mut runtime, &["height", "palms"]);
        survey_archipelago(&runtime)
    };
    let amounts = [0.0, 0.5, 1.0];

    let lands: Vec<f32> = amounts.iter().map(|&a| survey_at(a, 0.5, 0.6).0).collect();
    let shallows: Vec<f32> = amounts.iter().map(|&a| survey_at(0.5, a, 0.6).1).collect();
    let palms: Vec<usize> = amounts.iter().map(|&a| survey_at(0.5, 0.5, a).2).collect();

    assert!(lands.windows(2).all(|pair| pair[0] < pair[1]), "{lands:?}");
    assert!(
        shallows.windows(2).all(|pair| pair[0] < pair[1]),
        "{shallows:?}"
    );
    assert!(palms.windows(2).all(|pair| pair[0] < pair[1]), "{palms:?}");
}

/// The cave level's share of the rock below the hills' surface that its caves hollow out, the
/// share of its columns opened to the sky, the share of its solid voxels that are crystal, and how
/// many trees stand on it, checking on the way that every height and value is finite and every
/// tree stands on the hills' surface, never down a sinkhole.
fn survey_cave(runtime: &Runtime, pack: &Pack) -> (f32, f32, f32, usize) {
    let names = pack.kind("rock").expect("a rock stage").categories();
    let crystal = names
        .iter()
        .position(|&name| name == "crystal")
        .expect("crystal") as u8;
    let (mut below, mut hollow, mut solid, mut crystals) = (0, 0, 0, 0);
    let (mut columns, mut open, mut trees) = (0, 0, 0);
    for chunk in area() {
        let height = runtime.field("height", chunk).expect("generated");
        let top = runtime.field("top", chunk).expect("generated");
        let rock = runtime.volume("rock", chunk).expect("generated");
        let [sx, sy, levels] = rock.size;
        for y in 0..sy {
            for x in 0..sx {
                let surface = height.get(x, y);
                assert!(surface.is_finite(), "a height of {surface}");
                columns += 1;
                open += usize::from(top.get(x, y) < surface - 1.0);
                for level in 0..levels {
                    let value = rock.get(x, y, level);
                    assert!(value.is_finite(), "a value of {value}");
                    let z = (rock.bottom + level as i32) as f32 + 0.5;
                    if value > 0.0 {
                        solid += 1;
                        crystals += usize::from(rock.material(x, y, level) == crystal);
                    } else if z < surface {
                        hollow += 1;
                    }
                    below += usize::from(z < surface);
                }
            }
        }
        for tree in runtime.points("trees", chunk).expect("generated") {
            let [x, y] = [tree.position[0], tree.position[1]].map(|at| at.floor() as i64);
            let local =
                [x - i64::from(chunk.x) * 8, y - i64::from(chunk.y) * 8].map(|at| at as u32);
            assert!(
                (tree.position[2] - height.get(local[0], local[1])).abs() < 1.0,
                "a tree off the hills at {:?}",
                tree.position
            );
            trees += 1;
        }
    }
    (
        hollow as f32 / below as f32,
        open as f32 / columns as f32,
        crystals as f32 / solid as f32,
        trees,
    )
}

#[test]
fn the_caves_hills_rise_from_valley_floors() {
    // A square of 24 by 24 chunks around the origin, 192 cells a side, of the hills' surface.
    let mut runtime = Runtime::new(preset("cave"), 3, SIZE);
    let chunks: Vec<ChunkCoord> = (-12..12)
        .flat_map(|y| (-12..12).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect();
    let focus: Vec<FocusPoint> = chunks.iter().map(|&c| FocusPoint::new(c, 0)).collect();
    runtime.request(&focus, &["height"]).expect("the stages");
    runtime.run_until_idle().expect("the stages run");

    let (mut columns, mut flat) = (0, 0);
    for &chunk in &chunks {
        let height = runtime.field("height", chunk).expect("generated");
        for y in 1..7 {
            for x in 1..7 {
                let across = (height.get(x + 1, y) - height.get(x - 1, y)).abs();
                let along = (height.get(x, y + 1) - height.get(x, y - 1)).abs();
                flat += usize::from(across.max(along) < 0.1);
                columns += 1;
            }
        }
    }

    let floors = flat as f32 / columns as f32;
    println!("{floors} of the hills' surface flat");
    assert!(
        floors > 0.15,
        "only {floors} of the hills' surface on flat floors"
    );
}

#[test]
fn every_value_in_the_cave_ranges_gives_a_sound_world() {
    let pack = preset("cave");
    let grid = [0.0, 0.5, 1.0];

    for seed in [1, 2] {
        for caves in grid {
            for openings in grid {
                for crystals in grid {
                    let mut runtime = Runtime::new(Arc::clone(&pack), seed, SIZE);
                    let values = params([
                        ("caves", caves),
                        ("openings", openings),
                        ("crystals", crystals),
                    ]);
                    runtime.set_params(&values).expect("values in range");

                    generate(&mut runtime, &["height", "rock", "top", "trees"]);

                    let (hollow, open, crystal, trees) = survey_cave(&runtime, &pack);
                    let at = format!(
                        "seed {seed}, caves {caves}, openings {openings}, crystals {crystals}"
                    );
                    assert!(hollow > 0.03, "only {hollow} of the rock hollow at {at}");
                    assert!(crystal > 0.0, "no crystal at {at}");
                    assert!(trees > 20, "only {trees} trees at {at}");
                    if openings == 0.0 {
                        assert_eq!(open, 0.0, "caves open to the sky at {at}");
                    }
                }
            }
        }
    }
}

#[test]
fn more_caves_more_openings_and_more_crystals_each_make_more_of_theirs() {
    let pack = preset("cave");
    let survey_at = |caves: f32, openings: f32, crystals: f32| {
        let mut runtime = Runtime::new(Arc::clone(&pack), 3, SIZE);
        runtime
            .set_params(&params([
                ("caves", caves),
                ("openings", openings),
                ("crystals", crystals),
            ]))
            .expect("values in range");
        generate(&mut runtime, &["height", "rock", "top", "trees"]);
        survey_cave(&runtime, &pack)
    };
    let amounts = [0.0, 0.5, 1.0];

    let hollows: Vec<f32> = amounts.iter().map(|&a| survey_at(a, 0.6, 0.5).0).collect();
    let opens: Vec<f32> = amounts.iter().map(|&a| survey_at(0.5, a, 0.5).1).collect();
    let crystals: Vec<f32> = amounts.iter().map(|&a| survey_at(0.5, 0.6, a).2).collect();

    assert!(
        hollows.windows(2).all(|pair| pair[0] < pair[1]),
        "{hollows:?}"
    );
    assert!(opens.windows(2).all(|pair| pair[0] < pair[1]), "{opens:?}");
    assert!(
        crystals.windows(2).all(|pair| pair[0] < pair[1]),
        "{crystals:?}"
    );
}

/// The city module set the small city preset solves its city with.
fn city_rules() -> RuleFile {
    let text = std::fs::read_to_string(format!("{}/examples/city.ron", env!("CARGO_MANIFEST_DIR")))
        .expect("the city module set");
    parse_rule_file(&text).expect("a module set")
}

/// A runtime of the small city preset whose city is solved on the CPU by the reference solver, in
/// chunks of 8 by 8 by 8 cells as the preset's scene has them.
fn city_runtime(seed: u64) -> Runtime {
    let shape = ChunkShape { x: 8, y: 8, z: 8 };
    let towns = WfcTowns::new(shape)
        .with_rules("city", city_rules(), |ruleset| {
            Ok(ReferenceSolver::new(ruleset))
        })
        .expect("the rules compile");
    Runtime::new(preset("city"), seed, SIZE)
        .with_towns(Box::new(towns))
        .expect("matching chunks")
}

/// The small city's one site, how many of its cells hold a building, how many trees stand around
/// it, the countryside's relief, and the largest grass cover, checking on the way that every
/// height is finite, every cover is between 0 and 1, and no tree or grass stands in the city.
fn survey_city(runtime: &Runtime) -> (Site, usize, usize, f32, f32) {
    let rules = city_rules();
    let building: Vec<usize> = rules.tiles_tagged("building");
    let mut sites: Vec<Site> = Vec::new();
    let (mut buildings, mut trees) = (0, 0);
    for chunk in area() {
        for site in runtime.sites("places", chunk).expect("generated") {
            if !sites.iter().any(|known| known.id == site.id) {
                sites.push(site.clone());
            }
        }
        for &value in &runtime.field("level", chunk).expect("generated").values {
            assert!(value.is_finite(), "a height of {value}");
        }
        if let Some(town) = runtime.tiles("city", chunk) {
            buildings += town
                .tiles
                .iter()
                .filter(|&&tile| building.contains(&usize::from(tile)))
                .count();
        }
        trees += runtime.points("trees", chunk).expect("generated").len();
    }
    assert_eq!(sites.len(), 1, "{sites:?}");
    let city = sites.remove(0);
    for chunk in area() {
        let inside = (city.min.0..city.max.0).contains(&chunk.x)
            && (city.min.1..city.max.1).contains(&chunk.y);
        if inside {
            assert!(
                runtime
                    .points("trees", chunk)
                    .expect("generated")
                    .is_empty(),
                "a tree in the city's chunk {chunk:?}"
            );
        }
    }
    let (mut low, mut high, mut cover) = (f32::MAX, f32::MIN, 0.0_f32);
    for chunk in area() {
        let inside = (city.min.0..city.max.0).contains(&chunk.x)
            && (city.min.1..city.max.1).contains(&chunk.y);
        for &value in &runtime.field("cover", chunk).expect("generated").values {
            assert!((0.0..=1.0).contains(&value), "a cover of {value}");
            assert!(
                !inside || value == 0.0,
                "grass of {value} in the city's chunk {chunk:?}"
            );
            cover = cover.max(value);
        }
        if !inside {
            for &value in &runtime.field("level", chunk).expect("generated").values {
                low = low.min(value);
                high = high.max(value);
            }
        }
    }
    (city, buildings, trees, high - low, cover)
}

#[test]
fn the_city_stands_in_countryside_of_valley_floors_wet_where_it_drains() {
    // A square of 24 by 24 chunks around the origin, 192 cells a side, of the countryside alone:
    // the city's own stage is not asked for.
    let mut runtime = Runtime::new(preset("city"), 3, SIZE);
    let chunks: Vec<ChunkCoord> = (-12..12)
        .flat_map(|y| (-12..12).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect();
    let focus: Vec<FocusPoint> = chunks.iter().map(|&c| FocusPoint::new(c, 0)).collect();
    runtime
        .request(&focus, &["hills", "wet"])
        .expect("the stages");
    runtime.run_until_idle().expect("the stages run");

    let (mut heights, mut flat, mut wet_heights) = (Vec::new(), 0, Vec::new());
    for &chunk in &chunks {
        let height = runtime.field("hills", chunk).expect("generated");
        let wet = runtime.field("wet", chunk).expect("generated");
        for y in 1..7 {
            for x in 1..7 {
                let h = height.get(x, y);
                let across = (height.get(x + 1, y) - height.get(x - 1, y)).abs();
                let along = (height.get(x, y + 1) - height.get(x, y - 1)).abs();
                flat += usize::from(across.max(along) < 0.1);
                if wet.get(x, y) > 0.5 {
                    wet_heights.push(h);
                }
                heights.push(h);
            }
        }
    }
    heights.sort_by(f32::total_cmp);
    let median = heights[heights.len() / 2];
    let floors = flat as f32 / heights.len() as f32;
    let wet_mean = wet_heights.iter().sum::<f32>() / wet_heights.len().max(1) as f32;
    println!(
        "{floors} of the countryside flat, {} wet at a mean height of {wet_mean} against a median of {median}",
        wet_heights.len()
    );

    assert!(
        floors > 0.15,
        "only {floors} of the countryside on flat floors"
    );
    assert!(
        !wet_heights.is_empty() && wet_mean < median,
        "{} wet columns at a mean height of {wet_mean}, the land's median {median}",
        wet_heights.len()
    );
}

#[test]
fn every_value_in_the_city_ranges_gives_a_sound_world() {
    let grid = [0.0, 0.5, 1.0];

    for density in grid {
        for hills in grid {
            for trees in grid {
                let mut runtime = city_runtime(1);
                let values = params([("density", density), ("hills", hills), ("trees", trees)]);
                runtime.set_params(&values).expect("values in range");

                generate(
                    &mut runtime,
                    &["level", "surface", "cover", "city", "trees"],
                );

                let (city, buildings, tree_count, relief, cover) = survey_city(&runtime);
                let at = format!("density {density}, hills {hills}, trees {trees}");
                // A city of 3 by 3 chunks beside the world's centre.
                assert_eq!((city.min, city.max), ((-4, -4), (-1, -1)), "{at}");
                assert!(relief > 1.0, "a flat country of relief {relief} at {at}");
                assert!(cover > 0.5, "no grass around the city at {at}");
                if density == 0.0 {
                    assert_eq!(buildings, 0, "buildings at {at}");
                }
                if density == 1.0 {
                    assert!(buildings > 200, "only {buildings} buildings at {at}");
                }
                if trees == 0.0 {
                    assert_eq!(tree_count, 0, "trees at {at}");
                }
                if trees == 1.0 {
                    assert!(tree_count > 100, "only {tree_count} trees at {at}");
                }
            }
        }
    }
}

#[test]
fn more_density_more_hills_and_more_trees_each_make_more_of_theirs() {
    let survey_at = |density: f32, hills: f32, trees: f32| {
        let mut runtime = city_runtime(3);
        runtime
            .set_params(&params([
                ("density", density),
                ("hills", hills),
                ("trees", trees),
            ]))
            .expect("values in range");
        generate(&mut runtime, &["level", "cover", "city", "trees"]);
        survey_city(&runtime)
    };
    let amounts = [0.0, 0.5, 1.0];

    let buildings: Vec<usize> = amounts.iter().map(|&a| survey_at(a, 0.4, 0.5).1).collect();
    let reliefs: Vec<f32> = amounts.iter().map(|&a| survey_at(0.7, a, 0.5).3).collect();
    let trees: Vec<usize> = amounts.iter().map(|&a| survey_at(0.7, 0.4, a).2).collect();

    assert!(
        buildings.windows(2).all(|pair| pair[0] < pair[1]),
        "{buildings:?}"
    );
    assert!(
        reliefs.windows(2).all(|pair| pair[0] < pair[1]),
        "{reliefs:?}"
    );
    assert!(trees.windows(2).all(|pair| pair[0] < pair[1]), "{trees:?}");
}

/// Every preset with a ground has a far ground beyond it, drawn from a coarse copy of the ground's
/// height that has to stand where the ground does, or the far ground floats over the view's edge or
/// sinks under it: over the columns each coarse column spans, the far height and the ground's
/// average differ by little.
#[test]
fn every_far_ground_stands_where_its_ground_does() {
    for (name, ground) in [
        ("hills", "height"),
        ("islands", "height"),
        ("archipelago", "height"),
        ("mountains", "height"),
        ("canyon", "height"),
        ("city", "level"),
    ] {
        let pack = preset(name);
        let scale = pack.scale("far_height").expect("a far height") as i32;
        let mut runtime = if name == "city" {
            city_runtime(1)
        } else {
            Runtime::new(Arc::clone(&pack), 1, SIZE)
        };

        generate(&mut runtime, &[ground, "far_height", "far_surface"]);

        // The ground's sum and count over each coarse column, by the coarse column's coordinates.
        let side = SIZE[0] as i32;
        let mut near: BTreeMap<(i32, i32), (f32, i32)> = BTreeMap::new();
        for chunk in area() {
            let field = runtime.field(ground, chunk).expect("generated");
            for (index, &value) in field.values.iter().enumerate() {
                let x = chunk.x * side + index as i32 % side;
                let y = chunk.y * side + index as i32 / side;
                let entry = near
                    .entry((x.div_euclid(scale), y.div_euclid(scale)))
                    .or_default();
                entry.0 += value;
                entry.1 += 1;
            }
        }
        let mut differences: Vec<f32> = Vec::new();
        for (&(x, y), &(sum, count)) in &near {
            let coarse = ChunkCoord::new(x.div_euclid(side), y.div_euclid(side), 0);
            let far = runtime.field("far_height", coarse).expect("generated");
            assert!(
                runtime.categories("far_surface", coarse).is_some(),
                "{name}: no far surface"
            );
            let index = (y.rem_euclid(side) * side + x.rem_euclid(side)) as usize;
            differences.push((far.values[index] - sum / count as f32).abs());
        }
        let mean = differences.iter().sum::<f32>() / differences.len() as f32;
        // Within a coarse column the ground's detail, gullies and shores differ from one value at its
        // centre, by 0.1 to 0.8 cells on average at the presets' defaults; a far formula that has
        // drifted from its ground's shifts whole hills.
        assert!(
            mean < 1.0,
            "{name}: the far ground stands {mean} cells from the ground"
        );
    }
}
