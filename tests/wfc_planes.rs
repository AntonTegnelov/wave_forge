//! Wfc stages: a plane solved a region at a time from a module set learnt from a template, each
//! column taking the category its tile's template value stands for, the same whatever order its
//! chunks are asked for in, and read by other stages once its region is back from the town thread.
//!
//! These run on the CPU reference solver, so they need no GPU.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use wave_forge::loader::parse_rule_file;
use wave_forge::stages::{Pack, Runtime, StageError};
use wave_forge::template::{Template, learn};
use wave_forge::towns::WfcTowns;
use wave_forge::{ChunkCoord, ChunkShape, FocusPoint};
use wfc_core::reference::ReferenceSolver;

/// Rooms of floor (1) in walls (0), with doors (2) between them: a template that tiles.
const ROOMS: [u32; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0, //
    0, 1, 1, 1, 0, 1, 1, 0, //
    0, 1, 1, 1, 2, 1, 1, 0, //
    0, 1, 1, 1, 0, 1, 1, 0, //
    0, 0, 2, 0, 0, 0, 0, 0, //
    0, 1, 1, 0, 1, 1, 1, 0, //
    0, 1, 1, 2, 1, 1, 1, 0, //
    0, 0, 0, 0, 0, 0, 0, 0, //
];

const PACK: &str = r#"(
    version: 1,
    stages: [
        (name: "rooms", kind: Wfc(rules: "rooms", region: 2,
            legend: [(0, "wall"), (1, "floor"), (2, "door")], otherwise: "wall")),
        (name: "open", kind: Field(Is("rooms", ["floor", "door"]))),
    ],
)"#;

// Three layers, as towns have: a learnt set stacks freely, so the lowest layer is a plane of its own.
const CHUNK: ChunkShape = ChunkShape { x: 8, y: 8, z: 3 };

fn runtime(pack: &str) -> Runtime {
    let rooms = Template {
        width: 8,
        height: 8,
        cells: &ROOMS,
    };
    let file = parse_rule_file(&learn(rooms, 2, true).expect("a template")).expect("a module set");
    let towns = WfcTowns::new(CHUNK)
        .with_rules("rooms", file, |ruleset| Ok(ReferenceSolver::new(ruleset)))
        .expect("the rules compile");
    Runtime::new(
        Arc::new(Pack::parse(pack).expect("a valid pack")),
        9,
        [CHUNK.x, CHUNK.y],
    )
    .with_towns(Box::new(towns))
    .expect("matching chunks")
}

fn area() -> Vec<ChunkCoord> {
    (0..4)
        .flat_map(|y| (0..4).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect()
}

/// The template values of `stage`'s columns over the area, by column, from its categories.
fn values(
    runtime: &mut Runtime,
    stage: &str,
    order: &[Vec<ChunkCoord>],
) -> BTreeMap<(i32, i32), u8> {
    let mut out = BTreeMap::new();
    for request in order {
        let focus: Vec<FocusPoint> = request.iter().map(|&c| FocusPoint::new(c, 0)).collect();
        runtime.request(&focus, &[stage]).expect("a stage");
        runtime.run_until_idle().expect("the stages run");
        for &chunk in request {
            let categories = runtime.categories(stage, chunk).expect("generated");
            for (i, &value) in categories.values.iter().enumerate() {
                let (x, y) = (i as i32 % 8, i as i32 / 8);
                out.insert((chunk.x * 8 + x, chunk.y * 8 + y), value);
            }
        }
    }
    out
}

#[test]
fn every_window_of_a_region_is_one_of_the_templates() {
    let mut runtime = runtime(PACK);
    // Categories in legend order: wall 0, floor 1, door 2, which are the template's values.
    let template: BTreeSet<[u8; 4]> = (0..8)
        .flat_map(|y| (0..8).map(move |x| (x, y)))
        .map(|(x, y)| {
            let at = |dx: usize, dy: usize| ROOMS[(y + dy) % 8 * 8 + (x + dx) % 8] as u8;
            [at(0, 0), at(1, 0), at(0, 1), at(1, 1)]
        })
        .collect();

    let plane = values(&mut runtime, "rooms", &[area()]);

    // Each region is 16 columns a side; windows inside one region agree with the template.
    for region in [(0, 0), (16, 0), (0, 16), (16, 16)] {
        for y in region.1..region.1 + 15 {
            for x in region.0..region.0 + 15 {
                let window = [
                    plane[&(x, y)],
                    plane[&(x + 1, y)],
                    plane[&(x, y + 1)],
                    plane[&(x + 1, y + 1)],
                ];
                assert!(
                    template.contains(&window),
                    "window {window:?} at ({x}, {y}) is none of the template's"
                );
            }
        }
    }
}

#[test]
fn the_plane_is_the_same_whatever_order_its_chunks_come_in() {
    let all = area();
    let reversed: Vec<Vec<ChunkCoord>> = all.iter().rev().map(|&chunk| vec![chunk]).collect();

    let at_once = values(&mut runtime(PACK), "rooms", &[all]);
    let one_by_one = values(&mut runtime(PACK), "rooms", &reversed);

    assert_eq!(at_once, one_by_one);
}

#[test]
fn a_stage_reading_the_plane_waits_for_it_and_reads_its_categories() {
    let mut runtime = runtime(PACK);
    let focus: Vec<FocusPoint> = area().iter().map(|&c| FocusPoint::new(c, 0)).collect();

    runtime.request(&focus, &["open"]).expect("a stage");
    runtime.run_until_idle().expect("the stages run");

    for chunk in area() {
        let rooms = runtime.categories("rooms", chunk).expect("generated");
        let open = runtime.field("open", chunk).expect("generated");
        for (category, value) in rooms.values.iter().zip(&open.values) {
            assert_eq!(*value, if *category == 0 { 0.0 } else { 1.0 });
        }
    }
}

#[test]
fn a_plane_cannot_be_sampled_without_its_solver() {
    let runtime = runtime(PACK);

    let sampled = runtime.sample("rooms", [3.5, 3.5]);

    assert!(matches!(sampled, Err(StageError::NotSampled(stage)) if stage == "rooms"));
}

#[test]
fn a_legend_giving_one_value_twice_is_refused() {
    let pack = r#"(version: 1, stages: [
        (name: "rooms", kind: Wfc(rules: "rooms", region: 2,
            legend: [(0, "wall"), (0, "floor")], otherwise: "wall")),
    ])"#;

    let error = Pack::parse(pack).expect_err("refused").to_string();

    assert!(error.contains("value 0 twice"), "{error}");
}

#[test]
fn a_region_of_no_chunks_is_refused() {
    let pack = r#"(version: 1, stages: [
        (name: "rooms", kind: Wfc(rules: "rooms", region: 0, legend: [], otherwise: "wall")),
    ])"#;

    let error = Pack::parse(pack).expect_err("refused").to_string();

    assert!(error.contains("a region of 0 chunks"), "{error}");
}
