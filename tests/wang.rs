//! A Wang stage: painted tiles laid so that every two touching tiles agree on their shared edge,
//! each tile the one of its sheet whose edges have the colours a hash of each edge gives, with its
//! variant drawn by a hash of the tile. Every slot and variant of a sheet is laid somewhere, the
//! world is the same in any order and when sampled, `by` takes a column's tiles from its
//! category's sheet, and a sheet or a pack that cannot be read is refused.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use wave_forge::stages::{Pack, Painting, Runtime, StageError};
use wave_forge::{ChunkCoord, FocusPoint};

const PACK: &str = r#"(
    version: 1,
    stages: [
        (name: "x", kind: Field(X)),
        (name: "half", kind: Rules(rules: [
            (category: "west", when: [Less(Input("x"), Constant(32.0))]),
        ], otherwise: "east")),
        (name: "caves", kind: Wang(tiles: "caves", size: 4,
            legend: [((0, 0, 0), "zero"), ((255, 255, 255), "one"), ((128, 128, 128), "corner"),
                ((200, 0, 0), "inside"), ((0, 0, 200), "other inside"), ((0, 200, 0), "east inside")])),
    ],
)"#;

const SIZE: [u32; 2] = [8, 8];
const TILE: i64 = 4;
const ZERO: [u8; 4] = [0, 0, 0, 255];
const ONE: [u8; 4] = [255, 255, 255, 255];
const CORNER: [u8; 4] = [128, 128, 128, 255];
const INSIDE: [u8; 4] = [200, 0, 0, 255];
const OTHER_INSIDE: [u8; 4] = [0, 0, 200, 255];
const EAST_INSIDE: [u8; 4] = [0, 200, 0, 255];

type Column = (i64, i64);

/// A sheet of tiles of 4 pixels a side, one block of 16 slots per inside colour: each tile's top
/// row, right column, bottom row and left column (corners aside) painted with its slot's colour for
/// that edge, black for the first colour and white for the second, its corners grey and its inside
/// in the block's colour.
fn sheet(insides: &[[u8; 4]]) -> Painting {
    let side = 4 * TILE as u32;
    let (width, height) = (side, side * insides.len() as u32);
    let mut pixels = vec![CORNER; (width * height) as usize];
    for (variant, &inside) in insides.iter().enumerate() {
        for slot in 0..16_u32 {
            let bit = |n: u32| if slot >> n & 1 == 1 { ONE } else { ZERO };
            for py in 0..4_u32 {
                for px in 0..4_u32 {
                    let edge_x = px == 0 || px == 3;
                    let edge_y = py == 0 || py == 3;
                    let colour = match (edge_x, edge_y) {
                        (true, true) => CORNER,
                        (false, false) => inside,
                        (false, true) if py == 0 => bit(0),
                        (true, false) if px == 3 => bit(1),
                        (false, true) => bit(2),
                        (true, false) => bit(3),
                    };
                    let x = slot % 4 * 4 + px;
                    let y = variant as u32 * side + slot / 4 * 4 + py;
                    pixels[(y * width + x) as usize] = colour;
                }
            }
        }
    }
    Painting {
        width,
        height,
        pixels,
    }
}

fn runtime(pack: &str) -> Runtime {
    let mut runtime = Runtime::new(Arc::new(Pack::parse(pack).expect("a valid pack")), 9, SIZE);
    runtime
        .give_painting("caves", sheet(&[INSIDE, OTHER_INSIDE]))
        .expect("a sheet of tiles");
    runtime
}

fn area() -> Vec<ChunkCoord> {
    (-4..4)
        .flat_map(|y| (-4..4).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect()
}

/// The category of every column of `chunks`, each chunk's request run before the next.
fn columns(runtime: &mut Runtime, requests: &[Vec<ChunkCoord>]) -> BTreeMap<Column, String> {
    let pack = Pack::parse(PACK).expect("a valid pack");
    let names: Vec<String> = pack
        .kind("caves")
        .expect("a stage")
        .categories()
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    let mut out = BTreeMap::new();
    for request in requests {
        let focus: Vec<FocusPoint> = request.iter().map(|&c| FocusPoint::new(c, 0)).collect();
        runtime.request(&focus, &["caves"]).expect("the stage");
        runtime.run_until_idle().expect("the stage runs");
        for &chunk in request {
            let categories = runtime.categories("caves", chunk).expect("caves");
            for y in 0..SIZE[1] {
                for x in 0..SIZE[0] {
                    let column = (
                        i64::from(chunk.x) * i64::from(SIZE[0]) + i64::from(x),
                        i64::from(chunk.y) * i64::from(SIZE[1]) + i64::from(y),
                    );
                    let value = categories.values[(y * SIZE[0] + x) as usize];
                    out.insert(column, names[usize::from(value)].clone());
                }
            }
        }
    }
    out
}

/// The tile holding `column`, and the column's place in it.
fn tile_of((x, y): Column) -> (Column, Column) {
    (
        (x.div_euclid(TILE), y.div_euclid(TILE)),
        (x.rem_euclid(TILE), y.rem_euclid(TILE)),
    )
}

#[test]
fn every_two_touching_tiles_agree_on_their_shared_edge() {
    let columns = columns(&mut runtime(PACK), &[area()]);

    let mut checked = 0;
    for (&(x, y), category) in &columns {
        let (_, (px, py)) = tile_of((x, y));
        if px == TILE - 1
            && (1..TILE - 1).contains(&py)
            && let Some(across) = columns.get(&(x + 1, y))
        {
            assert_eq!(category, across, "the edge right of {:?}", (x, y));
            checked += 1;
        }
        if py == TILE - 1
            && (1..TILE - 1).contains(&px)
            && let Some(across) = columns.get(&(x, y + 1))
        {
            assert_eq!(category, across, "the edge below {:?}", (x, y));
            checked += 1;
        }
    }

    // 16 by 16 tiles: 15 inner edges of 2 columns along each of 16 rows, both ways.
    assert_eq!(checked, 960, "edge columns checked");
}

#[test]
fn every_slot_and_variant_of_the_sheet_is_laid_somewhere() {
    let columns = columns(&mut runtime(PACK), &[area()]);

    let mut slots = BTreeSet::new();
    let mut insides = BTreeSet::new();
    for (&column, category) in &columns {
        let (tile, (px, py)) = tile_of(column);
        if (px, py) == (1, 1) {
            insides.insert(category.clone());
            let at = |dx: i64, dy: i64| -> u32 {
                let column = (tile.0 * TILE + dx, tile.1 * TILE + dy);
                u32::from(columns[&column] == "one")
            };
            slots.insert(at(1, 0) | at(3, 1) << 1 | at(1, 3) << 2 | at(0, 1) << 3);
        }
    }

    assert_eq!(slots.len(), 16, "{slots:?}");
    assert_eq!(
        insides,
        BTreeSet::from(["inside".to_owned(), "other inside".to_owned()])
    );
}

#[test]
fn the_tiles_are_the_same_whatever_order_the_chunks_come_in() {
    let whole = columns(&mut runtime(PACK), &[area()]);
    let one_by_one: Vec<Vec<ChunkCoord>> = area().into_iter().rev().map(|c| vec![c]).collect();

    let piecemeal = columns(&mut runtime(PACK), &one_by_one);

    assert_eq!(whole, piecemeal);
}

#[test]
fn sampling_gives_what_the_chunks_hold() {
    let mut generated = runtime(PACK);
    let columns = columns(&mut generated, &[area()]);
    let sampler = runtime(PACK);
    let names = Pack::parse(PACK).expect("a valid pack");
    let names = names.kind("caves").expect("a stage").categories();

    for (&(x, y), category) in columns.iter().step_by(7) {
        let value = sampler
            .sample("caves", [x as f32 + 0.5, y as f32 + 0.5])
            .expect("a sample");
        assert_eq!(names[value as usize], category, "{:?}", (x, y));
    }
}

#[test]
fn by_takes_a_columns_tiles_from_its_categorys_sheet() {
    let pack = PACK.replace(
        "size: 4,\n",
        "size: 4, by: Some((\"half\", [(\"east\", \"east caves\")])),\n",
    );
    let mut runtime = runtime(&pack);
    runtime
        .give_painting("east caves", sheet(&[EAST_INSIDE]))
        .expect("a sheet of tiles");

    let columns = columns(&mut runtime, &[area()]);

    for (&(x, y), category) in &columns {
        let (_, (px, py)) = tile_of((x, y));
        if (1..TILE - 1).contains(&px) && (1..TILE - 1).contains(&py) {
            assert_eq!(
                category == "east inside",
                x >= 32,
                "{:?}: {category}",
                (x, y)
            );
        }
    }
}

#[test]
fn a_scatter_stage_at_spacing_1_puts_a_point_on_every_column_of_a_marker_colour() {
    let pack = PACK.replace(
        "    ],\n)",
        "        (name: \"floor\", kind: Field(Constant(0.0))),\n        \
         (name: \"markers\", kind: Scatter(kind: \"bat\", height: \"floor\", spacing: 1, \
         when: [Greater(Is(\"caves\", [\"other inside\"]), Constant(0.5))])),\n    ],\n)",
    );
    let mut runtime = runtime(&pack);
    let markers: BTreeSet<Column> = columns(&mut runtime, &[area()])
        .into_iter()
        .filter(|(_, category)| category == "other inside")
        .map(|(column, _)| column)
        .collect();

    let focus: Vec<FocusPoint> = area().iter().map(|&c| FocusPoint::new(c, 0)).collect();
    runtime
        .request(&focus, &["caves", "markers"])
        .expect("the stages");
    runtime.run_until_idle().expect("the stages run");
    let mut points = BTreeSet::new();
    for chunk in area() {
        for point in runtime.points("markers", chunk).expect("markers") {
            let column = (
                point.position[0].floor() as i64,
                point.position[1].floor() as i64,
            );
            assert!(points.insert(column), "two points on {column:?}");
        }
    }

    assert!(markers.len() > 100, "{} marker columns", markers.len());
    assert_eq!(points, markers);
}

#[test]
fn a_sheet_of_the_wrong_size_or_an_unknown_colour_is_refused() {
    let mut runtime = runtime(PACK);
    let mut narrow = sheet(&[INSIDE]);
    narrow.width -= 1;
    narrow
        .pixels
        .truncate((narrow.width * narrow.height) as usize);
    let mut short = sheet(&[INSIDE]);
    short.height -= 1;
    short.pixels.truncate((short.width * short.height) as usize);
    let mut unknown = sheet(&[INSIDE]);
    unknown.pixels[5] = [1, 2, 3, 255];

    for (what, painting) in [("narrow", narrow), ("short", short), ("unknown", unknown)] {
        assert!(
            matches!(
                runtime.give_painting("caves", painting),
                Err(StageError::Painting { .. })
            ),
            "{what}"
        );
    }
}

#[test]
fn a_stage_without_its_sheet_fails_to_generate() {
    let mut runtime = Runtime::new(Arc::new(Pack::parse(PACK).expect("a valid pack")), 9, SIZE);

    runtime
        .request(&[FocusPoint::new(ChunkCoord::new(0, 0, 0), 0)], &["caves"])
        .expect("the stage");

    assert!(matches!(
        runtime.run_until_idle(),
        Err(StageError::NoPainting(name)) if name == "caves"
    ));
}

#[test]
fn loading_refuses_tiles_of_no_columns_a_colour_given_twice_and_an_unknown_by_category() {
    let empty = PACK.replace("size: 4,", "size: 0,");
    let twice = PACK.replace(
        "((0, 200, 0), \"east inside\")",
        "((0, 0, 0), \"east inside\")",
    );
    let unknown = PACK.replace(
        "size: 4,\n",
        "size: 4, by: Some((\"half\", [(\"north\", \"north caves\")])),\n",
    );

    assert!(Pack::parse(&empty).is_err(), "tiles of 0 columns");
    assert!(Pack::parse(&twice).is_err(), "a colour given twice");
    assert!(Pack::parse(&unknown).is_err(), "an unknown `by` category");
}
