//! A Glacier stage: a height field worn by ice per region, the same in any order, meeting its input
//! along every region border, and worn only where ice gathered above the snowline reaches.

use std::collections::BTreeMap;
use std::sync::Arc;
use wave_forge::stages::{Pack, Runtime};
use wave_forge::{ChunkCoord, FocusPoint};

/// A range of 120 m cells, whose regions of 3.8 km a side hold snow enough for a glacier.
const PACK: &str = r#"(
    version: 1,
    stages: [
        (name: "ground", kind: Field(Mul(Noise(frequency: 0.03, octaves: 4), Constant(60.0)))),
        (name: "iced", kind: Glacier(height: "ground", region: 4, metres: 120.0, snowline: 40.0, depth: 4.0, width: 10.0, fade: 8)),
    ],
)"#;

const SIZE: [u32; 2] = [8, 8];
/// Columns along a region's side: 4 chunks of 8.
const REGION: i64 = 32;

fn area() -> Vec<ChunkCoord> {
    (-4..4)
        .flat_map(|y| (-4..4).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect()
}

/// Every column of the area: its ground and its worn ground, each chunk read once its request has
/// run, in the order of `requests`.
fn columns_asked(requests: &[Vec<ChunkCoord>]) -> BTreeMap<(i64, i64), [f32; 2]> {
    let mut runtime = Runtime::new(Arc::new(Pack::parse(PACK).expect("a valid pack")), 6, SIZE);
    let mut out = BTreeMap::new();
    for request in requests {
        let focus: Vec<FocusPoint> = request.iter().map(|&c| FocusPoint::new(c, 0)).collect();
        runtime
            .request(&focus, &["iced", "ground"])
            .expect("the stages");
        runtime.run_until_idle().expect("the stages run");
        for &chunk in request {
            let (ground, iced) = (
                runtime.field("ground", chunk).expect("ground"),
                runtime.field("iced", chunk).expect("iced"),
            );
            for y in 0..SIZE[1] {
                for x in 0..SIZE[0] {
                    let column = (
                        i64::from(chunk.x) * i64::from(SIZE[0]) + i64::from(x),
                        i64::from(chunk.y) * i64::from(SIZE[1]) + i64::from(y),
                    );
                    out.insert(column, [ground.get(x, y), iced.get(x, y)]);
                }
            }
        }
    }
    out
}

#[test]
fn the_worn_ground_is_the_same_in_any_order() {
    let one_by_one: Vec<Vec<ChunkCoord>> = area().into_iter().map(|c| vec![c]).collect();
    let backwards: Vec<Vec<ChunkCoord>> = area().into_iter().rev().map(|c| vec![c]).collect();

    let at_once = columns_asked(&[area()]);

    assert_eq!(at_once, columns_asked(&one_by_one));
    assert_eq!(at_once, columns_asked(&backwards));
}

#[test]
fn the_worn_ground_is_its_input_along_every_region_border() {
    let columns = columns_asked(&[area()]);

    let on_border = |c: i64| c.rem_euclid(REGION) == 0 || c.rem_euclid(REGION) == REGION - 1;
    let mut inside_worn = 0;
    for (&(x, y), &[ground, iced]) in &columns {
        if on_border(x) || on_border(y) {
            assert_eq!(iced, ground, "column ({x}, {y})");
        } else if iced < ground {
            inside_worn += 1;
        }
    }
    assert!(inside_worn > 0, "no column inside the regions was worn");
}

#[test]
fn the_ice_only_wears_the_ground_down() {
    let columns = columns_asked(&[area()]);

    for (&(x, y), &[ground, iced]) in &columns {
        assert!(
            iced <= ground,
            "column ({x}, {y}) rose from {ground} to {iced}"
        );
    }
}

#[test]
fn a_sample_of_the_worn_ground_is_what_its_chunk_holds() {
    let columns = columns_asked(&[area()]);
    let sampler = Runtime::new(Arc::new(Pack::parse(PACK).expect("a valid pack")), 6, SIZE);

    for (&(x, y), &[_, iced]) in &columns {
        let sampled = sampler
            .sample("iced", [x as f32 + 0.5, y as f32 + 0.5])
            .expect("a sample");

        assert_eq!(sampled.to_bits(), iced.to_bits(), "column ({x}, {y})");
    }
}
