//! G4's test pack (`tests/fixtures/tiled_caves.world.ron`): a 2D cave world over 4 by 3 biome
//! regions of a painted map, each filled with its biome's painted tiles laid as Wang tiles, with a
//! pixel scene stamped at its place. Every region is passable from each of its entries to every
//! exit, by a path search here; marker colours in the tiles and the scene become points, with ids
//! that do not depend on the order chunks come in; and each biome takes its own tiles.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use wave_forge::stages::{Pack, Painting, Runtime};
use wave_forge::{ChunkCoord, FocusPoint};

const SIZE: [u32; 2] = [8, 8];
/// Columns along a biome region's side.
const REGION: i64 = 32;
const REGIONS: [i64; 2] = [4, 3];
const TILE: u32 = 8;
const FUNGAL: [u8; 4] = [60, 140, 60, 255];
const ICE: [u8; 4] = [150, 200, 230, 255];
const ROCK: [u8; 4] = [0, 0, 0, 255];
const AIR: [u8; 4] = [255, 255, 255, 255];
const ICE_WALL: [u8; 4] = [90, 160, 255, 255];
const BAT: [u8; 4] = [220, 30, 30, 255];
const CRYSTAL: [u8; 4] = [30, 220, 220, 255];
const NONE: [u8; 4] = [255, 0, 255, 255];
const ALTAR: [u8; 4] = [240, 200, 40, 255];
/// Where the temple's first pixel lies, as the pack places it.
const TEMPLE_AT: (i64, i64) = (38, 40);
const STAGES: [&str; 5] = ["world", "passable", "bats", "crystals", "altars"];

type Column = (i64, i64);

/// The biomes, a row of the map at a time from its first.
fn map() -> Painting {
    Painting {
        width: 4,
        height: 3,
        pixels: vec![
            FUNGAL, ICE, FUNGAL, FUNGAL, //
            ICE, FUNGAL, ICE, FUNGAL, //
            FUNGAL, FUNGAL, ICE, ICE,
        ],
    }
}

/// A sheet of tiles of 8 pixels a side, 16 slots in each of two variants: walls of `wall` around
/// a room of air, each edge of the second colour opened in its middle into the room, and the
/// second variant's room holding `marker`.
fn tiles(wall: [u8; 4], marker: [u8; 4]) -> Painting {
    let side = 4 * TILE;
    let (width, height) = (side, 2 * side);
    let mut pixels = vec![wall; (width * height) as usize];
    for variant in 0..2 {
        for slot in 0..16_u32 {
            let open = |bit: u32| slot >> bit & 1 == 1;
            for py in 0..TILE {
                for px in 0..TILE {
                    let room = (2..6).contains(&px) && (2..6).contains(&py);
                    let middle_x = (3..5).contains(&px);
                    let middle_y = (3..5).contains(&py);
                    let door = (middle_x && py < 2 && open(0))
                        || (middle_y && px >= 6 && open(1))
                        || (middle_x && py >= 6 && open(2))
                        || (middle_y && px < 2 && open(3));
                    let colour = if variant == 1 && (px, py) == (3, 3) {
                        marker
                    } else if room || door {
                        AIR
                    } else {
                        continue;
                    };
                    let x = slot % 4 * TILE + px;
                    let y = variant * side + slot / 4 * TILE + py;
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

/// The temple, 10 by 8 pixels: rock walls round a hall of air with an altar, a door in its top
/// wall, and its corners left to what lies beneath.
fn temple() -> Painting {
    let (width, height) = (10_u32, 8_u32);
    let mut pixels = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let corner = (x == 0 || x == width - 1) && (y == 0 || y == height - 1);
            let wall = x == 0 || x == width - 1 || y == 0 || y == height - 1;
            let door = y == 0 && (4..6).contains(&x);
            pixels.push(match () {
                () if corner => NONE,
                () if (x, y) == (5, 4) => ALTAR,
                () if wall && !door => ROCK,
                () => AIR,
            });
        }
    }
    Painting {
        width,
        height,
        pixels,
    }
}

fn pack() -> Arc<Pack> {
    let text = std::fs::read_to_string(format!(
        "{}/tests/fixtures/tiled_caves.world.ron",
        env!("CARGO_MANIFEST_DIR")
    ))
    .expect("the pack");
    Arc::new(Pack::parse(&text).expect("a valid pack"))
}

fn runtime() -> Runtime {
    let mut runtime = Runtime::new(pack(), 5, SIZE);
    for (name, painting) in [
        ("map", map()),
        ("fungal tiles", tiles(ROCK, BAT)),
        ("ice tiles", tiles(ICE_WALL, CRYSTAL)),
        ("temple", temple()),
    ] {
        runtime.give_painting(name, painting).expect("a painting");
    }
    runtime
}

/// Every chunk of the world, row by row.
fn world() -> Vec<ChunkCoord> {
    let [width, height] = REGIONS.map(|regions| (regions * REGION / i64::from(SIZE[0])) as i32);
    (0..height)
        .flat_map(|y| (0..width).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect()
}

/// The world generated whole.
fn generated() -> Runtime {
    let mut runtime = runtime();
    runtime.request_bound(&STAGES).expect("a bounded world");
    runtime.run_until_idle().expect("the world generates");
    runtime
}

fn column_of(chunk: ChunkCoord, x: u32, y: u32) -> Column {
    (
        i64::from(chunk.x) * i64::from(SIZE[0]) + i64::from(x),
        i64::from(chunk.y) * i64::from(SIZE[1]) + i64::from(y),
    )
}

fn region_of((x, y): Column) -> Column {
    (x.div_euclid(REGION), y.div_euclid(REGION))
}

/// A categories stage's category at every column of the world, by name.
fn categories(runtime: &Runtime, stage: &str) -> BTreeMap<Column, String> {
    let pack = pack();
    let names = pack.kind(stage).expect("a stage").categories();
    let mut out = BTreeMap::new();
    for chunk in world() {
        let categories = runtime.categories(stage, chunk).expect("generated");
        for y in 0..SIZE[1] {
            for x in 0..SIZE[0] {
                let name = names[usize::from(categories.get(x, y))];
                out.insert(column_of(chunk, x, y), name.to_owned());
            }
        }
    }
    out
}

/// The passable columns of the world.
fn passable(runtime: &Runtime) -> BTreeSet<Column> {
    let mut out = BTreeSet::new();
    for chunk in world() {
        let field = runtime.field("passable", chunk).expect("generated");
        for y in 0..SIZE[1] {
            for x in 0..SIZE[0] {
                if field.get(x, y) > 0.5 {
                    out.insert(column_of(chunk, x, y));
                }
            }
        }
    }
    out
}

/// The columns of `within` a path, edge to edge through `within`, reaches from `start`.
fn reached(start: Column, within: &BTreeSet<Column>) -> BTreeSet<Column> {
    let mut seen = BTreeSet::from([start]);
    let mut queue = VecDeque::from([start]);
    while let Some((x, y)) = queue.pop_front() {
        for next in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] {
            if within.contains(&next) && seen.insert(next) {
                queue.push_back(next);
            }
        }
    }
    seen
}

/// The points of a Scatter stage, by their ids, at their columns.
fn points(runtime: &Runtime, stage: &str) -> BTreeMap<String, Column> {
    let mut out = BTreeMap::new();
    for chunk in world() {
        for point in runtime.points(stage, chunk).expect("generated") {
            let column = (
                point.position[0].floor() as i64,
                point.position[1].floor() as i64,
            );
            out.insert(format!("{:?}", point.id), column);
        }
    }
    out
}

#[test]
fn every_biome_region_is_passable_from_each_of_its_entries_to_every_exit() {
    let runtime = generated();
    let passable = passable(&runtime);

    for ry in 0..REGIONS[1] {
        for rx in 0..REGIONS[0] {
            let region = (rx, ry);
            let within: BTreeSet<Column> = passable
                .iter()
                .copied()
                .filter(|&c| region_of(c) == region)
                .collect();
            // An entry or exit: a passable column on the region's edge whose neighbour across the
            // edge, in another region, is passable too.
            let doors: Vec<Column> = within
                .iter()
                .copied()
                .filter(|&(x, y)| {
                    [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
                        .iter()
                        .any(|&next| region_of(next) != region && passable.contains(&next))
                })
                .collect();
            let neighbours: BTreeSet<Column> = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                .iter()
                .map(|(dx, dy)| (rx + dx, ry + dy))
                .filter(|(x, y)| (0..REGIONS[0]).contains(x) && (0..REGIONS[1]).contains(y))
                .collect();
            let opened: BTreeSet<Column> = doors
                .iter()
                .flat_map(|&(x, y)| [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)])
                .filter(|&next| region_of(next) != region && passable.contains(&next))
                .map(region_of)
                .collect();

            assert_eq!(opened, neighbours, "the regions {region:?} opens into");
            let from_first = reached(doors[0], &within);
            for door in &doors {
                assert!(from_first.contains(door), "region {region:?}: {door:?}");
            }
        }
    }
}

#[test]
fn each_marker_in_the_tiles_becomes_one_point_on_its_column() {
    let runtime = generated();
    let world = categories(&runtime, "world");

    for (stage, marker) in [("bats", "bat"), ("crystals", "crystal")] {
        let markers: BTreeSet<Column> = world
            .iter()
            .filter(|(_, category)| *category == marker)
            .map(|(&column, _)| column)
            .collect();
        let mut points: Vec<Column> = points(&runtime, stage).into_values().collect();
        points.sort_unstable();

        assert!(markers.len() > 5, "{} {marker}s", markers.len());
        assert_eq!(points, markers.into_iter().collect::<Vec<_>>(), "{stage}");
    }
}

#[test]
fn the_points_ids_are_the_same_whatever_order_the_chunks_come_in() {
    let whole = generated();
    let mut piecemeal = runtime();
    for chunk in world().into_iter().rev() {
        piecemeal
            .request(&[FocusPoint::new(chunk, 0)], &STAGES)
            .expect("the stages");
        piecemeal.run_until_idle().expect("the stages run");
        for stage in ["bats", "crystals", "altars"] {
            let held = piecemeal.points(stage, chunk).expect("generated");
            let first = whole.points(stage, chunk).expect("generated");
            assert_eq!(held, first, "{stage} in {chunk:?}");
        }
    }
}

#[test]
fn each_biome_takes_its_own_tiles() {
    let runtime = generated();
    let biomes = categories(&runtime, "biome");
    let caves = categories(&runtime, "caves");

    for (column, category) in &caves {
        match category.as_str() {
            "rock" | "bat" => assert_eq!(biomes[column], "fungal", "{column:?}"),
            "ice" | "crystal" => assert_eq!(biomes[column], "ice", "{column:?}"),
            _ => {}
        }
    }
}

#[test]
fn the_pixel_scene_is_stamped_at_its_place_and_its_altar_becomes_a_point() {
    let runtime = generated();
    let world = categories(&runtime, "world");
    let caves = categories(&runtime, "caves");
    let scene = temple();
    let named = |colour: [u8; 4]| match colour {
        ROCK => "rock",
        AIR => "air",
        ALTAR => "altar",
        _ => unreachable!("the temple's colours"),
    };

    for y in 0..scene.height {
        for x in 0..scene.width {
            let column = (TEMPLE_AT.0 + i64::from(x), TEMPLE_AT.1 + i64::from(y));
            let pixel = scene.pixels[(y * scene.width + x) as usize];
            let beneath = match caves[&column].as_str() {
                "bat" | "crystal" => caves[&column].as_str(),
                "rock" => "rock",
                "ice" => "ice",
                _ => "air",
            };
            let expected = if pixel == NONE { beneath } else { named(pixel) };
            assert_eq!(world[&column], expected, "{column:?}");
        }
    }
    let altars: Vec<Column> = points(&runtime, "altars").into_values().collect();
    assert_eq!(altars, vec![(TEMPLE_AT.0 + 5, TEMPLE_AT.1 + 4)]);
}
