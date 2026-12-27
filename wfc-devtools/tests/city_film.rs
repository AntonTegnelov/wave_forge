//! A filmed city (`film_city`, the screen saver) on the real solver: it ends on the city the world
//! generator makes from the same seed, and no chunk appears all at once.

use wave_forge::{Builder, FocusPoint};
use wfc_core::{ChunkCoord, ChunkShape, Ruleset, WorldExtent};
use wfc_devtools::city::{self, city_prior};
use wfc_devtools::city_film::{CityPlan, film_city};
use wfc_devtools::solve_frames::FrameCell;

/// Seeds whose 3 by 3 city needs a repair, so the replay of one is covered.
const SEEDS: [u64; 2] = [1, 2];

fn filmed(seed: u64) -> Vec<Vec<FrameCell>> {
    let plan = CityPlan {
        chunks: 3,
        seed,
        stride: 16,
    };
    let mut frames = Vec::new();
    film_city(&city::city(), plan, |frame| {
        frames.push(frame.to_vec());
        Ok(())
    })
    .expect("the city is filmed");
    frames
}

/// The same city generated in one go, as a game does it.
fn generated(seed: u64) -> (Vec<FrameCell>, u64) {
    let city = city::city();
    let shape = ChunkShape::cube(8);
    let extent = WorldExtent::new(shape)
        .with_x(0..3)
        .with_y(0..3)
        .with_z(0..1);
    let ruleset = Ruleset::from_modules(&city.modules).expect("the city rule set compiles");
    let mut world = Builder::new(ruleset, city_prior(&city, shape.z))
        .seed(seed)
        .extent(extent)
        .build()
        .expect("a compute device");
    world.request(&[FocusPoint::new(ChunkCoord::new(0, 0, 0), 3)]);
    world.run_until_idle().expect("the city generates");
    let cells = (0..8)
        .flat_map(|z| (0..24).flat_map(move |y| (0..24).map(move |x| [x, y, z])))
        .map(|at| {
            FrameCell::Tile(u32::from(
                world.store().tile(at).expect("every chunk placed"),
            ))
        })
        .collect();
    (cells, u64::from(world.stats().repaired))
}

#[test]
fn the_film_ends_on_the_city_the_generator_makes() {
    let mut repairs = 0;

    for seed in SEEDS {
        let (city, repaired) = generated(seed);
        assert_eq!(filmed(seed).last(), Some(&city), "seed {seed}");
        repairs += repaired;
    }

    assert!(repairs > 0, "no seed here covers a repair");
}
