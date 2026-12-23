//! A range worn by ice, seen and measured: ground raised while rivers wore it (an Uplift stage),
//! evened, worn by valley glaciers, then roughened, shed and gullied, drawn as shaded
//! relief at each step into `target/tmp`, with five measures of its relief that set a glaciated range
//! such as Sarek (Copernicus GLO-30) apart, over the middle 7.68 km of a region of 15.36 km.
//! `REFERENCE`, a file of little-endian f32 heights in metres 256 by 256, is measured and drawn
//! beside it; `PACK`, a pack file with the same stages, is drawn in place of the test's own.

use std::sync::Arc;
use wave_forge::stages::{Pack, Runtime};
use wave_forge::{ChunkCoord, FocusPoint};

const SIZE: [u32; 2] = [8, 8];
/// Chunks along the window's side, 32 of 8 columns of 30 m, 7.68 km, and the window's first chunk
/// along each axis in the region of 64.
const CHUNKS: i32 = 32;
const FIRST: i32 = 16;
const METRES: f32 = 30.0;

/// A range about 1 100 m high over a region of 512 columns of 30 m, its rise falling to nothing at
/// the region's edge.
const PACK: &str = r#"(
    version: 1,
    noises: {
        "range": (noise_type: SimplexSmooth, seed: 5, frequency: 0.008, fractal_octaves: 5),
        "rock": (noise_type: SimplexSmooth, seed: 15, frequency: 0.012, fractal_octaves: 3),
        "ground": (noise_type: SimplexSmooth, seed: 9, frequency: 0.04, fractal_octaves: 4),
    },
    stages: [
        (name: "rise", kind: Field(Mul(
            Smoothstep(0.0, 60.0, Min(Min(X, Sub(Constant(512.0), X)), Min(Y, Sub(Constant(512.0), Y)))),
            Add(Constant(31.0), Mul(FastNoise("range"), Constant(34.0))),
        ))),
        (name: "softness", kind: Field(Curve(FastNoise("rock"), [(-0.5, 0.33), (0.0, 1.0), (0.5, 3.0)]))),
        (name: "drained", kind: Uplift(height: "rise", region: 64, wear: 4.0, source: 400.0, softness: Some("softness"))),
        (name: "evened", kind: Blur(input: "drained", radius: 3)),
        (name: "iced", kind: Glacier(height: "evened", region: 64, metres: 30.0, snowline: 18.0, depth: 4.0, width: 58.0)),
        (name: "roughened", kind: Field(Add(Input("iced"), Mul(FastNoise("ground"), Constant(0.35))))),
        (name: "shed", kind: Talus(height: "roughened", region: 64, slope: 0.65, passes: 60)),
        (name: "gullied", kind: Erode(input: "shed", spacing: 12.0, octaves: 3, depth: 0.4, slope: 0.55, smooth: 2)),
    ],
)"#;
const STAGES: [&str; 7] = [
    "rise",
    "drained",
    "evened",
    "iced",
    "roughened",
    "shed",
    "gullied",
];

/// The window's heights, in metres, of each stage named, x fastest, printing how long each took from
/// the one before it.
fn heights(pack_text: &str, stages: &[&str]) -> Vec<Vec<f32>> {
    let pack = Pack::parse(pack_text).expect("a valid pack");
    let mut runtime = Runtime::new(Arc::new(pack), 3, SIZE);
    let chunks: Vec<ChunkCoord> = (0..CHUNKS)
        .flat_map(|y| (0..CHUNKS).map(move |x| ChunkCoord::new(FIRST + x, FIRST + y, 0)))
        .collect();
    let focus: Vec<FocusPoint> = chunks.iter().map(|&c| FocusPoint::new(c, 0)).collect();
    for (count, stage) in stages.iter().enumerate() {
        let started = std::time::Instant::now();
        runtime
            .request(&focus, &stages[..=count])
            .expect("the stages");
        runtime.run_until_idle().expect("the stages run");
        let seconds = started.elapsed().as_secs_f32();
        eprintln!("glacier_relief: {stage} in {seconds:.1} s");
    }
    let side = (CHUNKS as u32 * SIZE[0]) as usize;
    stages
        .iter()
        .map(|stage| {
            let mut out = vec![0.0f32; side * side];
            for &chunk in &chunks {
                let field = runtime.field(stage, chunk).expect(stage);
                for y in 0..SIZE[1] {
                    for x in 0..SIZE[0] {
                        let column = ((chunk.y - FIRST) as usize * SIZE[1] as usize + y as usize)
                            * side
                            + (chunk.x - FIRST) as usize * SIZE[0] as usize
                            + x as usize;
                        out[column] = field.get(x, y) * METRES;
                    }
                }
            }
            out
        })
        .collect()
}

/// Five measures of relief: median slope in degrees, the shares under 5° and over 35°,
/// the median of highest less lowest within 500 m, and the hypsometric integral.
fn measures(height: &[f32], side: usize) -> [f32; 5] {
    let at = |x: usize, y: usize| height[y * side + x];
    let mut slopes = Vec::new();
    let mut local = Vec::new();
    for y in 1..side - 1 {
        for x in 1..side - 1 {
            let gx = (at(x + 1, y) - at(x - 1, y)) / (2.0 * METRES);
            let gy = (at(x, y + 1) - at(x, y - 1)) / (2.0 * METRES);
            slopes.push(libm::atanf((gx * gx + gy * gy).sqrt()).to_degrees());
        }
    }
    let reach = (250.0 / METRES).round() as usize;
    for y in (reach..side - reach).step_by(4) {
        for x in (reach..side - reach).step_by(4) {
            let (mut low, mut high) = (f32::MAX, f32::MIN);
            for j in y - reach..=y + reach {
                for i in x - reach..=x + reach {
                    low = low.min(at(i, j));
                    high = high.max(at(i, j));
                }
            }
            local.push(high - low);
        }
    }
    let median = |v: &mut Vec<f32>| {
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    };
    let gentle = slopes.iter().filter(|&&s| s < 5.0).count() as f32 / slopes.len() as f32;
    let steep = slopes.iter().filter(|&&s| s > 35.0).count() as f32 / slopes.len() as f32;
    let (low, high) = height
        .iter()
        .fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
    let mean = height.iter().sum::<f32>() / height.len() as f32;
    [
        median(&mut slopes),
        gentle,
        steep,
        median(&mut local),
        (mean - low) / (high - low),
    ]
}

/// Shaded relief of `height`, lit from the north-west at 45°, as grey pixels.
fn shade(height: &[f32], side: usize) -> image::GrayImage {
    let at = |x: usize, y: usize| height[y.min(side - 1) * side + x.min(side - 1)];
    image::GrayImage::from_fn(side as u32, side as u32, |x, y| {
        let (x, y) = (x as usize, y as usize);
        let gx = (at(x + 1, y) - at(x.saturating_sub(1), y)) / (2.0 * METRES);
        let gy = (at(x, y + 1) - at(x, y.saturating_sub(1))) / (2.0 * METRES);
        let normal = [-gx, -gy, 1.0];
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + 1.0).sqrt();
        let light = [-0.5f32, -0.5, 0.707];
        let lit = (normal[0] * light[0] + normal[1] * light[1] + normal[2] * light[2]) / length;
        image::Luma([(lit.clamp(0.0, 1.0) * 255.0) as u8])
    })
}

#[test]
#[ignore = "draws and measures; run with --ignored --nocapture in release"]
fn a_range_worn_by_ice() {
    let side = (CHUNKS as u32 * SIZE[0]) as usize;

    let pack = std::env::var("PACK").map_or_else(
        |_| PACK.to_owned(),
        |path| std::fs::read_to_string(path).expect("the pack"),
    );
    let fields = heights(&pack, &STAGES);

    if let Ok(reference) = std::env::var("REFERENCE") {
        let bytes = std::fs::read(&reference).expect("the reference's heights");
        let field: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        show("reference", &field, side);
    }
    for (name, field) in STAGES.iter().zip(&fields) {
        show(name, field, side);
    }
}

/// Prints the measures of `height` and draws it.
fn show(name: &str, height: &[f32], side: usize) {
    let [slope, gentle, steep, local, hypsometry] = measures(height, side);
    eprintln!(
        "glacier_relief: {name}: median slope {slope:.1}°, under 5° {gentle:.2}, over 35° \
         {steep:.2}, local relief {local:.0} m, hypsometric integral {hypsometry:.2}"
    );
    let path =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("glacier_{name}.png"));
    shade(height, side).save(&path).expect("the picture");
}
