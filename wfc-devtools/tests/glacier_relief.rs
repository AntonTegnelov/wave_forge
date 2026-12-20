//! A range worn by ice, seen and measured: a pre-glacial range of noise cut by Erode's gullies, then
//! worn by a Glacier stage, drawn as shaded relief at each step into `target/tmp`, with five
//! measures of its relief that set a glaciated range such as Sarek (Copernicus GLO-30) apart, over
//! one window of 7.68 km. `SNOWLINE` and `DEPTH` (metres) and `EPOCHS` set the Glacier; `REFERENCE`, a file of
//! little-endian f32 heights in metres 256 by 256, is measured beside it.

use std::sync::Arc;
use wave_forge::stages::{Pack, Runtime};
use wave_forge::{ChunkCoord, FocusPoint};

const SIZE: [u32; 2] = [8, 8];
/// Chunks along the window's side: 32 of 8 columns of 30 m, 7.68 km.
const CHUNKS: i32 = 32;
const METRES: f32 = 30.0;

fn pack(snowline_m: f32, depth_m: f32) -> String {
    format!(
        r#"(
    version: 1,
    noises: {{
        "range": (noise_type: SimplexSmooth, seed: 5, frequency: 0.003, fractal_octaves: 5, fractal_gain: 0.45),
    }},
    stages: [
        (name: "uplift", kind: Field(Mul(Add(FastNoise("range"), Constant(1.0)), Constant(35.0)))),
        (name: "fluvial", kind: Erode(input: "uplift", spacing: 40.0, octaves: 3, depth: 4.0, slope: 0.4, smooth: 4)),
        (name: "glacial", kind: Glacier(height: "fluvial", region: 32, metres: {METRES}, snowline: {snowline}, depth: {depth}, epochs: {epochs}, fade: 1)),
    ],
)"#,
        snowline = snowline_m / METRES,
        epochs = std::env::var("EPOCHS").unwrap_or_else(|_| "16".to_owned()),
        depth = depth_m / METRES,
    )
}

/// The window's heights, in metres, of each stage named, x fastest.
fn heights(pack_text: &str, stages: &[&str]) -> Vec<Vec<f32>> {
    let pack = Pack::parse(pack_text).expect("a valid pack");
    let mut runtime = Runtime::new(Arc::new(pack), 3, SIZE);
    let chunks: Vec<ChunkCoord> = (0..CHUNKS)
        .flat_map(|y| (0..CHUNKS).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect();
    let focus: Vec<FocusPoint> = chunks.iter().map(|&c| FocusPoint::new(c, 0)).collect();
    runtime.request(&focus, stages).expect("the stages");
    runtime.run_until_idle().expect("the stages run");
    let side = (CHUNKS as u32 * SIZE[0]) as usize;
    stages
        .iter()
        .map(|stage| {
            let mut out = vec![0.0f32; side * side];
            for &chunk in &chunks {
                let field = runtime.field(stage, chunk).expect(stage);
                for y in 0..SIZE[1] {
                    for x in 0..SIZE[0] {
                        let column = (chunk.y as usize * SIZE[1] as usize + y as usize) * side
                            + chunk.x as usize * SIZE[0] as usize
                            + x as usize;
                        out[column] = field.get(x, y) * METRES;
                    }
                }
            }
            out
        })
        .collect()
}

/// The measures #534 gives for Sarek: median slope in degrees, the shares under 5° and over 35°,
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
    let snowline: f32 = std::env::var("SNOWLINE").map_or(1_000.0, |v| v.parse().expect("metres"));
    let depth: f32 = std::env::var("DEPTH").map_or(600.0, |v| v.parse().expect("metres"));
    let side = (CHUNKS as u32 * SIZE[0]) as usize;

    let started = std::time::Instant::now();
    let fields = heights(&pack(snowline, depth), &["uplift", "fluvial", "glacial"]);
    eprintln!(
        "glacier_relief: generated in {:.1} s",
        started.elapsed().as_secs_f32()
    );

    if let Ok(reference) = std::env::var("REFERENCE") {
        let bytes = std::fs::read(&reference).expect("the reference's heights");
        let field: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let [slope, gentle, steep, local, hypsometry] = measures(&field, side);
        eprintln!(
            "glacier_relief: reference: median slope {slope:.1}°, under 5° {gentle:.2}, over 35° \
             {steep:.2}, local relief {local:.0} m, hypsometric integral {hypsometry:.2}"
        );
    }
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    for (name, field) in ["uplift", "fluvial", "glacial"].iter().zip(&fields) {
        let [slope, gentle, steep, local, hypsometry] = measures(field, side);
        eprintln!(
            "glacier_relief: {name}: median slope {slope:.1}°, under 5° {gentle:.2}, over 35° \
             {steep:.2}, local relief {local:.0} m, hypsometric integral {hypsometry:.2}"
        );
        let path = dir.join(format!("glacier_{name}.png"));
        shade(field, side).save(&path).expect("the picture");
        eprintln!("glacier_relief: {}", path.display());
    }
}
