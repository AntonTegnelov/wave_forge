//! A Field's wide `Max`: terms that cannot win over a chunk or an atlas tile are skipped, and every
//! value stays bit for bit what the whole expression gives.
//!
//! The same expression is read once with `X` and `Y`, whose bounds over an area are known, and once
//! with `Input`s of fields holding `X` and `Y`, whose bounds are not, so nothing of it is skipped:
//! the two must agree in every column, of chunks and of atlases. The last test times the wide `Max`
//! that docs/research/measurements.md records.

use std::sync::Arc;
use std::time::Instant;
use wave_forge::stages::{Pack, Runtime};
use wave_forge::{ChunkCoord, FocusPoint};

const SIZE: [u32; 2] = [8, 8];

/// `Max` of `terms` as a balanced tree, which a pack's parser reads at any width.
fn max_of(terms: &[String]) -> String {
    if let [term] = terms {
        return term.clone();
    }
    let (low, high) = terms.split_at(terms.len() / 2);
    format!("Max({}, {})", max_of(low), max_of(high))
}

/// Ridges along x every 40 cells, then terms of every kind of node bounds are known for, and some
/// that tie at zeros of both signs, over the position read as `x` and `y`.
fn terms(x: &str, y: &str) -> Vec<String> {
    let mut terms: Vec<String> = (0..64)
        .map(|k| {
            format!(
                "Sub(Constant(100.0), Abs(Sub({x}, Constant({}.0))))",
                k * 40
            )
        })
        .collect();
    for k in 0..16 {
        let k = k as f32;
        terms.push(format!(
            "Add(Mul(Floor(Remap({x}, (0.0, 64.0), (0.0, {k}.5))), Constant(-3.0)), Clamp(Sub({y}, Constant({}.0)), -20.0, 20.0))",
            k * 50.0
        ));
        terms.push(format!(
            "Min(Mul({x}, Constant({}.25)), Select(when: Less({y}, Constant({}.0)), then: Constant(-0.0), otherwise: Sin({x})))",
            k - 8.0,
            k * 10.0 - 80.0
        ));
    }
    terms.push(format!("Mul({x}, Constant(0.0))"));
    terms.push("Constant(-0.0)".to_owned());
    terms.push(
        "Sub(Mul(Noise(frequency: 0.05, octaves: 2), Constant(40.0)), Constant(200.0))".to_owned(),
    );
    terms
}

fn pack(x: &str, y: &str) -> Arc<Pack> {
    let text = format!(
        r#"(
    version: 1,
    stages: [
        (name: "x", kind: Field(X)),
        (name: "y", kind: Field(Y)),
        (name: "ridges", kind: Field({})),
    ],
)"#,
        max_of(&terms(x, y))
    );
    Arc::new(Pack::parse(&text).expect("a valid pack"))
}

/// Every column of `ridges` within 4 chunks of a chunk far from the origin.
fn chunked(pack: Arc<Pack>) -> Vec<u32> {
    let mut runtime = Runtime::new(pack, 6, SIZE);
    let centre = ChunkCoord::new(20, -3, 0);
    runtime
        .request(&[FocusPoint::new(centre, 4)], &["ridges"])
        .expect("a stage");
    runtime.run_until_idle().expect("the stages run");
    let mut out = Vec::new();
    for cy in -4..=4 {
        for cx in -4..=4 {
            let chunk = ChunkCoord::new(centre.x + cx, centre.y + cy, 0);
            let field = runtime.field("ridges", chunk).expect("a generated chunk");
            out.extend(field.values.iter().map(|v| v.to_bits()));
        }
    }
    out
}

fn atlas(pack: Arc<Pack>, min: [i64; 2], size: [u32; 2]) -> Vec<u32> {
    Runtime::new(pack, 6, SIZE)
        .atlas("ridges", min, size)
        .expect("an atlas")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn chunks_hold_what_the_whole_expression_gives() {
    let known = chunked(pack("X", "Y"));

    let whole = chunked(pack(r#"Input("x")"#, r#"Input("y")"#));

    assert_eq!(known, whole);
}

#[test]
fn an_atlas_holds_what_the_whole_expression_gives() {
    let (min, size) = ([-37, 115], [181, 70]);

    let known = atlas(pack("X", "Y"), min, size);

    assert_eq!(
        known,
        atlas(pack(r#"Input("x")"#, r#"Input("y")"#), min, size)
    );
}

#[test]
#[ignore = "a measurement: run in release with --ignored --nocapture"]
fn time_an_atlas_of_a_wide_max() {
    let ridges: Vec<String> = (0..64)
        .map(|k| format!("Sub(Constant(100.0), Abs(Sub(X, Constant({}.0))))", k * 40))
        .collect();
    let text = format!(
        "(version: 1, stages: [(name: \"ridges\", kind: Field({}))])",
        max_of(&ridges)
    );
    let runtime = Runtime::new(Arc::new(Pack::parse(&text).expect("a valid pack")), 6, SIZE);

    let mut times = Vec::new();
    for _ in 0..5 {
        let started = Instant::now();
        runtime
            .atlas("ridges", [0, 0], [256, 256])
            .expect("an atlas");
        times.push(started.elapsed().as_secs_f64() * 1000.0);
    }

    times.sort_by(f64::total_cmp);
    eprintln!(
        "an atlas of 256 by 256 columns of a Max of 64 terms: median {:.1} ms, {times:.1?}",
        times[2]
    );
}
