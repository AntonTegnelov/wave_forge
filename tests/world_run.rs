//! A whole finite world as one run (docs/product/user-stories.md, M1): every chunk of the bound
//! written to a store as it is done, with the runtime holding only what one chunk reads, and a run
//! stopped part way and resumed writing the same bytes as one that went at once.

use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use wave_forge::stages::{
    Edit, Edits, Pack, Painting, RunProgress, Runtime, StageError, StageWorker,
};
use wave_forge::{ChunkCoord, FrozenStore, StoreError};

const PACK: &str = r#"(
    version: 1,
    bound: Some(Rect(min: (0.0, 0.0), max: (47.0, 39.0))),
    stages: [
        (name: "height", kind: Field(Mul(Noise(frequency: 0.05, octaves: 3), Constant(12.0)))),
        (name: "surface", kind: Rules(rules: [
            (category: "rock", when: [Greater(Input("height"), Constant(8.0))]),
        ], otherwise: "grass")),
        (name: "shrines", kind: Locations(height: "height", region: 3, kinds: [
            (name: "shrine", quota: 1, tries: 40),
        ])),
        (name: "ground", kind: Flatten(height: "height", sites: "shrines", blend: 3)),
        (name: "trees", kind: Scatter(kind: "tree", height: "ground", spacing: 3, apart: 2,
            avoid: Some(("shrines", 1)))),
    ],
)"#;

const TARGETS: [&str; 3] = ["ground", "surface", "trees"];
const SIZE: [u32; 2] = [8, 8];
/// How long a played world may take over anything here before a test gives up on it.
const PATIENCE: Duration = Duration::from_secs(10);

/// A store in memory, by layer and chunk, counting the chunks it has been asked to give back.
#[derive(Clone, Default)]
struct Memory(BTreeMap<(String, (i32, i32)), Vec<u8>>, usize);

impl FrozenStore for Memory {
    fn keep(&mut self, layer: &str, chunk: ChunkCoord, bytes: Vec<u8>) -> Result<(), StoreError> {
        self.0.insert((layer.to_owned(), (chunk.x, chunk.y)), bytes);
        Ok(())
    }

    fn fetch(&mut self, layer: &str, chunk: ChunkCoord) -> Result<Option<Vec<u8>>, StoreError> {
        self.1 += 1;
        Ok(self.0.get(&(layer.to_owned(), (chunk.x, chunk.y))).cloned())
    }

    fn holds(&mut self, layer: &str, chunk: ChunkCoord) -> Result<bool, StoreError> {
        Ok(self.0.contains_key(&(layer.to_owned(), (chunk.x, chunk.y))))
    }
}

fn runtime(text: &str) -> Runtime {
    Runtime::new(Arc::new(Pack::parse(text).expect("a valid pack")), 17, SIZE)
}

/// Runs the pack over `bound` to the end, and gives its last progress and the most products the
/// runtime held at once.
fn run(bound: &str) -> (RunProgress, usize, usize) {
    let text = PACK.replace("Rect(min: (0.0, 0.0), max: (47.0, 39.0))", bound);
    let mut store = Memory::default();
    let mut most = 0;
    let mut done = 0;
    let end = runtime(&text)
        .run_world(&TARGETS, &mut store, |progress| {
            // One chunk more after each chunk, and none more while a block generates.
            assert!(progress.done == done || progress.done == done + 1);
            done = progress.done;
            most = most.max(progress.held);
            ControlFlow::Continue(())
        })
        .expect("a bounded pack");
    // A chunk's targets are kept together, in one entry.
    assert_eq!(store.0.len(), end.total);
    (end, most, store.0.len())
}

#[test]
fn a_run_writes_every_target_of_every_chunk_holding_what_a_chunk_reads_whatever_the_worlds_size() {
    let (small, small_most, _) = run("Rect(min: (0.0, 0.0), max: (47.0, 39.0))");
    let (large, large_most, _) = run("Rect(min: (0.0, 0.0), max: (95.0, 79.0))");

    // 48 by 40 cells, 6 by 5 chunks; and 12 by 10.
    assert_eq!((small.done, small.total, small.skipped), (30, 30, 0));
    assert_eq!((large.done, large.total), (120, 120));
    // Four times the chunks, and no more held at once than a chunk's reads need.
    assert!(
        large_most <= small_most + small_most / 10,
        "held up to {small_most} products for 30 chunks and {large_most} for 120"
    );
}

#[test]
fn a_run_stopped_and_resumed_writes_the_same_bytes_as_one_at_once() {
    let mut at_once = Memory::default();
    runtime(PACK)
        .run_world(&TARGETS, &mut at_once, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");

    let mut pieces = Memory::default();
    let stopped = runtime(PACK)
        .run_world(&TARGETS, &mut pieces, |progress| {
            if progress.done == 11 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .expect("a bounded pack");
    // A fresh runtime, as after a crash, picks up from the store.
    let resumed = runtime(PACK)
        .run_world(&TARGETS, &mut pieces, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");

    assert_eq!((stopped.done, stopped.total), (11, 30));
    assert_eq!((resumed.done, resumed.skipped), (30, 11));
    assert_eq!(pieces.0, at_once.0);
}

#[test]
fn a_run_on_several_threads_writes_the_same_bytes_as_one_on_one_thread() {
    let mut one = Memory::default();
    runtime(PACK)
        .run_world(&TARGETS, &mut one, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");
    let mut several = Memory::default();

    runtime(PACK)
        .with_threads(std::num::NonZeroUsize::new(4).expect("four"))
        .run_world(&TARGETS, &mut several, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");

    assert_eq!(several.0, one.0);
}

// A finished continent's store is gigabytes, and reading it back once for every target only to
// skip it made resuming a done run take most of the time the run did.
#[test]
fn a_resumed_run_reads_what_the_store_holds_once_a_chunk() {
    let mut store = Memory::default();
    runtime(PACK)
        .run_world(&TARGETS, &mut store, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");
    store.1 = 0;

    let resumed = runtime(PACK)
        .run_world(&TARGETS, &mut store, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");

    assert_eq!((resumed.done, resumed.skipped), (30, 30));
    assert_eq!(store.1, 30);
}

#[test]
fn a_run_with_another_target_reads_each_chunks_entry_once() {
    let mut store = Memory::default();
    runtime(PACK)
        .run_world(&["ground", "surface"], &mut store, |_| {
            ControlFlow::Continue(())
        })
        .expect("a bounded pack");
    store.1 = 0;

    runtime(PACK)
        .run_world(&["ground", "trees"], &mut store, |_| {
            ControlFlow::Continue(())
        })
        .expect("a bounded pack");

    assert_eq!(store.1, 30);
}

#[test]
fn a_run_with_another_target_adds_it_to_every_chunk_and_keeps_the_rest() {
    let mut store = Memory::default();
    runtime(PACK)
        .run_world(&["ground", "surface"], &mut store, |_| {
            ControlFlow::Continue(())
        })
        .expect("a bounded pack");

    let again = runtime(PACK)
        .run_world(&["ground", "trees"], &mut store, |_| {
            ControlFlow::Continue(())
        })
        .expect("a bounded pack");
    let mut played = StageWorker::play(
        Arc::new(Pack::parse(PACK).expect("a valid pack")),
        SIZE,
        Box::new(store),
    );
    // Every chunk of the bound, from 0 to 47 by 0 to 39 cells: 6 by 5 chunks of 8.
    let bound: Vec<ChunkCoord> = (0..5)
        .flat_map(|y| (0..6).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect();
    let focus: Vec<wave_forge::FocusPoint> = bound
        .iter()
        .map(|&chunk| wave_forge::FocusPoint::new(chunk, 0))
        .collect();
    played.request(&focus, &TARGETS);
    drain_until(&mut played, |worker| {
        bound.iter().all(|&chunk| {
            TARGETS
                .iter()
                .all(|target| worker.product(target, chunk).is_some())
        })
    });

    assert_eq!((again.done, again.skipped), (30, 0));
    assert!(played.failure().is_none(), "{:?}", played.failure());
}

// M1: the same pack and seed give the same bake byte for byte, however its targets are listed.
#[test]
fn the_order_of_the_targets_changes_no_byte() {
    let mut listed = Memory::default();
    let mut reversed = Memory::default();
    let backwards: Vec<&str> = TARGETS.iter().rev().copied().collect();

    runtime(PACK)
        .run_world(&TARGETS, &mut listed, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");
    runtime(PACK)
        .run_world(&backwards, &mut reversed, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");

    assert_eq!(listed.0, reversed.0);
}

// A chunk kept by a run of other edits, facts or parameters holds products those decided, so it
// is not the world this run asks for.
#[test]
fn a_run_with_other_edits_generates_again_what_a_run_without_them_kept() {
    let mut edits = Edits::default();
    edits.push(Edit::Raise {
        stage: "height".to_owned(),
        column: (20, 20),
        by: 30.0,
    });
    let edited = || {
        let mut runtime = runtime(PACK);
        runtime.set_edits(&edits).expect("edits of the pack");
        runtime
    };
    let mut store = Memory::default();
    runtime(PACK)
        .run_world(&TARGETS, &mut store, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");
    let mut fresh = Memory::default();
    edited()
        .run_world(&TARGETS, &mut fresh, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");

    let again = edited()
        .run_world(&TARGETS, &mut store, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");

    assert_eq!(again.skipped, 0);
    assert_eq!(store.0, fresh.0);
}

#[test]
fn a_run_with_another_painting_generates_again_what_a_run_with_the_first_kept() {
    let pack = r#"(
        version: 1,
        bound: Some(Rect(min: (0.0, 0.0), max: (15.0, 15.0))),
        stages: [
            (name: "map", kind: Painted(painting: "map", origin: (0.0, 0.0), cell: 8.0,
                legend: [((0, 200, 0), "grass"), ((0, 0, 200), "sea")], otherwise: "void")),
        ],
    )"#;
    let painted = |rgb: [u8; 4]| {
        let mut runtime = runtime(pack);
        runtime
            .give_painting(
                "map",
                Painting {
                    width: 2,
                    height: 2,
                    pixels: vec![rgb; 4],
                },
            )
            .expect("a painting of the legend's colours");
        runtime
    };
    let mut store = Memory::default();
    painted([0, 200, 0, 255])
        .run_world(&["map"], &mut store, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");
    let mut fresh = Memory::default();
    painted([0, 0, 200, 255])
        .run_world(&["map"], &mut fresh, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");

    let again = painted([0, 0, 200, 255])
        .run_world(&["map"], &mut store, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");

    assert_eq!(again.skipped, 0);
    assert_eq!(store.0, fresh.0);
}

// A store an older Wave Forge wrote, a file per target, would otherwise look empty and be run
// again from the start beside the old files.
#[test]
fn a_store_of_the_older_layout_is_refused() {
    let mut store = Memory::default();
    store
        .keep("ground", ChunkCoord::new(0, 0, 0), b"(Field(...))".to_vec())
        .expect("kept");

    let result = runtime(PACK).run_world(&TARGETS, &mut store, |_| ControlFlow::Continue(()));

    assert!(
        matches!(&result, Err(StageError::Store(error)) if error.0.contains("older")),
        "{result:?}"
    );
}

#[test]
fn a_world_without_a_bound_cannot_be_run_whole() {
    let unbounded = PACK.replace("bound: Some(Rect(min: (0.0, 0.0), max: (47.0, 39.0))),", "");
    let mut store = Memory::default();

    let result = runtime(&unbounded).run_world(&TARGETS, &mut store, |_| ControlFlow::Continue(()));

    assert!(matches!(result, Err(StageError::Unbounded)), "{result:?}");
}

/// Drains `worker` until `done` holds or it fails, for [`PATIENCE`] at most.
fn drain_until(worker: &mut StageWorker, done: impl Fn(&StageWorker) -> bool) {
    let started = Instant::now();
    while !done(worker) && worker.failure().is_none() {
        worker.drain();
        assert!(started.elapsed() < PATIENCE, "nothing arrived");
        std::thread::yield_now();
    }
}

#[test]
fn a_played_world_serves_what_the_run_wrote_and_generates_nothing() {
    let mut store = Memory::default();
    runtime(PACK)
        .run_world(&TARGETS, &mut store, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");
    let pack = Arc::new(Pack::parse(PACK).expect("a valid pack"));
    let mut worker = StageWorker::play(Arc::clone(&pack), SIZE, Box::new(store));
    let centre = ChunkCoord::new(2, 2, 0);
    let around: Vec<ChunkCoord> = (1..=3)
        .flat_map(|y| (1..=3).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect();

    worker.request(&[wave_forge::FocusPoint::new(centre, 1)], &TARGETS);
    // As a runtime asked the same holds them: each target where the request and its readers
    // need it, and nowhere else.
    let mut asked = runtime(PACK);
    asked
        .request(&[wave_forge::FocusPoint::new(centre, 1)], &TARGETS)
        .expect("the stages");
    asked.run_until_idle().expect("the stages run");
    let lattice: Vec<ChunkCoord> = (-2..8)
        .flat_map(|y| (-2..8).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect();
    drain_until(&mut worker, |worker| {
        lattice.iter().all(|&chunk| {
            TARGETS.iter().all(|target| {
                asked.product(target, chunk).is_none() || worker.shared(target, chunk).is_some()
            })
        })
    });

    assert!(worker.failure().is_none(), "{:?}", worker.failure());
    let mut direct = runtime(PACK);
    let focus: Vec<wave_forge::FocusPoint> = around
        .iter()
        .map(|&chunk| wave_forge::FocusPoint::new(chunk, 0))
        .collect();
    direct.request(&focus, &TARGETS).expect("the stages");
    direct.run_until_idle().expect("the stages run");
    for &chunk in &around {
        for target in TARGETS {
            assert_eq!(
                worker.shared(target, chunk).as_deref(),
                direct.product(target, chunk),
                "{target} at {chunk:?}"
            );
        }
    }
    assert!(
        worker.timings().is_empty(),
        "a stage ran: {:?}",
        worker.timings()
    );
    for &chunk in &lattice {
        for target in TARGETS {
            assert_eq!(
                worker.shared(target, chunk).is_some(),
                asked.product(target, chunk).is_some(),
                "{target} at {chunk:?}"
            );
        }
    }
}

/// A store as slow as a test needs: it says which chunk it is asked for, then waits to be let on,
/// until the test drops its end and every read goes through.
struct Slow {
    store: Memory,
    asked: Sender<ChunkCoord>,
    on: Mutex<Receiver<()>>,
}

impl Slow {
    /// A slow store of the whole world of [`PACK`], what it is asked for, and the end that holds
    /// its reads.
    fn of_the_world() -> (Self, Receiver<ChunkCoord>, Sender<()>) {
        let mut store = Memory::default();
        runtime(PACK)
            .run_world(&TARGETS, &mut store, |_| ControlFlow::Continue(()))
            .expect("a bounded pack");
        let (asked, reads) = channel();
        let (hold, on) = channel();
        let slow = Self {
            store,
            asked,
            on: Mutex::new(on),
        };
        (slow, reads, hold)
    }
}

impl FrozenStore for Slow {
    fn keep(&mut self, layer: &str, chunk: ChunkCoord, bytes: Vec<u8>) -> Result<(), StoreError> {
        self.store.keep(layer, chunk, bytes)
    }

    fn fetch(&mut self, layer: &str, chunk: ChunkCoord) -> Result<Option<Vec<u8>>, StoreError> {
        let _ = self.asked.send(chunk);
        // An error is the test letting every read through.
        let _ = self.on.lock().expect("one reader").recv();
        self.store.fetch(layer, chunk)
    }
}

// Closing a game joins this thread, which took minutes on a slow disk when it first read every
// chunk the player had flown past.
#[test]
fn a_played_world_stops_after_the_chunk_it_is_reading_whatever_is_queued() {
    let (store, reads, hold) = Slow::of_the_world();
    let pack = Arc::new(Pack::parse(PACK).expect("a valid pack"));
    let worker = StageWorker::play(pack, SIZE, Box::new(store));
    for x in 0..6 {
        let centre = ChunkCoord::new(x, 2, 0);
        worker.request(&[wave_forge::FocusPoint::new(centre, 2)], &TARGETS);
    }
    reads.recv_timeout(PATIENCE).expect("a first read");

    let thread = worker.finish();
    drop(hold);
    thread.join().expect("the thread ends");

    assert_eq!(reads.try_iter().count(), 0, "chunks read after the stop");
}

#[test]
fn a_played_world_reads_no_further_for_a_request_a_newer_one_replaced() {
    let (store, reads, hold) = Slow::of_the_world();
    let pack = Arc::new(Pack::parse(PACK).expect("a valid pack"));
    let mut worker = StageWorker::play(Arc::clone(&pack), SIZE, Box::new(store));
    let left = [wave_forge::FocusPoint::new(ChunkCoord::new(5, 4, 0), 1)];
    let entered = [wave_forge::FocusPoint::new(ChunkCoord::new(0, 0, 0), 0)];
    worker.request(&left, &TARGETS);
    let first = reads.recv_timeout(PATIENCE).expect("a first read");

    worker.request(&entered, &TARGETS);
    drop(hold);

    // As a runtime asked only for the newer request holds them, and nothing else.
    let mut asked = runtime(PACK);
    asked.request(&entered, &TARGETS).expect("the stages");
    asked.run_until_idle().expect("the stages run");
    let world: Vec<(&str, ChunkCoord)> = (0..5)
        .flat_map(|y| (0..6).map(move |x| ChunkCoord::new(x, y, 0)))
        .flat_map(|chunk| TARGETS.map(|target| (target, chunk)))
        .collect();
    drain_until(&mut worker, |worker| {
        world.iter().all(|&(target, chunk)| {
            worker.shared(target, chunk).as_deref() == asked.product(target, chunk)
        })
    });
    assert!(worker.failure().is_none(), "{:?}", worker.failure());
    worker.finish().join().expect("the thread ends");
    for read in reads.try_iter() {
        assert!(
            TARGETS
                .iter()
                .any(|target| asked.product(target, read).is_some()),
            "{read:?} was read for the request that was replaced, after {first:?}"
        );
    }
}

// A player who never stands still replaces every request before it is done.
#[test]
fn a_played_world_hands_over_the_ground_nearest_the_player_first() {
    let (store, reads, hold) = Slow::of_the_world();
    let pack = Arc::new(Pack::parse(PACK).expect("a valid pack"));
    let mut worker = StageWorker::play(pack, SIZE, Box::new(store));
    let centre = ChunkCoord::new(3, 2, 0);

    worker.request(&[wave_forge::FocusPoint::new(centre, 2)], &TARGETS);
    let first = reads.recv_timeout(PATIENCE).expect("a first read");
    hold.send(()).expect("the store waits");
    reads.recv_timeout(PATIENCE).expect("a second read");

    assert_eq!(first, centre);
    drain_until(&mut worker, |worker| {
        worker.product("ground", centre).is_some()
    });
    assert!(worker.failure().is_none(), "{:?}", worker.failure());
}

#[test]
fn a_played_world_fails_on_a_stage_the_run_did_not_write_or_an_edit() {
    let mut store = Memory::default();
    runtime(PACK)
        .run_world(&TARGETS, &mut store, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");
    let pack = Arc::new(Pack::parse(PACK).expect("a valid pack"));
    let focus = [wave_forge::FocusPoint::new(ChunkCoord::new(2, 2, 0), 0)];

    let mut unwritten = StageWorker::play(Arc::clone(&pack), SIZE, Box::new(store.clone()));
    unwritten.request(&focus, &["height"]);
    drain_until(&mut unwritten, |_| false);
    let mut edited = StageWorker::play(pack, SIZE, Box::new(store));
    edited.set_edits(Edits::default());
    drain_until(&mut edited, |_| false);

    assert!(
        unwritten
            .failure()
            .is_some_and(|reason| reason.contains("height")),
        "{:?}",
        unwritten.failure()
    );
    assert!(
        edited.failure().is_some(),
        "an edit of a played world was taken"
    );
}

#[test]
fn a_run_reports_what_each_stage_has_generated_after_each_chunk() {
    let mut store = Memory::default();
    let mut reports: Vec<RunProgress> = Vec::new();

    runtime(PACK)
        .run_world(&TARGETS, &mut store, |progress| {
            reports.push(progress);
            ControlFlow::Continue(())
        })
        .expect("a bounded pack");

    let names: Vec<&str> = reports[0]
        .stages
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    assert_eq!(names, ["height", "surface", "shrines", "ground", "trees"]);
    for pair in reports.windows(2) {
        for ((name, before), (_, after)) in pair[0].stages.iter().zip(&pair[1].stages) {
            assert!(after.products >= before.products, "{name} went back");
        }
    }
    // Every target has generated at least every chunk of the world by the end.
    let last = reports.last().expect("a report per chunk");
    for (name, timing) in &last.stages {
        if TARGETS.contains(&name.as_str()) {
            assert!(timing.products >= 30, "{name}: {timing:?}");
        }
    }
}

const RIVERS: &str = r#"(
    version: 1,
    bound: Some(Rect(min: (0.0, 0.0), max: (95.0, 95.0))),
    water: Some((level: 0.0)),
    stages: [
        (name: "height", kind: Field(Sub(Mul(Noise(frequency: 0.04, octaves: 3), Constant(20.0)), Constant(4.0)))),
        (name: "rivers", kind: Rivers(height: "height", region: 4, sources: 2, step: 2)),
        (name: "ground", kind: Apply(height: "height", curves: "rivers", max_radius: 3, blend: 1, profile: Carve(1.0))),
    ],
)"#;

#[test]
fn a_run_generates_a_regions_inputs_about_once() {
    let pack = Arc::new(Pack::parse(RIVERS).expect("a valid pack"));
    let heights = |runtime: &Runtime| {
        runtime
            .timings()
            .into_iter()
            .find(|(stage, _)| stage == "height")
            .map_or(0, |(_, timing)| timing.products)
    };
    let mut at_once = Runtime::new(Arc::clone(&pack), 5, SIZE);
    at_once.request_bound(&["ground"]).expect("a bounded pack");
    at_once.run_until_idle().expect("the stages run");

    let mut run = Runtime::new(pack, 5, SIZE);
    run.run_world(&["ground"], &mut Memory::default(), |_| {
        ControlFlow::Continue(())
    })
    .expect("a bounded pack");

    // Twelve chunks a side in regions of four: the run may generate again only what a block's
    // neighbours read across its edges.
    assert!(
        heights(&run) * 2 <= heights(&at_once) * 3,
        "{} chunks of height for {} at once",
        heights(&run),
        heights(&at_once)
    );
}

/// A coarse height at scale 2 beside the cells' height, in a world whose bound starts inside the
/// first chunk of each lattice, so a coarse chunk's first fine chunk lies outside it.
const COARSE: &str = r#"(
    version: 1,
    bound: Some(Rect(min: (12.0, 0.0), max: (47.0, 39.0))),
    stages: [
        (name: "height", kind: Field(Mul(Noise(frequency: 0.05, octaves: 3), Constant(12.0)))),
        (name: "far", scale: 2, kind: Field(Mul(Noise(frequency: 0.02, octaves: 2), Constant(40.0)))),
    ],
)"#;

#[test]
fn a_run_writes_a_coarser_target_and_a_played_world_serves_it_as_a_runtime_generates_it() {
    let targets = ["height", "far"];
    let mut store = Memory::default();
    let end = runtime(COARSE)
        .run_world(&targets, &mut store, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");
    let pack = Arc::new(Pack::parse(COARSE).expect("a valid pack"));
    let mut worker = StageWorker::play(Arc::clone(&pack), SIZE, Box::new(store));
    // Fine chunks 1 to 5 by 0 to 4; coarse chunks 0 to 2 by 0 to 2.
    let coarse: Vec<ChunkCoord> = (0..=2)
        .flat_map(|y| (0..=2).map(move |x| ChunkCoord::new(x, y, 0)))
        .collect();

    worker.request(
        &[wave_forge::FocusPoint::new(ChunkCoord::new(3, 2, 0), 3)],
        &targets,
    );
    drain_until(&mut worker, |worker| {
        coarse
            .iter()
            .all(|&chunk| worker.shared("far", chunk).is_some())
    });

    assert_eq!((end.done, end.total), (25, 25));
    assert!(worker.failure().is_none(), "{:?}", worker.failure());
    let mut direct = runtime(COARSE);
    direct
        .request(
            &[wave_forge::FocusPoint::new(ChunkCoord::new(3, 2, 0), 3)],
            &targets,
        )
        .expect("the stages");
    direct.run_until_idle().expect("the stages run");
    for &chunk in &coarse {
        assert_eq!(
            worker.shared("far", chunk).as_deref(),
            direct.product("far", chunk),
            "far at {chunk:?}"
        );
    }
}

/// A height worn by droplets, in regions of four chunks over a world of twelve chunks a side.
const DROPLETS: &str = r#"(
    version: 1,
    bound: Some(Rect(min: (0.0, 0.0), max: (95.0, 95.0))),
    stages: [
        (name: "height", kind: Field(Mul(Noise(frequency: 0.04, octaves: 3), Constant(20.0)))),
        (name: "worn", kind: Droplets(height: "height", region: 4)),
    ],
)"#;

#[test]
fn a_run_of_worn_ground_stopped_and_resumed_writes_the_same_bytes_as_one_at_once() {
    let mut at_once = Memory::default();
    runtime(DROPLETS)
        .run_world(&["worn"], &mut at_once, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");

    let mut pieces = Memory::default();
    let stopped = runtime(DROPLETS)
        .run_world(&["worn"], &mut pieces, |progress| {
            if progress.done == 40 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .expect("a bounded pack");
    // A fresh runtime, as after a crash, drains the regions again and picks up from the store.
    let resumed = runtime(DROPLETS)
        .run_world(&["worn"], &mut pieces, |_| ControlFlow::Continue(()))
        .expect("a bounded pack");

    assert_eq!((stopped.done, stopped.total), (40, 144));
    assert_eq!((resumed.done, resumed.skipped), (144, 40));
    assert_eq!(pieces.0, at_once.0);
}
