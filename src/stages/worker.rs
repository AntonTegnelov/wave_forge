//! A pack's stages generated on a thread of their own, for an engine whose frame must not wait.
//!
//! The runtime is built inside the thread, because a town solver may own a device that belongs to
//! the thread that made it. The thread takes requests between small steps of generation, so a new
//! request never waits long, and hands every product back shared, so the engine's thread reads it
//! without a copy and without asking.

use super::edits::Edits;
use super::facts::{Facts, RowId};
use super::pack::Pack;
use super::regions::Curve;
use super::runtime::{
    Categories, Field, Judgement, Painting, Point, Product, Runtime, Site, StageTiming, Stamp,
    TownChunk, Volume,
};
use super::save::Save;
use crate::ChunkCoord;
use crate::frozen::FrozenStore;
use crate::scheduler::FocusPoint;
use crate::worker::panic_message;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::panic::AssertUnwindSafe;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

/// Products a thread of the runtime generates between two looks for new requests: small, so a
/// request waits little.
const STEP: usize = 8;

/// How long the thread waits for a town before looking for new orders again.
const TOWN_WAIT: Duration = Duration::from_millis(10);

enum Order {
    Request {
        focus: Vec<FocusPoint>,
        targets: Vec<Target>,
    },
    Facts(Facts),
    Edits(Edits),
    Save,
    Load(Box<Save>),
    Focus {
        table: String,
        id: RowId,
    },
    Painting {
        name: String,
        painting: Painting,
    },
    Params(BTreeMap<String, f32>),
    ScatterReport {
        stage: String,
        chunk: ChunkCoord,
    },
    Stop,
}

enum Report {
    /// Products, and every stage's cost so far.
    Generated(
        Vec<(String, ChunkCoord, Arc<Product>)>,
        Vec<(String, StageTiming)>,
    ),
    Dropped(Vec<(String, ChunkCoord)>),
    Failed(String),
    Saved(Box<Save>),
    Judged(String, ChunkCoord, Vec<Judgement>),
}

/// What changed about a stage's chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageEvent {
    /// The product is ready to read.
    Generated {
        /// The stage's name.
        stage: String,
        /// The chunk.
        chunk: ChunkCoord,
    },
    /// The product is no longer needed and was dropped, so anything built from it can go too.
    Dropped {
        /// The stage's name.
        stage: String,
        /// The chunk.
        chunk: ChunkCoord,
    },
    /// The save [`StageWorker::request_save`] asked for is ready to take
    /// ([`StageWorker::take_save`]).
    Saved,
    /// The report [`StageWorker::request_scatter_report`] asked for is ready to read
    /// ([`StageWorker::scatter_report`]).
    Judged {
        /// The Scatter stage's name.
        stage: String,
        /// The chunk the report is of.
        chunk: ChunkCoord,
    },
}

/// A runtime on its own thread. Dropping it asks the thread to stop and does not wait for it.
pub struct StageWorker {
    orders: Sender<Order>,
    thread: Option<JoinHandle<()>>,
    /// Behind a mutex only so the worker can live where Sync is required (a Bevy resource);
    /// `drain` takes `&mut self` and reaches it without locking.
    reports: Mutex<Receiver<Report>>,
    products: HashMap<(String, ChunkCoord), Arc<Product>>,
    failure: Option<String>,
    /// The save the thread last made, until it is taken.
    saved: Option<Save>,
    timings: Vec<(String, StageTiming)>,
    /// The Scatter reports the thread sent, by stage and chunk, until the chunk is dropped.
    judged: HashMap<(String, ChunkCoord), Vec<Judgement>>,
}

impl StageWorker {
    /// Starts a thread and builds the runtime on it with `build`; a failure to build arrives at the
    /// first [`StageWorker::drain`], as [`StageWorker::failure`].
    ///
    /// # Panics
    /// If the operating system will not start a thread.
    pub fn spawn<B>(build: B) -> Self
    where
        B: FnOnce() -> Result<Runtime, String> + Send + 'static,
    {
        let (orders, taken) = channel::<Order>();
        let (reports, received) = channel::<Report>();
        // Not joined when dropped: a thread still building (a device, kernels) takes seconds, and
        // an engine drops its worker on its main thread. `finish` gives the thread to wait for.
        let thread = std::thread::Builder::new()
            .name("wave forge stages".to_owned())
            .spawn(move || report_panic(&reports, || run(build, &taken, &reports)))
            .expect("a thread");
        Self {
            orders,
            thread: Some(thread),
            reports: Mutex::new(received),
            products: HashMap::new(),
            failure: None,
            saved: None,
            timings: Vec::new(),
            judged: HashMap::new(),
        }
    }

    /// A worker that plays a world [`Runtime::run_world`] wrote to `store`, generating nothing:
    /// a request's chunks of each target come from the store, as the run kept them, with the
    /// chunks of every other target a target reads within its reach, as a runtime would hold them,
    /// and those it no longer asks for are dropped, as a runtime's would be. `pack` is the pack the world was
    /// run from, and `size` its chunks' columns. A target chunk the store lacks, facts, edits,
    /// parameters and scatter reports stop the thread and arrive as a failure, since each would
    /// need generating; so does a save.
    #[must_use]
    pub fn play(pack: Arc<Pack>, size: [u32; 2], store: Box<dyn FrozenStore>) -> Self {
        let (orders, taken) = channel::<Order>();
        let (reports, received) = channel::<Report>();
        let thread = std::thread::Builder::new()
            .name("wave forge playback".to_owned())
            .spawn(move || {
                report_panic(&reports, || {
                    play(&pack, size, store, &taken, &reports);
                });
            })
            .expect("a thread");
        Self {
            orders,
            thread: Some(thread),
            reports: Mutex::new(received),
            products: HashMap::new(),
            failure: None,
            saved: None,
            timings: Vec::new(),
            judged: HashMap::new(),
        }
    }

    /// Stops the thread, as dropping the worker does, and gives the thread to wait for where
    /// waiting is acceptable, such as before the process exits. Once it has ended, the runtime and
    /// its towns' devices are gone; a device still being torn down on its own thread when the
    /// process exits faults in the driver. Waiting can take as long as the step or the build the
    /// thread is on.
    #[must_use]
    pub fn finish(mut self) -> JoinHandle<()> {
        self.thread
            .take()
            .expect("taken only here, which consumes the worker")
    }

    /// Asks for the `targets` stages around `focus`, replacing the previous request.
    pub fn request(&self, focus: &[FocusPoint], targets: &[&str]) {
        let targets: Vec<(&str, Option<u32>)> =
            targets.iter().map(|&target| (target, None)).collect();
        self.request_each(focus, &targets);
    }

    /// Asks for each of `targets` within its own radius of every focus point, or the focus
    /// point's radius for a target given none, as [`Runtime::request_each`] does.
    pub fn request_each(&self, focus: &[FocusPoint], targets: &[(&str, Option<u32>)]) {
        // A worker whose thread has stopped reports through `failure`.
        let _ = self.orders.send(Order::Request {
            focus: focus.to_vec(),
            targets: targets
                .iter()
                .map(|&(target, radius)| (target.to_owned(), radius))
                .collect(),
        });
    }

    /// Gives the runtime new facts, as [`Runtime::set_facts`] does: what they make stale arrives as
    /// drops, and is generated again. An error stops the thread and arrives as a failure.
    pub fn set_facts(&self, facts: Facts) {
        let _ = self.orders.send(Order::Facts(facts));
    }

    /// Gives the runtime the player's edits, as [`Runtime::set_edits`] does: what the change
    /// reaches arrives as drops, and is generated again with the edits. An error stops the thread
    /// and arrives as a failure.
    pub fn set_edits(&self, edits: Edits) {
        let _ = self.orders.send(Order::Edits(edits));
    }

    /// Asks the thread for a save of the world as [`Runtime::save`] makes it; it arrives as a
    /// [`StageEvent::Saved`] from [`StageWorker::drain`], to take with [`StageWorker::take_save`].
    pub fn request_save(&self) {
        let _ = self.orders.send(Order::Save);
    }

    /// The save the thread last made, once: `None` before it arrives or after it was taken.
    pub fn take_save(&mut self) -> Option<Save> {
        self.saved.take()
    }

    /// Brings the world back from `save`, as [`Runtime::load`] does: what it changes arrives as
    /// drops and is generated again. An error stops the thread and arrives as a failure.
    pub fn load(&self, save: Save) {
        let _ = self.orders.send(Order::Load(Box::new(save)));
    }

    /// Focuses the runtime on the row `id` of `table`, as [`Runtime::focus`] does, with what that
    /// makes stale arriving as drops. An error stops the thread and arrives as a failure.
    pub fn focus(&self, table: &str, id: RowId) {
        let _ = self.orders.send(Order::Focus {
            table: table.to_owned(),
            id,
        });
    }

    /// Gives the Painted stages that read painting `name` its pixels, as
    /// [`Runtime::give_painting`] does, with what that makes stale arriving as drops. An error
    /// stops the thread and arrives as a failure.
    pub fn give_painting(&self, name: &str, painting: Painting) {
        let _ = self.orders.send(Order::Painting {
            name: name.to_owned(),
            painting,
        });
    }

    /// Asks the thread what became of the candidates of Scatter stage `stage` in `chunk`, as
    /// [`Runtime::scatter_report`] says; it arrives as a [`StageEvent::Judged`] from
    /// [`StageWorker::drain`], to read with [`StageWorker::scatter_report`]. A chunk the runtime
    /// no longer holds, dropped since it was asked for, gets no report.
    pub fn request_scatter_report(&self, stage: &str, chunk: ChunkCoord) {
        let _ = self.orders.send(Order::ScatterReport {
            stage: stage.to_owned(),
            chunk,
        });
    }

    /// The report of a Scatter stage's chunk the thread sent, until the chunk is dropped.
    #[must_use]
    pub fn scatter_report(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Judgement]> {
        self.judged
            .get(&(stage.to_owned(), chunk))
            .map(Vec::as_slice)
    }

    /// Sets the pack's parameters, as [`Runtime::set_params`] does, with what that makes stale
    /// arriving as drops. An error stops the thread and arrives as a failure.
    pub fn set_params(&self, values: BTreeMap<String, f32>) {
        let _ = self.orders.send(Order::Params(values));
    }

    /// Takes what the thread has produced or dropped since the last call, without blocking.
    pub fn drain(&mut self) -> Vec<StageEvent> {
        let mut events = Vec::new();
        let reports = self
            .reports
            .get_mut()
            .expect("nothing panics while holding the reports");
        loop {
            match reports.try_recv() {
                Ok(Report::Generated(products, timings)) => {
                    self.timings = timings;
                    for (stage, chunk, product) in products {
                        events.push(StageEvent::Generated {
                            stage: stage.clone(),
                            chunk,
                        });
                        self.products.insert((stage, chunk), product);
                    }
                }
                Ok(Report::Dropped(dropped)) => {
                    for (stage, chunk) in dropped {
                        self.products.remove(&(stage.clone(), chunk));
                        self.judged.remove(&(stage.clone(), chunk));
                        events.push(StageEvent::Dropped { stage, chunk });
                    }
                }
                Ok(Report::Failed(reason)) => self.failure = Some(reason),
                Ok(Report::Saved(save)) => {
                    self.saved = Some(*save);
                    events.push(StageEvent::Saved);
                }
                Ok(Report::Judged(stage, chunk, report)) => {
                    self.judged.insert((stage.clone(), chunk), report);
                    events.push(StageEvent::Judged { stage, chunk });
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => return events,
            }
        }
    }

    /// What each stage has cost on the thread, as of the last [`StageWorker::drain`], in the
    /// order the pack lists them; empty until something is generated.
    #[must_use]
    pub fn timings(&self) -> &[(String, StageTiming)] {
        &self.timings
    }

    /// Why the thread stopped, if it did.
    #[must_use]
    pub fn failure(&self) -> Option<&str> {
        self.failure.as_deref()
    }

    /// What `stage` holds for `chunk`, as of the last [`StageWorker::drain`].
    #[must_use]
    pub fn product(&self, stage: &str, chunk: ChunkCoord) -> Option<&Product> {
        self.products
            .get(&(stage.to_owned(), chunk))
            .map(Arc::as_ref)
    }

    /// A 64-bit hash of what `stage` holds for `chunk`, over its every bit, if it has arrived: as
    /// [`super::Runtime::product_hash`] gives it.
    #[must_use]
    pub fn product_hash(&self, stage: &str, chunk: ChunkCoord) -> Option<u64> {
        self.product(stage, chunk).map(super::codec::hash)
    }

    /// A 64-bit hash of what `chunk` holds of each of `stages`, in that order, once every one has
    /// arrived: as [`super::Runtime::chunk_hash`] gives it.
    #[must_use]
    pub fn chunk_hash(&self, chunk: ChunkCoord, stages: &[&str]) -> Option<u64> {
        super::codec::chunk_hash(stages, |stage| self.product_hash(stage, chunk))
    }

    /// A stage's product for a chunk, shared, to hand to another thread, if it has arrived.
    #[must_use]
    pub fn shared(&self, stage: &str, chunk: ChunkCoord) -> Option<Arc<Product>> {
        self.products.get(&(stage.to_owned(), chunk)).cloned()
    }

    /// The volume `stage` holds for `chunk`, if it is a Volume stage and it has arrived.
    #[must_use]
    pub fn volume(&self, stage: &str, chunk: ChunkCoord) -> Option<&Volume> {
        match self.product(stage, chunk)? {
            Product::Volume(volume) => Some(volume),
            Product::Field(_)
            | Product::Sites(_)
            | Product::Tiles(_)
            | Product::Points(_)
            | Product::Categories(_)
            | Product::Curves(_)
            | Product::Stamps(_) => None,
        }
    }

    /// The field `stage` holds for `chunk`, if it is one and has arrived.
    #[must_use]
    pub fn field(&self, stage: &str, chunk: ChunkCoord) -> Option<&Field> {
        match self.product(stage, chunk)? {
            Product::Field(field) => Some(field),
            Product::Sites(_)
            | Product::Tiles(_)
            | Product::Points(_)
            | Product::Categories(_)
            | Product::Curves(_)
            | Product::Volume(_)
            | Product::Stamps(_) => None,
        }
    }

    /// The categories `stage` holds for `chunk`, if it is a Rules stage and they have arrived.
    #[must_use]
    pub fn categories(&self, stage: &str, chunk: ChunkCoord) -> Option<&Categories> {
        match self.product(stage, chunk)? {
            Product::Categories(categories) => Some(categories),
            Product::Field(_)
            | Product::Sites(_)
            | Product::Tiles(_)
            | Product::Points(_)
            | Product::Curves(_)
            | Product::Volume(_)
            | Product::Stamps(_) => None,
        }
    }

    /// The curves `stage` holds for `chunk`, if it is a Region stage and they have arrived.
    #[must_use]
    pub fn curves(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Curve]> {
        match self.product(stage, chunk)? {
            Product::Curves(curves) => Some(curves),
            Product::Field(_)
            | Product::Categories(_)
            | Product::Sites(_)
            | Product::Tiles(_)
            | Product::Points(_)
            | Product::Volume(_)
            | Product::Stamps(_) => None,
        }
    }

    /// The pieces an Assemble stage placed whose footprint overlaps a chunk, if they have
    /// arrived.
    #[must_use]
    pub fn stamps(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Stamp]> {
        match self.product(stage, chunk)? {
            Product::Stamps(stamps) => Some(stamps),
            Product::Field(_)
            | Product::Volume(_)
            | Product::Categories(_)
            | Product::Sites(_)
            | Product::Tiles(_)
            | Product::Points(_)
            | Product::Curves(_) => None,
        }
    }

    /// The sites `stage` holds for `chunk`, if it is a Sites stage and they have arrived.
    #[must_use]
    pub fn sites(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Site]> {
        match self.product(stage, chunk)? {
            Product::Sites(sites) => Some(sites),
            Product::Field(_)
            | Product::Tiles(_)
            | Product::Points(_)
            | Product::Categories(_)
            | Product::Curves(_)
            | Product::Volume(_)
            | Product::Stamps(_) => None,
        }
    }

    /// The town chunk `stage` holds for `chunk`, if it is a Solve stage's and lies in a site.
    #[must_use]
    pub fn tiles(&self, stage: &str, chunk: ChunkCoord) -> Option<&TownChunk> {
        match self.product(stage, chunk)? {
            Product::Tiles(town) => town.as_ref(),
            Product::Field(_)
            | Product::Sites(_)
            | Product::Points(_)
            | Product::Categories(_)
            | Product::Curves(_)
            | Product::Volume(_)
            | Product::Stamps(_) => None,
        }
    }

    /// The points `stage` placed in `chunk`, if it is a Scatter stage and they have arrived.
    #[must_use]
    pub fn points(&self, stage: &str, chunk: ChunkCoord) -> Option<&[Point]> {
        match self.product(stage, chunk)? {
            Product::Points(points) => Some(points),
            Product::Field(_)
            | Product::Sites(_)
            | Product::Tiles(_)
            | Product::Categories(_)
            | Product::Curves(_)
            | Product::Volume(_)
            | Product::Stamps(_) => None,
        }
    }
}

impl Drop for StageWorker {
    fn drop(&mut self) {
        let _ = self.orders.send(Order::Stop);
    }
}

/// A target of a request and its own radius, if it has one.
type Target = (String, Option<u32>);

/// A target's chunk, in the target's own lattice.
type TargetChunk = (String, ChunkCoord);

/// The thread of a played world: serves requests from `store` until it is told to stop, and reports
/// why if it cannot go on.
fn play(
    pack: &Pack,
    size: [u32; 2],
    mut store: Box<dyn FrozenStore>,
    orders: &Receiver<Order>,
    reports: &Sender<Report>,
) {
    if let Err(reason) = serve(pack, size, store.as_mut(), orders, reports) {
        let _ = reports.send(Report::Failed(reason));
    }
}

/// Reads one entry of the store at a time and looks for orders between two of them, since a slow
/// disk can take seconds over an entry: a stop then waits for one entry at most, and a request that
/// a newer one replaced is not read further. Each entry is reported as it is read, so a player who
/// moves on before a request is done still gets what was read of it.
fn serve(
    pack: &Pack,
    size: [u32; 2],
    store: &mut dyn FrozenStore,
    orders: &Receiver<Order>,
    reports: &Sender<Report>,
) -> Result<(), String> {
    let mut held: BTreeSet<TargetChunk> = BTreeSet::new();
    let mut targets: Vec<Target> = Vec::new();
    // The entries the newest request still lacks, nearest last, and what to take from each.
    let mut unread: Vec<(ChunkCoord, Vec<TargetChunk>)> = Vec::new();
    loop {
        // With nothing left to read there is nothing to do until an order arrives.
        let awaited = if unread.is_empty() {
            match orders.recv() {
                Ok(order) => Some(order),
                Err(_) => return Ok(()),
            }
        } else {
            None
        };
        let mut newest = None;
        for order in awaited.into_iter().chain(orders.try_iter()) {
            match order {
                Order::Stop => return Ok(()),
                Order::Request { focus, targets } => newest = Some((focus, targets)),
                Order::Facts(_)
                | Order::Edits(_)
                | Order::Params(_)
                | Order::Focus { .. }
                | Order::Painting { .. }
                | Order::Save
                | Order::Load(_)
                | Order::ScatterReport { .. } => {
                    return Err(
                        "a played world was generated once and changes only by being run again"
                            .to_owned(),
                    );
                }
            }
        }
        if let Some((focus, asked)) = newest {
            let needed = chunks_needed(pack, size, &focus, &asked)?;
            let gone: Vec<TargetChunk> = held.difference(&needed).cloned().collect();
            held.retain(|chunk| needed.contains(chunk));
            if !gone.is_empty() {
                let _ = reports.send(Report::Dropped(gone));
            }
            unread = entries_nearest_last(pack, size, &focus, needed.difference(&held));
            targets = asked;
        }
        if let Some((at, wanted)) = unread.pop() {
            let arrived = read_entry(store, at, &wanted, &targets)?;
            held.extend(wanted);
            let _ = reports.send(Report::Generated(arrived, Vec::new()));
        }
    }
}

/// Each target's chunks around the focus points, in its own lattice, inside the bound, and as a
/// runtime would hold them, every other target a target reads within its reach of it.
///
/// # Errors
/// If the pack has no stage of a target's name.
fn chunks_needed(
    pack: &Pack,
    size: [u32; 2],
    focus: &[FocusPoint],
    targets: &[Target],
) -> Result<BTreeSet<TargetChunk>, String> {
    let mut needed = BTreeSet::new();
    for (target, radius) in targets {
        let reach = pack
            .reach(target, size)
            .ok_or_else(|| format!("no stage is named {target:?}"))?;
        for (stage, _) in targets {
            let Some(&cells) = reach.get(stage) else {
                continue;
            };
            let scale = pack.scale(stage).expect("a stage the pack names");
            // The reach in chunks of the WFC lattice, as the focus points' radii are.
            let beyond = [0, 1].map(|axis| cells[axis].div_ceil(size[axis]) as i32);
            for point in focus {
                let radius = radius.unwrap_or(point.radius) as i32;
                let within = beyond.map(|beyond| radius + beyond);
                for chunk in super::runtime::chunks_around(point.chunk, within, scale) {
                    let [sx, sy] = size.map(|side| (side * scale) as f32);
                    let min = [chunk.x as f32 * sx, chunk.y as f32 * sy];
                    if pack
                        .bound()
                        .is_none_or(|bound| bound.meets(min, [min[0] + sx, min[1] + sy]))
                    {
                        needed.insert((stage.clone(), chunk));
                    }
                }
            }
        }
    }
    Ok(needed)
}

/// The store's entries that hold `chunks`, each once with the chunks to take from it, the nearest
/// to a focus point last. A player who keeps moving replaces requests before they are done, and
/// reading the nearest first is what still fills the ground around them.
fn entries_nearest_last<'chunks>(
    pack: &Pack,
    size: [u32; 2],
    focus: &[FocusPoint],
    chunks: impl Iterator<Item = &'chunks TargetChunk>,
) -> Vec<(ChunkCoord, Vec<TargetChunk>)> {
    let mut entries: BTreeMap<ChunkCoord, Vec<TargetChunk>> = BTreeMap::new();
    for (stage, chunk) in chunks {
        let scale = pack.scale(stage).expect("a stage the pack names");
        entries
            .entry(super::world_run::entry_of(pack, scale, *chunk, size))
            .or_default()
            .push((stage.clone(), *chunk));
    }
    let mut entries: Vec<_> = entries.into_iter().collect();
    entries.sort_by_key(|(at, _)| Reverse(focus.iter().map(|point| point.distance(*at)).min()));
    entries
}

/// The products of `wanted` from the store's entry at `at`, which a run kept them in together.
///
/// # Errors
/// If the store fails, or does not hold them all.
fn read_entry(
    store: &mut dyn FrozenStore,
    at: ChunkCoord,
    wanted: &[TargetChunk],
    targets: &[Target],
) -> Result<Vec<(String, ChunkCoord, Arc<Product>)>, String> {
    let entry = super::world_run::kept(store, at).map_err(|error| error.to_string())?;
    if entry.is_none() {
        let targets: Vec<&str> = targets.iter().map(|(target, _)| target.as_str()).collect();
        super::world_run::refuse_older_layout(store, &targets, at)
            .map_err(|error| error.to_string())?;
    }
    let products = entry.map_or_else(Vec::new, |entry| entry.products);
    wanted
        .iter()
        .map(|(stage, chunk)| {
            let (_, bytes) = products
                .iter()
                .find(|(name, _)| name == stage)
                .ok_or_else(|| {
                    format!(
                        "the store holds no chunk {chunk:?} of stage {stage:?}; run the world \
                         with it as a target"
                    )
                })?;
            let product = super::codec::decode(bytes).map_err(|error| {
                format!("the store's chunk {chunk:?} of stage {stage:?}: {error}")
            })?;
            Ok((stage.clone(), *chunk, Arc::new(product)))
        })
        .collect()
}

/// The thread: build, then alternate between taking orders and a step of generation.
fn run<B>(build: B, orders: &Receiver<Order>, reports: &Sender<Report>)
where
    B: FnOnce() -> Result<Runtime, String>,
{
    let mut runtime = match build() {
        Ok(runtime) => runtime,
        Err(reason) => {
            let _ = reports.send(Report::Failed(reason));
            return;
        }
    };
    loop {
        let order = if runtime.is_idle() {
            // Nothing to do until an order arrives, so wait for one rather than spinning.
            match orders.recv() {
                Ok(order) => Some(order),
                Err(_) => return,
            }
        } else {
            match orders.try_recv() {
                Ok(order) => Some(order),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => return,
            }
        };
        if let Some(order) = order {
            let result = match order {
                Order::Stop => return,
                Order::Request { focus, targets } => {
                    let targets: Vec<(&str, Option<u32>)> = targets
                        .iter()
                        .map(|(target, radius)| (target.as_str(), *radius))
                        .collect();
                    runtime.request_each(&focus, &targets)
                }
                Order::Facts(facts) => runtime.set_facts(facts),
                Order::Edits(edits) => runtime.set_edits(&edits),
                Order::Save => {
                    let _ = reports.send(Report::Saved(Box::new(runtime.save())));
                    Ok(Vec::new())
                }
                Order::Load(save) => runtime.load(&save),
                Order::Focus { table, id } => runtime.focus(&table, id),
                Order::Painting { name, painting } => runtime.give_painting(&name, painting),
                Order::Params(values) => runtime.set_params(&values),
                Order::ScatterReport { stage, chunk } => {
                    // A chunk dropped since it was asked for has no inputs left to decide from.
                    if runtime.product(&stage, chunk).is_some() {
                        let report = runtime.scatter_report(&stage, chunk);
                        report.map(|report| {
                            let _ = reports.send(Report::Judged(stage, chunk, report));
                            Vec::new()
                        })
                    } else {
                        Ok(Vec::new())
                    }
                }
            };
            match result {
                Ok(dropped) if dropped.is_empty() => {}
                Ok(dropped) => {
                    let _ = reports.send(Report::Dropped(dropped));
                }
                Err(error) => {
                    let _ = reports.send(Report::Failed(error.to_string()));
                    return;
                }
            }
            // Take every order already waiting before generating for this one.
            continue;
        }
        match runtime.step(STEP * runtime.threads.get()) {
            // Not idle with nothing generated: what is left waits for towns. Wait for one briefly,
            // so a new order is still taken soon.
            Ok(generated) if generated.is_empty() => {
                if let Err(error) = runtime.wait_for_towns(TOWN_WAIT) {
                    let _ = reports.send(Report::Failed(error.to_string()));
                    return;
                }
            }
            Ok(generated) => {
                let products = generated
                    .into_iter()
                    .map(|(stage, chunk)| {
                        let product = Arc::clone(
                            runtime
                                .shared(&stage, chunk)
                                .expect("a product just generated is held"),
                        );
                        (stage, chunk, product)
                    })
                    .collect();
                let _ = reports.send(Report::Generated(products, runtime.timings()));
            }
            Err(error) => {
                let _ = reports.send(Report::Failed(error.to_string()));
                return;
            }
        }
    }
}

/// Runs `body`, a worker thread's whole work, and reports a panic in it as the thread's failure: a
/// panic is a broken invariant, and reported, the engine says why generation stopped.
fn report_panic(reports: &Sender<Report>, body: impl FnOnce()) {
    if let Err(payload) = std::panic::catch_unwind(AssertUnwindSafe(body)) {
        let _ = reports.send(Report::Failed(format!(
            "the stages thread panicked: {}",
            panic_message(payload.as_ref())
        )));
    }
}
