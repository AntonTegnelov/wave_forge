//! Scenes bound to what Scatter, Assemble and Solve stages place (docs/reference/godot.md).
//!
//! A kind (a point's kind, a piece's or cave room's name, or a town's module) is bound to a scene,
//! or to a list of scenes, its variants, of which each point takes the one its variant names. A
//! scene whose root is a lone `MeshInstance3D` without a script is drawn as one `RenderingServer`
//! MultiMesh per block of chunks, kind and variant, never as nodes; any other scene is instantiated as nodes, off the tree, and
//! attached under a per-frame time budget nearest the followed position first. With promotion, a
//! scene placed as nodes is so only near the followed position; farther out it is drawn as a
//! MultiMesh of its first mesh, and a chunk crossing the radius is placed again. A chunk that is
//! dropped takes its MultiMeshes and nodes with it, except the nodes of a scene whose root defines
//! `_wave_forge_reset`: those are reset, taken out of the tree and kept for the next placement of
//! their kind.

use crate::gi::Gi;
use godot::classes::multi_mesh::TransformFormat;
use godot::classes::rendering_server::MultimeshTransformFormat;
use godot::classes::{
    DisplayServer, Material, Mesh, MeshInstance3D, MultiMesh, MultiMeshInstance3D, Node, Node3D,
    PackedScene, RenderingServer, ResourceLoader,
};
use godot::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use wave_forge::ChunkCoord;

/// The method whose presence on a scene's root opts the scene into pooling, and which resets a
/// pooled node before it is reused.
const RESET: &str = "_wave_forge_reset";

/// `ResourceLoader.ThreadLoadStatus` values.
const IN_PROGRESS: i64 = 1;
const LOADED: i64 = 3;

/// How many chunks from the followed one a stage reaches before its MultiMeshes are drawn per
/// block of [`BLOCK`] by [`BLOCK`] chunks: near, a chunk each culls best, and far out a draw per
/// chunk would be tens of thousands.
const BLOCKED_FROM: i32 = 16;
const BLOCK: i32 = 8;

/// Over which part of its stage's reach a plant shrinks into the ground, so none appears or
/// vanishes at once where its chunk arrives or goes.
const SHRINKS_FROM: f32 = 0.75;

/// The floats of an instance in a MultiMesh's buffer: its transform, a colour and custom data.
const INSTANCE_FLOATS: usize = 20;

/// What a kind is drawn with.
enum Binding {
    /// A scene still loading on Godot's loader threads, by its path.
    Loading(GString),
    /// A lone mesh, drawn as a MultiMesh per chunk.
    Mesh(Gd<Mesh>),
    /// A scene that cannot be placed, and why: it failed to load, or its root is not a `Node3D`.
    /// Reported once; its kind places nothing.
    Failed(String),
    /// A scene instantiated as nodes.
    Nodes {
        scene: Gd<PackedScene>,
        /// Its first mesh with where it sits in the scene, which stands in for it beyond the
        /// promotion radius.
        proxy: Option<(Gd<Mesh>, Transform3D)>,
        /// Whether its root defines [`RESET`], so a node freed from a chunk is kept for reuse.
        pooled: bool,
    },
}

/// One thing to place: its kind and its variant of it, where it stands in Godot's world, its id
/// within its chunk, how it sways (a phase as a fraction of a turn and a stiffness) and looks (its
/// random and its first appearance value), which a MultiMesh carries as each instance's custom
/// data for the vegetation shader, and the global illumination it takes part in, which is its
/// content class's: a stage's items all share one.
pub(crate) struct Item {
    pub(crate) kind: String,
    pub(crate) variant: u8,
    pub(crate) look: [f32; 2],
    pub(crate) transform: Transform3D,
    pub(crate) id: i64,
    pub(crate) sway: [f32; 2],
    pub(crate) gi: Gi,
}

/// What a stage's chunk placed: its part of its block's MultiMesh buffers, by kind and variant, the
/// global illumination those take part in, its nodes, and its nodes of pooled scenes by kind.
#[derive(Default)]
struct Placed {
    drawn: BTreeMap<Bound, Vec<f32>>,
    gi: Option<Gi>,
    nodes: Vec<Gd<Node3D>>,
    pooled: BTreeMap<Bound, Vec<Gd<Node3D>>>,
    /// Whether it was placed within the promotion radius.
    near: bool,
}

/// A MultiMesh, its instance and how many it draws.
type Drawn = (Rid, Rid, usize);

/// A kind and the index of one of its bound scenes.
type Bound = (String, usize);

/// Every kind's bindings, one per variant, the chunks waiting to be placed, what each placed, and
/// the nodes of pooled scenes waiting outside the tree to be placed again, by kind and variant. A
/// pool only holds nodes that were placed at once before, so it never outgrows the most its
/// variant has had placed.
#[derive(Default)]
pub(crate) struct Placements {
    bindings: BTreeMap<String, Vec<Binding>>,
    due: BTreeSet<(String, ChunkCoord)>,
    placed: HashMap<(String, ChunkCoord), Placed>,
    /// Each block's MultiMeshes, by its stage and its first chunk, and the
    /// blocks a chunk of changed since they were made.
    blocks: HashMap<(String, ChunkCoord), Vec<Drawn>>,
    stale: BTreeSet<(String, ChunkCoord)>,
    /// How many chunks from the followed one each stage reaches, and a chunk's width in world units.
    reaches: HashMap<String, i32>,
    chunk_width: f32,
    pools: HashMap<Bound, Vec<Gd<Node3D>>>,
}

/// A node a bake made, with the item it stands for; none for a MultiMesh of many.
pub(crate) type Baked<'a> = (Gd<Node3D>, Option<&'a Item>);

/// A node placed: the node, its chunk and its id, for `instance_spawned`.
pub(crate) type Spawned = (Gd<Node3D>, ChunkCoord, i64);

impl Placements {
    /// The bindings of `scenes`, kind to a `PackedScene` or a path to one, or to an array of
    /// them, its variants, whose loading starts on Godot's loader threads. `reaches` is how many
    /// chunks from the followed one each stage is generated.
    ///
    /// # Errors
    /// Naming the kind whose value is none of these or an empty array, or whose path cannot be
    /// loaded.
    pub(crate) fn new(
        scenes: &VarDictionary,
        reaches: HashMap<String, i32>,
        chunk_width: f32,
    ) -> Result<Self, String> {
        let mut bindings = BTreeMap::new();
        for (kind, value) in scenes.iter_shared() {
            let kind = kind.to::<GString>().to_string();
            let variants: Vec<Variant> = match value.try_to::<VarArray>() {
                Ok(array) => array.iter_shared().collect(),
                Err(_) => vec![value],
            };
            if variants.is_empty() {
                return Err(format!("scene of {kind:?}: an empty array of variants"));
            }
            let variants = variants
                .into_iter()
                .map(|value| binding(&kind, &value))
                .collect::<Result<Vec<Binding>, String>>()?;
            bindings.insert(kind, variants);
        }
        Ok(Self {
            bindings,
            reaches,
            chunk_width,
            ..Self::default()
        })
    }

    /// Whether any kind is bound, so the node looks for things to place at all.
    pub(crate) fn any(&self) -> bool {
        !self.bindings.is_empty()
    }

    /// Each kind whose first variant is drawn as a lone mesh with that mesh, once no scene is
    /// still loading; none before.
    pub(crate) fn lone_meshes(&self) -> Option<Vec<(String, Gd<Mesh>)>> {
        let mut meshes = Vec::new();
        for (kind, variants) in &self.bindings {
            for (index, binding) in variants.iter().enumerate() {
                match binding {
                    Binding::Loading(_) => return None,
                    Binding::Mesh(mesh) if index == 0 => {
                        meshes.push((kind.clone(), mesh.clone()));
                    }
                    Binding::Mesh(_) | Binding::Nodes { .. } | Binding::Failed(_) => {}
                }
            }
        }
        Some(meshes)
    }

    /// The kinds bound to a scene.
    pub(crate) fn kinds(&self) -> Vec<String> {
        self.bindings.keys().cloned().collect()
    }

    /// Every placed chunk, by its stage.
    pub(crate) fn held(&self) -> Vec<(String, ChunkCoord)> {
        self.placed.keys().cloned().collect()
    }

    /// A stage's chunk has arrived: it is placed in a later frame.
    pub(crate) fn arrived(&mut self, stage: &str, chunk: ChunkCoord) {
        self.due.insert((stage.to_owned(), chunk));
    }

    /// A stage's chunk was dropped: what it placed is freed.
    pub(crate) fn dropped(&mut self, stage: &str, chunk: ChunkCoord) {
        let key = (stage.to_owned(), chunk);
        self.due.remove(&key);
        if let Some(placed) = self.placed.remove(&key) {
            self.stale.insert(self.block_of(&key));
            self.release(placed);
        }
    }

    /// How many chunks wide the blocks are that `stage` is drawn in.
    fn block_width(&self, stage: &str) -> i32 {
        if self.reaches[stage] >= BLOCKED_FROM {
            BLOCK
        } else {
            1
        }
    }

    /// The block a stage's chunk is drawn in, by its first chunk.
    fn block_of(&self, (stage, chunk): &(String, ChunkCoord)) -> (String, ChunkCoord) {
        let width = self.block_width(stage);
        let first = |at: i32| at.div_euclid(width) * width;
        (
            stage.clone(),
            ChunkCoord::new(first(chunk.x), first(chunk.y), chunk.z),
        )
    }

    /// Makes the MultiMeshes of every block a chunk of changed, of all its chunks have placed.
    fn draw_stale(&mut self, scenario: Rid) {
        let mut rendering = RenderingServer::singleton();
        for block in std::mem::take(&mut self.stale) {
            for (multimesh, instance, _) in self.blocks.remove(&block).unwrap_or_default() {
                rendering.free_rid(instance);
                rendering.free_rid(multimesh);
            }
            let (stage, first) = &block;
            let width = self.block_width(stage);
            let mut buffers: BTreeMap<&Bound, (Gi, Vec<f32>)> = BTreeMap::new();
            for (x, y) in (0..width).flat_map(|y| (0..width).map(move |x| (x, y))) {
                let chunk = ChunkCoord::new(first.x + x, first.y + y, first.z);
                let Some(placed) = self.placed.get(&(stage.clone(), chunk)) else {
                    continue;
                };
                for (bound, part) in &placed.drawn {
                    let gi = placed.gi.expect("a chunk that draws has its items' class");
                    buffers
                        .entry(bound)
                        .or_insert_with(|| (gi, Vec::new()))
                        .1
                        .extend(part);
                }
            }
            let reach = self.reaches[stage] as f32 * self.chunk_width;
            let shrinks = Vector2::new(reach * SHRINKS_FROM, reach);
            let drawn: Vec<Drawn> = buffers
                .into_iter()
                .map(|((kind, variant), (gi, buffer))| {
                    let mesh = match &self.bindings[kind][*variant] {
                        Binding::Mesh(mesh) => mesh,
                        Binding::Nodes { proxy, .. } => {
                            &proxy.as_ref().expect("only a scene with a mesh is drawn").0
                        }
                        Binding::Loading(_) | Binding::Failed(_) => {
                            unreachable!("only a loaded scene is drawn")
                        }
                    };
                    let (multimesh, instance) = multimesh(mesh, &buffer, gi, scenario);
                    // Within a stage that reaches no chunk beyond the followed one, nothing is far
                    // enough to shrink.
                    if reach > 0.0 {
                        rendering.instance_geometry_set_shader_parameter(
                            instance,
                            "wave_forge_shrinks",
                            &shrinks.to_variant(),
                        );
                    }
                    (multimesh, instance, buffer.len() / INSTANCE_FLOATS)
                })
                .collect();
            if !drawn.is_empty() {
                self.blocks.insert(block, drawn);
            }
        }
    }

    /// How many nodes and how many MultiMesh instances are placed.
    pub(crate) fn counts(&self) -> (usize, usize) {
        let nodes = self
            .placed
            .values()
            .map(|placed| placed.nodes.len() + placed.pooled.values().map(Vec::len).sum::<usize>());
        let instances = self.blocks.values().flatten().map(|&(_, _, count)| count);
        (nodes.sum(), instances.sum())
    }

    /// How many MultiMeshes draw what is placed.
    pub(crate) fn draws(&self) -> usize {
        self.blocks.values().map(Vec::len).sum()
    }

    /// How many nodes of pooled scenes wait outside the tree to be placed again.
    pub(crate) fn pooled(&self) -> usize {
        self.pools.values().map(Vec::len).sum()
    }

    /// Chunks waiting to be placed.
    pub(crate) fn pending(&self) -> usize {
        self.due.len()
    }

    /// Places due chunks, and chunks that crossed the promotion radius, nearest `focus` first,
    /// until `budget_ms` is spent and at least one: each chunk's items as `items` gives them, a node
    /// scene's as nodes only where `near` holds. Waits while any scene is still loading. Returns the
    /// nodes placed.
    ///
    /// With them, naming each scene that has just turned out to have failed to load or to have a
    /// root that is not a `Node3D`, once: its kind places nothing, and every other kind places on.
    pub(crate) fn place(
        &mut self,
        holder: &mut Gd<Node>,
        scenario: Rid,
        focus: ChunkCoord,
        budget_ms: f64,
        near: impl Fn(ChunkCoord) -> bool,
        items: impl Fn(&str, ChunkCoord) -> Option<Vec<Item>>,
    ) -> (Vec<Spawned>, Vec<String>) {
        let started = std::time::Instant::now();
        let (loaded, failed) = self.loaded();
        if !loaded {
            return (Vec::new(), failed);
        }
        let crossed: Vec<(String, ChunkCoord)> = self
            .placed
            .iter()
            .filter(|((_, chunk), placed)| placed.near != near(*chunk))
            .map(|(key, _)| key.clone())
            .collect();
        self.due.extend(crossed);
        let mut due: Vec<(String, ChunkCoord)> = self.due.iter().cloned().collect();
        // Compared by reference: a key that cloned the stage's name allocated on every comparison,
        // and with thousands of chunks due, a continent's, the sort alone spent the frame's budget.
        let distance =
            |chunk: &ChunkCoord| (chunk.x - focus.x).abs().max((chunk.y - focus.y).abs());
        due.sort_by(|(a_stage, a), (b_stage, b)| {
            (distance(a), a, a_stage).cmp(&(distance(b), b, b_stage))
        });
        let mut spawned = Vec::new();
        // At least one chunk a frame, so a frame the budget is spent in before the first, a slow
        // one or one with many chunks due, still places.
        for (index, (stage, chunk)) in due.into_iter().enumerate() {
            if index > 0 && started.elapsed().as_secs_f64() * 1000.0 >= budget_ms {
                break;
            }
            let key = (stage, chunk);
            self.due.remove(&key);
            // Released first, so a chunk placed again reuses its own pooled nodes.
            if let Some(old) = self.placed.remove(&key) {
                self.release(old);
            }
            // Dropped since it arrived: nothing to place.
            let Some(items) = items(&key.0, chunk) else {
                continue;
            };
            let by_variant = self.by_variant(&items);
            let mut placed = Placed {
                near: near(chunk),
                gi: items.first().map(|item| item.gi),
                ..Placed::default()
            };
            for ((kind, variant), items) in by_variant {
                match &self.bindings[&kind][variant] {
                    Binding::Mesh(_) => {
                        let part = buffer(&items, Transform3D::IDENTITY);
                        placed.drawn.insert((kind, variant), part);
                    }
                    Binding::Nodes { proxy, .. } if !placed.near => {
                        if let Some((_, offset)) = proxy {
                            let part = buffer(&items, *offset);
                            placed.drawn.insert((kind, variant), part);
                        }
                    }
                    Binding::Nodes { scene, pooled, .. } => {
                        let mut pool =
                            pooled.then(|| self.pools.entry((kind.clone(), variant)).or_default());
                        let mut nodes = Vec::with_capacity(items.len());
                        for item in items {
                            // A pooled node the game freed is gone, not reusable.
                            let reused = pool.as_mut().and_then(|pool| {
                                std::iter::from_fn(|| pool.pop())
                                    .find(|node| node.is_instance_valid())
                            });
                            let mut node = match reused {
                                Some(node) => node,
                                None => scene.try_instantiate_as::<Node3D>().expect(
                                    "a scene whose root is no Node3D failed when it loaded",
                                ),
                            };
                            node.set_transform(item.transform);
                            holder.add_child(&node);
                            spawned.push((node.clone(), chunk, item.id));
                            nodes.push(node);
                        }
                        if *pooled {
                            placed.pooled.insert((kind, variant), nodes);
                        } else {
                            placed.nodes.extend(nodes);
                        }
                    }
                    Binding::Failed(_) => {}
                    Binding::Loading(_) => unreachable!("placing waits for every scene to load"),
                }
            }
            self.stale.insert(self.block_of(&key));
            self.placed.insert(key, placed);
        }
        self.draw_stale(scenario);
        (spawned, failed)
    }

    /// Plain nodes standing for `items`, for a scene of their own
    /// (`WaveForgeStages::bake`): a `MultiMeshInstance3D` per kind drawn as a MultiMesh, holding a
    /// `MultiMesh` of its mesh with every item's transform and sway, and an instance of its scene
    /// per item of a kind placed as nodes, wherever the followed position is, with the item it
    /// stands for.
    ///
    /// # Errors
    /// While a kind's scene is still loading, naming it.
    pub(crate) fn baked<'a>(&self, items: &'a [Item]) -> Result<Vec<Baked<'a>>, String> {
        let mut nodes = Vec::new();
        for ((kind, variant), items) in self.by_variant(items) {
            match &self.bindings[&kind][variant] {
                Binding::Mesh(mesh) => {
                    let mut multimesh = MultiMesh::new_gd();
                    multimesh.set_transform_format(TransformFormat::TRANSFORM_3D);
                    // The layout `buffer` writes: a colour and custom data per instance.
                    multimesh.set_use_colors(true);
                    multimesh.set_use_custom_data(true);
                    multimesh.set_mesh(mesh);
                    multimesh.set_instance_count(items.len() as i32);
                    multimesh.set_buffer(&PackedFloat32Array::from(buffer(
                        &items,
                        Transform3D::IDENTITY,
                    )));
                    let mut instance = MultiMeshInstance3D::new_alloc();
                    instance.set_name(&if variant == 0 {
                        kind.clone()
                    } else {
                        format!("{kind}{variant}")
                    });
                    instance.set_multimesh(&multimesh);
                    instance.set_gi_mode(items[0].gi.mode());
                    nodes.push((instance.upcast(), None));
                }
                Binding::Nodes { scene, .. } => {
                    for item in items {
                        let mut node = scene
                            .try_instantiate_as::<Node3D>()
                            .ok_or_else(|| format!("the scene of {kind:?} is not a Node3D"))?;
                        node.set_transform(item.transform);
                        nodes.push((node, Some(item)));
                    }
                }
                Binding::Loading(path) => {
                    return Err(format!(
                        "the scene of {kind:?} is still loading from {path}"
                    ));
                }
                Binding::Failed(why) => return Err(format!("the scene of {kind:?} {why}")),
            }
        }
        Ok(nodes)
    }

    /// Frees everything placed and every pooled node, and forgets what was due.
    pub(crate) fn clear(&mut self) {
        self.due.clear();
        self.stale.clear();
        for (_, placed) in self.placed.drain() {
            free(
                placed
                    .nodes
                    .into_iter()
                    .chain(placed.pooled.into_values().flatten()),
            );
        }
        let mut rendering = RenderingServer::singleton();
        for (multimesh, instance, _) in self.blocks.drain().flat_map(|(_, drawn)| drawn) {
            rendering.free_rid(instance);
            rendering.free_rid(multimesh);
        }
        for (_, pool) in self.pools.drain() {
            for node in pool {
                // Out of the tree, so nothing else frees it; the game may have freed it already.
                if node.is_instance_valid() {
                    node.free();
                }
            }
        }
    }

    /// Frees what a chunk placed, except its nodes of pooled scenes, which are reset and moved out
    /// of the tree into their kind's pool. A node the game freed or queued for freeing is left to
    /// the game.
    fn release(&mut self, placed: Placed) {
        free(placed.nodes.into_iter());
        for (bound, nodes) in placed.pooled {
            let pool = self.pools.entry(bound).or_default();
            for mut node in nodes {
                if !node.is_instance_valid() || node.is_queued_for_deletion() {
                    continue;
                }
                node.call(RESET, &[]);
                if let Some(mut parent) = node.get_parent() {
                    parent.remove_child(&node);
                }
                pool.push(node);
            }
        }
    }

    /// `items` by kind and the index of the variant each is drawn with: its variant, past the
    /// scenes bound to its kind counted round them again.
    fn by_variant<'a>(&self, items: &'a [Item]) -> BTreeMap<Bound, Vec<&'a Item>> {
        let mut by_variant: BTreeMap<Bound, Vec<&Item>> = BTreeMap::new();
        for item in items {
            let variant = usize::from(item.variant) % self.bindings[&item.kind].len();
            by_variant
                .entry((item.kind.clone(), variant))
                .or_default()
                .push(item);
        }
        by_variant
    }

    /// Whether every scene has loaded or failed, classifying those that just did, and why each
    /// that just failed did.
    fn loaded(&mut self) -> (bool, Vec<String>) {
        let mut loader = ResourceLoader::singleton();
        let mut all = true;
        let mut failed = Vec::new();
        for (kind, binding) in self
            .bindings
            .iter_mut()
            .flat_map(|(kind, variants)| variants.iter_mut().map(move |binding| (kind, binding)))
        {
            let Binding::Loading(path) = binding else {
                continue;
            };
            let status = loader.call("load_threaded_get_status", &[path.to_variant()]);
            *binding = match status.try_to::<i64>() {
                Ok(IN_PROGRESS) => {
                    all = false;
                    continue;
                }
                Ok(LOADED) => match loader
                    .call("load_threaded_get", &[path.to_variant()])
                    .try_to::<Gd<PackedScene>>()
                {
                    Ok(scene) => classify(&scene),
                    Err(_) => Binding::Failed(format!("{path} is not a PackedScene")),
                },
                _ => Binding::Failed(format!("{path} failed to load")),
            };
            if let Binding::Failed(why) = binding {
                failed.push(format!("scene of {kind:?}: {why}"));
            }
        }
        (all, failed)
    }
}

/// The binding of `value` for `kind`: a `PackedScene`, or a path to one whose loading starts on
/// Godot's loader threads.
fn binding(kind: &str, value: &Variant) -> Result<Binding, String> {
    // A scene that is already here and cannot be placed is refused now, with the others.
    let classified = |scene: &Gd<PackedScene>| match classify(scene) {
        Binding::Failed(why) => Err(format!("scene of {kind:?}: {why}")),
        binding => Ok(binding),
    };
    if let Ok(scene) = value.try_to::<Gd<PackedScene>>() {
        return classified(&scene);
    }
    let Ok(path) = value.try_to::<GString>() else {
        return Err(format!(
            "scene of {kind:?}: a PackedScene or a path to one, or an array of them, not {value}"
        ));
    };
    // A headless Godot's dummy renderer cannot create meshes and materials on several threads at
    // once: dozens of mesh scenes loading on loader threads printed "Attempting to initialize the
    // wrong RID" and could crash it. Headless, a scene loads here, on Godot's main thread.
    if DisplayServer::singleton().get_name() == "headless" {
        let scene = ResourceLoader::singleton()
            .load(&path)
            .and_then(|resource| resource.try_cast::<PackedScene>().ok())
            .ok_or_else(|| format!("scene of {kind:?}: {path} could not be loaded"))?;
        return classified(&scene);
    }
    // godot-rust leaves the threaded loader out of builds with its thread safeguards, because a
    // Rust resource loaded on a loader thread aborts the process
    // (docs/architecture/engine-integration.md); a plain scene holds none.
    let started = ResourceLoader::singleton().call(
        "load_threaded_request",
        &[path.to_variant(), "PackedScene".to_variant()],
    );
    if started.try_to::<i64>().ok() != Some(0) {
        return Err(format!("scene of {kind:?}: {path} could not be loaded"));
    }
    Ok(Binding::Loading(path))
}

/// How a scene is drawn: as a MultiMesh when its root is a lone `MeshInstance3D` without a script
/// holding a mesh, otherwise as nodes.
fn classify(scene: &Gd<PackedScene>) -> Binding {
    let Some(root) = scene.instantiate() else {
        return Binding::Failed("cannot be instantiated".to_owned());
    };
    if root.clone().try_cast::<Node3D>().is_err() {
        let class = root.get_class();
        root.free();
        return Binding::Failed(format!("has a {class} at its root, not a Node3D"));
    }
    let lone = root.get_child_count() == 0 && root.get_script().is_none();
    let mesh = root
        .clone()
        .try_cast::<MeshInstance3D>()
        .ok()
        .and_then(|instance| {
            instance
                .get_mesh()
                .map(|mesh| with_overrides(&instance, mesh))
        });
    let binding = match mesh {
        Some(mesh) if lone => Binding::Mesh(mesh),
        _ => Binding::Nodes {
            scene: scene.clone(),
            proxy: meshes(&root, Transform3D::IDENTITY).into_iter().next(),
            pooled: root.has_method(RESET),
        },
    };
    root.free();
    binding
}

/// `mesh` as `instance` draws it: a MultiMesh draws only a mesh, so a copy of it takes the
/// instance's material override, or else its surface override materials, on its surfaces.
fn with_overrides(instance: &Gd<MeshInstance3D>, mesh: Gd<Mesh>) -> Gd<Mesh> {
    let overrides: Vec<Option<Gd<Material>>> = (0..mesh.get_surface_count())
        .map(|surface| {
            instance
                .get_material_override()
                .or_else(|| instance.get_surface_override_material(surface))
        })
        .collect();
    if overrides.iter().all(Option::is_none) {
        return mesh;
    }
    let mut copy = mesh.duplicate_resource();
    for (surface, material) in overrides.iter().enumerate() {
        if let Some(material) = material {
            copy.surface_set_material(surface as i32, material);
        }
    }
    copy
}

/// Every mesh under `node`, depth first, with where it sits relative to the scene's root, given
/// that `node` sits at `at`.
pub(crate) fn meshes(node: &Gd<Node>, at: Transform3D) -> Vec<(Gd<Mesh>, Transform3D)> {
    let mut found = Vec::new();
    if let Ok(instance) = node.clone().try_cast::<MeshInstance3D>()
        && let Some(mesh) = instance.get_mesh()
    {
        found.push((mesh, at));
    }
    for child in node.get_children().iter_shared() {
        let placed = child
            .clone()
            .try_cast::<Node3D>()
            .map_or(at, |child| at * child.get_transform());
        found.extend(meshes(&child, placed));
    }
    found
}

/// A MultiMesh of `mesh` for every instance in `buffer`, drawn in `scenario`: the MultiMesh and its
/// instance.
fn multimesh(mesh: &Gd<Mesh>, buffer: &[f32], gi: Gi, scenario: Rid) -> (Rid, Rid) {
    let mut rendering = RenderingServer::singleton();
    let multimesh = rendering.multimesh_create();
    rendering.multimesh_set_mesh(multimesh, mesh.get_rid());
    rendering
        .multimesh_allocate_data_ex(
            multimesh,
            (buffer.len() / INSTANCE_FLOATS) as i32,
            MultimeshTransformFormat::TRANSFORM_3D,
        )
        .color_format(true)
        .custom_data_format(true)
        .done();
    rendering.multimesh_set_buffer(multimesh, &PackedFloat32Array::from(buffer));
    let instance = rendering.instance_create2(multimesh, scenario);
    gi.apply(instance);
    (multimesh, instance)
}

/// A MultiMesh's buffer of `items`, each standing at its transform times `offset`: its transform's
/// rows, a white colour, and each item's sway and look as custom data.
fn buffer(items: &[&Item], offset: Transform3D) -> Vec<f32> {
    items
        .iter()
        .flat_map(|item| {
            let Transform3D { basis, origin } = item.transform * offset;
            let [a, b, c] = basis.rows;
            let [phase, stiffness] = item.sway;
            // Apart rather than packed, since Compatibility keeps custom data at half precision.
            let [random, appearance] = item.look;
            [
                a.x, a.y, a.z, origin.x, b.x, b.y, b.z, origin.y, c.x, c.y, c.z, origin.z, 1.0,
                1.0, 1.0, 1.0, phase, stiffness, random, appearance,
            ]
        })
        .collect()
}

/// Frees nodes a chunk placed. One the game freed already is left alone.
fn free(nodes: impl Iterator<Item = Gd<Node3D>>) {
    for mut node in nodes {
        if node.is_instance_valid() {
            node.queue_free();
        }
    }
}
