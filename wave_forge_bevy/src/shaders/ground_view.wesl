// The vertices of Wave Forge's reference ground and water for Bevy, in the main pass and in the
// prepass and the shadows alike (docs/reference/bevy.md, "Far ground in levels"): a far ground's
// vertices move onto the next, coarser level as they near the distance their level ends at, and all
// of them drop by the curve of the planet. The vertex() of
// `wave_forge_godot/godot/addons/wave_forge/shaders/ground.gdshader` does the same for Godot.
import bevy_pbr::render::{mesh_functions, view_transformations::position_world_to_clip};

@if(PREPASS_PIPELINE)
import bevy_pbr::prepass::io::{Vertex, VertexOutput, decompress_vertex};
@else
import bevy_pbr::render::forward_io::{Vertex, VertexOutput, decompress_vertex};

// What `GroundView` in materials.rs writes.
struct GroundView {
    focus: vec2<f32>,
    span: vec2<f32>,
    curvature: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(114) var<storage, read> ground_view: GroundView;
@if(VERTEX_UVS_B)
@group(constants::MATERIAL_BIND_GROUP) @binding(113) var<uniform> morph: vec2<f32>;

@vertex
fn vertex(vertex_in: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let in = decompress_vertex(vertex_in, vertex_in.instance_index);
    let world_from_local = mesh_functions::get_world_from_local(vertex_in.instance_index);
    var local = in.position;
@if(VERTEX_NORMALS)
    var normal = in.normal;
    var world = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(local, 1.0));
    // `far_ground_mesh` in stages.rs puts the next level's height and normal in the two UVs.
@if(VERTEX_UVS_A && VERTEX_UVS_B) {
    let chunks = abs(world.xz - ground_view.focus) / ground_view.span;
    let moved = clamp((max(chunks.x, chunks.y) - morph.x) / (morph.y - morph.x), 0.0, 1.0);
    local.y = mix(local.y, in.uv.x, moved);
    let across = vec2<f32>(in.uv.y, in.uv_b.x);
    let coarser = vec3<f32>(across.x, sqrt(max(1.0 - dot(across, across), 0.0)), across.y);
@if(VERTEX_NORMALS)
    normal = normalize(mix(normal, coarser, moved));
    world = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(local, 1.0));
}
    let away = world.xz - ground_view.focus;
    world.y -= dot(away, away) * ground_view.curvature;
    out.world_position = world;
    out.position = position_world_to_clip(world.xyz);
@if(PREPASS_PIPELINE && UNCLIPPED_DEPTH_ORTHO_EMULATION) {
    out.unclipped_depth = out.position.z;
    out.position.z = min(out.position.z, 1.0);
}
@if(VERTEX_UVS_A)
    out.uv = in.uv;
@if(VERTEX_UVS_B)
    out.uv_b = in.uv_b;
@if(VERTEX_NORMALS && (!PREPASS_PIPELINE || NORMAL_PREPASS_OR_DEFERRED_PREPASS))
    out.world_normal = mesh_functions::mesh_normal_local_to_world(normal, vertex_in.instance_index);
@if(VERTEX_TANGENTS && (!PREPASS_PIPELINE || NORMAL_PREPASS_OR_DEFERRED_PREPASS))
    out.world_tangent = mesh_functions::mesh_tangent_local_to_world(world_from_local, in.tangent, vertex_in.instance_index);
@if(VERTEX_COLORS)
    out.color = in.color;
@if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    out.previous_world_position = world;
@if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = vertex_in.instance_index;
@if(VISIBILITY_RANGE_DITHER)
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(vertex_in.instance_index, world_from_local[3]);
    return out;
}
