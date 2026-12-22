//! The sea: a plane at the pack's water level under the followed chunk, drawn with the node's
//! `sea_material` through the rendering server (docs/reference/godot.md, "Ground and colliders").
//! It covers the pack's level only; a lake above it is not drawn. Where the chunks around the
//! followed one draw their own water, the sea's among it, the plane leaves a hole over them, so the
//! coasts there are the chunks' water, tinted by its depth, and the plane is the sea beyond.

use godot::classes::mesh::{ArrayType, PrimitiveType};
use godot::classes::{ArrayMesh, Material, RenderingServer};
use godot::obj::EngineEnum;
use godot::prelude::*;

/// The depth, in world units, every vertex of the plane carries in its second UV's x, as a water
/// mesh carries its own: deep enough that the reference water shader draws it as open sea.
const DEEP: f32 = 1000.0;

/// How many rings a curved sea is made of, and the innermost's width as a share of the outermost's: a
/// ring is about a sixth narrower than the one around it, so its squares stray from the curve by
/// far less than a pixel at any distance.
const CURVED_RINGS: i32 = 48;
const NARROWEST: f32 = 0.0002;

/// Has the water shader curve `instance` away with the planet: an instance's own value, so a game's
/// water material stays the one resource it can change while it is drawn.
pub(crate) fn curve_water(instance: Rid, curvature: f32) {
    RenderingServer::singleton().instance_geometry_set_shader_parameter(
        instance,
        "wave_forge_curvature",
        &curvature.to_variant(),
    );
}

/// A plane drawn at the sea's level, centred under the followed chunk.
pub(crate) struct Sea {
    /// Kept so the mesh the instance draws lives as long as it.
    _mesh: Gd<ArrayMesh>,
    instance: Rid,
    height: f32,
    /// The hole left for the chunks' own water, along Godot's x and z; zero for none.
    pub(crate) hole: [f32; 2],
}

impl Sea {
    /// A plane `side` units square at `height` in Godot's world, with a hole `hole` units along
    /// Godot's x and z (none where either is 0) whose centre lies `shift` from the plane's, drawn
    /// with `material` in `scenario`, which its shader drops by `curvature` times the square of the
    /// distance from the camera.
    pub(crate) fn new(
        material: &Gd<Material>,
        side: f32,
        hole: [f32; 2],
        shift: [f32; 2],
        height: f32,
        curvature: f32,
        scenario: Rid,
    ) -> Self {
        let (outer, inner) = (side / 2.0, [hole[0] / 2.0, hole[1] / 2.0]);
        let holed = hole[0] > 0.0 && hole[1] > 0.0;
        // Square rings from the outer edge in to the hole, or to the centre without one. A curved sea
        // takes rings close enough together, and squares along each, for the shader to bend it.
        let (rings, along) = if curvature > 0.0 {
            (CURVED_RINGS, 32)
        } else {
            (1, 1)
        };
        let mut vertices = PackedVector3Array::new();
        for ring in 0..=rings {
            let share = ring as f32 / rings as f32;
            let innermost = if holed { inner } else { [0.0, 0.0] };
            // Each ring is a fixed share narrower than the one around it, down to the last.
            let narrower = if ring == rings {
                0.0
            } else {
                NARROWEST.powf(share)
            };
            let half = innermost.map(|inner| inner + (outer - inner) * narrower);
            let centre = shift.map(|shift| if holed { shift * (1.0 - narrower) } else { 0.0 });
            for (corner, next) in [
                ([-1.0, -1.0], [1.0, -1.0]),
                ([1.0, -1.0], [1.0, 1.0]),
                ([1.0, 1.0], [-1.0, 1.0]),
                ([-1.0, 1.0], [-1.0, -1.0]),
            ] {
                for k in 0..along {
                    let t = k as f32 / along as f32;
                    let at = [0, 1].map(|axis: usize| {
                        let place = corner[axis] + (next[axis] - corner[axis]) * t;
                        place * half[axis] + centre[axis]
                    });
                    vertices.push(Vector3::new(at[0], 0.0, at[1]));
                }
            }
        }
        // Clockwise seen from above, as Godot's front faces are.
        let round = 4 * along;
        let indices: Vec<i32> = (0..rings)
            .flat_map(|ring| (0..round).map(move |k| (ring * round, k)))
            .flat_map(|(first, k)| {
                let next = (k + 1) % round;
                let (a, b) = (first + k, first + next);
                let (c, d) = (a + round, b + round);
                [a, b, c, b, d, c]
            })
            .collect();
        let count = vertices.len();
        let normals = PackedVector3Array::from(vec![Vector3::UP; count].as_slice());
        let depths = PackedVector2Array::from(vec![Vector2::new(DEEP, 0.0); count].as_slice());
        let mut arrays = VarArray::new();
        arrays.resize(ArrayType::MAX.ord() as usize, &Variant::nil());
        arrays.set(ArrayType::VERTEX.ord() as usize, &vertices.to_variant());
        arrays.set(ArrayType::NORMAL.ord() as usize, &normals.to_variant());
        arrays.set(ArrayType::TEX_UV2.ord() as usize, &depths.to_variant());
        arrays.set(
            ArrayType::INDEX.ord() as usize,
            &PackedInt32Array::from(indices.as_slice()).to_variant(),
        );
        let mut mesh = ArrayMesh::new_gd();
        mesh.add_surface_from_arrays(PrimitiveType::TRIANGLES, &arrays);
        mesh.surface_set_material(0, material);
        let mut rendering = RenderingServer::singleton();
        let instance = rendering.instance_create2(mesh.get_rid(), scenario);
        if curvature > 0.0 {
            curve_water(instance, curvature);
            let drop = 2.0 * outer * outer * curvature;
            let bounds = Aabb::new(
                Vector3::new(-outer, -drop, -outer),
                Vector3::new(side, drop, side),
            );
            rendering.instance_set_custom_aabb(instance, bounds);
        }
        Self {
            _mesh: mesh,
            instance,
            height,
            hole,
        }
    }

    /// Centres the plane under `centre`, in Godot's world, at the sea's level.
    pub(crate) fn place(&self, centre: Vector3) {
        let at = Transform3D::IDENTITY.translated(Vector3::new(centre.x, self.height, centre.z));
        RenderingServer::singleton().instance_set_transform(self.instance, at);
    }
}

impl Drop for Sea {
    fn drop(&mut self) {
        RenderingServer::singleton().free_rid(self.instance);
    }
}
