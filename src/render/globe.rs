//! Atmospheric shell renderer data: procedural UV-sphere mesh
//! (128 rings × 256 segments, CCW outward normals) shared by the rim halo
//! and the drifting cloud shell around the 360° voxel planet.

use bytemuck::{Pod, Zeroable};

pub const GLOBE_RINGS: usize = 128;
pub const GLOBE_SEGS: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GlobeVertex {
    pub pos: [f32; 3], // unit sphere
    pub uv: [f32; 2],
}

pub type GlobeVert = GlobeVertex;

/// Tilted annulus with radial UVs, suitable for a double-sided ring pipeline.
pub fn ring_mesh(inner_r: f32, outer_r: f32, segs: usize) -> (Vec<GlobeVert>, Vec<u32>) {
    let tilt_x = 24.0f32.to_radians();
    let tilt_z = 24.0f32.to_radians();
    let (sx, cx) = (tilt_x.sin(), tilt_x.cos());
    let (sz, cz) = (tilt_z.sin(), tilt_z.cos());
    let mut v = Vec::with_capacity(2 * (segs + 1));
    for ring in 0..2 {
        let radius = if ring == 0 { inner_r } else { outer_r };
        for j in 0..=segs {
            let angle = std::f32::consts::TAU * j as f32 / segs as f32;
            let x = radius * angle.cos();
            let z = radius * angle.sin();
            let y = -z * sx;
            let z = z * cx;
            v.push(GlobeVert {
                pos: [cz * x - sz * y, sz * x + cz * y, z],
                uv: [ring as f32, j as f32 / segs as f32],
            });
        }
    }
    let stride = (segs + 1) as u32;
    let mut idx = Vec::with_capacity(segs * 6);
    for j in 0..segs {
        let inner = j as u32;
        let outer = stride + inner;
        idx.extend_from_slice(&[inner, outer, inner + 1, inner + 1, outer, outer + 1]);
    }
    (v, idx)
}

/// UV sphere, CCW outward winding (FrontFace::Ccw golden rule), uv = (lon, lat).
pub fn uv_sphere_mesh() -> (Vec<GlobeVertex>, Vec<u32>) {
    let mut v = Vec::with_capacity((GLOBE_RINGS + 1) * (GLOBE_SEGS + 1));
    let mut idx = Vec::new();
    for i in 0..=GLOBE_RINGS {
        let theta = std::f32::consts::PI * (i as f32) / (GLOBE_RINGS as f32);
        let (st, ct) = (theta.sin(), theta.cos());
        for j in 0..=GLOBE_SEGS {
            let phi = std::f32::consts::TAU * (j as f32) / (GLOBE_SEGS as f32);
            v.push(GlobeVertex {
                pos: [st * phi.cos(), ct, st * phi.sin()],
                uv: [j as f32 / GLOBE_SEGS as f32, i as f32 / GLOBE_RINGS as f32],
            });
        }
    }
    // Winding: (v00, v11, v10) + (v00, v01, v11) is CCW viewed from outside.
    for i in 0..GLOBE_RINGS {
        for j in 0..GLOBE_SEGS {
            let v00 = (i * (GLOBE_SEGS + 1) + j) as u32;
            let v10 = v00 + (GLOBE_SEGS + 1) as u32;
            let v01 = v00 + 1;
            let v11 = v10 + 1;
            idx.extend_from_slice(&[v00, v11, v10, v00, v01, v11]);
        }
    }
    (v, idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_topology_radial_bounds_and_indices() {
        let (v, idx) = ring_mesh(92.0, 148.0, 128);
        assert_eq!(v.len(), 2 * 129);
        assert_eq!(idx.len(), 128 * 6);
        let mut min_r = f32::INFINITY;
        let mut max_r = 0.0f32;
        for (i, vertex) in v.iter().enumerate() {
            let radius = (vertex.pos[0].powi(2) + vertex.pos[1].powi(2) + vertex.pos[2].powi(2)).sqrt();
            min_r = min_r.min(radius);
            max_r = max_r.max(radius);
            assert_eq!(vertex.uv[0], if i < 129 { 0.0 } else { 1.0 });
            assert!((0.0..=1.0).contains(&vertex.uv[1]));
        }
        assert!((min_r - 92.0).abs() < 1e-4);
        assert!((max_r - 148.0).abs() < 1e-4);
        assert!(v.iter().any(|vertex| vertex.pos[1].abs() > 1.0));
        assert!(idx.iter().all(|&index| (index as usize) < v.len()));
    }

    #[test]
    fn ring_normal_is_orthogonal_to_all_ring_vertices() {
        let (vertices, _) = ring_mesh(92.0, 148.0, 128);
        let normal = [-0.371572, 0.834565, 0.406737];
        for vertex in vertices {
            let dot = normal[0] * vertex.pos[0] + normal[1] * vertex.pos[1] + normal[2] * vertex.pos[2];
            assert!(dot.abs() < 1e-4, "ring normal dot vertex: {dot}");
        }
    }

    #[test]
    fn sphere_topology_and_uvs() {
        let (v, idx) = uv_sphere_mesh();
        assert_eq!(v.len(), (GLOBE_RINGS + 1) * (GLOBE_SEGS + 1));
        assert_eq!(idx.len(), GLOBE_RINGS * GLOBE_SEGS * 6);
        // Unit radius everywhere.
        for vx in &v {
            let r = (vx.pos[0] * vx.pos[0] + vx.pos[1] * vx.pos[1] + vx.pos[2] * vx.pos[2]).sqrt();
            assert!((r - 1.0).abs() < 1e-4, "radius {r}");
        }
        // uv corners.
        assert_eq!(v[0].uv, [0.0, 0.0]);
        let last = v.len() - 1;
        assert!((v[last].uv[0] - 1.0).abs() < 1e-6);
        assert!((v[last].uv[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn sphere_winding_ccw_outward() {
        let (v, idx) = uv_sphere_mesh();
        for tri in idx.chunks(3) {
            let p = |k: usize| v[tri[k] as usize].pos;
            let e1 = [p(1)[0] - p(0)[0], p(1)[1] - p(0)[1], p(1)[2] - p(0)[2]];
            let e2 = [p(2)[0] - p(0)[0], p(2)[1] - p(0)[1], p(2)[2] - p(0)[2]];
            let cross = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let centroid = [
                (p(0)[0] + p(1)[0] + p(2)[0]) / 3.0,
                (p(0)[1] + p(1)[1] + p(2)[1]) / 3.0,
                (p(0)[2] + p(1)[2] + p(2)[2]) / 3.0,
            ];
            let dot: f32 = cross.iter().zip(centroid).map(|(a, b)| a * b).sum();
            // Pole-cap triangles are degenerate (zero area): skip them.
            let area2: f32 = cross.iter().map(|c| c * c).sum();
            if area2 < 1e-12 {
                continue;
            }
            assert!(dot > 0.0, "CW triangle: dot {dot}");
        }
    }
}
