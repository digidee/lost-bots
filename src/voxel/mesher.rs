//! Watertight solid crust mesher with fluid and cutaway tunnel surfaces.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use super::{CHUNK, FACE_CHUNKS, LAYER_H, PLANET_R, SEA_LEVEL, TileCoord, World, cube_to_sphere, step_tile};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub color: [f32; 3],
    pub normal: [f32; 3],
    pub emissive: f32,
    pub aux: f32,
}

#[derive(Clone, Debug, Default)]
pub struct ChunkMesh { pub vertices: Vec<MeshVertex>, pub indices: Vec<u32> }

#[derive(Clone, Copy, PartialEq, Eq)]
enum MeshMode { Opaque, Water }

fn radius_at(height: u8) -> f32 { PLANET_R + height as f32 * LAYER_H }
fn corner(face: super::Face, u: u32, v: u32, du: f32, dv: f32) -> Vec3 { cube_to_sphere(face, u as f32 + du, v as f32 + dv) }

fn quad(mesh: &mut ChunkMesh, points: [Vec3; 4], normal: Vec3, color: [f32; 3], emissive: f32, aux: f32) {
    let base = mesh.vertices.len() as u32;
    mesh.vertices.extend(points.into_iter().map(|point| MeshVertex { pos: point.to_array(), color, normal: normal.to_array(), emissive, aux }));
    mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

#[allow(clippy::too_many_arguments)]
fn surface_tile(mesh: &mut ChunkMesh, world: &World, tile: TileCoord) {
    let height = world.height(tile);
    let block = world.surface_block(tile);
    let color = block.color();
    let points = [corner(tile.face, tile.u, tile.v, 0.0, 0.0), corner(tile.face, tile.u, tile.v, 1.0, 0.0), corner(tile.face, tile.u, tile.v, 1.0, 1.0), corner(tile.face, tile.u, tile.v, 0.0, 1.0)].map(|point| point * radius_at(height));
    quad(mesh, points, tile.normal(), color, block.emissive(), 0.0);
    let walls = [
        (1, 0, tile.face.u_axis(), [(1.0, 0.0), (1.0, 1.0)]),
        (-1, 0, -tile.face.u_axis(), [(0.0, 1.0), (0.0, 0.0)]),
        (0, 1, tile.face.v_axis(), [(1.0, 1.0), (0.0, 1.0)]),
        (0, -1, -tile.face.v_axis(), [(0.0, 0.0), (1.0, 0.0)]),
    ];
    for (du, dv, normal, ends) in walls {
        let neighbor = step_tile(tile, du, dv);
        let neighbor_height = if world.is_dirty(neighbor.face, neighbor.u / CHUNK, neighbor.v / CHUNK) { 0 } else { world.height(neighbor) };
        let neighbor_height = if neighbor_height == 0 { 0 } else { world.height(neighbor) };
        if neighbor_height >= height { continue; }
        let top_radius = radius_at(height);
        let bottom_radius = radius_at(neighbor_height);
        let side = [color[0] * 0.72, color[1] * 0.72, color[2] * 0.72];
        let points = [
            corner(tile.face, tile.u, tile.v, ends[0].0, ends[0].1) * top_radius,
            corner(tile.face, tile.u, tile.v, ends[0].0, ends[0].1) * bottom_radius,
            corner(tile.face, tile.u, tile.v, ends[1].0, ends[1].1) * bottom_radius,
            corner(tile.face, tile.u, tile.v, ends[1].0, ends[1].1) * top_radius,
        ];
        quad(mesh, points, normal, side, block.emissive() * 0.75, 0.0);
    }
}

fn tunnel_tile(mesh: &mut ChunkMesh, world: &World, tile: TileCoord, depth: u8) {
    let radius = PLANET_R - depth as f32 * LAYER_H * 2.0;
    let points = [corner(tile.face, tile.u, tile.v, 0.0, 0.0), corner(tile.face, tile.u, tile.v, 1.0, 0.0), corner(tile.face, tile.u, tile.v, 1.0, 1.0), corner(tile.face, tile.u, tile.v, 0.0, 1.0)].map(|point| point * radius);
    quad(mesh, points, -tile.normal(), [0.26, 0.22, 0.18], 0.0, 0.0);
    let next = step_tile(tile, 1, 0);
    if world.underground_cell(next, depth) != super::UndergroundCell::Tunnel {
        let wall = [
            corner(tile.face, tile.u, tile.v, 1.0, 0.0) * radius,
            corner(tile.face, tile.u, tile.v, 1.0, 0.0) * (radius + LAYER_H),
            corner(tile.face, tile.u, tile.v, 1.0, 1.0) * (radius + LAYER_H),
            corner(tile.face, tile.u, tile.v, 1.0, 1.0) * radius,
        ];
        quad(mesh, wall, tile.face.u_axis(), [0.34, 0.29, 0.24], 0.0, 0.0);
    }
}

fn mesh_chunk(world: &World, discovered: &[u8], face: super::Face, cx: u32, cy: u32, mode: MeshMode) -> ChunkMesh {
    let mut mesh = ChunkMesh::default();
    for du in 0..CHUNK {
        for dv in 0..CHUNK {
            let tile = TileCoord::new(face, cx * CHUNK + du, cy * CHUNK + dv);
            if discovered.get(tile.index()).copied().unwrap_or(0) == 0 { continue; }
            if mode == MeshMode::Water {
                if world.height(tile) < SEA_LEVEL {
                    let radius = PLANET_R + (SEA_LEVEL as f32 - 0.12) * LAYER_H;
                    let points = [corner(face, tile.u, tile.v, 0.0, 0.0), corner(face, tile.u, tile.v, 1.0, 0.0), corner(face, tile.u, tile.v, 1.0, 1.0), corner(face, tile.u, tile.v, 0.0, 1.0)].map(|point| point * radius);
                    quad(&mut mesh, points, tile.normal(), world.water_tint, world.ocean_glow, 0.0);
                }
            } else {
                surface_tile(&mut mesh, world, tile);
                if world.cutaway_mode.is_active() {
                    for depth in 1..=super::MAX_UNDERGROUND_DEPTH {
                        if world.underground_cell(tile, depth) == super::UndergroundCell::Tunnel { tunnel_tile(&mut mesh, world, tile, depth); }
                    }
                }
            }
        }
    }
    mesh
}

pub fn remesh_dirty(world: &mut World) -> Vec<(super::Face, u32, u32, ChunkMesh, ChunkMesh)> {
    remesh_dirty_known(world, &vec![255; 6 * super::FACE_TILES])
}

pub fn remesh_dirty_known(world: &mut World, discovered: &[u8]) -> Vec<(super::Face, u32, u32, ChunkMesh, ChunkMesh)> {
    let mut output = Vec::new();
    for face in super::Face::ALL {
        for cx in 0..FACE_CHUNKS {
            for cy in 0..FACE_CHUNKS {
                if !world.is_dirty(face, cx, cy) { continue; }
                let opaque = mesh_chunk(world, discovered, face, cx, cy, MeshMode::Opaque);
                let water = mesh_chunk(world, discovered, face, cx, cy, MeshMode::Water);
                output.push((face, cx, cy, opaque, water));
            }
        }
    }
    for (face, cx, cy, _, _) in &output { world.clear_dirty(*face, *cx, *cy); }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn solid_crust_and_cutaway_tunnels_emit_geometry() {
        let mut world = World::new(1);
        let tile = TileCoord::new(super::super::Face::PosY, 16, 16);
        world.underground.overrides.insert((tile, 1), super::super::UndergroundCell::Tunnel);
        world.cutaway_mode = super::super::CutawayMode::Crust;
        world.dirty_all();
        let meshes = remesh_dirty_known(&mut world, &vec![255; 6 * super::super::FACE_TILES]);
        assert!(meshes.iter().map(|entry| entry.3.vertices.len() + entry.4.vertices.len()).sum::<usize>() > 24_576 * 4);
    }
}
