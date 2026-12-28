//! Watertight spherical crust mesher with baked AO, geological strata,
//! sea-level fluids, and complete cutaway tunnel geometry.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use super::{
    cube_to_sphere, step_tile, TileCoord, UndergroundCell, World, CHUNK, FACE_CHUNKS, LAYER_H,
    PLANET_R, SEA_LEVEL,
};
use super::block::Block;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub color: [f32; 3],
    pub normal: [f32; 3],
    pub emissive: f32,
    pub aux: f32,
    /// Box-projected object-space UV for GLB hero models; zero for voxels/cubes.
    pub uv: [f32; 2],
}

#[derive(Clone, Debug, Default)]
pub struct ChunkMesh {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MeshMode {
    Opaque,
    Water,
}

fn radius_at(height: u8) -> f32 {
    PLANET_R + height as f32 * LAYER_H
}

fn corner(face: super::Face, u: u32, v: u32, du: f32, dv: f32) -> Vec3 {
    cube_to_sphere(face, u as f32 + du, v as f32 + dv)
}

fn tile_corners(tile: TileCoord) -> [Vec3; 4] {
    [
        corner(tile.face, tile.u, tile.v, 0.0, 0.0),
        corner(tile.face, tile.u, tile.v, 1.0, 0.0),
        corner(tile.face, tile.u, tile.v, 1.0, 1.0),
        corner(tile.face, tile.u, tile.v, 0.0, 1.0),
    ]
}

fn quad(
    mesh: &mut ChunkMesh,
    points: [Vec3; 4],
    normal: Vec3,
    colors: [[f32; 3]; 4],
    emissive: f32,
    aux: f32,
) {
    let base = mesh.vertices.len() as u32;
    for (point, color) in points.into_iter().zip(colors) {
        mesh.vertices.push(MeshVertex {
            pos: point.to_array(),
            color,
            normal: normal.to_array(),
            emissive,
            aux,
            uv: [0.0; 2],
        });
    }
    mesh.indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn quad_ao(
    mesh: &mut ChunkMesh,
    points: [Vec3; 4],
    normal: Vec3,
    colors: [[f32; 3]; 4],
    emissive: f32,
    ao: [f32; 4],
) {
    let base = mesh.vertices.len() as u32;
    for ((point, color), ao) in points.into_iter().zip(colors).zip(ao) {
        mesh.vertices.push(MeshVertex {
            pos: point.to_array(),
            color,
            normal: normal.to_array(),
            emissive,
            aux: ao,
            uv: [0.0; 2],
        });
    }
    mesh.indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn solid_quad(mesh: &mut ChunkMesh, points: [Vec3; 4], normal: Vec3, color: [f32; 3]) {
    quad(mesh, points, normal, [color; 4], 0.0, 0.0);
}

/// Classic four-sample voxel AO. `step_tile` includes all twelve cube seams.
fn ao_level(world: &World, tile: TileCoord, du: i32, dv: i32) -> u8 {
    let h = world.height(tile) as i64;
    let side_u = world.height(step_tile(tile, du, 0)) as i64 > h;
    let side_v = world.height(step_tile(tile, 0, dv)) as i64 > h;
    let corner = world.height(step_tile(tile, du, dv)) as i64 > h;
    if side_u && side_v {
        0
    } else {
        3 - (side_u as u8 + side_v as u8 + corner as u8)
    }
}

fn ao_float(level: u8) -> f32 {
    [0.45, 0.65, 0.84, 1.0][level as usize]
}

fn tile_ao(world: &World, tile: TileCoord) -> [u8; 4] {
    [
        ao_level(world, tile, -1, -1),
        ao_level(world, tile, 1, -1),
        ao_level(world, tile, 1, 1),
        ao_level(world, tile, -1, 1),
    ]
}

fn scale_color(color: [f32; 3], factor: f32) -> [f32; 3] {
    [color[0] * factor, color[1] * factor, color[2] * factor]
}

type Wall = (i32, i32, Vec3, [(f32, f32); 2], [usize; 2]);

fn strata_block(surface: Block, layer: u8, height: u8) -> Block {
    if layer == height {
        surface
    } else if layer <= 2 {
        Block::Bedrock
    } else if layer + 1 == height {
        if surface == Block::Sand { Block::Sand } else { Block::Dirt }
    } else {
        Block::Stone
    }
}

fn surface_tile(mesh: &mut ChunkMesh, world: &World, tile: TileCoord) {
    let height = world.height(tile);
    let surface = if world.is_water(tile) { Block::Sand } else { world.surface_block(tile) };
    let base_color = surface.color();
    let emissive = surface.emissive();
    let ao = tile_ao(world, tile);
    let points = tile_corners(tile).map(|point| point * radius_at(height));
    let colors = ao.map(|level| scale_color(base_color, ao_float(level)));
    quad_ao(mesh, points, tile.normal(), colors, emissive, ao.map(ao_float));

    let walls: [Wall; 4] = [
        (1, 0, tile.face.u_axis(), [(1.0, 0.0), (1.0, 1.0)], [1, 2]),
        (-1, 0, -tile.face.u_axis(), [(0.0, 1.0), (0.0, 0.0)], [3, 0]),
        (0, 1, tile.face.v_axis(), [(1.0, 1.0), (0.0, 1.0)], [2, 3]),
        (0, -1, -tile.face.v_axis(), [(0.0, 0.0), (1.0, 0.0)], [0, 1]),
    ];
    for (du, dv, normal, ends, ao_indices) in walls {
        let neighbor_height = world.height(step_tile(tile, du, dv));
        if neighbor_height >= height {
            continue;
        }
        for layer in (neighbor_height + 1)..=height {
            let block = strata_block(surface, layer, height);
            let color = scale_color(block.color(), 0.82);
            let layer_ao = [
                scale_color(color, ao_float(ao[ao_indices[0]])),
                scale_color(color, ao_float(ao[ao_indices[0]])),
                scale_color(color, ao_float(ao[ao_indices[1]])),
                scale_color(color, ao_float(ao[ao_indices[1]])),
            ];
            let e0t = corner(tile.face, tile.u, tile.v, ends[0].0, ends[0].1) * radius_at(layer);
            let e1t = corner(tile.face, tile.u, tile.v, ends[1].0, ends[1].1) * radius_at(layer);
            let e0b = corner(tile.face, tile.u, tile.v, ends[0].0, ends[0].1) * radius_at(layer - 1);
            let e1b = corner(tile.face, tile.u, tile.v, ends[1].0, ends[1].1) * radius_at(layer - 1);
            quad_ao(
                mesh,
                [e0t, e0b, e1b, e1t],
                normal,
                layer_ao,
                block.emissive() * if layer == height { 0.75 } else { 0.5 },
                [
                    ao_float(ao[ao_indices[0]]),
                    ao_float(ao[ao_indices[0]]),
                    ao_float(ao[ao_indices[1]]),
                    ao_float(ao[ao_indices[1]]),
                ],
            );
        }
    }
}

fn tunnel_tile(mesh: &mut ChunkMesh, world: &World, tile: TileCoord, depth: u8) {
    let radius = PLANET_R - depth as f32 * LAYER_H * 2.0;
    let ceiling = radius + LAYER_H;
    let directions = tile_corners(tile);
    let rock = [0.30, 0.25, 0.21];
    solid_quad(mesh, directions.map(|point| point * radius), tile.normal(), rock);
    solid_quad(
        mesh,
        [directions[0], directions[3], directions[2], directions[1]].map(|point| point * ceiling),
        -tile.normal(),
        scale_color(rock, 0.75),
    );
    let walls = [
        (1, 0, tile.face.u_axis(), [(1.0, 0.0), (1.0, 1.0)]),
        (-1, 0, -tile.face.u_axis(), [(0.0, 1.0), (0.0, 0.0)]),
        (0, 1, tile.face.v_axis(), [(1.0, 1.0), (0.0, 1.0)]),
        (0, -1, -tile.face.v_axis(), [(0.0, 0.0), (1.0, 0.0)]),
    ];
    for (du, dv, normal, ends) in walls {
        if world.underground_cell(step_tile(tile, du, dv), depth) == UndergroundCell::Tunnel {
            continue;
        }
        let e0b = corner(tile.face, tile.u, tile.v, ends[0].0, ends[0].1) * radius;
        let e1b = corner(tile.face, tile.u, tile.v, ends[1].0, ends[1].1) * radius;
        let e0t = corner(tile.face, tile.u, tile.v, ends[0].0, ends[0].1) * ceiling;
        let e1t = corner(tile.face, tile.u, tile.v, ends[1].0, ends[1].1) * ceiling;
        solid_quad(mesh, [e0b, e0t, e1t, e1b], normal, rock);
    }
}

fn mesh_chunk(
    world: &World,
    _discovered: &[u8],
    face: super::Face,
    cx: u32,
    cy: u32,
    mode: MeshMode,
) -> ChunkMesh {
    let mut mesh = ChunkMesh::default();
    for du in 0..CHUNK {
        for dv in 0..CHUNK {
            let tile = TileCoord::new(face, cx * CHUNK + du, cy * CHUNK + dv);
            if mode == MeshMode::Water {
                if world.is_water(tile) {
                    let radius = PLANET_R + (SEA_LEVEL as f32 - 0.12) * LAYER_H;
                    let points = tile_corners(tile).map(|point| point * radius);
                    let mut foam = 0.0;
                    for (du, dv) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                        if !world.is_water(step_tile(tile, du, dv)) {
                            foam = 1.0;
                        }
                    }
                    let mut color = world.water_tint;
                    if foam > 0.0 && world.surface_block(tile) == Block::Lava {
                        color = [1.0, 0.78, 0.25];
                    }
                    quad(
                        &mut mesh,
                        points,
                        tile.normal(),
                        [scale_color(color, 0.85); 4],
                        world.ocean_glow,
                        foam,
                    );
                }
            } else {
                surface_tile(&mut mesh, world, tile);
                if world.cutaway_mode.is_active() {
                    for depth in 1..=super::MAX_UNDERGROUND_DEPTH {
                        if world.underground_cell(tile, depth) == UndergroundCell::Tunnel {
                            tunnel_tile(&mut mesh, world, tile, depth);
                        }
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

pub fn remesh_dirty_known(
    world: &mut World,
    discovered: &[u8],
) -> Vec<(super::Face, u32, u32, ChunkMesh, ChunkMesh)> {
    let mut output = Vec::new();
    for face in super::Face::ALL {
        for cx in 0..FACE_CHUNKS {
            for cy in 0..FACE_CHUNKS {
                if !world.is_dirty(face, cx, cy) {
                    continue;
                }
                let opaque = mesh_chunk(world, discovered, face, cx, cy, MeshMode::Opaque);
                let water = mesh_chunk(world, discovered, face, cx, cy, MeshMode::Water);
                output.push((face, cx, cy, opaque, water));
            }
        }
    }
    for (face, cx, cy, _, _) in &output {
        world.clear_dirty(*face, *cx, *cy);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solid_crust_and_cutaway_tunnels_emit_geometry() {
        let mut world = World::new(1);
        let tile = TileCoord::new(super::super::Face::PosY, 16, 16);
        world.underground.overrides.insert((tile, 1), UndergroundCell::Tunnel);
        world.cutaway_mode = super::super::CutawayMode::Crust;
        world.dirty_all();
        let meshes = remesh_dirty_known(&mut world, &vec![255; 6 * super::super::FACE_TILES]);
        assert!(meshes.iter().map(|entry| entry.3.vertices.len() + entry.4.vertices.len()).sum::<usize>() > 24_576 * 4);
    }

    #[test]
    fn ao_and_geological_strata_are_baked() {
        let mut world = World::new(1);
        let tile = TileCoord::new(super::super::Face::PosY, 16, 16);
        world.set_height(tile, 12);
        for (du, dv) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            world.set_height(step_tile(tile, du, dv), 1);
        }
        world.dirty_all();
        let mesh = mesh_chunk(&world, &[255; 6 * super::super::FACE_TILES], tile.face, 1, 1, MeshMode::Opaque);
        assert!(mesh.vertices.iter().any(|v| v.color[0] < 0.9 * Block::Dirt.color()[0] * 0.82));
        let bedrock = Block::Bedrock.color().map(|c| c * 0.82);
        assert!(mesh.vertices.iter().any(|v| (v.color[0] - bedrock[0]).abs() < 0.02 && (v.color[1] - bedrock[1]).abs() < 0.02 && (v.color[2] - bedrock[2]).abs() < 0.02));
    }
}
