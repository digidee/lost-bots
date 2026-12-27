//! Compact 360-degree cube-sphere voxel world and exact cardinal stepping.

pub mod block;
pub mod mesher;
pub mod r#gen;
pub mod raycast;

use std::collections::HashMap;
use glam::Vec3;

use block::Block;

pub const FACE_N: u32 = 64;
pub const FACE_TILES: usize = (FACE_N * FACE_N) as usize;
pub const PLANET_R: f32 = 64.0;
pub const LAYER_H: f32 = 0.85;
pub const SEA_LEVEL: u8 = 5;
pub const MAX_H: u8 = 14;
pub const MAX_UNDERGROUND_DEPTH: u8 = 6;
pub const FACE_CHUNKS: u32 = 4;
pub const CHUNK: u32 = 16;
pub const CHUNK_COUNT: usize = 6 * ((FACE_N / CHUNK) as usize).pow(2);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum Face { PosY = 0, NegY = 1, PosX = 2, NegX = 3, PosZ = 4, NegZ = 5 }

impl Face {
    pub const ALL: [Face; 6] = [Self::PosY, Self::NegY, Self::PosX, Self::NegX, Self::PosZ, Self::NegZ];
    pub fn normal(self) -> Vec3 {
        match self { Self::PosY => Vec3::Y, Self::NegY => Vec3::NEG_Y, Self::PosX => Vec3::X, Self::NegX => Vec3::NEG_X, Self::PosZ => Vec3::Z, Self::NegZ => Vec3::NEG_Z }
    }
    pub fn u_axis(self) -> Vec3 {
        match self { Self::PosY => Vec3::Z, Self::NegY => Vec3::X, Self::PosX => Vec3::Y, Self::NegX => Vec3::Z, Self::PosZ => Vec3::X, Self::NegZ => Vec3::Y }
    }
    pub fn v_axis(self) -> Vec3 {
        match self { Self::PosY => Vec3::X, Self::NegY => Vec3::Z, Self::PosX => Vec3::Z, Self::NegX => Vec3::Y, Self::PosZ => Vec3::Y, Self::NegZ => Vec3::X }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash, serde::Serialize, serde::Deserialize)]
pub struct TileCoord { pub face: Face, pub u: u32, pub v: u32 }

impl TileCoord {
    pub fn new(face: Face, u: u32, v: u32) -> Self { Self { face, u: u % FACE_N, v: v % FACE_N } }
    pub fn index(self) -> usize { (self.face as usize * FACE_N as usize + self.u as usize) * FACE_N as usize + self.v as usize }
    pub fn normal(self) -> Vec3 { cube_to_sphere(self.face, self.u as f32 + 0.5, self.v as f32 + 0.5) }
    pub fn surface_pos(self, h: u8) -> Vec3 { self.normal() * (PLANET_R + h as f32 * LAYER_H) }
}

pub fn cube_to_sphere(face: Face, u_f: f32, v_f: f32) -> Vec3 {
    let a = (u_f / FACE_N as f32) * 2.0 - 1.0;
    let b = (v_f / FACE_N as f32) * 2.0 - 1.0;
    let ta = (a * std::f32::consts::FRAC_PI_4).tan();
    let tb = (b * std::f32::consts::FRAC_PI_4).tan();
    (face.normal() + face.u_axis() * ta + face.v_axis() * tb).normalize()
}

pub fn sphere_to_tile(dir: Vec3) -> TileCoord {
    let d = dir.normalize();
    let (major, face) = if d.x.abs() >= d.y.abs() && d.x.abs() >= d.z.abs() {
        (d.x, if d.x > 0.0 { Face::PosX } else { Face::NegX })
    } else if d.y.abs() >= d.z.abs() {
        (d.y, if d.y > 0.0 { Face::PosY } else { Face::NegY })
    } else {
        (d.z, if d.z > 0.0 { Face::PosZ } else { Face::NegZ })
    };
    let inv = 1.0 / major.abs();
    let au = ((d.dot(face.u_axis()) * inv).atan() / std::f32::consts::FRAC_PI_4 + 1.0) * 0.5 * FACE_N as f32;
    let av = ((d.dot(face.v_axis()) * inv).atan() / std::f32::consts::FRAC_PI_4 + 1.0) * 0.5 * FACE_N as f32;
    TileCoord { face, u: (au.floor() as i64).clamp(0, FACE_N as i64 - 1) as u32, v: (av.floor() as i64).clamp(0, FACE_N as i64 - 1) as u32 }
}

#[derive(Clone, Copy)]
struct EdgeMap { neighbor: Face, enter_u: u32, enter_v: u32, along_is_u: bool, along_rev: bool }

fn build_edge_table() -> [[EdgeMap; 4]; 6] {
    let n = FACE_N as f32;
    let mut table = [[EdgeMap { neighbor: Face::PosY, enter_u: 0, enter_v: 0, along_is_u: false, along_rev: false }; 4]; 6];
    for (fi, &face) in Face::ALL.iter().enumerate() {
        for (ei, edge) in [0, 1, 2, 3].into_iter().enumerate() {
            let dirs: Vec<Vec3> = [0.25, 0.5, 0.75].iter().map(|&f| match edge {
                0 => cube_to_sphere(face, 0.0, f * n), 1 => cube_to_sphere(face, n, f * n),
                2 => cube_to_sphere(face, f * n, 0.0), _ => cube_to_sphere(face, f * n, n),
            }).collect();
            let outward = match edge { 0 => -face.u_axis(), 1 => face.u_axis(), 2 => -face.v_axis(), _ => face.v_axis() };
            let neighbor = sphere_to_tile((dirs[1] + outward * 0.02).normalize()).face;
            let samples: Vec<TileCoord> = dirs.iter().map(|&d| sphere_to_tile((d + outward * 0.02).normalize())).collect();
            let (u0, v0, u2, v2) = (samples[0].u, samples[0].v, samples[2].u, samples[2].v);
            table[fi][ei] = if u0 != u2 {
                EdgeMap { neighbor, enter_u: 0, enter_v: v0, along_is_u: true, along_rev: u2 < u0 }
            } else {
                EdgeMap { neighbor, enter_u: u0, enter_v: 0, along_is_u: false, along_rev: v2 < v0 }
            };
        }
    }
    table
}

static EDGE_TABLE: std::sync::OnceLock<[[EdgeMap; 4]; 6]> = std::sync::OnceLock::new();

pub fn step_tile_with_dir(t: TileCoord, du: i32, dv: i32) -> (TileCoord, (i32, i32)) {
    let nu = t.u as i64 + du as i64;
    let nv = t.v as i64 + dv as i64;
    if nu >= 0 && nu < FACE_N as i64 && nv >= 0 && nv < FACE_N as i64 { return (TileCoord::new(t.face, nu as u32, nv as u32), (du, dv)); }
    let table = EDGE_TABLE.get_or_init(build_edge_table);
    let m = &table[t.face as usize];
    let n = FACE_N - 1;
    let (em, p) = if du != 0 { (&m[if du < 0 { 0 } else { 1 }], t.v as i64) } else { (&m[if dv < 0 { 2 } else { 3 }], t.u as i64) };
    let along = (if em.along_rev { n as i64 - p } else { p }) as u32;
    if em.along_is_u {
        let ndir = if em.enter_v == 0 { (0, 1) } else { (0, -1) };
        (TileCoord::new(em.neighbor, along, em.enter_v), ndir)
    } else {
        let ndir = if em.enter_u == 0 { (1, 0) } else { (-1, 0) };
        (TileCoord::new(em.neighbor, em.enter_u, along), ndir)
    }
}

pub fn step_tile(t: TileCoord, du: i32, dv: i32) -> TileCoord { step_tile_with_dir(t, du, dv).0 }

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum PlanetTheme { #[default] Terran, Archipelago, FrozenAlpine, VolcanicIron, AetherDesert }
impl PlanetTheme {
    pub const ALL: [PlanetTheme; 5] = [Self::Terran, Self::Archipelago, Self::FrozenAlpine, Self::VolcanicIron, Self::AetherDesert];
    pub fn name(self) -> &'static str { match self { Self::Terran => "Terran", Self::Archipelago => "Oceanic", Self::FrozenAlpine => "Cryo", Self::VolcanicIron => "Volcanic", Self::AetherDesert => "Arid" } }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum UndergroundCell { Solid(Block), Tunnel }

#[derive(Clone, Debug, Default)]
pub struct UndergroundStrata { pub overrides: HashMap<(TileCoord, u8), UndergroundCell> }

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum CutawayMode { #[default] Off, Crust, Mantle, CoreXRay }
impl CutawayMode {
    pub fn next(self) -> Self { match self { Self::Off => Self::Crust, Self::Crust => Self::Mantle, Self::Mantle => Self::CoreXRay, Self::CoreXRay => Self::Off } }
    pub fn is_active(self) -> bool { self != Self::Off }
    pub fn shader_mode(self) -> f32 { match self { Self::Off => 0.0, Self::Crust => 1.0, Self::Mantle => 2.0, Self::CoreXRay => 3.0 } }
}

#[derive(Clone, Debug)]
pub struct World {
    pub heights: Vec<u8>,
    pub solid_mask: Vec<u32>,
    pub theme: PlanetTheme,
    pub overlay: HashMap<TileCoord, Block>,
    pub water_tint: [f32; 3],
    pub ocean_glow: f32,
    pub cutaway_mode: CutawayMode,
    pub underground: UndergroundStrata,
    dirty_chunks: Vec<bool>,
}

impl World {
    pub fn new(_seed: u64) -> Self {
        let heights = vec![7; 6 * FACE_TILES];
        let solid_mask = heights.iter().map(|&h| Self::full_column_mask(h)).collect();
        Self { heights, solid_mask, theme: PlanetTheme::Terran, overlay: HashMap::new(), water_tint: [0.10, 0.52, 0.72], ocean_glow: 0.05, cutaway_mode: CutawayMode::Off, underground: UndergroundStrata::default(), dirty_chunks: vec![true; CHUNK_COUNT] }
    }
    pub fn new_themed(seed: u64, theme: PlanetTheme) -> Self { let mut w = Self::new(seed); w.theme = theme; w }
    pub fn height(&self, t: TileCoord) -> u8 { self.heights[t.index()] }
    pub fn full_column_mask(h: u8) -> u32 { (1u32 << (h.clamp(1, MAX_H) as u32 + 1)) - 1 }
    pub fn set_height(&mut self, t: TileCoord, h: u8) {
        let h = h.clamp(1, MAX_H);
        self.heights[t.index()] = h;
        self.solid_mask[t.index()] = Self::full_column_mask(h);
        self.mark_dirty_with_neighbors(t);
    }
    pub fn is_water(&self, t: TileCoord) -> bool { self.height(t) <= SEA_LEVEL }
    pub fn surface_block(&self, t: TileCoord) -> Block {
        if let Some(&block) = self.overlay.get(&t) { return block; }
        if self.is_water(t) { return match self.theme { PlanetTheme::VolcanicIron => Block::Lava, PlanetTheme::FrozenAlpine => Block::Ice, _ => Block::Water }; }
        match self.theme {
            PlanetTheme::Terran => Block::Grass,
            PlanetTheme::Archipelago => if self.height(t) < SEA_LEVEL + 1 { Block::Sand } else { Block::Grass },
            PlanetTheme::FrozenAlpine => if self.height(t) > 9 { Block::Snow } else { Block::Stone },
            PlanetTheme::VolcanicIron => if self.height(t) > 9 { Block::Obsidian } else { Block::Dirt },
            PlanetTheme::AetherDesert => Block::Sand,
        }
    }
    pub fn underground_cell(&self, t: TileCoord, depth: u8) -> UndergroundCell {
        if depth == 0 || depth > MAX_UNDERGROUND_DEPTH { return UndergroundCell::Solid(Block::Bedrock); }
        self.underground.overrides.get(&(t, depth)).copied().unwrap_or(UndergroundCell::Solid(if depth == MAX_UNDERGROUND_DEPTH { Block::Bedrock } else { Block::Stone }))
    }
    #[cfg(test)]
    pub fn underground_pos(t: TileCoord, depth: u8) -> Vec3 { t.normal() * (PLANET_R - depth as f32 * LAYER_H * 2.0) }
    pub fn mark_dirty_with_neighbors(&mut self, t: TileCoord) {
        self.mark_dirty(t);
        for (du, dv) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)] { self.mark_dirty(step_tile(t, du, dv)); }
    }
    pub fn mark_dirty(&mut self, t: TileCoord) {
        self.dirty_chunks[t.face as usize * 16 + (t.u / CHUNK) as usize * 4 + (t.v / CHUNK) as usize] = true;
    }
    pub fn is_dirty(&self, face: Face, cx: u32, cy: u32) -> bool { self.dirty_chunks[face as usize * 16 + cx as usize * 4 + cy as usize] }
    pub fn clear_dirty(&mut self, face: Face, cx: u32, cy: u32) { self.dirty_chunks[face as usize * 16 + cx as usize * 4 + cy as usize] = false; }
    pub fn dirty_all(&mut self) { self.dirty_chunks.fill(true); }
    pub fn mark_all_dirty(&mut self) { self.dirty_all(); }
}

pub fn surface_pos_for(t: TileCoord, h: u8) -> Vec3 { t.surface_pos(h) }
pub fn tile_normal(t: TileCoord) -> Vec3 { t.normal() }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cube_mapping_and_seams_roundtrip() {
        for face in Face::ALL {
            for (u, v) in [(0, 0), (1, 2), (32, 33), (63, 63)] {
                let tile = TileCoord::new(face, u, v);
                assert_eq!(sphere_to_tile(tile.normal()), tile, "roundtrip failed for {tile:?}");
            }
        }
        for face in Face::ALL {
            for dir in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let start = TileCoord::new(face, 63, 20);
                let (next, next_dir) = step_tile_with_dir(start, dir.0, dir.1);
                let (back, _) = step_tile_with_dir(next, -next_dir.0, -next_dir.1);
                assert_eq!(back, start);
            }
        }
    }
}
