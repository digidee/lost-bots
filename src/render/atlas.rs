#![allow(clippy::items_after_test_module)]

use crate::sim::GameSim;
use crate::voxel::block::Block;
use crate::voxel::{Face, TileCoord};

pub(crate) struct FogAtlasCache {
    fingerprint: Option<u64>,
    buffer: Vec<u8>,
}

impl FogAtlasCache {
    pub(crate) fn new() -> Self {
        Self { fingerprint: None, buffer: vec![0u8; 384 * 64 * 4] }
    }

    fn mix(h: &mut u64, v: u64) {
        *h ^= v;
        *h = h.wrapping_mul(0x100000001b3);
    }

    fn tile_bits(t: TileCoord) -> u64 {
        ((t.face as u64) << 16) | ((t.u as u64) << 8) | (t.v as u64)
    }

    fn fingerprint(sim: &GameSim) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let world = &sim.level.world;
        Self::mix(&mut h, world.theme as u64);
        Self::mix(&mut h, world.heights.len() as u64);
        for chunk in world.heights.chunks(8) {
            let mut word = 0u64;
            for (i, &b) in chunk.iter().enumerate() {
                word |= (b as u64) << (i * 8);
            }
            Self::mix(&mut h, word);
        }
        Self::mix(&mut h, world.overlay.len() as u64);
        let mut ov_xor = 0u64;
        for (&tile, &blk) in &world.overlay {
            let entry = (Self::tile_bits(tile) << 8) ^ (blk as u64).wrapping_mul(0x9e3779b97f4a7c15);
            ov_xor ^= entry.rotate_left((tile.u + tile.v) & 63);
        }
        Self::mix(&mut h, ov_xor);
        Self::mix(&mut h, sim.level.revealed.len() as u64);
        let mut rev_xor = 0u64;
        for &tile in &sim.level.revealed {
            let bits = Self::tile_bits(tile).wrapping_mul(0x9e3779b97f4a7c15);
            rev_xor ^= bits.rotate_left((tile.u + tile.v) & 63);
        }
        Self::mix(&mut h, rev_xor);
        Self::mix(&mut h, Self::tile_bits(sim.level.pod_tile));
        Self::mix(&mut h, Self::tile_bits(sim.level.ship_tile));
        Self::mix(&mut h, sim.level.gates.len() as u64);
        for gate in &sim.level.gates {
            Self::mix(&mut h, Self::tile_bits(gate.barrier));
            Self::mix(&mut h, u64::from(gate.open));
        }
        Self::mix(&mut h, sim.level.teleporters.len() as u64);
        for &(a, b) in &sim.level.teleporters {
            Self::mix(&mut h, Self::tile_bits(a));
            Self::mix(&mut h, Self::tile_bits(b));
        }
        h
    }

    /// Rebuilds the 384x64x4 fog/material atlas only when relevant world or
    /// visibility state changes. Returns `true` when the buffer was updated.
    pub(crate) fn update(&mut self, sim: &GameSim) -> bool {
        let fp = Self::fingerprint(sim);
        if self.fingerprint == Some(fp) {
            return false;
        }
        for face in 0..6usize {
            for u in 0..64usize {
                for v in 0..64usize {
                    let target = (v * 384 + face * 64 + u) * 4;
                    let tile = TileCoord::new(Face::ALL[face], u as u32, v as u32);
                    let discovered = sim.level.revealed.contains(&tile);
                    self.buffer[target..target + 4].copy_from_slice(&material_atlas_texel(sim, tile, discovered));
                }
            }
        }
        self.fingerprint = Some(fp);
        true
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.buffer
    }
}

#[cfg(test)]
mod fog_cache_tests {
    use super::*;

    #[test]
    fn fog_atlas_cache_hits_when_unchanged_and_invalidates_on_reveal() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let mut cache = FogAtlasCache::new();
        assert!(cache.update(&sim), "first update must populate atlas");
        assert!(!cache.update(&sim), "second unchanged update must hit cache");
        let new_tile = Face::ALL.into_iter()
            .flat_map(|f| (0..64).map(move |u| TileCoord::new(f, u, 32)))
            .find(|t| !sim.level.revealed.contains(t))
            .expect("unrevealed tile exists");
        sim.level.revealed.insert(new_tile);
        assert!(cache.update(&sim), "revealing a new tile must invalidate cache");
        assert!(!cache.update(&sim), "subsequent unchanged update must hit cache again");
    }
}

pub(crate) fn material_atlas_texel(sim: &GameSim, tile: TileCoord, discovered: bool) -> [u8; 4] {
    let world = &sim.level.world;
    let surface = world.surface_block(tile);
    let material = match surface {
        Block::Lava => 255,
        Block::Ice | Block::Snow => 170,
        Block::CrackedRock => 36,
        Block::Bridge => 64,
        Block::Fragile => 96,
        _ if world.is_water(tile) => 85,
        _ => 0,
    };
    let emissive = if surface == Block::Lava {
        255
    } else if sim.level.teleporters.iter().any(|&(_, exit)| exit == tile)
        || sim.level.gates.iter().any(|gate| gate.barrier == tile && !gate.open)
    {
        170
    } else if sim.level.teleporters.iter().any(|&(entry, _)| entry == tile)
        || sim.level.gates.iter().any(|gate| gate.barrier == tile && gate.open)
        || sim.level.pod_tile == tile
        || (sim.level.ship_tile == tile && sim.level.revealed.contains(&tile))
    {
        85
    } else {
        0
    };
    [u8::from(discovered) * 255, world.heights[tile.index()], material, emissive]
}
