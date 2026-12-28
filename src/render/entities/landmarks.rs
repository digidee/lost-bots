use glam::{Mat4, Vec3};

use crate::sim::GameSim;
use crate::voxel::block::Block;
use crate::voxel::{step_tile, PlanetTheme, TileCoord};
use crate::render::models::ModelId;
use super::{cube, frame, EInst};

type LandmarkEntry = (TileCoord, ModelId, Mat4, [f32; 3], f32);

thread_local! {
    static LANDMARK_CACHE: std::cell::RefCell<Option<(u64, Vec<LandmarkEntry>)>> = const { std::cell::RefCell::new(None) };
}

pub fn biome_landmark_fingerprint(sim: &GameSim) -> u64 {
    let level = &sim.level;
    let world = &level.world;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |x: u64| { hash ^= x; hash = hash.wrapping_mul(0x1000_0000_01b3); };
    mix(world.theme as u64);
    for &height in &world.heights { mix(height as u64); }
    mix(world.overlay.len() as u64);
    let mut overlay_hash: u64 = 0;
    for (tile, block) in &world.overlay {
        overlay_hash ^= tile.index() as u64 ^ (*block as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    mix(overlay_hash);
    mix(level.revealed.len() as u64);
    let mut revealed_hash: u64 = 0;
    for tile in &level.revealed {
        revealed_hash ^= tile.index() as u64 ^ (tile.face as u64).wrapping_mul(0x85eb_ca6b_27bb_91a2);
    }
    mix(revealed_hash);
    mix(level.pod_tile.index() as u64);
    mix(level.ship_tile.index() as u64);
    mix(level.gates.len() as u64);
    for gate in &level.gates { mix(gate.plate.index() as u64); mix(gate.barrier.index() as u64); mix(gate.open as u64); }
    mix(level.teleporters.len() as u64);
    for &(entry, exit) in &level.teleporters { mix(entry.index() as u64); mix(exit.index() as u64); }
    mix(level.traps.len() as u64);
    mix(level.built_tiles.len() as u64);
    mix(level.tunnel_tiles.len() as u64);
    hash
}

pub fn biome_landmark_candidates(sim: &GameSim) -> Vec<LandmarkEntry> {
    let fingerprint = biome_landmark_fingerprint(sim);
    if let Some(cached) = LANDMARK_CACHE.with(|cache| cache.borrow().as_ref().cloned())
        && cached.0 == fingerprint
    {
        return cached.1;
    }
    let candidates = biome_landmark_candidates_uncached(sim);
    LANDMARK_CACHE.with(|cache| *cache.borrow_mut() = Some((fingerprint, candidates.clone())));
    candidates
}

pub fn biome_landmark_candidates_uncached(sim: &GameSim) -> Vec<LandmarkEntry> {
    let world = &sim.level.world;
    let terran = world.theme == PlanetTheme::Terran;
    let volcanic = world.theme == PlanetTheme::VolcanicIron;
    let arid = world.theme == PlanetTheme::AetherDesert;
    let cryo = world.theme == PlanetTheme::FrozenAlpine;
    if !terran && !volcanic && !arid && !cryo && world.theme != PlanetTheme::Archipelago {
        return Vec::new();
    }
    let (id, tint, glow) = if terran {
        (ModelId::AetherSpire, [0.22, 0.96, 0.78], 0.85)
    } else if volcanic {
        (ModelId::GeothermalVent, [1.0, 0.35, 0.05], 1.2)
    } else if arid {
        (ModelId::SolarObelisk, [1.0, 0.78, 0.22], 0.9)
    } else if cryo {
        (ModelId::CryoPrism, [0.42, 0.88, 1.0], 0.95)
    } else {
        (ModelId::TidalBeacon, [0.1, 0.75, 1.0], 0.6)
    };
    let pod = sim.level.pod_tile;
    let mut candidates: Vec<TileCoord> = sim.level.revealed.iter().copied().filter(|&tile| {
        let hash = tile.u.wrapping_mul(73_856_093)
            ^ tile.v.wrapping_mul(19_349_663)
            ^ (tile.face as u32).wrapping_mul(83_492_791);
        let interval = if terran || cryo { 31 } else if arid { 29 } else { 37 };
        if !hash.is_multiple_of(interval)
            || tile == sim.level.ship_tile
            || pod == tile
            || [(1, 0), (-1, 0), (0, 1), (0, -1)].into_iter().any(|(du, dv)| step_tile(tile, du, dv) == pod)
            || sim.level.gates.iter().any(|gate| gate.plate == tile || gate.barrier == tile)
            || sim.level.teleporters.iter().any(|&(entry, exit)| entry == tile || exit == tile)
            || sim.level.traps.contains_key(&tile)
            || sim.level.built_tiles.contains(&tile)
            || sim.level.tunnel_tiles.contains(&tile)
            || world.is_water(tile)
        {
            return false;
        }
        let surface_valid = if terran {
            matches!(world.surface_block(tile), Block::Grass | Block::Stone)
        } else if arid {
            matches!(world.surface_block(tile), Block::Sand | Block::Stone)
        } else if volcanic {
            world.surface_block(tile) == Block::Obsidian
        } else if cryo {
            matches!(world.surface_block(tile), Block::Snow | Block::Ice | Block::Stone)
        } else {
            true
        };
        if !surface_valid {
            return false;
        }
        terran || arid || cryo || [(1, 0), (-1, 0), (0, 1), (0, -1)].into_iter().any(|(du, dv)| {
            let adjacent = world.surface_block(step_tile(tile, du, dv));
            if volcanic { adjacent == Block::Lava }
            else { matches!(adjacent, Block::Water | Block::Ice) }
        })
    }).collect();
    candidates.sort_by_key(|tile| tile.index());
    candidates.into_iter().take(8)
        .map(|tile| (tile, id, frame(world, tile, (1, 0), 0.0, 0.65), tint, glow))
        .collect()
}

pub fn biome_landmarks(sim: &GameSim) -> Vec<(ModelId, Mat4, [f32; 3], f32)> {
    biome_landmark_candidates(sim)
        .into_iter()
        .map(|(_, id, matrix, tint, glow)| (id, matrix, tint, glow))
        .collect()
}

pub fn revealed_landmark_lights(sim: &GameSim) -> Vec<(Vec3, [f32; 4], f32)> {
    let mut lights = Vec::new();
    for (tile, id, _, _, _) in biome_landmark_candidates(sim) {
        if !sim.level.revealed.contains(&tile) { continue; }
        let (lift, color, radius) = match id {
            ModelId::TidalBeacon => (0.85, [0.14, 0.92, 1.0, 1.25], 7.0),
            ModelId::GeothermalVent => (0.45, [1.0, 0.45, 0.12, 1.35], 7.5),
            ModelId::SolarObelisk => (1.05, [1.0, 0.76, 0.24, 1.30], 7.5),
            ModelId::AetherSpire => (1.08, [0.20, 0.95, 0.78, 1.25], 7.2),
            ModelId::CryoPrism => (1.05, [0.44, 0.78, 1.0, 1.30], 7.4),
            _ => continue,
        };
        let position = tile.surface_pos(sim.level.world.height(tile)) + tile.normal() * lift;
        lights.push((position, color, radius));
    }
    lights
}

pub fn biome_landmark_vfx(sim: &GameSim, time: f32) -> Vec<EInst> {
    let mut out = Vec::new();
    for (tile, id, base, _, _) in biome_landmark_candidates(sim) {
        if !sim.level.revealed.contains(&tile) { continue; }
        match id {
            ModelId::TidalBeacon => {
                out.extend((0..2).map(|beam| {
                    let angle = time * 0.9 + beam as f32 * std::f32::consts::PI;
                    let matrix = base * Mat4::from_rotation_y(angle)
                        * Mat4::from_translation(Vec3::new(0.42, 0.92, 0.0))
                        * Mat4::from_scale(Vec3::new(0.44, 0.018, 0.028));
                    cube(matrix, [0.14, 0.92, 1.0], 3.2)
                }));
            }
            ModelId::GeothermalVent => {
                let hash = tile.u.wrapping_mul(73_856_093)
                    ^ tile.v.wrapping_mul(19_349_663)
                    ^ (tile.face as u32).wrapping_mul(83_492_791);
                let seed = hash as f32 / u32::MAX as f32;
                out.extend((0..3).map(|mote| {
                    let phase = (time * 0.24 + seed + mote as f32 / 3.0).fract();
                    let offset = Vec3::new((mote as f32 - 1.0) * 0.12, 0.52 + phase * 0.70, 0.08);
                    let scale = 0.045 * (1.0 - phase * 0.35);
                    let matrix = base * Mat4::from_translation(offset) * Mat4::from_scale(Vec3::splat(scale));
                    cube(matrix, [1.0, 0.52, 0.14], 2.6)
                }));
            }
            ModelId::SolarObelisk => {
                out.extend((0..2).map(|mote| {
                    let angle = time * 1.15 + mote as f32 * std::f32::consts::PI;
                    let matrix = base * Mat4::from_rotation_y(angle)
                        * Mat4::from_translation(Vec3::new(0.26, 1.05, 0.0))
                        * Mat4::from_scale(Vec3::splat(0.036));
                    cube(matrix, [1.0, 0.82, 0.28], 3.0)
                }));
            }
            ModelId::AetherSpire => {
                out.extend((0..2).map(|mote| {
                    let phase = (time * 0.18 + mote as f32 * 0.5).fract();
                    let angle = time * 1.1 + mote as f32 * std::f32::consts::PI;
                    let matrix = base * Mat4::from_rotation_y(angle)
                        * Mat4::from_translation(Vec3::new(0.24, 0.45 + phase * 0.75, 0.0))
                        * Mat4::from_scale(Vec3::splat(0.034));
                    cube(matrix, [0.24, 0.98, 0.80], 2.9)
                }));
            }
            ModelId::CryoPrism => {
                out.extend((0..2).map(|shard| {
                    let i = shard as f32;
                    let angle = time * 0.95 * (1.0 - 2.0 * i);
                    let y = 0.85 + 0.14 * (time * 1.4 + i * std::f32::consts::PI).sin();
                    let matrix = base * Mat4::from_rotation_y(angle)
                        * Mat4::from_translation(Vec3::new(0.25, y, 0.0))
                        * Mat4::from_scale(Vec3::new(0.045, 0.10, 0.035));
                    let color = if shard == 0 { [0.36, 0.96, 0.82] } else { [0.66, 0.44, 1.0] };
                    cube(matrix, color, 3.1)
                }));
            }
            _ => {}
        }
    }
    out
}
