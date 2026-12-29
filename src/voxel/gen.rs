//! Deterministic constructive Lost Bots planet generation.

use std::collections::{HashMap, HashSet};
#[cfg(test)]
use std::cmp::Reverse;
#[cfg(test)]
use std::collections::BinaryHeap;

use crate::sim::{
    ArcFence, BoulderLane, DynamicHazards, Gate, GateKind, Hazard, HoverShuttle, JumpPad,
    LightningNode, Level, MeteorStrike, SatelliteCrash, SentinelBot, SentryTurret, SkillKind,
    Trap, Whirlwind, ZoneKind, EAST,
};
#[cfg(test)]
use crate::sim::CARDINALS;
use crate::voxel::block::Block;
use crate::voxel::{
    step_tile_with_dir, Face, PlanetTheme, TileCoord, UndergroundCell, World, PLANET_R,
};

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn range(&mut self, low: u64, high: u64) -> u64 {
        low + self.next() % (high - low + 1)
    }
}

fn lattice_hash(seed: u64, x: i32, y: i32, z: i32) -> f64 {
    let mut h = seed
        ^ (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (y as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (z as u64).rotate_left(23)
        ^ 0xa57c_91d3_4e20_6b81;
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    (h ^ (h >> 31)) as f64 / u64::MAX as f64
}

/// Smooth, allocation-free 3D value noise. Sampling unit sphere directions
/// makes the six cube-face edges agree without a seam.
fn value_noise(seed: u64, p: [f64; 3]) -> f64 {
    let cell = [p[0].floor() as i32, p[1].floor() as i32, p[2].floor() as i32];
    let f = [p[0] - p[0].floor(), p[1] - p[1].floor(), p[2] - p[2].floor()];
    let s = f.map(|v| v * v * (3.0 - 2.0 * v));
    let mut value: f64 = 0.0;
    for dz in 0i32..=1 {
        let wz = if dz == 0 { 1.0 - s[2] } else { s[2] };
        for dy in 0i32..=1 {
            let wy = if dy == 0 { 1.0 - s[1] } else { s[1] };
            for dx in 0i32..=1 {
                let wx = if dx == 0 { 1.0 - s[0] } else { s[0] };
                let weight = wx * wy * wz;
                value += lattice_hash(seed, cell[0] + dx, cell[1] + dy, cell[2] + dz) * weight;
            }
        }
    }
    value.clamp(0.0, 1.0)
}

fn fbm(seed: u64, p: [f64; 3], octaves: usize) -> f64 {
    let mut sum = 0.0;
    let mut amplitude = 1.0;
    let mut normalization = 0.0;
    for octave in 0..octaves {
        let scale = 2.0f64.powi(octave as i32);
        sum += value_noise(seed + octave as u64 * 0x9e37, [p[0] * scale, p[1] * scale, p[2] * scale]) * amplitude;
        normalization += amplitude;
        amplitude *= 0.5;
    }
    sum / normalization
}

fn surface_for(theme: PlanetTheme, height: u8) -> Block {
    use super::SEA_LEVEL;
    if height <= SEA_LEVEL {
        return Block::Sand;
    }
    match theme {
        PlanetTheme::Terran => {
            if height == SEA_LEVEL + 1 { Block::Sand }
            else if height <= 9 { Block::Grass }
            else if height >= 12 { Block::Snow }
            else { Block::Stone }
        }
        PlanetTheme::Archipelago => {
            if height == SEA_LEVEL + 1 { Block::Sand }
            else if height <= 9 { Block::Grass }
            else if height >= 12 { Block::Snow }
            else { Block::Stone }
        }
        PlanetTheme::FrozenAlpine => {
            if height <= 9 { Block::Stone }
            else if height >= 12 { Block::Ice }
            else { Block::Snow }
        }
        PlanetTheme::VolcanicIron => {
            if height == SEA_LEVEL + 1 { Block::Stone }
            else if height <= 7 { Block::Dirt }
            else if height >= 10 { Block::Obsidian }
            else { Block::Stone }
        }
        PlanetTheme::AetherDesert => {
            if height <= 9 { Block::Sand } else { Block::Stone }
        }
    }
}

/// Find a clean, straight route span with a safe launch and landing tile.
/// Shorter spans are preferred only when the requested width cannot fit.
#[cfg(test)]
fn find_straight_span(
    route: &[TileCoord],
    used: &HashSet<TileCoord>,
    start_range: std::ops::Range<usize>,
    span_len: usize,
) -> Option<usize> {
    find_straight_span_with_len(route, used, start_range, span_len).map(|(index, _)| index)
}

fn find_straight_span_with_len(
    route: &[TileCoord],
    used: &HashSet<TileCoord>,
    start_range: std::ops::Range<usize>,
    span_len: usize,
) -> Option<(usize, usize)> {
    for len in (1..=span_len).rev() {
        for index in start_range.clone() {
            if index == 0 || index + len >= route.len() {
                continue;
            }
            if used.contains(&route[index - 1])
                || used.contains(&route[index + len])
                || (index..=index + len).any(|i| used.contains(&route[i]))
            {
                continue;
            }
            let launch_dir = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                .into_iter()
                .find(|&dir| step_tile_with_dir(route[index - 1], dir.0, dir.1).0 == route[index])
                .unwrap();
            if (index..=index + len).all(|i| {
                step_tile_with_dir(route[i], launch_dir.0, launch_dir.1).0 == route[i + 1]
            }) {
                return Some((index, len));
            }
        }
    }
    None
}

fn flank_tiles(
    route: &[TileCoord],
    span_start: usize,
    span_len: usize,
    route_set: &HashSet<TileCoord>,
    turn_overshoots: &[TileCoord],
) -> HashSet<TileCoord> {
    let mut flanks = HashSet::new();
    for k in span_start..span_start + span_len {
        let dir = [(1, 0), (-1, 0), (0, 1), (0, -1)]
            .into_iter()
            .find(|&dir| step_tile_with_dir(route[k], dir.0, dir.1).0 == route[k + 1])
            .unwrap();
        for perpendicular in [(-dir.1, dir.0), (dir.1, -dir.0)] {
            let mut flank = route[k];
            for _ in 1..=2 {
                flank = step_tile_with_dir(flank, perpendicular.0, perpendicular.1).0;
                if !route_set.contains(&flank) && !turn_overshoots.contains(&flank) {
                    flanks.insert(flank);
                }
            }
        }
    }
    flanks
}

/// M147: forward route direction from `route[i]` toward `route[i + 1]`.
fn route_dir(route: &[TileCoord], i: usize) -> (i32, i32) {
    [(1, 0), (-1, 0), (0, 1), (0, -1)]
        .into_iter()
        .find(|&dir| step_tile_with_dir(route[i], dir.0, dir.1).0 == route[i + 1])
        .unwrap_or(EAST)
}

/// M147: first clean straight run of `len` consecutive route tiles at or after
/// `start`; every tile in the run must be unused and mutually straight.
fn find_clean_run(
    route: &[TileCoord],
    used: &HashSet<TileCoord>,
    start: usize,
    len: usize,
) -> Option<usize> {
    let last = route.len().saturating_sub(len + 1);
    if start > last {
        return None;
    }
    for index in start..=last {
        if (index..index + len).any(|i| used.contains(&route[i])) {
            continue;
        }
        let dir = route_dir(route, index);
        if (index..index + len - 1)
            .all(|i| step_tile_with_dir(route[i], dir.0, dir.1).0 == route[i + 1])
        {
            return Some(index);
        }
    }
    None
}

fn find_clear_span(
    route: &[TileCoord],
    used: &HashSet<TileCoord>,
    route_set: &HashSet<TileCoord>,
    turn_overshoots: &[TileCoord],
    sealed: &HashSet<TileCoord>,
    start_range: std::ops::Range<usize>,
    span_len: usize,
) -> Option<(usize, usize)> {
    let mut range = start_range;
    while let Some((index, len)) = find_straight_span_with_len(route, used, range.clone(), span_len) {
        if flank_tiles(route, index, len, route_set, turn_overshoots).is_disjoint(sealed) {
            return Some((index, len));
        }
        range = index + 1..range.end;
    }
    None
}

/// Generate planet `planet` (one-based) from an independent level seed.
/// The same pair always produces byte-for-byte equivalent terrain and rules.
pub fn generate_level(planet: u32, seed: u64) -> Level {
    let theme = PlanetTheme::ALL[(planet.saturating_sub(1) as usize) % PlanetTheme::ALL.len()];
    let mut rng = Rng(seed ^ (planet as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let mut world = World::new_themed(seed, theme);
    let turns = match planet {
        1 => 1,
        2..=4 => 2,
        5..=7 => 3,
        _ => 4,
    };
    let length = rng.range((42 + (planet - 1).saturating_mul(3).min(42)) as u64, (46 + (planet - 1).saturating_mul(3).min(42)) as u64) as usize;
    let mut        segments = vec![length - 1];
    if turns > 0 {
        let base: &[usize] = match turns {
            1 => &[5, 5],
            2 => &[6, 6, 8],
            _ => &[6, 6, 8, 6],
        };
        segments = base.to_vec();
        segments.resize(turns + 1, 0);
        for _ in base.iter().sum::<usize>()..(length - 1) {
            let index = rng.range(1, segments.len() as u64 - 1) as usize;
            segments[index] += 1;
        }
    }
    let mut route_attempts = 0;
    // Seed the alternating turn parity deterministically; retries flip it so a
    // square loop back to the pod cannot survive repeated construction.
    let turn_parity_base = ((seed ^ (planet as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 7) & 1;
    let (route, turn_tiles, turn_overshoots) = 'construction: loop {
        route_attempts += 1;
        assert!(route_attempts <= 256, "could not construct route for planet {planet} with segments {segments:?}");
        let turn_parity = turn_parity_base ^ ((route_attempts - 1) & 1) as u64;
        if route_attempts > 1 {
            let total = segments.iter().sum::<usize>();
            segments.fill(1);
            for _ in segments.len()..total {
                let index = rng.range(0, segments.len() as u64 - 1) as usize;
                segments[index] += 1;
            }
        }
        assert!(segments.len() <= 5, "too many route segments for planet {planet}");
        let mut route = vec![TileCoord::new(Face::PosY, 16, 16)];
        let mut visited = HashSet::from([route[0]]);
        let mut turn_tiles = HashSet::new();
        let mut turn_overshoots = Vec::new();
        let mut direction = EAST;
        for (index, segment_len) in segments.iter().copied().enumerate() {
            for _ in 0..segment_len {
                let (next, next_dir) = step_tile_with_dir(*route.last().unwrap(), direction.0, direction.1);
                direction = next_dir;
                if !visited.insert(next) { continue 'construction; }
                route.push(next);
            }
            if index + 1 < length.min(turns + 1) {
                let overshoot = step_tile_with_dir(*route.last().unwrap(), direction.0, direction.1).0;
                if !visited.insert(overshoot) { continue 'construction; }
                turn_overshoots.push(overshoot);
                // Alternate left/right turns sweep the route outward across the
                // planet instead of spiraling it back into a square around the pod.
                direction = if (index + turn_parity as usize).is_multiple_of(2) {
                    (-direction.1, direction.0)
                } else {
                    (direction.1, -direction.0)
                };
                turn_tiles.insert(*route.last().unwrap());
            }
        }
        assert_eq!(route.len(), length);
        // Keep the ship far from the pod on flattened ground so a single
        // Blocker cannot bypass the whole course with a 4-5 tile walk back.
        let pod = route[0];
        let ship = *route.last().unwrap();
        let separation = (ship.normal() - pod.normal()).length() * PLANET_R;
        let required = (length as f32 * 0.42).min(24.0);
        let early_end = (route.len() / 3).max(2);
        let doubles_back = route[..early_end]
            .iter()
            .any(|&tile| (tile.normal() - ship.normal()).length() * PLANET_R < required * 0.5);
        // Relax gracefully after 128 attempts so extreme planets never panic.
        if route_attempts <= 128 && (separation < required || doubles_back) {
            continue 'construction;
        }
        break (route, turn_tiles, turn_overshoots);
    };
    // Seamless continental FBM on every cube-sphere face. The route is
    // stamped afterwards, so procedural peaks cannot break level solvability.
    let seed = seed ^ (planet as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let (continent_offset, height_scale) = match theme {
        PlanetTheme::Terran => (0.0, 1.0),
        PlanetTheme::Archipelago => (-1.25, 1.05),
        PlanetTheme::FrozenAlpine => (0.15, 1.18),
        PlanetTheme::VolcanicIron => (-0.25, 1.08),
        PlanetTheme::AetherDesert => (1.35, 0.95),
    };
    world.water_tint = match theme {
        PlanetTheme::Terran => [0.10, 0.52, 0.72],
        PlanetTheme::Archipelago => [0.05, 0.66, 0.62],
        PlanetTheme::FrozenAlpine => [0.16, 0.38, 0.62],
        PlanetTheme::VolcanicIron => [0.95, 0.30, 0.06],
        PlanetTheme::AetherDesert => [0.06, 0.46, 0.50],
    };
    world.ocean_glow = if theme == PlanetTheme::VolcanicIron { 0.85 } else { 0.05 };
    for &face in &Face::ALL {
        for u in 0..super::FACE_N {
            for v in 0..super::FACE_N {
                let direction = super::cube_to_sphere(face, u as f32 + 0.5, v as f32 + 0.5);
                let p = [direction.x as f64, direction.y as f64, direction.z as f64];
                let continent = fbm(seed ^ 0xc077, [p[0] * 1.65, p[1] * 1.65, p[2] * 1.65], 4);
                let detail = fbm(seed ^ 0xa5a5, [p[0] * 5.2, p[1] * 5.2, p[2] * 5.2], 3);
                let ridge_noise = fbm(seed ^ 0x9e1d, [p[0] * 2.6, p[1] * 2.6, p[2] * 2.6], 3);
                let ridge = (1.0 - (ridge_noise * 2.0 - 1.0).abs() * 1.65).max(0.0);
                let mountain_mask = ((continent - 0.48) / 0.27).clamp(0.0, 1.0);
                let height = 4.1 + (continent - 0.5) * 12.0 * height_scale
                    + (detail - 0.5) * 1.8
                    + ridge * 7.0 * mountain_mask
                    + continent_offset;
                let h = height.round().clamp(1.0, super::MAX_H as f64) as u8;
                let tile = TileCoord::new(face, u, v);
                world.heights[tile.index()] = h;
                world.solid_mask[tile.index()] = World::full_column_mask(h);
                if h > super::SEA_LEVEL {
                    world.overlay.insert(tile, surface_for(theme, h));
                }
            }
        }
    }

    // Feather the constructive corridor into the surrounding globe. Exact
    // route heights are restored below, including the gap, cliff, and drop.
    let route_heights: HashMap<TileCoord, u8> = route.iter().map(|&tile| (tile, 7)).collect();
    for &face in &Face::ALL {
        for u in 0..super::FACE_N {
            for v in 0..super::FACE_N {
                let tile = TileCoord::new(face, u, v);
                if route_heights.contains_key(&tile) {
                    continue;
                }
                let direction = tile.normal();
                let nearest = route.iter().copied().max_by(|a, b| {
                    direction.dot(a.normal()).total_cmp(&direction.dot(b.normal()))
                }).unwrap();
                let influence = (direction.dot(nearest.normal()) - 0.996) / 0.004;
                if influence > 0.0 {
                    let t = influence.clamp(0.0, 1.0);
                    let blend = t * t * (3.0 - 2.0 * t);
                    let original = world.height(tile) as f32;
                    let h = (original * (1.0 - blend) + 7.0 * blend).round() as u8;
                    world.set_height(tile, h);
                    world.overlay.insert(tile, surface_for(theme, h));
                }
            }
        }
    }
    for &tile in &route {
        world.set_height(tile, 7);
        world.overlay.remove(&tile);
    }
    for &tile in &turn_overshoots {
        world.set_height(tile, 7);
        world.overlay.remove(&tile);
    }
    fn try_take_index(route: &[TileCoord], used: &mut HashSet<TileCoord>, rng: &mut Rng, range: std::ops::Range<usize>) -> Option<usize> {
        let candidates: Vec<usize> = range.clone()
            .filter(|&index| !used.contains(&route[index]))
            .collect();
        if candidates.is_empty() {
            return None;
        }
        let index = candidates[rng.range(0, candidates.len() as u64 - 1) as usize];
        used.insert(route[index]);
        Some(index)
    }
    #[allow(dead_code)]
    fn take_index(route: &[TileCoord], used: &mut HashSet<TileCoord>, rng: &mut Rng, range: std::ops::Range<usize>) -> usize {
        try_take_index(route, used, rng, range.clone()).unwrap_or_else(|| panic!(
            "not enough distinct route feature tiles in {}..{}",
            range.start,
            range.end
        ))
    }

    let mut used = HashSet::from([route[0], route[length - 1]]);
    used.extend(turn_tiles.iter().copied());
    used.extend(turn_overshoots.iter().copied());
    let route_set: HashSet<TileCoord> = route.iter().copied().collect();
    let liquid = if theme == PlanetTheme::VolcanicIron { Block::Lava } else { Block::Water };
    let mut sealed_flank = HashSet::new();
    let seal_flanks = |world: &mut World, span_start: usize, span_len: usize, block: Block, height: u8| {
        for tile in flank_tiles(&route, span_start, span_len, &route_set, &turn_overshoots) {
            world.set_height(tile, height);
            world.overlay.insert(tile, block);
        }
    };

    let strait_width = match planet {
        1..=2 => 2,
        3..=4 => 3,
        5..=7 => 4,
        8..=14 => 5,
        _ => 6,
    };
    let strait_span = find_clear_span(
        &route,
        &used,
        &route_set,
        &turn_overshoots,
        &sealed_flank,
        2..(length / 3) + 1,
        strait_width,
    ).or_else(|| find_clear_span(
        &route, &used, &route_set, &turn_overshoots, &sealed_flank, 2..length - 1, strait_width,
    ));
    let (strait_index, strait_len) = strait_span.unwrap_or((2, 1));
    for tile in &route[strait_index..strait_index + strait_len] {
        world.set_height(*tile, 2);
        world.overlay.insert(*tile, liquid);
        used.insert(*tile);
    }
    used.insert(route[strait_index - 1]);
    used.insert(route[strait_index + strait_len]);
    seal_flanks(&mut world, strait_index, strait_len, liquid, 2);
    sealed_flank.extend(flank_tiles(&route, strait_index, strait_len, &route_set, &turn_overshoots));

    let bastion_width = match planet {
        1..=2 => 1,
        3..=7 => 2,
        _ => 3,
    };
    let bastion_h = match planet {
        1..=2 => 10,
        3..=7 => 11,
        _ => 12,
    };
    let bastion_start = strait_index + strait_len + 2;
    let bastion_span = find_clear_span(
        &route,
        &used,
        &route_set,
        &turn_overshoots,
        &sealed_flank,
        bastion_start.min(length - 1)..length - 1,
        bastion_width,
    ).or_else(|| find_clear_span(
        &route, &used, &route_set, &turn_overshoots, &sealed_flank, 2..length - 1, bastion_width,
    ));
    let (wall_index, wall_len) = bastion_span.unwrap_or(((strait_index + strait_len + 1).min(length - 2), 1));
    for tile in &route[wall_index..wall_index + wall_len] {
        world.set_height(*tile, bastion_h);
        world.overlay.insert(*tile, Block::CrackedRock);
        used.insert(*tile);
    }
    used.insert(route[wall_index - 1]);
    used.insert(route[wall_index + wall_len]);
    seal_flanks(&mut world, wall_index, wall_len, Block::Stone, (bastion_h + 2).min(super::MAX_H));
    sealed_flank.extend(flank_tiles(&route, wall_index, wall_len, &route_set, &turn_overshoots));

    if planet >= 5 {
        let second_start = wall_index + wall_len + 2;
        if let Some((index, len)) = find_clear_span(
            &route,
            &used,
            &route_set,
            &turn_overshoots,
            &sealed_flank,
            second_start.min(length - 1)..length - 1,
            2,
        ) {
            for tile in &route[index..index + len] {
                world.set_height(*tile, bastion_h);
                world.overlay.insert(*tile, Block::CrackedRock);
                used.insert(*tile);
            }
            used.insert(route[index - 1]);
            used.insert(route[index + len]);
            seal_flanks(&mut world, index, len, Block::Stone, (bastion_h + 2).min(super::MAX_H));
            sealed_flank.extend(flank_tiles(&route, index, len, &route_set, &turn_overshoots));
        }
    }

    // M146: even hard planets get a subterranean mountain-underpass setpiece.
    // A two-tile (three on planet >= 12) impassable Obsidian ridge seals the
    // surface corridor; the squad must Digger under it and Climber back out.
    // Odd planets keep pure multi-bastion surface engineering.
    if planet >= 6 && planet.is_multiple_of(2) {
        let ridge_len = if planet >= 12 { 3 } else { 2 };
        let ridge_start = (wall_index + wall_len + 2).min(length - 1);
        let ridge_span = find_clear_span(
            &route,
            &used,
            &route_set,
            &turn_overshoots,
            &sealed_flank,
            ridge_start..length - 1,
            ridge_len,
        ).or_else(|| find_clear_span(
            &route, &used, &route_set, &turn_overshoots, &sealed_flank, 2..length - 1, ridge_len,
        ));
        if let Some((index, len)) = ridge_span {
            for tile in &route[index..index + len] {
                world.set_height(*tile, super::MAX_H);
                world.overlay.insert(*tile, Block::Obsidian);
                used.insert(*tile);
            }
            used.insert(route[index - 1]);
            used.insert(route[index + len]);
            // Seal the flanks three tiles deep so surface walking cannot step
            // around the ridge ends at a glance.
            for k in index..index + len {
                let dir = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                    .into_iter()
                    .find(|&dir| step_tile_with_dir(route[k], dir.0, dir.1).0 == route[k + 1])
                    .unwrap();
                for perpendicular in [(-dir.1, dir.0), (dir.1, -dir.0)] {
                    let mut flank = route[k];
                    for _ in 1..=3 {
                        flank = step_tile_with_dir(flank, perpendicular.0, perpendicular.1).0;
                        if !route_set.contains(&flank) && !turn_overshoots.contains(&flank) {
                            world.set_height(flank, super::MAX_H);
                            world.overlay.insert(flank, Block::Obsidian);
                            sealed_flank.insert(flank);
                        }
                    }
                }
            }
            // Guarantee the underpass beneath launch..landing is diggable ore,
            // never Bedrock, so the Digger tunnel is always carvable.
            for &tile in route[(index - 1)..=(index + len)].iter() {
                let ore = if matches!(
                    world.underground_cell(tile, 1),
                    UndergroundCell::Solid(Block::Bedrock)
                ) {
                    Block::Quartz
                } else {
                    Block::IronOre
                };
                world
                    .underground
                    .overrides
                    .insert((tile, 1), UndergroundCell::Solid(ore));
                world.mark_dirty(tile);
            }
        }
    }

    let fragile_index = if planet >= 2 {
        Some(take_index(&route, &mut used, &mut rng, (wall_index + 1).min(length - 1)..length - 1))
    } else {
        None
    };
    if let Some(index) = fragile_index {
        world.overlay.insert(route[index], Block::Fragile);
    }

    if planet >= 3
        && let Some(index) = try_take_index(&route, &mut used, &mut rng, 2..length - 1)
    {
        world.set_height(route[index], 3);
    }
    let mut gates = if planet >= 3 {
        match try_take_index(&route, &mut used, &mut rng, 2..(length / 2) + 1) {
            Some(plate_index) => {
                match try_take_index(&route, &mut used, &mut rng, plate_index + 1..length - 1) {
                    Some(barrier_index) => {
                        let barrier = route[barrier_index];
                        world.set_height(barrier, 4);
                        world.overlay.insert(barrier, if theme == PlanetTheme::VolcanicIron { Block::Lava } else { Block::Water });
                        vec![Gate { plate: route[plate_index], barrier, kind: GateKind::RaiseBridge, open: false }]
                    }
                    None => {
                        used.remove(&route[plate_index]);
                        Vec::new()
                    }
                }
            }
            None => Vec::new(),
        }
    } else {
        Vec::new()
    };
    let last_turn_index = turn_tiles
        .iter()
        .filter_map(|tile| route.iter().position(|candidate| candidate == tile))
        .max()
        .unwrap_or(0);
    let teleporters = if planet >= 2 {
        let plate_after = gates.first().map_or_else(|| wall_index + 1, |gate| {
            route.iter().position(|&tile| tile == gate.plate).unwrap() + 1
        });
        let entry_start = plate_after.max(last_turn_index + 1);
        if entry_start < length.saturating_sub(3) {
            if let Some(entry_index) = try_take_index(&route, &mut used, &mut rng, entry_start..length - 3) {
                let exit_index = try_take_index(&route, &mut used, &mut rng, (entry_index + 1).max(length - 3)..length - 1)
                    .or_else(|| try_take_index(&route, &mut used, &mut rng, (entry_index + 1)..(length - 1)));
                if let Some(exit_index) = exit_index {
                    vec![(route[entry_index], route[exit_index])]
                } else {
                    used.remove(&route[entry_index]);
                    Vec::new()
                }
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let trap_count = match planet {
        1 => 2,
        2 => 3,
        3..=4 => 4,
        5..=7 => 6,
        _ => 9,
    };
    let mut traps = HashMap::new();
    for trap_index in 0..trap_count {
        // M146: keep traps out of unbashable Obsidian / liquid bottlenecks so
        // both human players and AutoSolver always have clean detour/bomb space.
        let candidates: Vec<usize> = (6.min(length - 2)..length - 1)
            .filter(|&i| {
                let tile = route[i];
                !used.contains(&tile)
                    && crate::sim::CARDINALS.into_iter().all(|dir| {
                        let neighbor = step_tile_with_dir(tile, dir.0, dir.1).0;
                        !matches!(
                            world.surface_block(neighbor),
                            Block::Obsidian | Block::Bedrock | Block::Water | Block::Lava
                        ) && !world.is_water(neighbor)
                    })
            })
            .collect();
        let Some(&index) = (!candidates.is_empty())
            .then(|| &candidates[rng.range(0, candidates.len() as u64 - 1) as usize])
        else {
            break;
        };
        used.insert(route[index]);
        let (period, active_ticks) = match planet {
            2 => (13, 1),
            3..=4 => (11, 1),
            5..=7 => (9, 1),
            _ => (7, 1),
        };
        let hazards = match planet {
            1 => vec![Hazard::Spike, Hazard::Vent],
            2 => vec![Hazard::Crusher, Hazard::Spike, Hazard::Vent],
            3 => vec![Hazard::Geyser, Hazard::Crusher, Hazard::Spike, Hazard::Vent],
            _ => vec![Hazard::TeslaPylon, Hazard::Geyser, Hazard::Crusher, Hazard::Spike, Hazard::Vent],
        };
        let hazard = if trap_index == 0 {
            hazards[0]
        } else {
            hazards[rng.range(0, hazards.len() as u64 - 1) as usize]
        };
        traps.insert(
            route[index],
            Trap {
                hazard,
                period,
                active_ticks,
                offset: rng.range(0, period as u64 - 1) as u32,
            },
        );
    }

    // M147: deterministic biome-themed environmental physics zones stamped on
    // clean unused straight route tiles. `used` already covers pod/ship, turns,
    // overshoots, straits, bastions, fragile tiles, traps, gates and
    // teleporters, so no setpiece ever collides with a zone.
    let mut zones: HashMap<TileCoord, ZoneKind> = HashMap::new();
    let ice_len = 2 + (rng.next() % 2) as usize;
    match theme {
        PlanetTheme::FrozenAlpine => {
            if let Some(index) = find_clean_run(&route, &used, 4, ice_len) {
                for tile in &route[index..index + ice_len] {
                    world.overlay.insert(*tile, Block::Ice);
                    zones.insert(*tile, ZoneKind::IceSlide);
                    used.insert(*tile);
                }
                if let Some(tail) = find_clean_run(&route, &used, index + ice_len, 2) {
                    for (offset, tile) in route[tail..tail + 2].iter().enumerate() {
                        let dir = route_dir(&route, tail + offset);
                        zones.insert(*tile, ZoneKind::Wind { dir });
                        used.insert(*tile);
                    }
                }
            }
        }
        PlanetTheme::AetherDesert => {
            let slow_len = 1 + (rng.next() % 2) as usize;
            // M147: place AntiGravity on flat open desert tiles (no adjacent
            // high cliff flanks) so bots don't accidentally vault onto raw
            // off-corridor ridges on a turn.
            if let Some(index) = (4..route.len().saturating_sub(3)).find(|&i| {
                (i..i + 2).all(|k| {
                    !used.contains(&route[k])
                        && crate::sim::CARDINALS.into_iter().all(|dir| {
                            let n = step_tile_with_dir(route[k], dir.0, dir.1).0;
                            world.height(n) <= 7 && !world.is_water(n)
                        })
                }) && !turn_tiles.contains(&route[i - 1])
                    && !turn_tiles.contains(&route[i + 2])
                    && route_dir(&route, i) == route_dir(&route, i + 1)
                    && world.height(route[i + 2]) == 7
            }) {
                for tile in &route[index..index + 2] {
                    zones.insert(*tile, ZoneKind::AntiGravity);
                    used.insert(*tile);
                }
            }
            if let Some(index) = find_clean_run(&route, &used, 6, 2) {
                for tile in &route[index..index + 2] {
                    zones.insert(*tile, ZoneKind::SpeedBoost);
                    used.insert(*tile);
                }
            }
            // M147: place SlowZone after the final turn so 0.5x quicksand never
            // compresses trailing bots onto the pioneer before a Blocker turn.
            let slow_start = (last_turn_index + 2).min(length.saturating_sub(slow_len + 1));
            if let Some(index) = find_clean_run(&route, &used, slow_start, slow_len) {
                for tile in &route[index..index + slow_len] {
                    zones.insert(*tile, ZoneKind::SlowZone);
                    used.insert(*tile);
                }
            }
        }
        PlanetTheme::Terran => {
            if let Some(index) = find_clean_run(&route, &used, 4, 2) {
                for tile in &route[index..index + 2] {
                    zones.insert(*tile, ZoneKind::SpeedBoost);
                    used.insert(*tile);
                }
            }
            if let Some(index) = find_clean_run(&route, &used, 8, 1) {
                zones.insert(
                    route[index],
                    ZoneKind::EnergyShield { allow_dir: route_dir(&route, index) },
                );
                used.insert(route[index]);
            }
            if let Some(index) = find_clean_run(&route, &used, 10, 1) {
                zones.insert(
                    route[index],
                    ZoneKind::MagneticField { pull_dir: route_dir(&route, index) },
                );
                used.insert(route[index]);
            }
        }
        PlanetTheme::Archipelago => {
            if let Some(index) = find_clean_run(&route, &used, 4, 2) {
                for (offset, tile) in route[index..index + 2].iter().enumerate() {
                    let dir = route_dir(&route, index + offset);
                    zones.insert(*tile, ZoneKind::Wind { dir });
                    used.insert(*tile);
                }
            }
            if let Some(index) = find_clean_run(&route, &used, 8, 1) {
                zones.insert(
                    route[index],
                    ZoneKind::EnergyShield { allow_dir: route_dir(&route, index) },
                );
                used.insert(route[index]);
            }
            if let Some(index) = find_clean_run(&route, &used, 10, 1) {
                zones.insert(route[index], ZoneKind::AntiGravity);
                used.insert(route[index]);
            }
        }
        PlanetTheme::VolcanicIron => {
            if let Some(index) = find_clean_run(&route, &used, 4, 2) {
                for tile in &route[index..index + 2] {
                    zones.insert(*tile, ZoneKind::SlowZone);
                    used.insert(*tile);
                }
            }
            let mut emp_index = None;
            if planet >= 4
                && let Some(index) = find_clean_run(&route, &used, 8, 1)
            {
                zones.insert(route[index], ZoneKind::EmpDeadZone);
                used.insert(route[index]);
                emp_index = Some(index);
            }
            if let Some(index) = find_clean_run(&route, &used, 12, 1) {
                zones.insert(route[index], ZoneKind::HighGravity);
                used.insert(route[index]);
            }
            if let Some(emp_index) = emp_index {
                let plate_index = emp_index.saturating_sub(2).max(1);
                gates.push(Gate {
                    plate: route[plate_index],
                    barrier: route[emp_index],
                    kind: GateKind::PowerRelay,
                    open: false,
                });
            }
        }
    }
    debug_assert!(gates.len() <= 8, "M147 relay gate budget exceeded");

    // M148: deterministic biome dynamic hazards stamped on clean unused route
    // tiles (index >= 6) with a flattened perpendicular detour row, so the
    // AutoSolver's corridor planner + trap-cost pricing routes around them
    // with zero casualties. `used` already covers every earlier setpiece; the
    // detour row additionally refuses sealed strait/bastion/Obsidian flanks so
    // no setpiece geometry is punched through.
    let mut dynamics = DynamicHazards::default();
    let flank_walkable = |tile: TileCoord, world: &World| -> bool {
        !route_set.contains(&tile)
            && !sealed_flank.contains(&tile)
            && !matches!(
                world.surface_block(tile),
                Block::Obsidian | Block::Bedrock | Block::Water | Block::Lava
            )
    };
    let flatten_flank = |tile: TileCoord, world: &mut World, used: &mut HashSet<TileCoord>| {
        world.set_height(tile, 7);
        world.overlay.remove(&tile);
        world.mark_dirty(tile);
        used.insert(tile);
    };
    // Flatten a perpendicular detour row spanning route[from..=to]; returns
    // None when any flank is sealed/blocked so the caller can retry the other
    // side or skip the hazard gracefully.
    let detour_row = |from: usize, to: usize, side: (i32, i32), world: &mut World, used: &mut HashSet<TileCoord>| -> Option<()> {
        let mut row = Vec::new();
        for &rt in &route[from..=to] {
            let flank = step_tile_with_dir(rt, side.0, side.1).0;
            if !flank_walkable(flank, world) {
                return None;
            }
            row.push(flank);
        }
        for flank in row {
            flatten_flank(flank, world, used);
        }
        Some(())
    };
    if planet >= 3 {
        // Pick an unused straight route tile whose immediate neighbors are free
        // of physics zones (e.g. IceSlide) so a Blocker can always anchor cleanly
        // before or after the dynamic hazard.
        let anchor = (6..route.len().saturating_sub(2)).find(|&i| {
            !used.contains(&route[i])
                && !zones.contains_key(&route[i - 1])
                && !zones.contains_key(&route[i + 1])
        });
        match theme {
            PlanetTheme::FrozenAlpine | PlanetTheme::VolcanicIron => {
                if let Some(a) = anchor {
                    let dir = route_dir(&route, a);
                    let perp = (-dir.1, dir.0);
                    let neg = (-perp.0, -perp.1);
                    // Detour row on the side free of sealed setpiece flanks;
                    // the boulder always rolls down from the opposite side so
                    // it never overlaps the bypass lane.
                    let boulder_side = if detour_row(a - 1, a + 1, neg, &mut world, &mut used).is_some() {
                        Some(perp)
                    } else if detour_row(a - 1, a + 1, perp, &mut world, &mut used).is_some() {
                        Some(neg)
                    } else {
                        None
                    };
                    if let Some(side) = boulder_side {
                        let near = step_tile_with_dir(route[a], side.0, side.1).0;
                        let far = step_tile_with_dir(near, side.0, side.1).0;
                        flatten_flank(near, &mut world, &mut used);
                        flatten_flank(far, &mut world, &mut used);
                        dynamics.boulders.push(BoulderLane {
                            tiles: vec![far, near, route[a]],
                            period: 16,
                            offset: rng.range(0, 15) as u32,
                            disabled: false,
                        });
                    }
                }
            }
            PlanetTheme::AetherDesert => {
                if let Some(a) = anchor {
                    let dir = route_dir(&route, a);
                    let perp = (-dir.1, dir.0);
                    let pos = step_tile_with_dir(route[a], perp.0, perp.1).0;
                    let across = step_tile_with_dir(route[a], -perp.0, -perp.1).0;
                    // Detour row on the +perp side (over the turret perch itself).
                    let detoured = if flank_walkable(pos, &world) {
                        for &rt in [route[a - 1], route[a + 1]].iter() {
                            let flank = step_tile_with_dir(rt, perp.0, perp.1).0;
                            if !flank_walkable(flank, &world) {
                                break;
                            }
                            flatten_flank(flank, &mut world, &mut used);
                        }
                        flatten_flank(pos, &mut world, &mut used);
                        flatten_flank(across, &mut world, &mut used);
                        true
                    } else {
                        false
                    };
                    if detoured {
                        dynamics.turrets.push(SentryTurret {
                            pos,
                            fire_dir: (-perp.0, -perp.1),
                            lane: vec![route[a], across],
                            period: 18,
                            offset: rng.range(0, 17) as u32,
                            destroyed: false,
                        });
                    }
                }
            }
            PlanetTheme::Terran | PlanetTheme::Archipelago => {
                if let Some(a) = find_clean_run(&route, &used, 6, 3) {
                    let dir = route_dir(&route, a);
                    let perp = (-dir.1, dir.0);
                    let neg = (-perp.0, -perp.1);
                    // Detour row spans the whole patrol plus the re-entry tile.
                    let detoured = detour_row(a - 1, a + 3, perp, &mut world, &mut used)
                        .or_else(|| detour_row(a - 1, a + 3, neg, &mut world, &mut used));
                    if detoured.is_some() {
                        dynamics.sentinels.push(SentinelBot {
                            patrol: route[a..a + 3].to_vec(),
                            index: 0,
                            forward: true,
                            step_counter: 0,
                            alive: true,
                        });
                    }
                }
            }
        }
        // VolcanicIron planet >= 5 and Archipelago add a timed arc fence on a
        // separate clean anchor further down the route.
        let fence_theme = (theme == PlanetTheme::VolcanicIron && planet >= 5)
            || theme == PlanetTheme::Archipelago;
        if fence_theme {
            let fence_start = anchor.map_or(6, |a| a + 4);
            if let Some(b) = find_clean_run(&route, &used, fence_start, 1) {
                let dir = route_dir(&route, b);
                let perp = (-dir.1, dir.0);
                let neg = (-perp.0, -perp.1);
                if detour_row(b - 1, b + 1, perp, &mut world, &mut used).is_none() {
                    let _ = detour_row(b - 1, b + 1, neg, &mut world, &mut used);
                }
                dynamics.arc_fences.push(ArcFence {
                    tile: route[b],
                    dir,
                    period: 12,
                    active_ticks: 3,
                    offset: rng.range(0, 11) as u32,
                    disabled: false,
                });
            }
        }
    }

    // M149: deterministic planetary weather & orbital events plus magnetic
    // jump pads and hover shuttles, stamped on clean unused straight route
    // tiles (index >= 6) with a flattened perpendicular detour row, mirroring
    // the M148 corridor pattern so the AutoSolver's trap-cost pricing routes
    // around them with zero casualties. `used` plus the M148 dynamic footprint
    // are excluded so no two setpieces collide.
    if planet >= 4 {
        let m148_dyn_tiles: HashSet<TileCoord> = dynamics
            .boulders
            .iter()
            .flat_map(|b| b.tiles.iter().copied())
            .chain(dynamics.arc_fences.iter().map(|f| f.tile))
            .chain(dynamics.turrets.iter().flat_map(|t| t.lane.iter().copied()))
            .chain(dynamics.turrets.iter().map(|t| t.pos))
            .chain(dynamics.sentinels.iter().flat_map(|s| s.patrol.iter().copied()))
            .collect();
        let clean_route_at = |i: usize| -> bool {
            i >= 6
                && i + 1 < route.len()
                && !used.contains(&route[i])
                && !m148_dyn_tiles.contains(&route[i])
                && !zones.contains_key(&route[i - 1])
                && !zones.contains_key(&route[i + 1])
                && world.height(route[i]) == 7
                && !world.is_water(route[i])
        };
        let m149_anchor = (6..route.len().saturating_sub(2)).find(|&i| clean_route_at(i));
        let perp_of = |i: usize| {
            let dir = route_dir(&route, i);
            (-dir.1, dir.0)
        };
        let flat_flank_lane = |base: usize, len: usize, world: &mut World, used: &mut HashSet<TileCoord>| -> Option<Vec<TileCoord>> {
            let perp = perp_of(base);
            let neg = (-perp.0, -perp.1);
            let mut lane = Vec::with_capacity(len);
            for &rt in &route[base..base + len] {
                let flank = step_tile_with_dir(rt, perp.0, perp.1).0;
                if !flank_walkable(flank, world) || sealed_flank.contains(&flank) {
                    return None;
                }
                lane.push(flank);
            }
            // Try the opposite flank if the first is blocked mid-lane.
            let mut alt = Vec::with_capacity(len);
            for &rt in &route[base..base + len] {
                let flank = step_tile_with_dir(rt, neg.0, neg.1).0;
                if !flank_walkable(flank, world) || sealed_flank.contains(&flank) {
                    return None;
                }
                alt.push(flank);
            }
            // Prefer the flank whose tiles are not already used by a detour row.
            let chosen = if lane.iter().all(|t| !used.contains(t)) { lane } else { alt };
            for flank in &chosen {
                flatten_flank(*flank, world, used);
            }
            Some(chosen)
        };
        match theme {
            PlanetTheme::VolcanicIron => {
                if let Some(a) = m149_anchor {
                    let perp = perp_of(a);
                    let neg = (-perp.0, -perp.1);
                    let _ = detour_row(a - 1, a + 1, perp, &mut world, &mut used)
                        .or_else(|| detour_row(a - 1, a + 1, neg, &mut world, &mut used));
                    dynamics.meteors.push(MeteorStrike {
                        tile: route[a],
                        period: 40,
                        offset: rng.range(0, 39) as u32,
                        cratered: false,
                    });
                }
                let sat_base = (8..route.len().saturating_sub(2))
                    .find(|&i| !used.contains(&route[i]) && !m148_dyn_tiles.contains(&route[i]));
                if planet >= 9
                    && let Some(s) = sat_base.and_then(|s| flat_flank_lane(s, 1, &mut world, &mut used))
                {
                    dynamics.satellites.push(SatelliteCrash {
                        target: s[0],
                        impact_tick: 140,
                        crashed: false,
                    });
                }
            }
            PlanetTheme::AetherDesert => {
                if let Some(a) = m149_anchor {
                    let perp = perp_of(a);
                    let neg = (-perp.0, -perp.1);
                    let detour_to = (a + 3).min(route.len() - 1);
                    let detoured = detour_row(a - 1, detour_to, perp, &mut world, &mut used)
                        .or_else(|| detour_row(a - 1, detour_to, neg, &mut world, &mut used));
                    if detoured.is_some() && a + 3 <= route.len() {
                        dynamics.whirlwinds.push(Whirlwind {
                            patrol: route[a..a + 3].to_vec(),
                            index: 0,
                            forward: true,
                            step_counter: 0,
                        });
                    }
                }
                let shuttle_base = (10..route.len().saturating_sub(4)).find(|&i| {
                    !used.contains(&route[i])
                        && !m148_dyn_tiles.contains(&route[i])
                        && route_dir(&route, i) == route_dir(&route, i + 1)
                        && route_dir(&route, i + 1) == route_dir(&route, i + 2)
                });
                if let Some(s) = shuttle_base
                    && let Some(lane) = flat_flank_lane(s, 3, &mut world, &mut used)
                {
                    dynamics.shuttles.push(HoverShuttle {
                        lane,
                        index: 0,
                        forward: true,
                        step_counter: 0,
                    });
                }
            }
            PlanetTheme::FrozenAlpine | PlanetTheme::Archipelago => {
                if let Some(a) = m149_anchor {
                    let perp = perp_of(a);
                    let neg = (-perp.0, -perp.1);
                    let _ = detour_row(a - 1, a + 1, perp, &mut world, &mut used)
                        .or_else(|| detour_row(a - 1, a + 1, neg, &mut world, &mut used));
                    dynamics.lightning.push(LightningNode {
                        tile: route[a],
                        period: 24,
                        offset: rng.range(0, 23) as u32,
                    });
                }
                if planet >= 7 {
                    let w_start = m149_anchor.map_or(11, |a| a + 5).min(route.len().saturating_sub(5));
                    if let Some(w) = find_clean_run(&route, &used, w_start, 3)
                        .filter(|&w| w + 3 <= route.len())
                    {
                        let perp = perp_of(w);
                        let neg = (-perp.0, -perp.1);
                        let detoured = detour_row(w - 1, w + 3, perp, &mut world, &mut used)
                            .or_else(|| detour_row(w - 1, w + 3, neg, &mut world, &mut used));
                        if detoured.is_some() {
                            dynamics.whirlwinds.push(Whirlwind {
                                patrol: route[w..w + 3].to_vec(),
                                index: 0,
                                forward: true,
                                step_counter: 0,
                            });
                        }
                    }
                }
            }
            PlanetTheme::Terran => {
                let sat_base = (8..route.len().saturating_sub(2))
                    .find(|&i| !used.contains(&route[i]) && !m148_dyn_tiles.contains(&route[i]));
                if planet >= 6
                    && let Some(s) = sat_base.and_then(|s| flat_flank_lane(s, 1, &mut world, &mut used))
                {
                    dynamics.satellites.push(SatelliteCrash {
                        target: s[0],
                        impact_tick: 140,
                        crashed: false,
                    });
                }
                let shuttle_base = (10..route.len().saturating_sub(4)).find(|&i| {
                    !used.contains(&route[i])
                        && !m148_dyn_tiles.contains(&route[i])
                        && route_dir(&route, i) == route_dir(&route, i + 1)
                        && route_dir(&route, i + 1) == route_dir(&route, i + 2)
                });
                if let Some(s) = shuttle_base
                    && let Some(lane) = flat_flank_lane(s, 3, &mut world, &mut used)
                {
                    dynamics.shuttles.push(HoverShuttle {
                        lane,
                        index: 0,
                        forward: true,
                        step_counter: 0,
                    });
                }
            }
        }
        // Magnetic jump pad on a clean straight route span: the pad tile plus
        // both landing tiles must be flat dry h=7 ground with no zones, traps,
        // or M148/M149 dynamics, so the vault is always a clean forward hop.
        if let Some(pa) = find_clean_run(&route, &used, 8, 3).filter(|&a| {
            a + 2 < route.len()
                && !(a..=a + 2)
                    .any(|k| m148_dyn_tiles.contains(&route[k]) || zones.contains_key(&route[k]))
                && (a..=a + 2).all(|k| {
                    world.height(route[k]) == 7
                        && !world.is_water(route[k])
                        && !traps.contains_key(&route[k])
                })
        }) {
            dynamics.jump_pads.push(JumpPad {
                tile: route[pa],
                dir: route_dir(&route, pa),
                dist: 2,
            });
        }
    }

    // A short optional dug route provides an underground shortcut/cavern.
    if rng.next() & 1 == 0 {
        let tile = route[length / 3];
        world
            .underground
            .overrides
            .insert((tile, 1), UndergroundCell::Tunnel);
        world
            .underground
            .overrides
            .insert((tile, 2), UndergroundCell::Tunnel);
        world.mark_dirty(tile);
    }

    let mut skill_charges = HashMap::new();
    for skill in SkillKind::ALL {
        let charges = match (planet, skill) {
            (_, SkillKind::Blocker) => turns as u32 + 3,
            (_, SkillKind::Builder) => if planet >= 15 { 9 } else if planet >= 8 { 8 } else { 6 },
            (_, SkillKind::Basher) => 6,
            (_, SkillKind::Bomber) => 2,
            (_, SkillKind::Miner) => 3,
            (_, SkillKind::Climber | SkillKind::Floater | SkillKind::Digger) => 4,
        };
        skill_charges.insert(skill, charges);
    }
    let quota = 14 + (planet - 1).saturating_mul(3).min(42) as usize;
    Level {
        world,
        pod_tile: route[0],
        ship_tile: *route.last().unwrap(),
        initial_direction: EAST,
        time_limit_ticks: 960 + quota as u32 * 64,
        quota,
        drop_count: quota * 2,
        skill_charges,
        scanner_charges: 5,
        traps,
        gates,
        zones,
        dynamics,
        teleporters,
        revealed: HashSet::new(),
        built_tiles: HashSet::new(),
        tunnel_tiles: HashSet::new(),
        mine_entrances: HashSet::new(),
        mine_exits: HashSet::new(),
        fragile_uses: HashMap::new(),
        voxel_events: Vec::new(),
        route,
    }
}

/// Search the terrain rather than trusting the constructive route. Charges and
/// acquired skills are part of each search state, so one expensive action cannot
/// be reused by every branch.
#[cfg(test)]
pub fn verify_level_solvability(level: &Level) -> bool {
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    struct State {
        tile: TileCoord,
        depth: u8,
        remaining: [u8; 8],
        owned: u8,
        gates_open: u8,
        cost: u32,
    }

    fn skill_index(skill: SkillKind) -> usize {
        match skill {
            SkillKind::Blocker => 0,
            SkillKind::Builder => 1,
            SkillKind::Basher => 2,
            SkillKind::Digger => 3,
            SkillKind::Climber => 4,
            SkillKind::Floater => 5,
            SkillKind::Bomber => 6,
            SkillKind::Miner => 7,
        }
    }

    let mut initial = State {
        tile: level.pod_tile,
        depth: 0,
        remaining: [0; 8],
        owned: 0,
        gates_open: 0,
        cost: 0,
    };
    for skill in SkillKind::ALL {
        initial.remaining[skill_index(skill)] = level.charges(skill).min(u8::MAX as u32) as u8;
    }
    let start_score = ((1.0 - initial.tile.normal().dot(level.ship_tile.normal())) * 10_000.0) as u64;
    let mut queue = BinaryHeap::from([Reverse((start_score, 0u64, initial))]);
    let mut serial = 0u64;
    let state_key = |s: &State| (s.tile, s.depth, s.remaining, s.owned, s.gates_open);
    let mut seen = HashSet::from([state_key(&initial)]);
    // The bound keeps malformed levels and deep, charge-rich searches bounded.
    for _ in 0..400_000 {
        let Some(Reverse((_, _, state))) = queue.pop() else {
            return false;
        };
        if state.depth == 0 && state.tile == level.ship_tile {
            return true;
        }
        let mut reached = false;
        let mut enqueue = |mut next: State| {
            next.cost = state.cost + 1;
            for (index, gate) in level.gates.iter().enumerate() {
                if next.tile == gate.plate {
                    next.gates_open |= 1 << index;
                }
            }
            if next.depth == 0 && next.tile == level.ship_tile {
                reached = true;
                return;
            }
            if seen.insert(state_key(&next)) {
                let heuristic = ((1.0 - next.tile.normal().dot(level.ship_tile.normal())) * 10_000.0) as u64;
                let rem_sum: u64 = next.remaining.iter().map(|&c| c as u64).sum();
                let init_sum: u64 = initial.remaining.iter().map(|&c| c as u64).sum();
                let spent = init_sum.saturating_sub(rem_sum);
                let score = heuristic + next.cost as u64 * 10 + next.depth as u64 * 350 + spent * 45;
                serial += 1;
                queue.push(Reverse((score, serial, next)));
            }
        };
        let spend = |mut state: State, skill: SkillKind| {
            let index = skill_index(skill);
            state.remaining[index] -= 1;
            state.owned |= 1 << index;
            state
        };

        for dir in CARDINALS {
            let next = step_tile_with_dir(state.tile, dir.0, dir.1).0;
            // M147: one-way energy shields only admit entries along allow_dir.
            if let Some(&ZoneKind::EnergyShield { allow_dir }) = level.zones.get(&next)
                && dir != allow_dir
            {
                continue;
            }
            if state.depth > 0 {
                if state.owned & ((1 << skill_index(SkillKind::Digger))
                    | (1 << skill_index(SkillKind::Basher)))
                    != 0
                    && !matches!(
                        level.world.underground_cell(next, state.depth),
                        UndergroundCell::Solid(Block::Bedrock)
                    )
                {
                    enqueue(State { tile: next, ..state });
                }
                continue;
            }
            let gate_blocked = level.gates.iter().enumerate().any(|(index, gate)| {
                gate.kind != GateKind::PowerRelay
                    && next == gate.barrier
                    && state.gates_open & (1 << index) == 0
            });
            if !gate_blocked {
                let from_h = level.world.height(state.tile);
                let raised_bridge = level.gates.iter().enumerate().any(|(index, gate)| {
                    gate.kind == GateKind::RaiseBridge
                        && next == gate.barrier
                        && state.gates_open & (1 << index) != 0
                });
                let to_h = if raised_bridge { from_h.max(crate::voxel::SEA_LEVEL + 1) } else { level.world.height(next) };
            // M147: EMP dead zones stall surface bots until a PowerRelay opens;
            // a Builder bridge insulates the tile (handled by the unconditional
            // Builder enqueue below).
            let emp_active = level.zones.get(&next) == Some(&ZoneKind::EmpDeadZone)
                && !level.gates.iter().enumerate().any(|(index, gate)| {
                    gate.kind == GateKind::PowerRelay
                        && next == gate.barrier
                        && state.gates_open & (1 << index) != 0
                });
            let hazard = !raised_bridge && (level.world.is_water(next)
                || matches!(level.world.surface_block(next), Block::Lava | Block::Fragile)
                || emp_active);
            // M147: anti-gravity lift and high-gravity drop envelope mirror GameSim.
            let anti_grav = level.zones.get(&state.tile) == Some(&ZoneKind::AntiGravity)
                || level.zones.get(&next) == Some(&ZoneKind::AntiGravity);
            let high_grav = level.zones.get(&next) == Some(&ZoneKind::HighGravity);
            let effective_safe_drop = if high_grav { 1 } else { crate::sim::SAFE_DROP };
            if !hazard {
                if to_h > from_h {
                    if anti_grav && to_h <= from_h + 3 {
                        enqueue(State { tile: next, ..state });
                    } else if state.remaining[skill_index(SkillKind::Climber)] > 0 {
                        enqueue(State { tile: next, ..spend(state, SkillKind::Climber) });
                    } else if state.remaining[skill_index(SkillKind::Basher)] > 0
                        && !matches!(
                            level.world.surface_block(next),
                            Block::Obsidian | Block::Bedrock
                        )
                    {
                        // M146: unbashable Obsidian ridges and Bedrock refuse the Basher.
                        enqueue(State { tile: next, ..spend(state, SkillKind::Basher) });
                    }
                } else if from_h > to_h + effective_safe_drop && !anti_grav {
                    // M147: high gravity voids floater protection — only a
                    // Builder bridge flattens the drop.
                    if !high_grav && state.remaining[skill_index(SkillKind::Floater)] > 0 {
                        enqueue(State { tile: next, ..spend(state, SkillKind::Floater) });
                    }
                } else {
                    enqueue(State { tile: next, ..state });
                }
            }
            if state.remaining[skill_index(SkillKind::Builder)] > 0 {
                enqueue(State { tile: next, ..spend(state, SkillKind::Builder) });
            }
            if !hazard && state.remaining[skill_index(SkillKind::Basher)] > 0
                && !matches!(
                    level.world.surface_block(next),
                    Block::Obsidian | Block::Bedrock
                )
            {
                // M146: unbashable Obsidian ridges and Bedrock refuse the Basher.
                enqueue(State { tile: next, ..spend(state, SkillKind::Basher) });
            }
            }
        }

        if state.depth == 0 && state.remaining[skill_index(SkillKind::Digger)] > 0
            && !matches!(
                level.world.underground_cell(state.tile, 1),
                UndergroundCell::Solid(Block::Bedrock)
            )
        {
            enqueue(State { depth: 1, ..spend(state, SkillKind::Digger) });
        }
        if state.depth > 0 && state.remaining[skill_index(SkillKind::Digger)] > 0
            && state.depth < 6
            && !matches!(
                level.world.underground_cell(state.tile, state.depth + 1),
                UndergroundCell::Solid(Block::Bedrock)
            )
        {
            enqueue(State { depth: state.depth + 1, ..spend(state, SkillKind::Digger) });
        }
        if state.depth > 0 && state.remaining[skill_index(SkillKind::Climber)] > 0
            // M146: climbing out at depth 1 must land on a safe surface tile.
            && (state.depth > 1
                || (!level.world.is_water(state.tile)
                    && !matches!(
                        level.world.surface_block(state.tile),
                        Block::Lava | Block::Fragile
                    )
                    && !level.traps.contains_key(&state.tile)))
        {
            enqueue(State { depth: state.depth - 1, ..spend(state, SkillKind::Climber) });
        }
        if reached {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::GameSim;

    #[test]
    fn m147_every_biome_places_distinct_physics_zones_and_stays_solvable() {
        // Seeds 1..=5 cycle all five biomes. Every generated level must stamp
        // at least one physics zone strictly on its constructive route and
        // remain solvable under the zone-mirrored verifier.
        for planet in 1..=5u32 {
            let level = generate_level(planet, 1);
            assert!(
                !level.zones.is_empty(),
                "planet {planet} ({:?}) placed no physics zones",
                level.world.theme
            );
            for (tile, zone) in &level.zones {
                assert!(
                    level.route.contains(tile),
                    "planet {planet}: {zone:?} zone at off-route tile {tile:?}"
                );
            }
            assert!(
                verify_level_solvability(&level),
                "planet {planet} ({:?}) unsolvable with M147 zones active",
                level.world.theme
            );
        }

        // VolcanicIron planet 4+ pairs its EMP dead zone with an earlier
        // PowerRelay plate on the same straight route run.
        let volcanic = generate_level(4, 1);
        assert_eq!(volcanic.world.theme, PlanetTheme::VolcanicIron);
        let emp_tiles: Vec<TileCoord> = volcanic
            .zones
            .iter()
            .filter(|(_, z)| **z == ZoneKind::EmpDeadZone)
            .map(|(t, _)| *t)
            .collect();
        assert!(!emp_tiles.is_empty(), "VolcanicIron planet 4 has no EMP zone");
        for emp in &emp_tiles {
            let relay = volcanic
                .gates
                .iter()
                .find(|g| g.kind == GateKind::PowerRelay && g.barrier == *emp)
                .expect("EMP zone missing its PowerRelay gate");
            let plate_idx = volcanic
                .route
                .iter()
                .position(|t| *t == relay.plate)
                .expect("relay plate off route");
            let emp_idx = volcanic.route.iter().position(|t| *t == *emp).unwrap();
            assert!(
                plate_idx < emp_idx,
                "PowerRelay plate must precede EMP barrier on the route"
            );
        }
    }

    #[test]
    fn m148_planets_3_to_7_spawn_biome_dynamic_hazards_and_stay_solvable() {
        // Planets 3..=7 cycle all five biomes exactly once. Each must stamp at
        // least one dynamic hazard on its constructive route and remain
        // solvable under the terrain verifier.
        for planet in 3..=7u32 {
            let level = generate_level(planet, 1);
            let d = &level.dynamics;
            let total = d.boulders.len() + d.arc_fences.len() + d.turrets.len() + d.sentinels.len();
            assert!(total >= 1, "planet {planet} ({:?}) spawned no dynamic hazards", level.world.theme);
            match level.world.theme {
                PlanetTheme::FrozenAlpine | PlanetTheme::VolcanicIron => {
                    assert_eq!(d.boulders.len(), 1, "planet {planet} boulder lanes");
                    assert!((3..=5).contains(&d.boulders[0].tiles.len()), "lane width");
                    if level.world.theme == PlanetTheme::VolcanicIron && planet >= 5 {
                        assert_eq!(d.arc_fences.len(), 1, "planet {planet} arc fences");
                        assert_eq!(d.arc_fences[0].period, 12);
                        assert_eq!(d.arc_fences[0].active_ticks, 3);
                    }
                }
                PlanetTheme::AetherDesert => {
                    assert_eq!(d.turrets.len(), 1, "planet {planet} turrets");
                    assert_eq!(d.turrets[0].period, 18);
                    assert!((2..=3).contains(&d.turrets[0].lane.len()), "turret lane width");
                }
                PlanetTheme::Terran | PlanetTheme::Archipelago => {
                    assert_eq!(d.sentinels.len(), 1, "planet {planet} sentinels");
                    assert_eq!(d.sentinels[0].patrol.len(), 3);
                    if level.world.theme == PlanetTheme::Archipelago {
                        assert_eq!(d.arc_fences.len(), 1, "planet {planet} arc fences");
                    }
                }
            }
            // Every hazard footprint must sit on a clean flat route tile with
            // dry cardinal detour space so the AutoSolver never dies.
            let route_tiles: HashSet<TileCoord> = level.route.iter().copied().collect();
            let anchors: Vec<TileCoord> = d
                .boulders
                .iter()
                .flat_map(|lane| lane.tiles.iter().copied())
                .chain(d.arc_fences.iter().map(|f| f.tile))
                .chain(d.turrets.iter().flat_map(|t| t.lane.iter().copied()))
                .chain(d.turrets.iter().map(|t| t.pos))
                .chain(d.sentinels.iter().flat_map(|s| s.patrol.iter().copied()))
                .filter(|t| route_tiles.contains(t))
                .collect();
            assert!(!anchors.is_empty(), "planet {planet}: no hazard touches the route");
            for &anchor in &anchors {
                assert_eq!(level.world.height(anchor), 7, "planet {planet}: hazard anchor {anchor:?} not flat");
                assert!(!level.world.is_water(anchor), "planet {planet}: hazard anchor {anchor:?} wet");
                assert!(
                    !matches!(
                        level.world.surface_block(anchor),
                        Block::Obsidian | Block::Water | Block::Lava
                    ),
                    "planet {planet}: hazard anchor {anchor:?} blocked"
                );
            }
            // Sentinel patrols march on flat route tiles only.
            for sentinel in &d.sentinels {
                for &tile in &sentinel.patrol {
                    assert!(route_tiles.contains(&tile), "planet {planet}: patrol tile {tile:?} off route");
                    assert_eq!(level.world.height(tile), 7);
                }
            }
            assert!(
                verify_level_solvability(&level),
                "planet {planet} ({:?}) unsolvable with M148 dynamics",
                level.world.theme
            );
        }
    }

    #[test]
    fn m149_planets_4_to_8_spawn_weather_and_orbital_events_and_stay_solvable() {
        // Planets 4..=8 cycle all five biomes exactly once (Volcanic, Arid,
        // Terran, Oceanic, Cryo). Each planet >= 4 must stamp planetary
        // weather / orbital events plus magnetic jump pads on its clean route
        // and stay solvable under the terrain verifier.
        for planet in 4..=8u32 {
            let level = generate_level(planet, 1);
            let d = &level.dynamics;
            let total = d.meteors.len() + d.whirlwinds.len() + d.lightning.len()
                + d.satellites.len() + d.jump_pads.len() + d.shuttles.len();
            assert!(total >= 1, "planet {planet} ({:?}) spawned no M149 features", level.world.theme);
            match level.world.theme {
                PlanetTheme::VolcanicIron => {
                    assert_eq!(d.meteors.len(), 1, "planet {planet} meteors");
                    assert_eq!(d.meteors[0].period, 40);
                    assert!(!d.meteors[0].cratered);
                }
                PlanetTheme::AetherDesert => {
                    assert_eq!(d.whirlwinds.len(), 1, "planet {planet} whirlwinds");
                    assert_eq!(d.whirlwinds[0].patrol.len(), 3);
                    assert_eq!(d.shuttles.len(), 1, "planet {planet} hover shuttles");
                    assert_eq!(d.shuttles[0].lane.len(), 3);
                }
                PlanetTheme::Terran => {
                    assert_eq!(d.satellites.len(), 1, "planet {planet} satellite crashes (planet >= 6)");
                    assert_eq!(d.satellites[0].impact_tick, 140);
                    assert!(!d.satellites[0].crashed);
                    assert_eq!(d.shuttles.len(), 1, "planet {planet} hover shuttles");
                    assert_eq!(d.shuttles[0].lane.len(), 3);
                }
                PlanetTheme::Archipelago | PlanetTheme::FrozenAlpine => {
                    assert_eq!(d.lightning.len(), 1, "planet {planet} lightning nodes");
                    assert_eq!(d.lightning[0].period, 24);
                    // Whirlwinds only join the storm party on planet >= 7.
                    if planet >= 7 {
                        assert_eq!(d.whirlwinds.len(), 1, "planet {planet} whirlwinds");
                        assert_eq!(d.whirlwinds[0].patrol.len(), 3);
                    }
                }
            }
            // Magnetic jump pads vault bots on flat dry route spans.
            let route_tiles: HashSet<TileCoord> = level.route.iter().copied().collect();
            for pad in &d.jump_pads {
                assert_eq!(pad.dist, 2);
                assert!(route_tiles.contains(&pad.tile), "planet {planet}: jump pad {pad:?} off route");
                assert_eq!(level.world.height(pad.tile), 7, "planet {planet}: jump pad anchor not flat");
                assert!(!level.world.is_water(pad.tile));
            }
            // Weather footprints on the route must sit on flat dry ground.
            let route_anchors: Vec<TileCoord> = d
                .meteors
                .iter()
                .map(|m| m.tile)
                .chain(d.lightning.iter().map(|n| n.tile))
                .chain(d.whirlwinds.iter().flat_map(|w| w.patrol.iter().copied()))
                .filter(|t| route_tiles.contains(t))
                .collect();
            for &anchor in &route_anchors {
                assert_eq!(level.world.height(anchor), 7, "planet {planet}: M149 anchor {anchor:?} not flat");
                assert!(!level.world.is_water(anchor), "planet {planet}: M149 anchor {anchor:?} wet");
            }
            // Satellite crash zones land on dry flank ground beside the corridor.
            for sat in &d.satellites {
                assert!(!level.world.is_water(sat.target), "planet {planet}: satellite target flooded");
            }
            assert!(
                verify_level_solvability(&level),
                "planet {planet} ({:?}) unsolvable with M149 weather",
                level.world.theme
            );
        }
    }

    #[test]
    fn difficulty_curve_lengthens_routes_and_raises_quotas() {
        let previous = (0, 0, 0);
        for planet in 1..=20 {
            let level = generate_level(planet, 0x1234_5678);
            assert!(level.route.len() >= 42 + (planet as usize - 1).min(14) * 3,
                "planet {planet} route was {}", level.route.len());
            assert!(level.quota >= 14 + (planet as usize - 1).min(14) * 3,
                "planet {planet} quota was {}", level.quota);
            assert_eq!(level.drop_count, level.quota * 2);
            assert!(level.traps.len() >= 2);
            assert!(level.time_limit_ticks < 960 + (level.quota as u32 - 1) * 120 + 480);
            let current = (level.route.len(), level.quota, level.traps.len());
            assert!(current.0 > previous.0 || current.1 > previous.1 || current.2 > previous.2);
        }
    }

    #[test]
    fn planets_one_through_eight_are_constructive() {
        for planet in 1..=8 {
            let level = generate_level(planet, 0x1234_5678);
            assert!(verify_level_solvability(&level), "planet {planet}");
            assert!(!level.traps.is_empty(), "planet {planet}");
            assert!(level.charges(SkillKind::Builder) >= 1);
            assert!(level.charges(SkillKind::Basher) >= 1);
            assert!(level.charges(SkillKind::Floater) >= 1);
        }
    }

    #[test]
    fn even_hard_planets_have_obsidian_underpass_and_are_solvable() {
        for planet in [6, 8, 10, 12, 14] {
            for seed in 0..3u64 {
                let level = generate_level(planet, seed ^ 0x1234_5678);
                let ridge_tiles: Vec<TileCoord> = level
                    .route
                    .iter()
                    .copied()
                    .filter(|&tile| level.world.surface_block(tile) == Block::Obsidian)
                    .collect();
                assert!(
                    !ridge_tiles.is_empty(),
                    "planet {planet} seed {seed}: no Obsidian ridge on route {:?}, blocks {:?}",
                    level.route,
                    (2..level.route.len() - 1)
                        .map(|i| level.world.surface_block(level.route[i]))
                        .collect::<Vec<_>>()
                );
                // The ridge must be a full-height unbashable wall.
                for &tile in &ridge_tiles {
                    assert_eq!(level.world.height(tile), crate::voxel::MAX_H, "planet {planet} seed {seed}");
                }
                assert!(
                    verify_level_solvability(&level),
                    "planet {planet} seed {seed}: underpass level unsolvable"
                );
            }
        }
    }

    #[test]
    fn strait_and_bastion_scale_with_tier_and_seal_flanks() {
        fn longest_run(level: &Level, block: Block) -> (usize, usize) {
            let mut best = (0, 0);
            for start in 0..level.route.len() {
                let mut len = 0;
                while start + len < level.route.len()
                    && level.world.surface_block(level.route[start + len]) == block
                {
                    len += 1;
                }
                if len > best.1 {
                    best = (start, len);
                }
            }
            best
        }

        for (planet, strait_width, bastion_width) in [(1, 2, 1), (8, 5, 3)] {
            let level = generate_level(planet, 0x1234_5678);
            assert!(find_straight_span(&level.route, &HashSet::new(), 2..level.route.len() - 1, strait_width).is_some());
            let route_set: HashSet<TileCoord> = level.route.iter().copied().collect();
            let liquid = if level.world.theme == PlanetTheme::VolcanicIron { Block::Lava } else { Block::Water };
            let (strait, strait_len) = longest_run(&level, liquid);
            let (bastion, bastion_len) = longest_run(&level, Block::CrackedRock);
            assert!(strait_len >= strait_width, "planet {planet}: strait {strait_len}");
            assert!(bastion_len >= bastion_width, "planet {planet}: bastion {bastion_len}");
            for (start, len, block, height) in [
                (strait, strait_len, liquid, 2),
                (bastion, bastion_len, Block::Stone, if planet >= 8 { 14 } else { 12 }),
            ] {
                for k in start..start + len {
                    let dir = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                        .into_iter()
                        .find(|&dir| step_tile_with_dir(level.route[k], dir.0, dir.1).0 == level.route[k + 1])
                        .unwrap();
                    for perpendicular in [(-dir.1, dir.0), (dir.1, -dir.0)] {
                        let mut flank = level.route[k];
                        for _ in 1..=2 {
                            flank = step_tile_with_dir(flank, perpendicular.0, perpendicular.1).0;
                            if !route_set.contains(&flank) {
                                assert_eq!(level.world.surface_block(flank), block,
                                    "planet {planet}, unsealed flank {flank:?}, route {:?}, spans {start}..{} and {bastion}..{}", level.route, start + len, bastion + bastion_len);
                                if block == Block::Obsidian {
                                    assert!(level.world.height(flank) >= height);
                                } else {
                                    assert_eq!(level.world.height(flank), height);
                                }
                            }
                        }
                    }
                }
            }
        }
        for planet in 1..=15 {
            assert!(verify_level_solvability(&generate_level(planet, 0x1234_5678)), "planet {planet}");
        }
    }

    #[test]
    fn hard_and_expert_planets_keep_ship_far_from_pod() {
        for planet in 1..=20 {
            for seed in 0..3u64 {
                let level = generate_level(planet, seed);
                let pod = level.pod_tile;
                let ship = level.ship_tile;
                let separation = (ship.normal() - pod.normal()).length() * PLANET_R;
                // A left-only square loop parks the ship 4-5 tiles (~7-9 units)
                // from the pod on flattened ground; demand a real walk instead.
                assert!(separation >= 10.0,
                    "planet {planet}, seed {seed}: ship only {separation:.2} units from pod");
                if planet >= 8 {
                    assert!(separation >= 10.0,
                        "expert planet {planet}, seed {seed}: weak separation {separation:.2} units");
                }
                let early_end = (level.route.len() / 3).max(2);
                let closest_early = level.route[..early_end]
                    .iter()
                    .map(|tile| (tile.normal() - ship.normal()).length() * PLANET_R)
                    .fold(f32::INFINITY, f32::min);
                assert!(closest_early >= 8.0,
                    "planet {planet}, seed {seed}: route doubles back {closest_early:.2} units from ship");
                assert!(verify_level_solvability(&level), "planet {planet}, seed {seed} is unsolvable");
            }
        }
    }

    #[test]
    fn deterministic_and_themed() {
        for planet in 1..=8 {
            let a = generate_level(planet, 99);
            let b = generate_level(planet, 99);
            assert_eq!(a.world.heights, b.world.heights);
            assert_eq!(a.world.solid_mask, b.world.solid_mask);
            assert_eq!(a.route, b.route);
            assert_eq!(a.traps, b.traps);
            assert_eq!(a.world.theme, PlanetTheme::ALL[((planet - 1) % 5) as usize]);
        }
    }

    #[test]
    fn seeds_change_levels() {
        assert_ne!(generate_level(1, 1).route, generate_level(1, 2).route);
    }

    #[test]
    fn search_ignores_route_and_enforces_charges() {
        let mut level = generate_level(1, 7);
        level.route.clear();
        assert!(verify_level_solvability(&level));

        let mut blocked = generate_level(1, 7);
        blocked.skill_charges.clear();
        for dir in CARDINALS {
            blocked.world.set_height(
                step_tile_with_dir(blocked.pod_tile, dir.0, dir.1).0,
                4,
            );
        }
        assert!(!verify_level_solvability(&blocked));
    }

    #[test]
    fn search_supports_underground_depth_transitions() {
        let mut level = generate_level(1, 7);
        for skill in SkillKind::ALL {
            level.skill_charges.insert(skill, 0);
        }
        level.skill_charges.insert(SkillKind::Digger, 4);
        level.skill_charges.insert(SkillKind::Climber, 2);
        let pod = level.pod_tile;
        for depth in 1..=2 {
            level.world.underground.overrides.insert((pod, depth), UndergroundCell::Tunnel);
        }
        level.world.mark_dirty(pod);
        for dir in CARDINALS {
            level.world.set_height(step_tile_with_dir(pod, dir.0, dir.1).0, 14);
        }
        assert!(verify_level_solvability(&level), "route {:?}, traps {:?}, gates {:?}", level.route, level.traps, level.gates);
    }

    #[test]
    fn hundred_seed_solvability_soak() {
        for planet in 1..=20 {
            for seed in 0..5 {
                let level = generate_level(planet, seed);
                assert!(level.route.iter().any(|tile| {
                    matches!(level.world.surface_block(*tile), Block::Water | Block::Lava)
                        && level.world.height(*tile) == 2
                }));
                assert!(level.route.iter().any(|tile| level.world.surface_block(*tile) == Block::CrackedRock));
                if planet >= 2 {
                    assert!(level.route.iter().any(|tile| level.world.surface_block(*tile) == Block::Fragile));
                }
                assert!(verify_level_solvability(&level), "planet {planet}, seed {seed}");
            }
        }
    }

    #[test]
    fn high_planet_feature_placement_never_panics() {
        for planet in 1..=60 {
            for seed in 0..10 {
                let level = generate_level(planet, seed);
                assert!(level.teleporters.iter().all(|(entry, exit)| {
                    entry != exit && level.route.contains(entry) && level.route.contains(exit)
                }), "invalid teleporter on planet {planet}, seed {seed}");
            }
        }
    }

    #[test]
    fn generated_sim_can_be_constructed_headlessly() {
        let level = generate_level(8, 42);
        let game = GameSim::new(level);
        assert_eq!(game.bots.len(), 1);
        assert_eq!(game.tick, 0);
    }
}
