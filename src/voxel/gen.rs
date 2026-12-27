//! Deterministic constructive Lost Bots planet generation.

use std::collections::{HashMap, HashSet};
#[cfg(test)]
use std::cmp::Reverse;
#[cfg(test)]
use std::collections::BinaryHeap;

use crate::sim::{Level, SkillKind, Trap, EAST};
#[cfg(test)]
use crate::sim::CARDINALS;
use crate::voxel::block::Block;
use crate::voxel::{
    step_tile_with_dir, Face, PlanetTheme, TileCoord, UndergroundCell, World,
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

/// Generate planet `planet` (one-based) from an independent level seed.
/// The same pair always produces byte-for-byte equivalent terrain and rules.
pub fn generate_level(planet: u32, seed: u64) -> Level {
    let theme = PlanetTheme::ALL[(planet.saturating_sub(1) as usize) % PlanetTheme::ALL.len()];
    let mut rng = Rng(seed ^ (planet as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let mut world = World::new_themed(seed, theme);
    let mut route = vec![TileCoord::new(Face::PosY, 16, 16)];
    let mut direction = EAST;
    let length = rng.range(22, 36) as usize;
    while route.len() < length {
        if route.len() > 4 && rng.next().is_multiple_of(5) {
            direction = if rng.next() & 1 == 0 {
                (-direction.1, direction.0)
            } else {
                (direction.1, -direction.0)
            };
        }
        let (next, next_dir) = step_tile_with_dir(*route.last().unwrap(), direction.0, direction.1);
        route.push(next);
        direction = next_dir;
    }
    for &tile in &route {
        world.set_height(tile, 7);
        world.overlay.remove(&tile);
    }
    let gap = route[(length / 3).max(8).min(length - 4)];
    world.set_height(gap, 4);
    world.overlay.insert(gap, Block::Water);
    let wall = route[(length / 2).max(11).min(length - 3)];
    world.set_height(wall, 10);
    let drop = route[((length * 3) / 4).min(length - 2)];
    world.set_height(drop, 3);

    let trap_count = rng.range(2, 4) as usize;
    let mut traps = HashMap::new();
    let mut trap_tiles = HashSet::new();
    while traps.len() < trap_count {
        let index = rng.range(7, (length - 2) as u64) as usize;
        let tile = route[index];
        if trap_tiles.insert(tile) {
            traps.insert(
                tile,
                Trap {
                    hazard: if rng.next() & 1 == 0 { crate::sim::Hazard::Spike } else { crate::sim::Hazard::Vent },
                    period: rng.range(6, 12) as u32,
                    active_ticks: rng.range(1, 3) as u32,
                    offset: rng.range(0, 5) as u32,
                },
            );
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
        skill_charges.insert(skill, if matches!(skill, SkillKind::Blocker) { 2 } else { 4 });
    }
    Level {
        world,
        pod_tile: route[0],
        ship_tile: *route.last().unwrap(),
        initial_direction: EAST,
        time_limit_ticks: 180 * 4,
        quota: 6,
        drop_count: 16,
        skill_charges,
        scanner_charges: 5,
        traps,
        revealed: HashSet::new(),
        #[cfg(test)]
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
        remaining: [u8; 6],
        owned: u8,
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
        }
    }

    let mut initial = State {
        tile: level.pod_tile,
        depth: 0,
        remaining: [0; 6],
        owned: 0,
        cost: 0,
    };
    for skill in SkillKind::ALL {
        initial.remaining[skill_index(skill)] = level.charges(skill).min(u8::MAX as u32) as u8;
    }
    let start_score = ((1.0 - initial.tile.normal().dot(level.ship_tile.normal())) * 10_000.0) as u64;
    let mut queue = BinaryHeap::from([Reverse((start_score, 0u64, initial))]);
    let mut serial = 0u64;
    let mut seen = HashSet::from([initial]);
    // The bound keeps malformed levels and deep, charge-rich searches bounded.
    for _ in 0..400_000 {
        let Some(Reverse((_, _, state))) = queue.pop() else {
            return false;
        };
        if state.depth == 0 && state.tile == level.ship_tile {
            return true;
        }
        let mut enqueue = |mut next: State| {
            next.cost = state.cost + 1;
            if seen.insert(next) {
                let heuristic = ((1.0 - next.tile.normal().dot(level.ship_tile.normal())) * 10_000.0) as u64;
                let score = heuristic + next.cost as u64 * 10;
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
            let from_h = level.world.height(state.tile);
            let to_h = level.world.height(next);
            let hazard = level.world.is_water(next)
                || matches!(level.world.surface_block(next), Block::Lava);
            if !hazard {
                if to_h > from_h + 1 {
                    if state.remaining[skill_index(SkillKind::Climber)] > 0 {
                        enqueue(State { tile: next, ..spend(state, SkillKind::Climber) });
                    } else if state.remaining[skill_index(SkillKind::Basher)] > 0 {
                        enqueue(State { tile: next, ..spend(state, SkillKind::Basher) });
                    }
                } else if from_h > to_h + crate::sim::SAFE_DROP {
                    if state.remaining[skill_index(SkillKind::Floater)] > 0 {
                        enqueue(State { tile: next, ..spend(state, SkillKind::Floater) });
                    }
                } else {
                    enqueue(State { tile: next, ..state });
                }
            }
            if state.remaining[skill_index(SkillKind::Builder)] > 0 {
                enqueue(State { tile: next, ..spend(state, SkillKind::Builder) });
            }
            if state.remaining[skill_index(SkillKind::Basher)] > 0 {
                enqueue(State { tile: next, ..spend(state, SkillKind::Basher) });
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
        if state.depth > 0 && state.remaining[skill_index(SkillKind::Climber)] > 0 {
            enqueue(State { depth: state.depth - 1, ..spend(state, SkillKind::Climber) });
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::GameSim;

    #[test]
    fn planets_one_through_eight_are_constructive() {
        for planet in 1..=8 {
            let level = generate_level(planet, 0x1234_5678);
            assert!(verify_level_solvability(&level), "planet {planet}");
            assert_eq!(level.traps.len().clamp(2, 4), level.traps.len());
            assert!(level.charges(SkillKind::Builder) >= 1);
            assert!(level.charges(SkillKind::Basher) >= 1);
            assert!(level.charges(SkillKind::Floater) >= 1);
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
        level.skill_charges.insert(SkillKind::Digger, 2);
        level.skill_charges.insert(SkillKind::Climber, 1);
        let pod = level.pod_tile;
        for dir in CARDINALS {
            level.world.set_height(step_tile_with_dir(pod, dir.0, dir.1).0, 14);
        }
        assert!(verify_level_solvability(&level));
    }

    #[test]
    fn generated_sim_can_be_constructed_headlessly() {
        let level = generate_level(8, 42);
        let game = GameSim::new(level);
        assert_eq!(game.bots.len(), 1);
        assert_eq!(game.tick, 0);
    }
}
