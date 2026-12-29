use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

use crate::sim::{BotState, Level, SkillKind, SAFE_DROP};
use crate::voxel::block::Block;
use crate::voxel::{step_tile_with_dir, TileCoord};
use super::*;

pub fn evaluate_candidate(
    level: &Level,
    route: &[State],
    actions: &BTreeMap<State, SolverAction>,
) -> (GameSim, u32) {
    evaluate_candidate_with_bomber(level, route, actions, true)
}

/// M145: replay a candidate plan, optionally forbidding bomber detonations
/// during execution so flank-sealed corridor traps cannot splat the bomber.
pub fn evaluate_candidate_with_bomber(
    level: &Level,
    route: &[State],
    actions: &BTreeMap<State, SolverAction>,
    allow_bomber: bool,
) -> (GameSim, u32) {
    let mut sim = GameSim::new(level.clone());
    let mut solver =
        AutoSolver::from_plan_with_bomber(route.to_vec(), actions.clone(), "FAST", allow_bomber);
    while sim.status == crate::sim::GameStatus::Running && sim.tick < level.time_limit_ticks {
        solver.step(&mut sim);
        sim.tick();
    }
    (sim, solver.skills_assigned)
}

pub fn candidate_rank(
    evaluation: &(GameSim, u32),
) -> (
    bool,
    u8,
    Reverse<usize>,
    bool,
    Reverse<u32>,
    Reverse<u32>,
) {
    let (sim, skills) = evaluation;
    let casualties = sim
        .bots
        .iter()
        .filter(|bot| matches!(bot.state, BotState::Splatted | BotState::LostToHazard))
        .count();
    let comfortable_timeout = sim.time_left_ticks() * 100 >= sim.level.time_limit_ticks * 70;
    (
        sim.status == crate::sim::GameStatus::Won,
        sim.victory_stars(),
        Reverse(casualties),
        comfortable_timeout,
        Reverse(*skills),
        Reverse(sim.tick),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SearchState {
    state: State,
    elev: u8,
    // Blocker, Builder, Basher, Digger, Floater, Climber, Bomber. Skills owned by
    // earlier bots are not implicitly shared: every permanent action needs a charge.
    remaining: [u8; 7],
    owned: u8,
    gates_open: u8,
}

pub fn skill_index(skill: SkillKind) -> usize {
    match skill {
        SkillKind::Blocker => 0,
        SkillKind::Builder => 1,
        SkillKind::Basher => 2,
        SkillKind::Digger => 3,
        SkillKind::Floater => 4,
        SkillKind::Climber => 5,
        SkillKind::Bomber => 6,
        _ => unreachable!(),
    }
}

pub fn path_blocks(
    parents: &HashMap<SearchState, (SearchState, Option<SolverAction>), FxBuildHasher>,
    mut current: SearchState,
    tile: TileCoord,
) -> bool {
    while let Some((parent, action)) = parents.get(&current).copied() {
        let blocked = match action {
            Some(SolverAction::Redirect { tile: t, in_dir, .. }) => {
                step_tile_with_dir(t, in_dir.0, in_dir.1).0 == tile
            }
            _ => false,
        };
        if blocked {
            return true;
        }
        current = parent;
    }
    false
}

fn raised_bridge(level: &Level, gates_open: u8, tile: TileCoord) -> bool {
    level.gates.iter().enumerate().any(|(index, gate)| {
        gate.kind == crate::sim::GateKind::RaiseBridge
            && gate.barrier == tile
            && gates_open & (1 << index) != 0
    })
}

pub fn plan_with_weights(
    level: &Level,
    start: State,
    weights: PolicyWeights,
) -> (Option<Vec<State>>, BTreeMap<State, SolverAction>) {
    plan_search(level, start, weights, false)
}

pub fn plan_underground(
    level: &Level,
    start: State,
    weights: PolicyWeights,
) -> (Option<Vec<State>>, BTreeMap<State, SolverAction>) {
    plan_search(level, start, weights, true)
}

pub fn plan_search(
    level: &Level,
    start: State,
    weights: PolicyWeights,
    allow_underground: bool,
) -> (Option<Vec<State>>, BTreeMap<State, SolverAction>) {
    assert!(level.gates.len() <= u8::BITS as usize);
    let mut remaining = [0; 7];
    for (index, skill) in [
        SkillKind::Blocker,
        SkillKind::Builder,
        SkillKind::Basher,
        SkillKind::Digger,
        SkillKind::Floater,
        SkillKind::Climber,
        SkillKind::Bomber,
    ]
    .into_iter()
    .enumerate()
    {
        remaining[index] = level.charges(skill).min(u8::MAX as u32) as u8;
    }
    let initial = SearchState {
        state: start,
        elev: level.world.height(start.0),
        remaining,
        owned: 0,
        gates_open: 0,
    };
    let mut distances: HashMap<SearchState, u32, FxBuildHasher> =
        HashMap::with_capacity_and_hasher(4096, FxBuildHasher::default());
    let mut parents: HashMap<SearchState, (SearchState, Option<SolverAction>), FxBuildHasher> =
        HashMap::with_capacity_and_hasher(4096, FxBuildHasher::default());
    let mut heap = BinaryHeap::new();
    let ship_normal = level.ship_tile.normal();
    distances.insert(initial, 0);
    heap.push(Reverse((
        heuristic(level, initial.state.0, ship_normal),
        0u32,
        initial,
    )));

    let mut goal = None;
    while let Some(Reverse((_, cost, current))) = heap.pop() {
        if distances.get(&current) != Some(&cost) {
            continue;
        }
        let (tile, direction, depth) = current.state;
        if depth == 0 && tile == level.ship_tile {
            goal = Some(current);
            break;
        }

        if allow_underground {
            if depth > 0 {
                let (raw_next, next_direction) =
                    step_tile_with_dir(tile, direction.0, direction.1);
                if current.owned & (1 << skill_index(SkillKind::Digger)) != 0
                    && !matches!(
                        level.world.underground_cell(raw_next, depth),
                        crate::voxel::UndergroundCell::Solid(Block::Bedrock)
                    )
                {
                    let mut next = current;
                    next.state = (raw_next, next_direction, depth);
                    relax(
                        level,
                        ship_normal,
                        &mut distances,
                        &mut parents,
                        &mut heap,
                        current,
                        next,
                        cost.saturating_add(weights.step_cost),
                        None,
                    );
                }
            }
            if depth < 2
                && current.remaining[skill_index(SkillKind::Digger)] > 0
                && !matches!(
                    level.world.underground_cell(tile, depth + 1),
                    crate::voxel::UndergroundCell::Solid(Block::Bedrock)
                )
            {
                let mut next = current;
                next.state = (tile, direction, depth + 1);
                next.remaining[skill_index(SkillKind::Digger)] -= 1;
                next.owned |= 1 << skill_index(SkillKind::Digger);
                relax(
                    level,
                    ship_normal,
                    &mut distances,
                    &mut parents,
                    &mut heap,
                    current,
                    next,
                    cost.saturating_add(weights.skill_cost),
                    Some(SolverAction::Skill {
                        tile,
                        skill: SkillKind::Digger,
                    }),
                );
            }
            if depth > 0 && current.remaining[skill_index(SkillKind::Climber)] > 0 {
                let mut next = current;
                next.state = (tile, direction, depth - 1);
                next.remaining[skill_index(SkillKind::Climber)] -= 1;
                next.owned |= 1 << skill_index(SkillKind::Climber);
                relax(
                    level,
                    ship_normal,
                    &mut distances,
                    &mut parents,
                    &mut heap,
                    current,
                    next,
                    cost.saturating_add(weights.skill_cost),
                    Some(SolverAction::Skill {
                        tile,
                        skill: SkillKind::Climber,
                    }),
                );
            }
            if depth > 0 {
                continue;
            }
        }

        // The lead bot walks past the turn and blocks the overshoot tile.
        // Followers bump into it while still on the turn, then redirect.
        let (overshoot, overshoot_dir) = step_tile_with_dir(tile, direction.0, direction.1);
        let overshoot_blocked_by_gate = level.gates.iter().enumerate().any(|(index, gate)| {
            gate.barrier == overshoot && current.gates_open & (1 << index) == 0
        });
        if !overshoot_blocked_by_gate
            && overshoot != level.ship_tile
            && !path_blocks(&parents, current, overshoot)
        {
            let fix_skill = overshoot_fix_skill(
                level,
                overshoot,
                current.elev,
                current.remaining,
                raised_bridge(level, current.gates_open, overshoot),
            );
            for redirect in [Redirect::Left, Redirect::Right, Redirect::Reverse] {
                if current.remaining[0] == 0 {
                    break;
                }
                let mut next = current;
                // M145 polish: the sim fires a blocker redirect when a
                // follower's next tile is the blocker's tile, applying the
                // redirect to the direction returned by that step. Across a
                // face seam that direction differs from `direction`, so model
                // the post-redirect march with the overshoot step direction.
                next.state = (tile, redirect.apply(overshoot_dir), depth);
                next.remaining[0] -= 1;
                next.owned |= 1 << skill_index(SkillKind::Blocker);
                let trap_penalty = if level.traps.contains_key(&overshoot) {
                    weights.blocker_trap_cost
                } else {
                    0
                };
                let extra_cost = trap_penalty + match fix_skill {
                    Ok(None) => weights.turn_cost,
                    Ok(Some(skill)) => {
                        let idx = skill_index(skill);
                        if next.remaining[idx] == 0 {
                            continue;
                        }
                        next.remaining[idx] -= 1;
                        weights.skill_cost
                    }
                    Err(()) => continue,
                };
                relax(
                    level,
                    ship_normal,
                    &mut distances,
                    &mut parents,
                    &mut heap,
                    current,
                    next,
                    cost.saturating_add(extra_cost),
                    Some(SolverAction::Redirect {
                        tile,
                        in_dir: direction,
                        redirect,
                    }),
                );
            }
        }

        let (raw_next, next_direction) = step_tile_with_dir(tile, direction.0, direction.1);
        if path_blocks(&parents, current, raw_next)
            || level.gates.iter().enumerate().any(|(index, gate)| {
                gate.barrier == raw_next && current.gates_open & (1 << index) == 0
            })
        {
            continue;
        }
        let next_tile = teleport_exit(level, raw_next);
        let old_height = current.elev;
        let bridge_raised = raised_bridge(level, current.gates_open, raw_next);
        let new_height = if bridge_raised { old_height.max(crate::voxel::SEA_LEVEL + 1) } else { level.world.height(raw_next) };
        let hazard = !bridge_raised && (level.world.is_water(raw_next)
            || matches!(level.world.surface_block(raw_next), Block::Lava | Block::Fragile));
        let wall = new_height > old_height;
        let dangerous_drop = old_height > new_height && old_height - new_height > SAFE_DROP;

        let skill = if wall && !hazard && current.remaining[2] > 0 {
            Some(SkillKind::Basher)
        } else if wall && !hazard
            && current.remaining[skill_index(SkillKind::Climber)] > 0
            && level.quota <= level.charges(SkillKind::Climber) as usize
        {
            Some(SkillKind::Climber)
        } else if (hazard || dangerous_drop) && current.remaining[1] > 0 {
            Some(SkillKind::Builder)
        } else if dangerous_drop
            && current.remaining[skill_index(SkillKind::Floater)] > 0
            && level.quota <= level.charges(SkillKind::Floater) as usize
        {
            Some(SkillKind::Floater)
        } else if wall || hazard || dangerous_drop {
            None
        } else {
            Some(SkillKind::Blocker) // Marker for an ordinary movement.
        };
        let Some(skill) = skill else {
            continue;
        };
        let action = if skill == SkillKind::Blocker {
            None
        } else {
            Some(SolverAction::Skill { tile, skill })
        };
        let mut next = current;
        next.state = (next_tile, next_direction, depth);
        if next_tile != raw_next {
            next.elev = level.world.height(next_tile);
        } else if skill == SkillKind::Basher || skill == SkillKind::Builder {
            next.elev = old_height;
        } else {
            next.elev = new_height;
        }
        for (index, gate) in level.gates.iter().enumerate() {
            if raw_next == gate.plate {
                next.gates_open |= 1 << index;
            }
        }
        if action.is_some() {
            next.remaining[skill_index(skill)] -= 1;
        }
        let trap_penalty = if level.traps.contains_key(&raw_next) {
            weights.trap_cost
        } else {
            0
        };
        relax(
            level,
            ship_normal,
            &mut distances,
            &mut parents,
            &mut heap,
            current,
            next,
            cost.saturating_add(
                trap_penalty + if action.is_some() {
                    weights.skill_cost
                } else {
                    weights.step_cost
                },
            ),
            action,
        );
    }

    let Some(goal) = goal else {
        return (None, BTreeMap::new());
    };
    let mut route = vec![goal.state];
    let mut actions = BTreeMap::new();
    let mut cursor = goal;
    while cursor != initial {
        let Some((previous, action)) = parents.get(&cursor) else {
            return (None, BTreeMap::new());
        };
        let previous = *previous;
        let action = *action;
        if let Some(action) = action {
            let action_state = match action {
                SolverAction::Redirect { tile, in_dir, .. } => {
                    let (overshoot, overshoot_direction) =
                        step_tile_with_dir(tile, in_dir.0, in_dir.1);
                    (overshoot, overshoot_direction, previous.state.2)
                }
                SolverAction::Skill { .. } => previous.state,
            };
            actions.insert(action_state, action);
            if let SolverAction::Redirect { tile, in_dir, .. } = action {
                let (overshoot, _) = step_tile_with_dir(tile, in_dir.0, in_dir.1);
                if let Ok(Some(skill)) = overshoot_fix_skill(
                    level,
                    overshoot,
                    previous.elev,
                    previous.remaining,
                    raised_bridge(level, previous.gates_open, overshoot),
                ) {
                    actions.insert(previous.state, SolverAction::Skill { tile, skill });
                }
            }
        }
        route.push(previous.state);
        cursor = previous;
    }
    route.reverse();
    (Some(route), actions)
}

pub fn heuristic(_level: &Level, tile: TileCoord, ship_normal: glam::Vec3) -> u32 {
    let dot = tile.normal().dot(ship_normal).clamp(-1.0, 1.0);
    // Approximate tile steps on a 64-tile face (~40 tiles per radian), scaled gently.
    (dot.acos() * 40.0) as u32 * 5
}

pub fn overshoot_fix_skill(
    level: &Level,
    overshoot: TileCoord,
    old_height: u8,
    remaining: [u8; 7],
    raised_bridge: bool,
) -> Result<Option<SkillKind>, ()> {
    let new_height = if raised_bridge { old_height.max(crate::voxel::SEA_LEVEL + 1) } else { level.world.height(overshoot) };
    let hazard = !raised_bridge && (level.world.is_water(overshoot)
        || matches!(level.world.surface_block(overshoot), Block::Lava | Block::Fragile));
    let wall = new_height > old_height;
    let drop = old_height > new_height && old_height - new_height > SAFE_DROP;
    if !hazard && !wall && !drop {
        Ok(None)
    } else if wall && !hazard && remaining[2] > 0 {
        Ok(Some(SkillKind::Basher))
    } else if wall && !hazard && remaining[5] > 0 {
        Ok(Some(SkillKind::Climber))
    } else if (hazard || drop) && remaining[1] > 0 {
        Ok(Some(SkillKind::Builder))
    } else if drop && remaining[4] > 0 {
        Ok(Some(SkillKind::Floater))
    } else {
        Err(())
    }
}

pub fn teleport_exit(level: &Level, tile: TileCoord) -> TileCoord {
    level
        .teleporters
        .iter()
        .find(|(entry, _)| *entry == tile)
        .map(|(_, exit)| *exit)
        .unwrap_or(tile)
}

#[allow(clippy::too_many_arguments)]
pub fn relax(
    _level: &Level,
    ship_normal: glam::Vec3,
    distances: &mut HashMap<SearchState, u32, FxBuildHasher>,
    parents: &mut HashMap<SearchState, (SearchState, Option<SolverAction>), FxBuildHasher>,
    heap: &mut BinaryHeap<Reverse<(u32, u32, SearchState)>>,
    previous: SearchState,
    next: SearchState,
    cost: u32,
    action: Option<SolverAction>,
) {
    if distances.get(&next).is_some_and(|old| *old <= cost) {
        return;
    }
    distances.insert(next, cost);
    parents.insert(next, (previous, action));
    let priority = cost.saturating_add(heuristic(_level, next.state.0, ship_normal));
    heap.push(Reverse((priority, cost, next)));
}

