use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};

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
    plan_search(level, start, weights, false, 0)
}

pub fn plan_underground(
    level: &Level,
    start: State,
    weights: PolicyWeights,
) -> (Option<Vec<State>>, BTreeMap<State, SolverAction>) {
    plan_search(level, start, weights, true, 0)
}

/// M146: fast corridor-bounded search (route tiles + `corridor_margin`-tile
/// cardinal margin) that solves Obsidian mountain-underpass planets in
/// milliseconds without wandering into off-corridor wall-bounce pockets.
pub fn plan_corridor(
    level: &Level,
    start: State,
    weights: PolicyWeights,
    allow_underground: bool,
    corridor_margin: u8,
) -> (Option<Vec<State>>, BTreeMap<State, SolverAction>) {
    plan_search(level, start, weights, allow_underground, corridor_margin)
}

pub fn plan_search(
    level: &Level,
    start: State,
    weights: PolicyWeights,
    allow_underground: bool,
    corridor_margin: u8,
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
    // M146: soft off-corridor penalty keeps A* hugging the verified flattened
    // route (preventing raw-terrain drowning, wall-bounce pockets, and
    // volcanic Obsidian expansion blowups) while still allowing trap detours.
    let route_set: HashSet<TileCoord, FxBuildHasher> =
        level.route.iter().copied().collect();
    // M146: when `corridor_margin > 0`, restrict search states to the
    // constructive route plus `corridor_margin` cardinal rings (1 for fast
    // nominal planning, 2 for trap-averse detours).
    let corridor_set: HashSet<TileCoord, FxBuildHasher> =
        if corridor_margin > 0 && !level.route.is_empty() {
            let mut set: HashSet<TileCoord, FxBuildHasher> = HashSet::with_capacity_and_hasher(
                level.route.len() * (1 + 4 * corridor_margin as usize),
                FxBuildHasher::default(),
            );
            for &t in &level.route {
                set.insert(t);
            }
            for _ in 0..corridor_margin {
                let frontier: Vec<TileCoord> = set.iter().copied().collect();
                for t in frontier {
                    for dir in crate::sim::CARDINALS {
                        set.insert(step_tile_with_dir(t, dir.0, dir.1).0);
                    }
                }
            }
            set.insert(start.0);
            set.insert(level.ship_tile);
            set
        } else {
            HashSet::default()
        };
    let in_corridor = |t: TileCoord| corridor_set.is_empty() || corridor_set.contains(&t);
    distances.insert(initial, 0);
    heap.push(Reverse((
        heuristic(level, initial.state.0, ship_normal),
        0u32,
        initial,
    )));

    // M146: hard safety cap prevents parallel A* policies from ever ballooning
    // RAM while remaining generous enough for all 20-planet Omega routes.
    let max_expansions: usize = if allow_underground { 1_500_000 } else { 4_000_000 };
    let mut expanded: usize = 0;
    let mut goal = None;
    while let Some(Reverse((_, cost, current))) = heap.pop() {
        if distances.get(&current) != Some(&cost) {
            continue;
        }
        expanded += 1;
        if expanded > max_expansions {
            break;
        }
        let (tile, direction, depth) = current.state;
        // M147: magnetic field tiles steer marching bots along the pull vector
        // before any step is judged (surface only, mirroring GameSim).
        let direction = if depth == 0
            && let Some(&crate::sim::ZoneKind::MagneticField { pull_dir }) = level.zones.get(&tile)
        {
            pull_dir
        } else {
            direction
        };
        if depth == 0 && tile == level.ship_tile {
            goal = Some(current);
            break;
        }
        let off_route_cost = |t: TileCoord| -> u32 {
            // Only apply gentle corridor preference during the fast 1-tile
            // nominal corridor pass; keep surface and 2-tile trap-averse
            // detours completely unpenalized so zero-casualty detours win.
            if corridor_margin == 1 && !route_set.is_empty() && !route_set.contains(&t) {
                6
            } else {
                0
            }
        };

        if allow_underground {
            let route_pos = level.route.iter().position(|&t| t == tile);
            if depth > 0 {
                let (raw_next, next_direction) =
                    step_tile_with_dir(tile, direction.0, direction.1);
                let cell = level.world.underground_cell(raw_next, depth);
                let overhead_blocked = |t: TileCoord| {
                    (route_set.is_empty() || route_set.contains(&t))
                        && (level.world.height(t) > current.elev
                            || level.world.is_water(t)
                            || matches!(
                                level.world.surface_block(t),
                                Block::Obsidian | Block::Bedrock | Block::Lava | Block::Fragile
                            )
                            || level.traps.contains_key(&t))
                };
                // M146: only keep marching underground while still passing
                // beneath an overhead obstacle (or an existing carved tunnel);
                // once on clear ground past the ridge, climb out immediately.
                let stay_under = level.route.is_empty()
                    || cell == crate::voxel::UndergroundCell::Tunnel
                    || overhead_blocked(tile)
                    || overhead_blocked(raw_next)
                    || raw_next == level.ship_tile;
                // M146: an already-carved shared tunnel is traversable by any
                // bot; otherwise the Digger-owned bit is required to carve on.
                if stay_under
                    && in_corridor(raw_next)
                    && (cell == crate::voxel::UndergroundCell::Tunnel
                        || (current.owned & (1 << skill_index(SkillKind::Digger)) != 0
                            && !matches!(
                                cell,
                                crate::voxel::UndergroundCell::Solid(Block::Bedrock)
                            )))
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
                        cost.saturating_add(weights.step_cost + off_route_cost(next.state.0)),
                        None,
                    );
                }
            }
            // M146: prune underground branching so A* stays fast on large
            // planets — only dig down from the surface when facing an obstacle
            // (wall/Obsidian/hazard/trap) or an existing tunnel shaft.
            let ahead = match route_pos {
                Some(pos) if pos + 1 < level.route.len() => level.route[pos + 1],
                _ => step_tile_with_dir(tile, direction.0, direction.1).0,
            };
            let worth_digging = if depth == 0 {
                // M146: only dive beneath the corridor's own obstacle wall so
                // the squad never tunnels off into featureless bedrock.
                let on_corridor = level.route.is_empty() || route_pos.is_some();
                on_corridor
                    && ((tile == level.pod_tile && level.route.is_empty())
                        || matches!(
                            level.world.surface_block(ahead),
                            Block::Obsidian | Block::Bedrock
                        )
                        || (level.world.height(ahead) > current.elev
                            && current.remaining[skill_index(SkillKind::Basher)] == 0)
                        || level.world.underground_cell(tile, 1)
                            == crate::voxel::UndergroundCell::Tunnel)
            } else {
                matches!(
                    level.world.underground_cell(ahead, depth),
                    crate::voxel::UndergroundCell::Solid(Block::Bedrock)
                )
            };
            if depth < 2
                && worth_digging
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
            if depth > 0 && current.remaining[skill_index(SkillKind::Climber)] > 0
                // M146: climbing out at depth 1 must land on a safe surface tile.
                && (depth > 1
                    || (!level.world.is_water(tile)
                        && !matches!(
                            level.world.surface_block(tile),
                            Block::Lava | Block::Fragile
                        )
                        && !level.traps.contains_key(&tile)))
            {
                let mut next = current;
                next.state = (tile, direction, depth - 1);
                // M146: surfacing from depth 1 lands the bot on `tile`; sync the
                // search elevation with GameSim's mine-exit reset so the follow-on
                // surface steps judge walls/drops from the correct height.
                if depth == 1 {
                    next.elev = level.world.height(tile);
                }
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
            gate.kind != crate::sim::GateKind::PowerRelay
                && gate.barrier == overshoot
                && current.gates_open & (1 << index) == 0
        });
        // M147: frictionless IceSlide tiles refuse to anchor a Blocker, and a
        // Blocker redirect landing on ice is just as useless in the sim.
        let ice_anchor_blocked = matches!(level.zones.get(&tile), Some(crate::sim::ZoneKind::IceSlide))
            || matches!(level.zones.get(&overshoot), Some(crate::sim::ZoneKind::IceSlide));
        if !overshoot_blocked_by_gate
            && !ice_anchor_blocked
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
                let trap_penalty = if level.traps.contains_key(&overshoot)
                    || level.dynamics.is_hazard_tile(overshoot)
                {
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

        let (raw_next, mut next_direction) = step_tile_with_dir(tile, direction.0, direction.1);
        // M147: a magnetic tile ahead re-steers the march along its pull vector
        // (the sim applies the same steering on arrival).
        if depth == 0
            && let Some(&crate::sim::ZoneKind::MagneticField { pull_dir }) = level.zones.get(&raw_next)
        {
            next_direction = pull_dir;
        }
        // M147: one-way energy shields only admit entries along allow_dir.
        if depth == 0
            && let Some(&crate::sim::ZoneKind::EnergyShield { allow_dir }) = level.zones.get(&raw_next)
            && next_direction != allow_dir
        {
            continue;
        }
        if !in_corridor(raw_next)
            || path_blocks(&parents, current, raw_next)
            || level.gates.iter().enumerate().any(|(index, gate)| {
                gate.kind != crate::sim::GateKind::PowerRelay
                    && gate.barrier == raw_next
                    && current.gates_open & (1 << index) == 0
            })
        {
            continue;
        }
        let next_tile = teleport_exit(level, raw_next);
        let old_height = current.elev;
        let bridge_raised = raised_bridge(level, current.gates_open, raw_next);
        let new_height = if bridge_raised { old_height.max(crate::voxel::SEA_LEVEL + 1) } else { level.world.height(raw_next) };
        // M149: mirror the sim's magnetic jump pad vault. The pad sits on the
        // tile the bot just stepped onto; a surface bot marching along pad.dir
        // vaults `dist` tiles forward with a safe landing (elev = landing).
        let mut next_tile = next_tile;
        if depth == 0
            && let Some(pad) = level
                .dynamics
                .jump_pads
                .iter()
                .find(|pad| pad.tile == raw_next && pad.dir == next_direction)
        {
            let mut landed = raw_next;
            for _ in 0..pad.dist {
                let (lt, ld) = step_tile_with_dir(landed, pad.dir.0, pad.dir.1);
                landed = lt;
                next_direction = ld;
            }
            next_tile = landed;
        }
        // M147: an EMP dead zone stalls surface bots until a PowerRelay opens;
        // a Builder bridge insulates the tile just like in GameSim.
        let emp_active = level.zones.get(&raw_next) == Some(&crate::sim::ZoneKind::EmpDeadZone)
            && !level.gates.iter().enumerate().any(|(index, gate)| {
                gate.kind == crate::sim::GateKind::PowerRelay
                    && gate.barrier == raw_next
                    && current.gates_open & (1 << index) != 0
            });
        let hazard = !bridge_raised && (level.world.is_water(raw_next)
            || matches!(level.world.surface_block(raw_next), Block::Lava | Block::Fragile)
            || emp_active);
        // M147: anti-gravity lifts bots over low cliffs without a Climber and
        // protects them from drops; high gravity shrinks the safe envelope to
        // one voxel and voids floater protection.
        let anti_grav = matches!(level.zones.get(&tile), Some(crate::sim::ZoneKind::AntiGravity))
            || matches!(level.zones.get(&raw_next), Some(crate::sim::ZoneKind::AntiGravity));
        let high_grav =
            matches!(level.zones.get(&raw_next), Some(crate::sim::ZoneKind::HighGravity));
        let effective_safe_drop = if high_grav { 1 } else { SAFE_DROP };
        let wall = new_height > old_height && !(anti_grav && new_height <= old_height + 3);
        let dangerous_drop =
            !anti_grav && old_height > new_height && old_height - new_height > effective_safe_drop;

        let skill = if wall && !hazard && current.remaining[2] > 0
            && !matches!(
                level.world.surface_block(raw_next),
                Block::Obsidian | Block::Bedrock
            )
        {
            // M146: unbashable Obsidian ridges and Bedrock refuse the Basher;
            // the search must dig under them instead.
            Some(SkillKind::Basher)
        } else if wall && !hazard
            && current.remaining[skill_index(SkillKind::Climber)] > 0
            && level.quota <= level.charges(SkillKind::Climber) as usize
        {
            Some(SkillKind::Climber)
        } else if (hazard || (dangerous_drop && !anti_grav)) && current.remaining[1] > 0 {
            Some(SkillKind::Builder)
        } else if dangerous_drop
            && !high_grav
            && current.remaining[skill_index(SkillKind::Floater)] > 0
            && level.quota <= level.charges(SkillKind::Floater) as usize
        {
            Some(SkillKind::Floater)
        } else if wall || hazard || (dangerous_drop && !anti_grav) {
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
        let trap_penalty = if level.traps.contains_key(&raw_next)
            || level.dynamics.is_hazard_tile(raw_next)
        {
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
                trap_penalty + off_route_cost(next.state.0) + if action.is_some() {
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
    let anti_grav =
        matches!(level.zones.get(&overshoot), Some(crate::sim::ZoneKind::AntiGravity));
    let high_grav =
        matches!(level.zones.get(&overshoot), Some(crate::sim::ZoneKind::HighGravity));
    let effective_safe_drop = if high_grav { 1 } else { SAFE_DROP };
    let wall = new_height > old_height && !(anti_grav && new_height <= old_height + 3);
    let drop = !anti_grav && old_height > new_height && old_height - new_height > effective_safe_drop;
    if !hazard && !wall && !drop {
        Ok(None)
    } else if wall && !hazard && remaining[2] > 0
        && !matches!(
            level.world.surface_block(overshoot),
            Block::Obsidian | Block::Bedrock
        )
    {
        // M146: unbashable Obsidian ridges and Bedrock refuse the Basher.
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

