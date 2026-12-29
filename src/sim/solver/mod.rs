//! Deterministic terrain-only route planning and execution.
//!
//! The search operates on the same logical states as the simulation: a tile
//! and the direction in which a marching bot arrived. Turns are represented by
//! blocker redirects; Builder, Basher and Floater are represented by the move
//! which needs them. No wall-clock time or randomness is used.

pub mod bench;
pub mod search;

#[allow(unused_imports)]
pub use bench::{BenchReport, BenchRun, run_benchmark, run_benchmark_job};
use search::*;

use std::collections::{BTreeMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::sim::{BotState, GameSim, Level, Redirect, SAFE_DROP, SkillKind};
use crate::voxel::block::Block;
use crate::voxel::{TileCoord, step_tile_with_dir};

type State = (TileCoord, (i32, i32), u8);

const FX_SEED: u64 = 0x517cc1b727220a95;

pub struct FxHasher(u64);

impl Default for FxHasher {
    fn default() -> Self {
        Self(FX_SEED)
    }
}

impl Hasher for FxHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(byte)).wrapping_mul(FX_SEED);
        }
    }
}

type FxBuildHasher = BuildHasherDefault<FxHasher>;

#[derive(Clone, Copy, Debug)]
pub struct PolicyWeights {
    pub(crate) step_cost: u32,
    pub(crate) turn_cost: u32,
    pub(crate) skill_cost: u32,
    pub(crate) trap_cost: u32,
    pub(crate) blocker_trap_cost: u32,
}

type Candidate = (
    &'static str,
    Vec<State>,
    BTreeMap<State, SolverAction>,
    (GameSim, u32),
    bool,
);

/// M141: one policy's surface plan plus its full-simulation evaluation,
/// computed concurrently by the scoped worker threads in `from_start`.
struct PolicyPlan {
    route: Option<Vec<State>>,
    actions: BTreeMap<State, SolverAction>,
    evaluation: Option<(GameSim, u32)>,
    /// M145: whether the winning evaluation permitted bomber detonations.
    allow_bomber: bool,
}

/// M141: pure plan+evaluate pipeline for a single policy; identical work to
/// the legacy sequential loop body, safe to run on any scoped thread.
fn plan_and_evaluate(level: &Level, start: State, weights: PolicyWeights) -> PolicyPlan {
    // M146: on Obsidian-ridge levels, run `plan_underground` directly so we
    // never waste millions of surface-only expansions trying to route around
    // an unbashable flank-sealed mountain wall.
    let has_obsidian_ridge = level
        .route
        .iter()
        .any(|&tile| level.world.surface_block(tile) == Block::Obsidian);
    let plan = |w: PolicyWeights, margin: u8| {
        if has_obsidian_ridge {
            match plan_corridor(level, start, w, true, margin) {
                (Some(route), actions) => (Some(route), actions),
                _ => plan_underground(level, start, w),
            }
        } else {
            match plan_with_weights(level, start, w) {
                (Some(route), actions) => (Some(route), actions),
                _ => plan_underground(level, start, w),
            }
        }
    };
    let evaluate = |route: &Option<Vec<State>>, actions: &BTreeMap<State, SolverAction>| {
        // M145: evaluate with bombers first; if that run splats or loses a bot,
        // also evaluate without bomber detonations and keep the higher-ranked
        // candidate so zero-casualty wins are preferred over bomber-sacrifice wins.
        let mut allow_bomber = true;
        let evaluation = route.as_ref().map(|route| {
            let with_bomber = evaluate_candidate(level, route, actions);
            let has_casualties = with_bomber
                .0
                .bots
                .iter()
                .any(|bot| matches!(bot.state, BotState::Splatted | BotState::LostToHazard));
            if !has_casualties {
                return with_bomber;
            }
            let without_bomber = evaluate_candidate_with_bomber(level, route, actions, false);
            if candidate_rank(&without_bomber) > candidate_rank(&with_bomber) {
                allow_bomber = false;
                without_bomber
            } else {
                with_bomber
            }
        });
        (evaluation, allow_bomber)
    };
    let (mut route, mut actions) = plan(weights, 1);
    let (mut evaluation, mut allow_bomber) = evaluate(&route, &actions);
    let has_issue = evaluation.as_ref().is_none_or(|(sim, _)| {
        sim.status != crate::sim::GameStatus::Won
            || sim.bots.iter().any(|bot| {
                matches!(bot.state, BotState::Splatted | BotState::LostToHazard)
            })
    });
    // M145/M147 polish: when the initial plan loses or suffers casualties
    // (phase-aligned trap, seam redirect, or off-route AntiGravity shortcut),
    // re-plan with trap-averse weights and corridor-bounded margins and keep
    // whichever candidate ranks highest.
    if has_issue {
        let trap_averse = PolicyWeights {
            trap_cost: weights
                .trap_cost
                .saturating_mul(8)
                .max(weights.skill_cost.saturating_mul(6))
                .max(1600),
            blocker_trap_cost: weights
                .blocker_trap_cost
                .saturating_mul(4)
                .max(weights.skill_cost.saturating_mul(8))
                .max(2400),
            ..weights
        };
        let mut try_candidate = |alt_route: Option<Vec<State>>,
                                 alt_actions: BTreeMap<State, SolverAction>|
         -> bool {
            let (alt_evaluation, alt_allow_bomber) = evaluate(&alt_route, &alt_actions);
            let better = match (&evaluation, &alt_evaluation) {
                (Some(current), Some(candidate)) => {
                    candidate_rank(candidate) > candidate_rank(current)
                }
                (None, Some(_)) => true,
                _ => false,
            };
            if better {
                route = alt_route;
                actions = alt_actions;
                evaluation = alt_evaluation;
                allow_bomber = alt_allow_bomber;
            }
            evaluation.as_ref().is_none_or(|(sim, _)| {
                sim.status != crate::sim::GameStatus::Won
                    || sim.bots.iter().any(|bot| {
                        matches!(bot.state, BotState::Splatted | BotState::LostToHazard)
                    })
            })
        };
        let mut still_issue = true;
        if !has_obsidian_ridge && !level.route.is_empty() {
            let (c_route, c_actions) = plan_corridor(level, start, weights, false, 1);
            still_issue = try_candidate(c_route, c_actions);
            if still_issue {
                let (ct_route, ct_actions) = plan_corridor(level, start, trap_averse, false, 2);
                still_issue = try_candidate(ct_route, ct_actions);
            }
        }
        for margin in [2u8, 3, 4] {
            if !still_issue || (margin > 2 && !has_obsidian_ridge) {
                break;
            }
            let (alt_route, alt_actions) = plan(trap_averse, margin);
            still_issue = try_candidate(alt_route, alt_actions);
        }
    }
    PolicyPlan { route, actions, evaluation, allow_bomber }
}

/// An action attached to the planned state at `tile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverAction {
    Redirect {
        tile: TileCoord,
        in_dir: (i32, i32),
        redirect: Redirect,
    },
    Skill {
        tile: TileCoord,
        skill: SkillKind,
    },
}

/// A shortest-route planner for a single level.
///
/// `new` performs a deterministic Dijkstra search. `step` issues only actions
/// for marching bots whose logical state is on that route. In particular, it
/// never assigns a Builder, Basher or Floater to the wrong bot or repeatedly
/// sets a blocker redirect. Repeated terrain jobs apply their full terrain edit
/// and charge each time.
pub struct AutoSolver {
    route: Option<Vec<State>>,
    actions: BTreeMap<State, SolverAction>,
    completed_tiles: HashSet<State>,
    issued_skills: HashSet<(u64, TileCoord, SkillKind, u8)>,
    scanner_used: bool,
    last_ping: Option<crate::sim::ScannerPing>,
    pub(crate) skills_assigned: u32,
    pub(crate) policy_name: &'static str,
    /// M145: when false, `step` skips safe-bomber detonations so a trap on
    /// the flank-sealed corridor cannot splat the bomber bot.
    allow_bomber: bool,
    status: String,
}

impl AutoSolver {
    pub fn new(level: &Level) -> Self {
        Self::from_start(level, (level.pod_tile, level.initial_direction, 0))
    }

    fn from_start(level: &Level, start: State) -> Self {
        let policies = [
            (
                "FAST",
                PolicyWeights {
                    step_cost: 10,
                    turn_cost: 4,
                    skill_cost: 24,
                    trap_cost: 18,
                    blocker_trap_cost: 60,
                },
            ),
            (
                "SAFE",
                PolicyWeights {
                    step_cost: 10,
                    turn_cost: 4,
                    skill_cost: 22,
                    trap_cost: 140,
                    blocker_trap_cost: 240,
                },
            ),
            (
                "THRIFTY",
                PolicyWeights {
                    step_cost: 10,
                    turn_cost: 12,
                    skill_cost: 36,
                    trap_cost: 45,
                    blocker_trap_cost: 120,
                },
            ),
            (
                "MINIMAL",
                PolicyWeights {
                    step_cost: 10,
                    turn_cost: 8,
                    skill_cost: 110,
                    trap_cost: 160,
                    blocker_trap_cost: 240,
                },
            ),
            (
                "SURGICAL",
                PolicyWeights {
                    step_cost: 4,
                    turn_cost: 2,
                    skill_cost: 350,
                    trap_cost: 200,
                    blocker_trap_cost: 280,
                },
            ),
            (
                "PARSIMONY",
                PolicyWeights {
                    step_cost: 10,
                    turn_cost: 4,
                    skill_cost: 420,
                    trap_cost: 75,
                    blocker_trap_cost: 190,
                },
            ),
        ];
        // M141: evaluate all six Pareto policies concurrently. Each thread runs
        // the identical pure plan+evaluate pipeline, so results are bit-equal to
        // the legacy sequential loop; the filtering pass below then replays the
        // original policy order, pruning rules and tie-breaks deterministically.
        let mut plans: Vec<Option<PolicyPlan>> = (0..policies.len()).map(|_| None).collect();
        {
            let mut slots = plans.iter_mut();
            std::thread::scope(|scope| {
                for &(_, weights) in &policies {
                    let slot = slots.next().expect("one slot per policy");
                    scope.spawn(move || {
                        *slot = Some(plan_and_evaluate(level, start, weights));
                    });
                }
            });
        }
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut prune_safe = false;
        for ((policy_name, _weights), plan) in policies.into_iter().zip(plans) {
            let Some(PolicyPlan {
                route,
                actions,
                evaluation,
                allow_bomber,
            }) = plan
            else {
                continue;
            };
            if policy_name == "SAFE" && prune_safe {
                continue;
            }
            let Some(route) = route else {
                continue;
            };
            let Some(evaluation) = evaluation else {
                continue;
            };
            if matches!(policy_name, "MINIMAL" | "SURGICAL" | "PARSIMONY")
                && candidates.iter().any(|(_, _, _, (sim, skills), _)| {
                    sim.status == crate::sim::GameStatus::Won
                        && *skills <= 3
                        && sim.bots.iter().all(|bot| {
                            !matches!(bot.state, BotState::Splatted | BotState::LostToHazard)
                        })
                })
            {
                continue;
            }
            if candidates.iter().any(|(_, other_route, other_actions, _, _)| {
                *other_route == route && *other_actions == actions
            }) {
                continue;
            }
            if policy_name == "FAST" {
                let casualties = evaluation.0.bots.iter().filter(|bot| {
                    matches!(bot.state, BotState::Splatted | BotState::LostToHazard)
                }).count();
                let won_without_casualties = evaluation.0.status == crate::sim::GameStatus::Won
                    && casualties == 0;
                if won_without_casualties {
                    prune_safe = !route.iter().any(|(tile, _, _)| level.traps.contains_key(tile));
                    if evaluation.1 <= 2
                        && evaluation.0.time_left_ticks() * 100 > level.time_limit_ticks * 75
                    {
                        let mut solver =
                            Self::from_plan_with_bomber(route, actions, "FAST", allow_bomber);
                        solver.status = "AUTO[FAST]: ROUTE READY".to_string();
                        return solver;
                    }
                }
            }
            candidates.push((policy_name, route, actions, evaluation, allow_bomber));
        }
        let mut best: Option<Candidate> = None;
        for candidate in candidates {
            let replace = match &best {
                None => true,
                Some(current) => candidate_rank(&candidate.3) > candidate_rank(&current.3),
            };
            if replace {
                best = Some(candidate);
            }
        }
        let (policy_name, route, actions, best_allow_bomber) = match best {
            Some((policy_name, route, actions, _, allow_bomber)) => {
                (policy_name, Some(route), actions, allow_bomber)
            }
            None => ("FAST", None, BTreeMap::new(), true),
        };
        let status = if route.is_some() {
            format!("AUTO[{policy_name}]: ROUTE READY")
        } else {
            format!("AUTO[{policy_name}]: NO ROUTE")
        };
        Self {
            route,
            actions,
            completed_tiles: HashSet::new(),
            issued_skills: HashSet::new(),
            scanner_used: false,
            last_ping: None,
            skills_assigned: 0,
            policy_name,
            allow_bomber: best_allow_bomber,
            status,
        }
    }

    pub fn replan_from_sim(&mut self, sim: &GameSim) {
        let start = if sim.spawned < sim.level.drop_count as u64 {
            (sim.level.pod_tile, sim.level.initial_direction, 0)
        } else {
            sim.bots
                .iter()
                .find(|bot| {
                    bot.state == BotState::Marching
                        && !bot.skills.contains(&SkillKind::Blocker)
                })
                .map(|bot| (bot.tile, bot.direction, bot.depth))
                .unwrap_or((sim.level.pod_tile, sim.level.initial_direction, 0))
        };
        *self = Self::from_start(&sim.level, start);
        self.status = if self.route.is_some() {
            format!("AUTO[REPLAN/{}]: ROUTE READY", self.policy_name)
        } else {
            "AUTO: NO ROUTE".to_string()
        };
    }

    // M145: kept as the bomber-permitting convenience constructor; only the
    // test harness calls it directly now that execution threads through
    // `from_plan_with_bomber`.
    #[allow(dead_code)]
    pub(crate) fn from_plan(
        route: Vec<State>,
        actions: BTreeMap<State, SolverAction>,
        policy_name: &'static str,
    ) -> Self {
        Self::from_plan_with_bomber(route, actions, policy_name, true)
    }

    /// M145: same as `from_plan` but lets the caller forbid bomber
    /// detonations during execution (zero-casualty corridor routes).
    pub(crate) fn from_plan_with_bomber(
        route: Vec<State>,
        actions: BTreeMap<State, SolverAction>,
        policy_name: &'static str,
        allow_bomber: bool,
    ) -> Self {
        Self {
            route: Some(route),
            actions,
            completed_tiles: HashSet::new(),
            issued_skills: HashSet::new(),
            scanner_used: false,
            last_ping: None,
            skills_assigned: 0,
            policy_name,
            allow_bomber,
            status: String::new(),
        }
    }

    fn assign_skill(&mut self, sim: &mut GameSim, id: u64, skill: SkillKind) -> bool {
        let assigned = GameSim::assign_skill(sim, id, skill);
        if assigned {
            self.skills_assigned += 1;
        }
        assigned
    }

    fn assign_safe_bomber(&mut self, sim: &mut GameSim) {
        if sim.level.charges(SkillKind::Bomber) == 0
            || sim.bots.iter().any(|bot| bot.bomb_ticks.is_some())
        {
            return;
        }
        let route: Vec<TileCoord> = self
            .route
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .map(|(tile, _, _)| *tile)
            .collect();
        let candidates: Vec<(u64, usize)> = sim
            .bots
            .iter()
            .filter(|bot| bot.state == BotState::Marching)
            .filter_map(|bot| {
                route
                    .iter()
                    .position(|tile| *tile == bot.tile)
                    .map(|index| (bot.id, index))
            })
            .collect();
        for (id, bot_index) in candidates {
            for trap_index in bot_index..route.len() {
                let trap = route[trap_index];
                if !sim.level.traps.get(&trap).is_some_and(|trap| {
                    trap.period <= 9
                        && sim.level.quota.saturating_sub(sim.saved) > trap.period as usize
                })
                    || !(2..=3).contains(&(trap_index - bot_index))
                {
                    continue;
                }
                let detonation_index = (bot_index + crate::sim::BOMB_DURATION_TICKS as usize / 4)
                    .min(route.len() - 1);
                let blast_is_safe = |center| {
                    std::iter::once(center)
                        .chain(crate::sim::CARDINALS.into_iter().map(|dir| {
                            step_tile_with_dir(center, dir.0, dir.1).0
                        }))
                        .all(|tile| {
                            tile != sim.level.pod_tile
                                && tile != sim.level.ship_tile
                                && !sim.level.world.is_water(tile)
                                && !matches!(sim.level.world.surface_block(tile), Block::Lava)
                                && !sim.bots.iter().any(|bot| {
                                    bot.tile == tile && bot.skills.contains(&SkillKind::Blocker)
                                })
                        })
                };
                if blast_is_safe(trap) && blast_is_safe(route[detonation_index])
                    && self.assign_skill(sim, id, SkillKind::Bomber)
                {
                    return;
                }
            }
        }
    }

    /// Issue this tick's planned actions and return an ASCII status line.
    pub fn step(&mut self, sim: &mut GameSim) -> Option<String> {
        // M145: flank-sealed corridor traps can splat the bomber bot itself,
        // so detonations only happen when the plan permits them.
        if self.allow_bomber {
            self.assign_safe_bomber(sim);
        }
        let mut ids: Vec<u64> = sim
            .bots
            .iter()
            .filter(|bot| bot.state == BotState::Marching)
            .map(|bot| bot.id)
            .collect();
        ids.sort_unstable();

        for id in ids {
            let Some(bot) = sim.bots.iter().find(|bot| bot.id == id) else {
                continue;
            };
            let state = (bot.tile, bot.direction, bot.depth);
            let Some(&action) = self.actions.get(&state) else {
                let on_route = self
                    .route
                    .as_ref()
                    .is_some_and(|route| route.contains(&state));
                if on_route && bot.depth == 0 {
                    let (next, _) =
                        step_tile_with_dir(bot.tile, bot.direction.0, bot.direction.1);
                    let closed_gate = sim
                        .level
                        .gates
                        .iter()
                        .any(|gate| gate.barrier == next && !gate.open);
                    let hazard = sim.level.world.is_water(next)
                        || matches!(sim.level.world.surface_block(next), Block::Lava);
                    let old_height = sim.level.world.height(bot.tile);
                    let new_height = sim.level.world.height(next);
                    if !closed_gate && !hazard {
                        if new_height > old_height
                            && !bot.skills.contains(&SkillKind::Basher)
                            && !bot.skills.contains(&SkillKind::Climber)
                        {
                            if sim.level.charges(SkillKind::Basher) > 0 {
                                self.assign_skill(sim, id, SkillKind::Basher);
                            } else {
                                self.assign_skill(sim, id, SkillKind::Climber);
                            }
                        } else if old_height > new_height + SAFE_DROP
                            && !bot.skills.contains(&SkillKind::Builder)
                        {
                            self.assign_skill(sim, id, SkillKind::Builder);
                        }
                    }
                }
                continue;
            };
            match action {
                SolverAction::Redirect { redirect, .. } => {
                    let has_redirect = sim.bots.iter().any(|bot| {
                        bot.state == BotState::Marching
                            && bot.tile == state.0
                            && bot.skills.contains(&SkillKind::Blocker)
                            && sim.blocker_redirects().get(&bot.id) == Some(&redirect)
                    });
                    if has_redirect {
                        continue;
                    }
                    if !bot.skills.contains(&SkillKind::Blocker)
                        && self.assign_skill(sim, id, SkillKind::Blocker)
                    {
                        sim.set_blocker_redirect(id, redirect);
                    }
                }
                SolverAction::Skill { skill, .. } => {
                    // M146: shared mine shafts - skip redundant assignments
                    // when the entrance/exit lift is already open on this tile.
                    if skill == SkillKind::Digger && sim.level.mine_entrances.contains(&bot.tile) {
                        continue;
                    }
                    if skill == SkillKind::Climber
                        && bot.depth > 0
                        && sim.level.mine_exits.contains(&bot.tile)
                    {
                        continue;
                    }
                    let is_terrain = matches!(
                        skill,
                        SkillKind::Builder
                            | SkillKind::Basher
                            | SkillKind::Digger
                            | SkillKind::Miner
                    );
                    if is_terrain && self.completed_tiles.contains(&state) {
                        continue;
                    }
                    let key = (id, state.0, skill, bot.depth);
                    if self.issued_skills.contains(&key) {
                        continue;
                    }
                    let already_assigned = sim
                        .bots
                        .iter()
                        .any(|bot| bot.id == id && bot.skills.contains(&skill));
                    if is_terrain
                        && already_assigned
                        && matches!(skill, SkillKind::Digger | SkillKind::Miner)
                    {
                        continue;
                    }
                    if matches!(skill, SkillKind::Builder | SkillKind::Basher) {
                        let (next, _) = step_tile_with_dir(bot.tile, bot.direction.0, bot.direction.1);
                        let old_height = sim.level.world.height(bot.tile);
                        let new_height = sim.level.world.height(next);
                        let hazard = sim.level.world.is_water(next)
                            || matches!(sim.level.world.surface_block(next), Block::Lava | Block::Fragile);
                        let wall = new_height > old_height;
                        let dangerous_drop =
                            old_height > new_height && old_height - new_height > SAFE_DROP;
                        let needed = match skill {
                            SkillKind::Builder => hazard || dangerous_drop,
                            SkillKind::Basher => wall && !hazard,
                            _ => true,
                        };
                        if !needed {
                            continue;
                        }
                    }
                    let assigned = if already_assigned
                        && !matches!(skill, SkillKind::Builder | SkillKind::Basher)
                    {
                        if matches!(skill, SkillKind::Digger | SkillKind::Climber) {
                            let bot = sim.bots.iter_mut().find(|bot| bot.id == id).unwrap();
                            bot.depth = if skill == SkillKind::Digger {
                                bot.depth + 1
                            } else {
                                bot.depth - 1
                            };
                        }
                        true
                    } else {
                        self.assign_skill(sim, id, skill)
                    };
                    if assigned {
                        self.issued_skills.insert(key);
                        if is_terrain {
                            self.completed_tiles.insert(state);
                        }
                    }
                }
            }
        }

        // The scanner is useful just before the first bot arrives at most
        // nearby destinations. If a caller skips tick 3, tick 4 still works.
        if !self.scanner_used && (3..=4).contains(&sim.tick) {
            self.last_ping = sim.ping();
            self.scanner_used = true;
        }

        let lost = sim
            .bots
            .iter()
            .filter(|bot| {
                matches!(bot.state, BotState::Splatted | BotState::LostToHazard)
            })
            .count();
        self.status = format!(
            "AUTO[{}]: TICK {} | SAVED {}/{} | LOST {} | SKILLS {}",
            self.policy_name, sim.tick, sim.saved, sim.level.quota, lost, self.skills_assigned
        );
        Some(self.status.clone())
    }

    pub fn route_tiles(&self) -> Vec<TileCoord> {
        let mut seen = HashSet::new();
        self.route
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .filter(|(tile, _, _)| seen.insert(*tile))
            .map(|(tile, _, _)| *tile)
            .collect()
    }

    pub fn pending_skill_tiles(&self) -> Vec<TileCoord> {
        let mut seen = HashSet::new();
        self.actions
            .iter()
            .filter(|(state, _)| !self.completed_tiles.contains(state))
            .filter_map(|(_, action)| match action {
                SolverAction::Redirect { tile, .. } | SolverAction::Skill { tile, .. } => {
                    seen.insert(*tile).then_some(*tile)
                }
            })
            .collect()
    }

    #[cfg(test)]
    pub fn skills_assigned(&self) -> u32 {
        self.skills_assigned
    }

    #[cfg(test)]
    pub fn status(&self) -> &str {
        &self.status
    }

    #[cfg(test)]
    pub fn is_planned(&self) -> bool {
        self.route.is_some()
    }

    #[cfg(test)]
    pub fn route(&self) -> Option<&[State]> {
        self.route.as_deref()
    }

    #[cfg(test)]
    pub fn actions(&self) -> Vec<(TileCoord, (i32, i32), u8, SolverAction)> {
        self.actions
            .iter()
            .map(|(&(tile, direction, depth), &action)| (tile, direction, depth, action))
            .collect()
    }

    #[cfg(test)]
    pub fn last_ping(&self) -> Option<crate::sim::ScannerPing> {
        self.last_ping
    }
}

impl std::fmt::Display for AutoSolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{DynamicHazards, EAST, Gate, GateKind, Hazard, Trap};
    use crate::voxel::Face;
    use std::collections::HashMap;

    fn level() -> Level {
        let mut world = crate::voxel::World::new(7);
        let pod = TileCoord::new(Face::PosY, 20, 20);
        let ship = TileCoord::new(Face::PosY, 24, 20);
        for u in 20..=35 {
            world.set_height(TileCoord::new(Face::PosY, u, 20), 7);
        }
        Level {
            world,
            pod_tile: pod,
            ship_tile: ship,
            initial_direction: EAST,
            time_limit_ticks: 500,
            quota: 1,
            drop_count: 8,
            skill_charges: SkillKind::ALL.into_iter().map(|s| (s, 20)).collect(),
            scanner_charges: 2,
            traps: HashMap::new(),
            gates: Vec::new(),
            zones: HashMap::new(),
            dynamics: DynamicHazards::default(),
            teleporters: Vec::new(),
            revealed: HashSet::new(),
            built_tiles: HashSet::new(),
            tunnel_tiles: HashSet::new(),
            mine_entrances: HashSet::new(),
            mine_exits: HashSet::new(),
            fragile_uses: HashMap::new(),
            voxel_events: Vec::new(),
            route: Vec::new(),
        }
    }

    #[test]
    fn flat_route_is_deterministic_and_executes() {
        let mut a = AutoSolver::new(&level());
        let b = AutoSolver::new(&level());
        assert_eq!(a.actions(), b.actions());
        assert!(a.is_planned());
        let mut sim = GameSim::new(level());
        for _ in 0..100 {
            a.step(&mut sim);
            sim.tick();
        }
        assert_eq!(sim.saved, 1);
    }

    #[test]
    fn pending_skill_tiles_are_deduplicated_and_clear_completed_states() {
        let first = TileCoord::new(Face::PosY, 20, 20);
        let duplicate = TileCoord::new(Face::PosY, 20, 21);
        let second = TileCoord::new(Face::PosY, 21, 20);
        let first_state = (first, (1, 0), 0);
        let duplicate_state = (duplicate, (1, 0), 0);
        let second_state = (second, (-1, 0), 1);
        let actions = BTreeMap::from([
            (
                first_state,
                SolverAction::Skill {
                    tile: first,
                    skill: SkillKind::Builder,
                },
            ),
            (
                duplicate_state,
                SolverAction::Skill {
                    tile: first,
                    skill: SkillKind::Digger,
                },
            ),
            (
                second_state,
                SolverAction::Redirect {
                    tile: second,
                    in_dir: (-1, 0),
                    redirect: Redirect::Right,
                },
            ),
        ]);
        let mut solver = AutoSolver::from_plan(Vec::new(), actions, "FAST");
        assert_eq!(solver.pending_skill_tiles(), vec![first, second]);

        solver.completed_tiles.insert(first_state);
        assert_eq!(solver.pending_skill_tiles(), vec![first, second]);
        solver.completed_tiles.insert(duplicate_state);
        assert_eq!(solver.pending_skill_tiles(), vec![second]);
        solver.completed_tiles.insert(second_state);
        assert!(solver.pending_skill_tiles().is_empty());
    }

    #[test]
    fn wall_uses_basher_once() {
        let mut level = level();
        level
            .world
            .set_height(TileCoord::new(Face::PosY, 21, 20), 12);
        let mut solver = AutoSolver::new(&level);
        assert!(solver.actions().iter().any(|(_, _, _, action)| {
            *action
                == SolverAction::Skill {
                    tile: level.pod_tile,
                    skill: SkillKind::Basher,
                }
        }));
        let mut sim = GameSim::new(level);
        solver.step(&mut sim);
        solver.step(&mut sim);
        assert_eq!(sim.level.charges(SkillKind::Basher), 19);
        assert!(sim.bots[0].skills.contains(&SkillKind::Basher));
    }

    #[test]
    fn long_drop_uses_builder() {
        let mut level = level();
        level.world.set_height(level.pod_tile, 12);
        let mut solver = AutoSolver::new(&level);
        assert!(solver.actions().iter().any(|(_, _, _, action)| {
            *action
                == SolverAction::Skill {
                    tile: level.pod_tile,
                    skill: SkillKind::Builder,
                }
        }));
        let mut sim = GameSim::new(level);
        solver.step(&mut sim);
        for _ in 0..20 {
            solver.step(&mut sim);
            sim.tick();
        }
        assert_eq!(sim.saved, 1);
    }

    #[test]
    fn turn_overshoot_drop_assigns_builder_to_lead_bot() {
        let mut level = level();
        level.skill_charges.insert(SkillKind::Blocker, 1);
        level.ship_tile = TileCoord::new(Face::PosY, 21, 19);
        level.world.set_height(level.ship_tile, 7);
        level
            .world
            .set_height(TileCoord::new(Face::PosY, 22, 20), 3);
        let mut solver = AutoSolver::new(&level);
        assert!(
            solver.actions().iter().any(|(_, _, _, action)| {
                *action
                    == SolverAction::Skill {
                        tile: TileCoord::new(Face::PosY, 21, 20),
                        skill: SkillKind::Builder,
                    }
            }),
            "{:?}",
            solver.actions()
        );
        let mut sim = GameSim::new(level);
        for _ in 0..100 {
            solver.step(&mut sim);
            sim.tick();
        }
        assert_eq!(sim.saved, 1);
    }

    #[test]
    fn redirect_turns_a_following_bot() {
        let mut level = level();
        level.ship_tile = TileCoord::new(Face::PosY, 23, 19);
        level.world.set_height(level.ship_tile, 7);
        level
            .world
            .set_height(TileCoord::new(Face::PosY, 24, 20), 7);
        let solver = AutoSolver::new(&level);
        assert!(
            solver.actions().iter().any(|(_, _, _, action)| matches!(
                action,
                SolverAction::Redirect {
                    redirect: Redirect::Right,
                    ..
                }
            )),
            "{:?}",
            solver.actions()
        );
        let mut sim = GameSim::new(level);
        let mut solver = solver;
        for _ in 0..150 {
            solver.step(&mut sim);
            sim.tick();
        }
        assert_eq!(sim.saved, 1);
    }

    #[test]
    fn closed_gate_requires_plate_first() {
        let mut level = level();
        level.gates.push(Gate {
            plate: TileCoord::new(Face::PosY, 21, 20),
            barrier: TileCoord::new(Face::PosY, 22, 20),
            kind: GateKind::Barrier,
            open: false,
        });
        let solver = AutoSolver::new(&level);
        assert!(solver.is_planned());
        let mut sim = GameSim::new(level);
        let mut solver = solver;
        for _ in 0..40 {
            solver.step(&mut sim);
            sim.tick();
        }
        assert!(sim.level.gates[0].open);
        assert_eq!(sim.saved, 1);
    }

    #[test]
    fn teleport_is_part_of_route() {
        let mut level = level();
        let entry = TileCoord::new(Face::PosY, 21, 20);
        let exit = TileCoord::new(Face::PosY, 30, 30);
        level.teleporters.push((entry, exit));
        level.ship_tile = exit;
        let solver = AutoSolver::new(&level);
        assert!(solver.route().unwrap().last().unwrap().0 == exit);
    }

    #[test]
    fn multi_policy_selector_picks_zero_casualty_safe_plan() {
        let mut level = level();
        for u in 20..=26 {
            level.world.set_height(TileCoord::new(Face::PosY, u, 19), 7);
            level.world.set_height(TileCoord::new(Face::PosY, u, 18), 7);
        }
        let trap = TileCoord::new(Face::PosY, 23, 20);
        level.ship_tile = TileCoord::new(Face::PosY, 24, 20);
        level.quota = 4;
        level.drop_count = 12;
        level.skill_charges.insert(SkillKind::Bomber, 0);
        level.traps.insert(
            trap,
            Trap {
                hazard: Hazard::Spike,
                period: 2,
                active_ticks: 1,
                offset: 0,
            },
        );
        let mut solver = AutoSolver::new(&level);
        assert_eq!(solver.policy_name, "SAFE");
        assert!(
            solver
                .route()
                .unwrap()
                .iter()
                .all(|(tile, _, _)| *tile != trap),
            "policy={} route={:?} actions={:?}",
            solver.policy_name,
            solver.route(),
            solver.actions()
        );
        let mut sim = GameSim::new(level);
        for _ in 0..200 {
            solver.step(&mut sim);
            sim.tick();
        }
        assert_eq!(sim.status, crate::sim::GameStatus::Won);
        assert_eq!(sim.saved, 4);
        assert!(
            sim.bots
                .iter()
                .all(|bot| !matches!(bot.state, BotState::Splatted | BotState::LostToHazard))
        );
    }

    #[test]
    fn climber_fallback_scales_wall_when_basher_empty() {
        let mut level = level();
        level
            .world
            .set_height(TileCoord::new(Face::PosY, 21, 20), 12);
        level.skill_charges.insert(SkillKind::Basher, 0);
        level.skill_charges.insert(SkillKind::Climber, 2);
        let mut solver = AutoSolver::new(&level);
        let mut sim = GameSim::new(level);
        solver.step(&mut sim);
        solver.step(&mut sim);
        assert_eq!(solver.skills_assigned(), 1);
        assert!(sim.bots[0].skills.contains(&SkillKind::Climber));
        assert_eq!(sim.level.charges(SkillKind::Basher), 0);
        for _ in 0..100 {
            solver.step(&mut sim);
            sim.tick();
        }
        assert_eq!(sim.status, crate::sim::GameStatus::Won);
    }

    #[test]
    fn safe_bomber_clears_route_trap_on_detonation_tick() {
        let mut level = level();
        level.ship_tile = TileCoord::new(Face::PosY, 28, 20);
        level.world.set_height(level.ship_tile, 7);
        level.quota = 8;
        level.drop_count = 16;
        let trap = TileCoord::new(Face::PosY, 23, 20);
        level.traps.insert(
            trap,
            Trap {
                hazard: Hazard::Spike,
                period: 7,
                active_ticks: 1,
                offset: 0,
            },
        );
        let start = (level.pod_tile, level.initial_direction, 0);
        let (route, actions) = plan_with_weights(
            &level,
            start,
            PolicyWeights {
                step_cost: 10,
                turn_cost: 4,
                skill_cost: 24,
                trap_cost: 0,
                blocker_trap_cost: 60,
            },
        );
        let mut solver = AutoSolver::from_plan(route.unwrap(), actions, "FAST");
        assert!(solver.route_tiles().contains(&trap));
        let mut sim = GameSim::new(level);
        solver.assign_safe_bomber(&mut sim);
        assert!(sim.bots[0].skills.contains(&SkillKind::Bomber));
        assert_eq!(sim.bots[0].bomb_ticks, Some(crate::sim::BOMB_DURATION_TICKS));
        for _ in 0..crate::sim::BOMB_DURATION_TICKS {
            sim.tick();
        }
        assert!(!sim.level.traps.contains_key(&trap));
    }

    #[test]
    fn underground_digger_and_climber_bypasses_impassable_surface_wall() {
        let mut level = level();
        for skill in [
            SkillKind::Blocker,
            SkillKind::Builder,
            SkillKind::Basher,
            SkillKind::Floater,
            SkillKind::Bomber,
            SkillKind::Miner,
        ] {
            level.skill_charges.insert(skill, 0);
        }
        level.skill_charges.insert(SkillKind::Digger, 4);
        level.skill_charges.insert(SkillKind::Climber, 4);
        for u in 22..=23 {
            level.world.overlay.insert(
                TileCoord::new(Face::PosY, u, 20),
                Block::Lava,
            );
        }

        let mut solver = AutoSolver::new(&level);
        assert!(
            solver.actions().iter().any(|(_, _, _, action)| matches!(
                action,
                SolverAction::Skill {
                    skill: SkillKind::Digger,
                    ..
                }
            )),
            "route={:?} actions={:?}",
            solver.route(),
            solver.actions()
        );
        assert!(solver.actions().iter().any(|(_, _, _, action)| {
            *action
                == SolverAction::Skill {
                    tile: level.ship_tile,
                    skill: SkillKind::Climber,
                }
        }));
        let mut sim = GameSim::new(level);
        for _ in 0..sim.level.time_limit_ticks {
            if sim.status != crate::sim::GameStatus::Running {
                break;
            }
            solver.step(&mut sim);
            sim.tick();
        }
        assert_eq!(sim.status, crate::sim::GameStatus::Won);
    }

    #[test]
    fn planet_6_seed_0_has_zero_casualties() {
        let level = crate::voxel::r#gen::generate_level(6, 0);
        let time_limit = level.time_limit_ticks;
        let mut sim = GameSim::new(level);
        let mut solver = AutoSolver::new(&sim.level);
        for _ in 0..time_limit {
            if sim.status != crate::sim::GameStatus::Running {
                break;
            }
            solver.step(&mut sim);
            sim.tick();
        }
        let casualties: Vec<_> = sim
            .bots
            .iter()
            .filter(|bot| matches!(bot.state, BotState::Splatted | BotState::LostToHazard))
            .collect();
        assert_eq!(
            casualties.len(),
            0,
            "policy={}, status={}, casualties={:?}",
            solver.policy_name,
            solver.status(),
            casualties
        );
    }

    #[test]
    fn thrifty_beats_fast_with_fewer_skills_and_zero_casualties() {
        let level = crate::voxel::r#gen::generate_level(4, 1);
        let start = (level.pod_tile, level.initial_direction, 0);
        let (fast_route, fast_actions) = plan_with_weights(
            &level,
            start,
            PolicyWeights {
                step_cost: 10,
                turn_cost: 4,
                skill_cost: 24,
                trap_cost: 18,
                blocker_trap_cost: 60,
            },
        );
        let fast = evaluate_candidate(&level, &fast_route.unwrap(), &fast_actions);
        let (thrifty_route, thrifty_actions) = plan_with_weights(
            &level,
            start,
            PolicyWeights {
                step_cost: 10,
                turn_cost: 12,
                skill_cost: 36,
                trap_cost: 45,
                blocker_trap_cost: 120,
            },
        );
        let thrifty = evaluate_candidate(&level, &thrifty_route.unwrap(), &thrifty_actions);

        for evaluation in [&fast, &thrifty] {
            assert_eq!(evaluation.0.status, crate::sim::GameStatus::Won);
            assert!(
                evaluation.0.bots.iter().all(|bot| {
                    !matches!(bot.state, BotState::Splatted | BotState::LostToHazard)
                }),
                "states: {:?}",
                evaluation.0.bots.iter().map(|bot| bot.state).collect::<Vec<_>>()
            );
            assert!(evaluation.0.time_left_ticks() * 100 >= level.time_limit_ticks * 70);
        }
        assert!(thrifty.1 <= fast.1);
        assert!(candidate_rank(&thrifty) >= candidate_rank(&fast));
        let thrifty_strictly_better = (1..=8).flat_map(|p| (1..=3).map(move |s| (p, s))).any(|(p, s)| {
            let lvl = crate::voxel::r#gen::generate_level(p, s);
            let st = (lvl.pod_tile, lvl.initial_direction, 0);
            let (fr, fa) = plan_with_weights(&lvl, st, PolicyWeights { step_cost: 10, turn_cost: 4, skill_cost: 24, trap_cost: 18, blocker_trap_cost: 60 });
            let (tr, ta) = plan_with_weights(&lvl, st, PolicyWeights { step_cost: 10, turn_cost: 12, skill_cost: 36, trap_cost: 45, blocker_trap_cost: 120 });
            let (Some(fr), Some(tr)) = (fr, tr) else { return false; };
            let f_eval = evaluate_candidate(&lvl, &fr, &fa);
            let t_eval = evaluate_candidate(&lvl, &tr, &ta);
            f_eval.0.status == crate::sim::GameStatus::Won
                && t_eval.0.status == crate::sim::GameStatus::Won
                && t_eval.0.bots.iter().all(|b| !matches!(b.state, BotState::Splatted | BotState::LostToHazard))
                && t_eval.1 < f_eval.1
                && candidate_rank(&t_eval) > candidate_rank(&f_eval)
        });
        assert!(thrifty_strictly_better, "thrifty policy must strictly beat fast on at least one planet");
    }

    #[test]
    fn auto_solver_achieves_fast_optimal_clears_across_planets_1_to_20() {
        let mut total_saved = 0usize;
        let mut total_lost = 0usize;
        let mut total_time_left_pct = 0u64;
        let mut runs = 0u64;
        for planet in 1..=20 {
            for seed in 0..3 {
                let level = crate::voxel::r#gen::generate_level(planet, seed);
                let time_limit = level.time_limit_ticks;
                let mut sim = GameSim::new(level);
                let mut solver = AutoSolver::new(&sim.level);
                for _ in 0..time_limit {
                    if sim.status != crate::sim::GameStatus::Running {
                        break;
                    }
                    solver.step(&mut sim);
                    sim.tick();
                }
                assert_eq!(
                    sim.status,
                    crate::sim::GameStatus::Won,
                    "planet {planet}, seed {seed}, saved {}, tick {}, {}",
                    sim.saved,
                    sim.tick,
                    solver.status()
                );
                assert!(
                    sim.time_left_ticks() * 100 > time_limit * 40,
                    "planet {planet}, seed {seed}, tick {} / {time_limit}",
                    sim.tick
                );
                assert!(solver.status().is_ascii());
                total_saved += sim.saved;
                total_lost += sim
                    .bots
                    .iter()
                    .filter(|bot| {
                        matches!(bot.state, BotState::Splatted | BotState::LostToHazard)
                    })
                    .count();
                total_time_left_pct += u64::from(sim.time_left_ticks() * 100 / time_limit);
                runs += 1;
            }
        }
        let avg_time_left_pct = total_time_left_pct as f64 / runs as f64;
        println!(
            "20-planet AI benchmark: runs={runs} total_saved={total_saved} total_lost={total_lost} avg_time_left_pct={avg_time_left_pct:.2}"
        );
    }

    #[test]
    fn auto_solver_100_seed_optimal_soak() {
        let mut total_saved = 0usize;
        let mut total_lost = 0usize;
        let mut total_time_left_pct = 0u64;
        let mut runs = 0u64;
        for planet in 1..=10 {
            for seed in 0..10 {
                let level = crate::voxel::r#gen::generate_level(planet, seed);
                let time_limit = level.time_limit_ticks;
                let mut sim = GameSim::new(level);
                let mut solver = AutoSolver::new(&sim.level);
                for _ in 0..time_limit {
                    if sim.status != crate::sim::GameStatus::Running {
                        break;
                    }
                    solver.step(&mut sim);
                    sim.tick();
                }
                assert_eq!(
                    sim.status,
                    crate::sim::GameStatus::Won,
                    "planet {planet}, seed {seed}, saved {}, tick {}, {}",
                    sim.saved,
                    sim.tick,
                    solver.status()
                );
                assert!(
                    sim.time_left_ticks() * 100 > time_limit * 40,
                    "planet {planet}, seed {seed}, tick {} / {time_limit}",
                    sim.tick
                );
                assert!(solver.status().is_ascii());
                total_saved += sim.saved;
                total_lost += sim
                    .bots
                    .iter()
                    .filter(|bot| {
                        matches!(bot.state, BotState::Splatted | BotState::LostToHazard)
                    })
                    .count();
                total_time_left_pct += u64::from(sim.time_left_ticks() * 100 / time_limit);
                runs += 1;
            }
        }
        assert_eq!(runs, 100);
        let survival_pct = total_saved as f64 / (total_saved + total_lost) as f64 * 100.0;
        let avg_time_left_pct = total_time_left_pct as f64 / runs as f64;
        assert!(survival_pct >= 99.0, "survival_pct={survival_pct:.2}%");
        println!(
            "100-seed AI soak: runs={runs} total_saved={total_saved} total_lost={total_lost} survival_pct={survival_pct:.2}% avg_time_left_pct={avg_time_left_pct:.2}%"
        );
    }

    #[test]
    fn replan_from_sim_adapts_after_player_mutates_world_and_wins() {
        let mut level = level();
        let wall = TileCoord::new(Face::PosY, 21, 20);
        level.world.set_height(wall, 12);
        let mut sim = GameSim::new(level);
        let mut solver = AutoSolver::new(&sim.level);
        assert!(solver.actions().iter().any(|(_, _, _, action)| {
            *action == SolverAction::Skill {
                tile: sim.level.pod_tile,
                skill: SkillKind::Basher,
            }
        }));

        assert!(sim.assign_skill(0, SkillKind::Basher));
        solver.replan_from_sim(&sim);

        assert!(!solver.actions().iter().any(|(_, _, _, action)| {
            matches!(action, SolverAction::Skill { skill: SkillKind::Basher, .. })
        }));
        assert!(solver.status().starts_with("AUTO[REPLAN/"));
        assert!(solver.status().is_ascii());
        for _ in 0..sim.level.time_limit_ticks {
            if sim.status != crate::sim::GameStatus::Running {
                break;
            }
            solver.step(&mut sim);
            sim.tick();
        }
        assert_eq!(sim.status, crate::sim::GameStatus::Won);
    }

    #[test]
    fn parallel_benchmark_output_is_deterministic() {
        let first = run_benchmark(6, 2);
        let second = run_benchmark(6, 2);
        assert_eq!(first.wins, 12);
        assert_eq!(second.wins, 12);
        assert_eq!(first.format_ascii(), second.format_ascii());
    }

    #[test]
    fn benchmark_report_is_strictly_ascii_and_wins_all() {
        let report = run_benchmark(5, 2);
        assert_eq!(report.wins, 10);
        assert!(report.survival_pct() >= 99.0);
        let formatted = report.format_ascii();
        assert!(formatted.contains("avg_skills="));
        let policies = formatted
            .lines()
            .find(|line| line.starts_with("POLICIES FAST="))
            .expect("policy distribution must be present");
        let counts: Vec<u64> = policies
            .strip_prefix("POLICIES ")
            .unwrap()
            .split_whitespace()
            .map(|policy| policy.split_once('=').unwrap().1.parse().unwrap())
            .collect();
        assert_eq!(counts.iter().sum::<u64>(), report.runs);
        assert!(formatted.is_ascii());
    }

    #[test]
    fn minimal_policy_is_ascii_and_never_degrades_benchmark_quality() {
        let report = run_benchmark(20, 5);
        assert_eq!(report.runs, 100);
        assert_eq!(report.wins, 100);
        assert_eq!(report.total_lost, 0);
        assert_eq!(report.survival_pct(), 100.0);
        // Expert planets now sweep outward over real obstacles instead of
        // looping back to the pod, so skill usage rose from the ~3.6 era.
        assert!(report.avg_skills() < 10.5);
        assert!(report.format_ascii().is_ascii());

        let minimal = report
            .results
            .iter()
            .find(|run| run.policy == "MINIMAL")
            .expect("MINIMAL must strictly improve at least one candidate");
        let level = crate::voxel::r#gen::generate_level(minimal.planet, minimal.seed);
        let time_limit = level.time_limit_ticks;
        let mut sim = GameSim::new(level);
        let mut solver = AutoSolver::new(&sim.level);
        assert_eq!(solver.policy_name, "MINIMAL");
        while sim.status == crate::sim::GameStatus::Running && sim.tick < time_limit {
            let status = solver.step(&mut sim).unwrap();
            assert!(status.starts_with("AUTO[MINIMAL]: "));
            assert!(status.is_ascii());
            sim.tick();
        }
        assert_eq!(sim.status, crate::sim::GameStatus::Won);
        assert!(sim.time_left_ticks() * 100 >= time_limit * 70);
        assert!(sim.bots.iter().all(|bot| {
            !matches!(bot.state, BotState::Splatted | BotState::LostToHazard)
        }));
    }

    #[test]
    fn surgical_policy_is_ascii_and_never_degrades_benchmark_quality() {
        let report = run_benchmark(20, 5);
        assert_eq!(report.runs, 100);
        assert_eq!(report.wins, 100);
        assert_eq!(report.total_lost, 0);
        assert_eq!(report.survival_pct(), 100.0);
        // Expert planets now sweep outward over real obstacles instead of
        // looping back to the pod, so skill usage rose from the ~3.6 era.
        assert!(report.avg_skills() < 10.5);
        let formatted = report.format_ascii();
        assert!(formatted.is_ascii());
        assert!(formatted.contains("MINIMAL="));
        assert!(formatted.contains("SURGICAL="));

        let surgical = report
            .results
            .iter()
            .find(|run| run.policy == "SURGICAL")
            .expect("SURGICAL must strictly improve at least one candidate");
        let level = crate::voxel::r#gen::generate_level(surgical.planet, surgical.seed);
        let time_limit = level.time_limit_ticks;
        let mut sim = GameSim::new(level);
        let mut solver = AutoSolver::new(&sim.level);
        assert_eq!(solver.policy_name, "SURGICAL");
        while sim.status == crate::sim::GameStatus::Running && sim.tick < time_limit {
            let status = solver.step(&mut sim).unwrap();
            assert!(status.starts_with("AUTO[SURGICAL]: "));
            assert!(status.is_ascii());
            sim.tick();
        }
        assert_eq!(sim.status, crate::sim::GameStatus::Won);
        assert!(sim.time_left_ticks() * 100 >= time_limit * 70);
        assert!(sim.bots.iter().all(|bot| {
            !matches!(bot.state, BotState::Splatted | BotState::LostToHazard)
        }));
    }

    #[test]
    fn parsimony_policy_is_ascii_and_preserves_zero_casualty_optimality() {
        let report = run_benchmark(20, 5);
        assert_eq!(report.runs, 100);
        assert_eq!(report.wins, 100);
        assert_eq!(report.total_lost, 0);
        assert_eq!(report.survival_pct(), 100.0);
        // Expert planets now sweep outward over real obstacles instead of
        // looping back to the pod, so skill usage rose from the ~3.6 era.
        assert!(report.avg_skills() <= 10.5);

        let formatted = report.format_ascii();
        assert!(formatted.is_ascii());
        assert!(formatted.contains("PARSIMONY="));
    }

    #[test]
    fn status_is_ascii_and_ping_is_single_shot() {
        let mut solver = AutoSolver::new(&level());
        let mut sim = GameSim::new(level());
        sim.tick = 4;
        let status = solver.step(&mut sim).unwrap();
        assert!(status.is_ascii());
        assert!(solver.last_ping().is_some());
        assert_eq!(sim.level.scanner_charges, 1);
        solver.step(&mut sim);
        assert_eq!(sim.level.scanner_charges, 1);
    }
}
