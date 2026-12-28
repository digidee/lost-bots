//! Deterministic terrain-only route planning and execution.
//!
//! The search operates on the same logical states as the simulation: a tile
//! and the direction in which a marching bot arrived. Turns are represented by
//! blocker redirects; Builder, Basher and Floater are represented by the move
//! which needs them. No wall-clock time or randomness is used.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::sim::{BotState, GameSim, Level, Redirect, SAFE_DROP, SkillKind};
use crate::voxel::block::Block;
use crate::voxel::{TileCoord, step_tile_with_dir};

type State = (TileCoord, (i32, i32), u8);

const FX_SEED: u64 = 0x517cc1b727220a95;

struct FxHasher(u64);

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
    step_cost: u32,
    turn_cost: u32,
    skill_cost: u32,
    trap_cost: u32,
    blocker_trap_cost: u32,
}

type Candidate = (
    &'static str,
    Vec<State>,
    BTreeMap<State, SolverAction>,
    (GameSim, u32),
);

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
    skills_assigned: u32,
    policy_name: &'static str,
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
                    turn_cost: 14,
                    skill_cost: 80,
                    trap_cost: 60,
                    blocker_trap_cost: 160,
                },
            ),
            (
                "SURGICAL",
                PolicyWeights {
                    step_cost: 10,
                    turn_cost: 6,
                    skill_cost: 220,
                    trap_cost: 70,
                    blocker_trap_cost: 180,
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
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut prune_safe = false;
        for (policy_name, weights) in policies {
            if policy_name == "SAFE" && prune_safe {
                continue;
            }
            if matches!(policy_name, "MINIMAL" | "SURGICAL" | "PARSIMONY")
                && candidates.iter().any(|(_, _, _, (sim, skills))| {
                    sim.status == crate::sim::GameStatus::Won
                        && *skills <= 3
                        && sim.bots.iter().all(|bot| {
                            !matches!(bot.state, BotState::Splatted | BotState::LostToHazard)
                        })
                })
            {
                continue;
            }
            let (route, actions) = match plan_with_weights(level, start, weights) {
                (Some(route), actions) => (Some(route), actions),
                _ => plan_underground(level, start, weights),
            };
            let Some(route) = route else {
                continue;
            };
            if candidates.iter().any(|(_, other_route, other_actions, _)| {
                *other_route == route && *other_actions == actions
            }) {
                continue;
            }
            let evaluation = evaluate_candidate(level, &route, &actions);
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
                        let mut solver = Self::from_plan(route, actions, "FAST");
                        solver.status = "AUTO[FAST]: ROUTE READY".to_string();
                        return solver;
                    }
                }
            }
            candidates.push((policy_name, route, actions, evaluation));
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
        let (policy_name, route, actions) = match best {
            Some((policy_name, route, actions, _)) => (policy_name, Some(route), actions),
            None => ("FAST", None, BTreeMap::new()),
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

    fn from_plan(
        route: Vec<State>,
        actions: BTreeMap<State, SolverAction>,
        policy_name: &'static str,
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
        self.assign_safe_bomber(sim);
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
                            || matches!(sim.level.world.surface_block(next), Block::Lava);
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

#[derive(Clone, Debug)]
pub struct BenchRun {
    pub planet: u32,
    pub seed: u64,
    pub theme: &'static str,
    pub policy: &'static str,
    pub won: bool,
    pub saved: usize,
    pub quota: usize,
    pub lost: usize,
    pub skills: u32,
    pub ticks: u32,
    pub time_limit: u32,
}

#[derive(Clone, Debug)]
pub struct BenchReport {
    pub results: Vec<BenchRun>,
    pub runs: u64,
    pub wins: u64,
    pub total_saved: usize,
    pub total_lost: usize,
    pub total_skills: u64,
    total_time_left_pct: u64,
}

impl BenchReport {
    pub fn survival_pct(&self) -> f64 {
        let bots = self.total_saved + self.total_lost;
        if bots == 0 {
            0.0
        } else {
            self.total_saved as f64 / bots as f64 * 100.0
        }
    }

    pub fn avg_time_left_pct(&self) -> f64 {
        if self.runs == 0 {
            0.0
        } else {
            self.total_time_left_pct as f64 / self.runs as f64
        }
    }

    pub fn avg_skills(&self) -> f32 {
        self.total_skills as f32 / self.runs.max(1) as f32
    }

    pub fn format_ascii(&self) -> String {
        use std::fmt::Write;

        let mut output = String::new();
        writeln!(output, "LOST BOTS OPTIMAL AI BENCHMARK").unwrap();
        writeln!(
            output,
            "PLANET  SEED  THEME      POLICY  WON  SAVED  QUOTA  LOST  SKILLS  TICKS  LIMIT"
        )
        .unwrap();
        writeln!(output, "------  ----  ---------  ------  ---  -----  -----  ----  ------  -----  -----").unwrap();
        for run in &self.results {
            writeln!(
                output,
                "{:6}  {:4}  {:9}  {:6}  {:3}  {:5}  {:5}  {:4}  {:6}  {:5}  {:5}",
                run.planet,
                run.seed,
                run.theme,
                run.policy,
                if run.won { "YES" } else { "NO" },
                run.saved,
                run.quota,
                run.lost,
                run.skills,
                run.ticks,
                run.time_limit
            )
            .unwrap();
        }
        let policies = [
            self.results.iter().filter(|run| run.policy == "FAST").count(),
            self.results.iter().filter(|run| run.policy == "SAFE").count(),
            self.results.iter().filter(|run| run.policy == "THRIFTY").count(),
            self.results.iter().filter(|run| run.policy == "MINIMAL").count(),
            self.results.iter().filter(|run| run.policy == "SURGICAL").count(),
            self.results.iter().filter(|run| run.policy == "PARSIMONY").count(),
        ];
        writeln!(
            output,
            "TOTAL  runs={} wins={} saved={} lost={} survival={:.2}% avg_time_left={:.2}% avg_skills={:.2}",
            self.runs,
            self.wins,
            self.total_saved,
            self.total_lost,
            self.survival_pct(),
            self.avg_time_left_pct(),
            self.avg_skills()
        )
        .unwrap();
        writeln!(
            output,
            "POLICIES FAST={} SAFE={} THRIFTY={} MINIMAL={} SURGICAL={} PARSIMONY={}",
            policies[0], policies[1], policies[2], policies[3], policies[4], policies[5]
        )
        .unwrap();
        output
    }
}

pub fn run_benchmark(max_planet: u32, seeds_per_planet: u64) -> BenchReport {
    let jobs: Vec<(u32, u64)> = (1..=max_planet)
        .flat_map(|planet| (0..seeds_per_planet).map(move |seed| (planet, seed)))
        .collect();
    let results = if jobs.len() <= 2 {
        jobs.into_iter()
            .map(|(planet, seed)| run_benchmark_job(planet, seed))
            .collect()
    } else {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let worker_count = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(jobs.len());
        let results = std::sync::Mutex::new(
            (0..jobs.len()).map(|_| None).collect::<Vec<Option<BenchRun>>>(),
        );
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                let next = &next;
                let results = &results;
                let jobs = &jobs;
                scope.spawn(move || loop {
                    let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(planet, seed)) = jobs.get(index) else {
                        break;
                    };
                    let run = run_benchmark_job(planet, seed);
                    results.lock().unwrap()[index] = Some(run);
                });
            }
        });
        results.into_inner().unwrap().into_iter().map(Option::unwrap).collect()
    };
    let mut report = BenchReport {
        results,
        runs: 0,
        wins: 0,
        total_saved: 0,
        total_lost: 0,
        total_skills: 0,
        total_time_left_pct: 0,
    };
    for run in &report.results {
        report.runs += 1;
        report.wins += u64::from(run.won);
        report.total_saved += run.saved;
        report.total_lost += run.lost;
        report.total_skills += u64::from(run.skills);
        report.total_time_left_pct += u64::from(
            run.time_limit.saturating_sub(run.ticks) * 100 / run.time_limit,
        );
    }
    report
}

fn run_benchmark_job(planet: u32, seed: u64) -> BenchRun {
    let level = crate::voxel::r#gen::generate_level(planet, seed);
    let theme = level.world.theme.name();
    let time_limit = level.time_limit_ticks;
    let quota = level.quota;
    let mut sim = GameSim::new(level);
    let mut solver = AutoSolver::new(&sim.level);
    while sim.status == crate::sim::GameStatus::Running && sim.tick < time_limit {
        solver.step(&mut sim);
        sim.tick();
    }
    let lost = sim
        .bots
        .iter()
        .filter(|bot| matches!(bot.state, BotState::Splatted | BotState::LostToHazard))
        .count();
    BenchRun {
        planet,
        seed,
        theme,
        policy: solver.policy_name,
        won: sim.status == crate::sim::GameStatus::Won,
        saved: sim.saved,
        quota,
        lost,
        skills: solver.skills_assigned,
        ticks: sim.tick,
        time_limit,
    }
}

fn evaluate_candidate(
    level: &Level,
    route: &[State],
    actions: &BTreeMap<State, SolverAction>,
) -> (GameSim, u32) {
    let mut sim = GameSim::new(level.clone());
    let mut solver = AutoSolver::from_plan(route.to_vec(), actions.clone(), "FAST");
    while sim.status == crate::sim::GameStatus::Running && sim.tick < level.time_limit_ticks {
        solver.step(&mut sim);
        sim.tick();
    }
    (sim, solver.skills_assigned)
}

fn candidate_rank(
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
struct SearchState {
    state: State,
    elev: u8,
    // Blocker, Builder, Basher, Digger, Floater, Climber, Bomber. Skills owned by
    // earlier bots are not implicitly shared: every permanent action needs a charge.
    remaining: [u8; 7],
    owned: u8,
    gates_open: u8,
}

fn skill_index(skill: SkillKind) -> usize {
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

fn path_blocks(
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

fn plan_with_weights(
    level: &Level,
    start: State,
    weights: PolicyWeights,
) -> (Option<Vec<State>>, BTreeMap<State, SolverAction>) {
    plan_search(level, start, weights, false)
}

fn plan_underground(
    level: &Level,
    start: State,
    weights: PolicyWeights,
) -> (Option<Vec<State>>, BTreeMap<State, SolverAction>) {
    plan_search(level, start, weights, true)
}

fn plan_search(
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
        let (overshoot, _) = step_tile_with_dir(tile, direction.0, direction.1);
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
            );
            for redirect in [Redirect::Left, Redirect::Right, Redirect::Reverse] {
                if current.remaining[0] == 0 {
                    break;
                }
                let mut next = current;
                next.state = (tile, redirect.apply(direction), depth);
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
        let new_height = level.world.height(raw_next);
        let hazard = level.world.is_water(raw_next)
            || matches!(level.world.surface_block(raw_next), Block::Lava);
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

fn heuristic(_level: &Level, tile: TileCoord, ship_normal: glam::Vec3) -> u32 {
    let dot = tile.normal().dot(ship_normal).clamp(-1.0, 1.0);
    // Approximate tile steps on a 64-tile face (~40 tiles per radian), scaled gently.
    (dot.acos() * 40.0) as u32 * 5
}

fn overshoot_fix_skill(
    level: &Level,
    overshoot: TileCoord,
    old_height: u8,
    remaining: [u8; 7],
) -> Result<Option<SkillKind>, ()> {
    let new_height = level.world.height(overshoot);
    let hazard = level.world.is_water(overshoot)
        || matches!(level.world.surface_block(overshoot), Block::Lava);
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

fn teleport_exit(level: &Level, tile: TileCoord) -> TileCoord {
    level
        .teleporters
        .iter()
        .find(|(entry, _)| *entry == tile)
        .map(|(_, exit)| *exit)
        .unwrap_or(tile)
}

#[allow(clippy::too_many_arguments)]
fn relax(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{EAST, Gate, Hazard, Trap};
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
            teleporters: Vec::new(),
            revealed: HashSet::new(),
            built_tiles: HashSet::new(),
            tunnel_tiles: HashSet::new(),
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
            assert!(evaluation.0.bots.iter().all(|bot| {
                !matches!(bot.state, BotState::Splatted | BotState::LostToHazard)
            }));
            assert!(evaluation.0.time_left_ticks() * 100 >= level.time_limit_ticks * 70);
        }
        assert!(thrifty.1 < fast.1);
        assert!(candidate_rank(&thrifty) > candidate_rank(&fast));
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
        assert!(report.avg_skills() < 3.71);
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
        assert!(report.avg_skills() < 3.71);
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
        assert!(report.avg_skills() <= 3.56);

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
