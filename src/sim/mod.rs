//! Deterministic, headless Lemmings simulation.
//!
//! Time is integer ticks (four ticks per second). All world mutations go
//! through `World`, so generated levels and constructed terrain agree with the
//! renderer. No simulation code uses randomness or wall-clock time.

use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::voxel::block::Block;
pub mod dynamics;
pub mod replay;
pub mod solver;
#[allow(unused_imports)]
pub use dynamics::{
    ArcFence, BoulderLane, DynamicHazards, HoverShuttle, JumpPad, LightningNode, LightningPhase,
    MeteorPhase, MeteorStrike, SatelliteCrash, SatellitePhase, SentinelBot, SentryTurret,
    TurretPhase, Whirlwind,
};
pub use replay::{ReplayAction, ReplayEvent, ReplayLog, ReplayPlayer};
use crate::voxel::{
    step_tile_with_dir, TileCoord, UndergroundCell, World, MAX_H, MAX_UNDERGROUND_DEPTH,
};

pub const TICKS_PER_SECOND: u32 = 4;
pub const DROP_POD_INTERVAL_TICKS: u32 = 2 * TICKS_PER_SECOND;
pub const SAFE_DROP: u8 = 3;
pub const FOG_RADIUS: u32 = 4;
pub const SCANNER_WARM_RADIUS: u32 = 24;
pub const BOMB_DURATION_TICKS: u32 = 12;
pub const PROGRESS_PATH: &str = "saves/progress.json";

pub const NORTH: (i32, i32) = (0, 1);
pub const EAST: (i32, i32) = (1, 0);
pub const SOUTH: (i32, i32) = (0, -1);
pub const WEST: (i32, i32) = (-1, 0);
pub const CARDINALS: [(i32, i32); 4] = [NORTH, EAST, SOUTH, WEST];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Redirect {
    #[default]
    Left,
    Right,
    Reverse,
}

impl Redirect {
    pub fn apply(self, dir: (i32, i32)) -> (i32, i32) {
        match self {
            Self::Left => (-dir.1, dir.0),
            Self::Right => (dir.1, -dir.0),
            Self::Reverse => (-dir.0, -dir.1),
        }
    }
    pub fn next(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Reverse,
            Self::Reverse => Self::Left,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SkillKind {
    Blocker,
    Builder,
    Basher,
    Digger,
    Climber,
    Floater,
    Bomber,
    Miner,
}

impl SkillKind {
    pub const ALL: [SkillKind; 8] = [
        SkillKind::Blocker,
        SkillKind::Builder,
        SkillKind::Basher,
        SkillKind::Digger,
        SkillKind::Climber,
        SkillKind::Floater,
        SkillKind::Bomber,
        SkillKind::Miner,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::Blocker => "Blocker",
            Self::Builder => "Builder",
            Self::Basher => "Basher",
            Self::Digger => "Digger",
            Self::Climber => "Climber",
            Self::Floater => "Floater",
            Self::Bomber => "Bomber",
            Self::Miner => "Miner",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoxelEventKind { Build, Debris, Blast, Collapse }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxelEvent { pub tile: TileCoord, pub kind: VoxelEventKind, pub tick: u32 }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Hazard {
    Spike,
    Vent,
    Geyser,
    TeslaPylon,
    Crusher,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Trap {
    pub hazard: Hazard,
    /// Active for `active_ticks`, then inactive for the rest of `period`.
    pub period: u32,
    pub active_ticks: u32,
    pub offset: u32,
}

impl Trap {
    pub fn active(self, tick: u32) -> bool {
        self.state(tick) == TrapState::Active
    }

    pub fn state(self, tick: u32) -> TrapState {
        let period = self.period.max(1);
        let phase = (tick + self.offset) % period;
        if self.active_ticks > 0 && phase == period - 1 {
            TrapState::Warning
        } else if phase < self.active_ticks {
            TrapState::Active
        } else {
            TrapState::Safe
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateKind {
    Barrier,
    RaiseBridge,
    /// M147: stepping on the plate powers the relay, neutralizing an EMP
    /// dead zone anchored on the gate barrier tile.
    PowerRelay,
}

/// M147: deterministic biome-themed physics & sci-fi field zones stamped on
/// clean route tiles. Speed scaling, cliff lift, fall protection, EMP stalls,
/// magnetic steering and one-way shields all read from `Level::zones`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ZoneKind {
    IceSlide,
    SpeedBoost,
    SlowZone,
    Wind { dir: (i32, i32) },
    AntiGravity,
    HighGravity,
    EmpDeadZone,
    MagneticField { pull_dir: (i32, i32) },
    EnergyShield { allow_dir: (i32, i32) },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gate {
    pub plate: TileCoord,
    pub barrier: TileCoord,
    pub kind: GateKind,
    pub open: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrapState {
    Safe,
    Warning,
    Active,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BotState {
    Marching,
    Falling,
    Splatted,
    LostToHazard,
    Rescued,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bot {
    pub id: u64,
    pub tile: TileCoord,
    pub prev_tile: TileCoord,
    pub direction: (i32, i32),
    /// Direction at the start of the current move, used by the renderer.
    pub prev_direction: (i32, i32),
    /// Zero at the start of a move, one on arrival.
    pub move_progress: f32,
    /// Movement progress at the previous simulation tick, used by the renderer.
    pub prev_move_progress: f32,
    /// Visual surface elevation and underground layer.
    pub elev: u8,
    pub depth: u8,
    pub prev_elev: u8,
    pub prev_depth: u8,
    pub fall_distance: u8,
    pub fall_ticks: u8,
    pub state: BotState,
    pub skills: HashSet<SkillKind>,
    pub bomb_ticks: Option<u32>,
    /// Remaining automatic downward transitions after a Miner assignment.
    pub miner_steps: u8,
}

impl Bot {
    pub fn new(id: u64, tile: TileCoord, direction: (i32, i32), elev: u8) -> Self {
        Self {
            id,
            tile,
            prev_tile: tile,
            direction,
            prev_direction: direction,
            move_progress: 0.0,
            prev_move_progress: 0.0,
            elev,
            depth: 0,
            prev_elev: elev,
            prev_depth: 0,
            fall_distance: 0,
            fall_ticks: 0,
            state: BotState::Marching,
            skills: HashSet::new(),
            bomb_ticks: None,
            miner_steps: 0,
        }
    }
    pub fn alive(&self) -> bool {
        matches!(self.state, BotState::Marching | BotState::Falling)
    }
    pub fn is_climber(&self) -> bool {
        self.skills.contains(&SkillKind::Climber)
    }
    pub fn is_floater(&self) -> bool {
        self.skills.contains(&SkillKind::Floater)
    }
}

#[derive(Clone, Debug)]
pub struct Level {
    pub world: World,
    pub pod_tile: TileCoord,
    pub ship_tile: TileCoord,
    pub initial_direction: (i32, i32),
    pub time_limit_ticks: u32,
    pub quota: usize,
    pub drop_count: usize,
    pub skill_charges: HashMap<SkillKind, u32>,
    pub scanner_charges: u32,
    pub traps: HashMap<TileCoord, Trap>,
    pub gates: Vec<Gate>,
    /// M147: biome-themed environmental physics zones keyed by tile.
    pub zones: HashMap<TileCoord, ZoneKind>,
    /// M148: deterministic dynamic hazards (boulders, arc fences, turrets, sentinels).
    pub dynamics: DynamicHazards,
    pub teleporters: Vec<(TileCoord, TileCoord)>,
    pub revealed: HashSet<TileCoord>,
    pub built_tiles: HashSet<TileCoord>,
    pub tunnel_tiles: HashSet<TileCoord>,
    /// M146: surface tiles where a Digger opened a shared mine entrance (depth 0 -> 1).
    pub mine_entrances: HashSet<TileCoord>,
    /// M146: underground tiles where a Climber opened a shared mine exit lift (depth -> depth - 1).
    pub mine_exits: HashSet<TileCoord>,
    pub fragile_uses: HashMap<TileCoord, u8>,
    pub voxel_events: Vec<VoxelEvent>,
    /// Constructive route retained for diagnostics, generation tests, and the
    /// M146 underground planner (Obsidian ridge detection).
    pub route: Vec<TileCoord>,
}

impl Level {
    pub fn charges(&self, skill: SkillKind) -> u32 {
        self.skill_charges.get(&skill).copied().unwrap_or(0)
    }
    pub fn difficulty(planet: u32) -> &'static str {
        match planet {
            1 => "EASY",
            2 => "EASY+",
            3..=4 => "MEDIUM",
            5..=7 => "HARD",
            _ => "EXPERT",
        }
    }
    pub fn reveal_around(&mut self, center: TileCoord, radius: u32) {
        self.reveal_around_impl(center, radius);
    }
    fn reveal_around_impl(&mut self, center: TileCoord, radius: u32) {
        let mut queue = std::collections::VecDeque::from([(center, 0)]);
        let mut seen = HashSet::from([center]);
        while let Some((tile, distance)) = queue.pop_front() {
            self.revealed.insert(tile);
            if distance == radius {
                continue;
            }
            for dir in CARDINALS {
                let (next, _) = step_tile_with_dir(tile, dir.0, dir.1);
                if seen.insert(next) {
                    queue.push_back((next, distance + 1));
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameStatus {
    Running,
    Won,
    Lost,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanetBest {
    pub stars: u8,
    pub saved: usize,
    /// M139: cleared with zero bots lost (0-loss medal).
    #[serde(default)]
    pub zero_casualty: bool,
    /// M139: fewest distinct skills used on a winning clear (par medal).
    #[serde(default)]
    pub best_skills: Option<u32>,
    /// M144: compact strictly-ASCII LB1 replay code for the best recorded win.
    #[serde(default)]
    pub best_replay: Option<String>,
}

/// M139: par skill budget for planet `planet`; scales gently with planet
/// number and caps at 7 so late planets stay achievable.
pub fn planet_par_skills(planet: u32) -> u32 {
    3 + (planet / 3).min(4)
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Progress {
    #[serde(default)]
    planets: std::collections::BTreeMap<String, PlanetBest>,
}

impl Progress {
    pub fn load() -> Self {
        Self::load_from(std::path::Path::new(PROGRESS_PATH))
    }

    fn load_from(path: &std::path::Path) -> Self {
        std::fs::read(path)
            .ok()
            .and_then(|data| serde_json::from_slice(&data).ok())
            .unwrap_or_default()
    }

    pub fn best(&self, planet: u32) -> PlanetBest {
        self.planets.get(&planet.to_string()).cloned().unwrap_or_default()
    }

    #[allow(dead_code)] // Public API surface kept for parity with record_win_with_replay.
    pub fn record_win(&mut self, planet: u32, stars: u8, saved: usize, zero_casualty: bool, skills_used: u32) {
        self.record_win_with_replay(planet, stars, saved, zero_casualty, skills_used, None);
    }

    #[allow(dead_code)] // Test-only delegate; production goes through record_win_with_replay.
    fn record_win_to(&mut self, planet: u32, stars: u8, saved: usize, zero_casualty: bool, skills_used: u32, path: &std::path::Path) {
        self.record_win_with_replay_to(planet, stars, saved, zero_casualty, skills_used, None, path);
    }

    /// M144: like `record_win` but also persists the winning run's compact
    /// strictly-ASCII LB1 replay code for the best recorded clear.
    pub fn record_win_with_replay(&mut self, planet: u32, stars: u8, saved: usize, zero_casualty: bool, skills_used: u32, replay_code: Option<String>) {
        self.record_win_with_replay_to(planet, stars, saved, zero_casualty, skills_used, replay_code, std::path::Path::new(PROGRESS_PATH));
    }

    #[allow(clippy::too_many_arguments)] // Spec'd signature for the M144 replay-persistence merge.
    fn record_win_with_replay_to(&mut self, planet: u32, stars: u8, saved: usize, zero_casualty: bool, skills_used: u32, replay_code: Option<String>, path: &std::path::Path) {
        let best = self.planets.entry(planet.to_string()).or_default();
        let prev_stars = best.stars;
        let prev_best_skills = best.best_skills;
        best.stars = best.stars.max(stars.min(3));
        best.saved = best.saved.max(saved);
        // M139 medals: zero-loss latches permanently; best skills keeps the minimum.
        best.zero_casualty = best.zero_casualty || zero_casualty;
        best.best_skills = Some(best.best_skills.map_or(skills_used, |best| best.min(skills_used)));
        // M144 replay replacement rule: keep the first code, then upgrade only
        // on strictly more stars, or equal stars with fewer skills used.
        if let Some(code) = replay_code {
            let upgrade = best.best_replay.is_none()
                || stars > prev_stars
                || (stars == prev_stars && skills_used < prev_best_skills.unwrap_or(u32::MAX));
            if upgrade {
                best.best_replay = Some(code);
            }
        }
        self.save_to(path);
    }

    fn save_to(&self, path: &std::path::Path) {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(data) = serde_json::to_vec(self) {
            let _ = std::fs::write(path, data);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScannerPing {
    pub ship_tile: TileCoord,
    /// Geodesic tile distance along the constructive route when available.
    pub distance_tiles: u32,
    pub warm: bool,
    /// Best local cardinal bearing; `None` means the ship is underneath.
    pub bearing: Option<(i32, i32)>,
}

impl ScannerPing {
    pub fn band(&self) -> &'static str {
        match self.distance_tiles {
            0..=5 => "BURNING",
            6..=11 => "HOT",
            12..=18 => "WARM",
            19..=30 => "COLD",
            _ => "FREEZING",
        }
    }
}

#[derive(Clone, Debug)]
pub struct GameSim {
    pub level: Level,
    pub bots: Vec<Bot>,
    pub tick: u32,
    pub spawned: u64,
    pub teleports_used: usize,
    pub saved: usize,
    pub status: GameStatus,
    pub loss_reason: Option<String>,
    next_spawn_tick: u32,
    // Redirect assignments are kept out of Bot's compact public data.
    redirects: HashMap<u64, Redirect>,
    /// M143: every successful skill/redirect assignment, stamped with its tick.
    /// `Clone` snapshots (Undo/Redo) preserve the exact prefix automatically.
    pub replay_events: Vec<ReplayEvent>,
}

impl GameSim {
    pub fn new(level: Level) -> Self {
        let mut sim = Self {
            level,
            bots: Vec::new(),
            tick: 0,
            spawned: 0,
            teleports_used: 0,
            saved: 0,
            status: GameStatus::Running,
            loss_reason: None,
            next_spawn_tick: 0,
            redirects: HashMap::new(),
            replay_events: Vec::new(),
        };
        sim.spawn_drop_pod();
        sim.reveal_for_bots();
        sim
    }

    pub fn time_left_ticks(&self) -> u32 {
        self.level.time_limit_ticks.saturating_sub(self.tick)
    }

    pub fn victory_stars(&self) -> u8 {
        let bonus = self.saved.saturating_sub(self.level.quota);
        let time_left = self.time_left_ticks() as u64;
        let limit = self.level.time_limit_ticks as u64;
        if self.saved < self.level.quota {
            return 0;
        }
        if bonus >= 4 && time_left * 100 > limit * 50 {
            3
        } else if bonus >= 2 || time_left * 100 > limit * 40 {
            2
        } else {
            1
        }
    }

    /// M139: distinct skill kinds assigned across all bots in this run, used
    /// for the par-skill medal recorded on a winning clear.
    pub fn skills_used(&self) -> u32 {
        let mut used = HashSet::new();
        for bot in &self.bots {
            used.extend(bot.skills.iter().copied());
        }
        used.len() as u32
    }

    pub fn spawn_drop_pod(&mut self) {
        if self.status != GameStatus::Running || self.spawned as usize >= self.level.drop_count {
            return;
        }
        let bot = Bot::new(
            self.spawned,
            self.level.pod_tile,
            self.level.initial_direction,
            self.level.world.height(self.level.pod_tile),
        );
        self.spawned += 1;
        self.bots.push(bot);
        self.next_spawn_tick = self.tick + DROP_POD_INTERVAL_TICKS;
    }

    pub fn bot(&self, id: u64) -> Option<&Bot> {
        self.bots.iter().find(|b| b.id == id)
    }

    pub fn assign_skill(&mut self, id: u64, skill: SkillKind) -> bool {
        if self.status != GameStatus::Running || self.level.charges(skill) == 0 {
            return false;
        }
        let Some(bot) = self.bots.iter_mut().find(|b| b.id == id && b.state == BotState::Marching) else {
            return false;
        };
        // M147: frictionless IceSlide refuses to anchor a Blocker.
        if skill == SkillKind::Blocker
            && matches!(self.level.zones.get(&bot.tile), Some(ZoneKind::IceSlide))
        {
            return false;
        }
        if bot.skills.contains(&skill)
            && !matches!(skill, SkillKind::Builder | SkillKind::Basher)
        {
            return false;
        }
        bot.skills.insert(skill);
        if skill == SkillKind::Bomber {
            bot.bomb_ticks = Some(BOMB_DURATION_TICKS);
        }
        let (tile, direction, depth) = (bot.tile, bot.direction, bot.depth);
        if let Some(left) = self.level.skill_charges.get_mut(&skill) {
            *left -= 1;
        }
        match skill {
            SkillKind::Builder => {
                let mut current = tile;
                let mut cur_dir = direction;
                let mut built = Vec::new();
                for _ in 0..4 {
                    let (next, next_dir) = step_tile_with_dir(current, cur_dir.0, cur_dir.1);
                    current = next;
                    cur_dir = next_dir;
                    self.level.built_tiles.insert(current);
                    built.push(current);
                }
                build_forward(&mut self.level.world, tile, direction);
                for built_tile in built {
                    self.level.fragile_uses.remove(&built_tile);
                    self.level.voxel_events.push(VoxelEvent { tile: built_tile, kind: VoxelEventKind::Build, tick: self.tick });
                }
            }
            SkillKind::Basher => {
                let mut current = tile;
                let mut cur_dir = direction;
                let mut debris = Vec::new();
                let mut acted = vec![tile];
                for _ in 0..5 {
                    let (next, next_dir) = step_tile_with_dir(current, cur_dir.0, cur_dir.1);
                    current = next;
                    cur_dir = next_dir;
                    // M146: solid Obsidian mountain walls and Bedrock cannot be bashed.
                    if matches!(self.level.world.surface_block(current), Block::Obsidian | Block::Bedrock) {
                        break;
                    }
                    acted.push(current);
                    self.level.tunnel_tiles.insert(current);
                    let floor = self.level.world.height(tile).min(self.level.world.height(current));
                    if self.level.world.surface_block(current) == Block::CrackedRock
                        || self.level.world.height(current) > floor
                    {
                        debris.push(current);
                    }
                }
                bash_forward(&mut self.level.world, tile, direction);
                self.destroy_pylons(&acted, VoxelEventKind::Debris);
                for debris_tile in debris {
                    self.level.voxel_events.push(VoxelEvent { tile: debris_tile, kind: VoxelEventKind::Debris, tick: self.tick });
                }
            }
            SkillKind::Digger => {
                self.destroy_pylons(&[tile], VoxelEventKind::Debris);
                if self.level.world.overlay.get(&tile) == Some(&Block::CrackedRock) {
                    self.level.world.overlay.remove(&tile);
                    self.level.world.mark_dirty(tile);
                }
                if dig_down(&mut self.level.world, tile, depth.saturating_add(1)) {
                    self.level.tunnel_tiles.insert(tile);
                    self.level.voxel_events.push(VoxelEvent { tile, kind: VoxelEventKind::Debris, tick: self.tick });
                    self.bots.iter_mut().find(|b| b.id == id).unwrap().depth = depth + 1;
                    // M146: a surface Digger opens a shared mine entrance so the
                    // trailing squad can auto-descend without spending charges.
                    if depth == 0 {
                        self.level.mine_entrances.insert(tile);
                    }
                }
            }
            SkillKind::Climber if depth > 0 => {
                let bot = self.bots.iter_mut().find(|b| b.id == id).unwrap();
                bot.depth = depth - 1;
                // M146: an underground Climber opens a shared mine exit lift so
                // the trailing squad can auto-climb back to the surface.
                self.level.mine_exits.insert(tile);
                if bot.depth == 0 && bot.tile == self.level.ship_tile {
                    bot.state = BotState::Rescued;
                    self.saved += 1;
                }
            }
            SkillKind::Miner => {
                let mut mined = tile;
                let mut cur_dir = direction;
                for step in 1..=3u8 {
                    let (next, next_dir) = step_tile_with_dir(mined, cur_dir.0, cur_dir.1);
                    mined = next;
                    cur_dir = next_dir;
                    let next_depth = depth.saturating_add(step);
                    if next_depth > MAX_UNDERGROUND_DEPTH
                        || matches!(self.level.world.underground_cell(mined, next_depth), UndergroundCell::Solid(Block::Bedrock))
                    {
                        break;
                    }
                    if self.level.world.overlay.get(&mined) == Some(&Block::CrackedRock) {
                        self.level.world.overlay.remove(&mined);
                        self.level.world.mark_dirty(mined);
                    }
                    self.level.voxel_events.push(VoxelEvent { tile: mined, kind: VoxelEventKind::Debris, tick: self.tick });
                }
                let carved = mine_forward(&mut self.level.world, tile, direction, depth);
                let mut current = tile;
                for _ in 0..carved {
                    current = step_tile_with_dir(current, direction.0, direction.1).0;
                    self.level.tunnel_tiles.insert(current);
                }
                if carved > 0 {
                    let bot = self.bots.iter_mut().find(|b| b.id == id).unwrap();
                    bot.depth = (depth + 1).min(MAX_UNDERGROUND_DEPTH);
                    bot.miner_steps = carved - 1;
                }
            }
            _ => {}
        }
        // M143: record the successful assignment for deterministic replay.
        self.replay_events.push(ReplayEvent {
            tick: self.tick,
            action: ReplayAction::Skill { bot_id: id, skill },
        });
        true
    }

    pub fn set_blocker_redirect(&mut self, id: u64, redirect: Redirect) -> bool {
        let Some(bot) = self.bots.iter_mut().find(|b| b.id == id) else {
            return false;
        };
        if !bot.skills.contains(&SkillKind::Blocker) {
            return false;
        }
        self.redirects.insert(id, redirect);
        // M143: record the successful redirect for deterministic replay.
        self.replay_events.push(ReplayEvent {
            tick: self.tick,
            action: ReplayAction::Redirect { bot_id: id, redirect },
        });
        true
    }

    pub fn scan(&self) -> ScannerPing {
        let from = self
            .bots
            .iter()
            .find(|b| b.alive())
            .map(|b| b.tile)
            .unwrap_or(self.level.pod_tile);
        self.scan_from(from)
    }

    pub fn scan_from(&self, from: TileCoord) -> ScannerPing {
        let to = self.level.ship_tile;
        let mut queue = VecDeque::from([(from, 0u32)]);
        let mut seen = HashSet::from([from]);
        let mut distance = None;
        while let Some((tile, d)) = queue.pop_front() {
            if tile == to {
                distance = Some(d);
                break;
            }
            for dir in CARDINALS {
                let (next, _) = step_tile_with_dir(tile, dir.0, dir.1);
                if seen.insert(next) {
                    queue.push_back((next, d + 1));
                }
            }
        }
        let distance = distance.unwrap_or(0);
        let a = from.normal();
        let b = to.normal();
        let delta = b - a;
        let u = delta.dot(from.face.u_axis());
        let v = delta.dot(from.face.v_axis());
        let bearing = if u.abs() < 1e-5 && v.abs() < 1e-5 {
            None
        } else if u.abs() >= v.abs() {
            Some(if u > 0.0 { EAST } else { WEST })
        } else {
            Some(if v > 0.0 { NORTH } else { SOUTH })
        };
        ScannerPing {
            ship_tile: to,
            distance_tiles: distance,
            warm: distance <= SCANNER_WARM_RADIUS,
            bearing,
        }
    }

    pub fn scanner_ping(&self) -> ScannerPing {
        self.scan()
    }

    pub fn ping(&mut self) -> Option<ScannerPing> {
        if self.status != GameStatus::Running || self.level.scanner_charges == 0 { return None; }
        self.level.scanner_charges -= 1;
        let ping = self.scan();
        let from = self
            .bots
            .iter()
            .find(|b| b.alive())
            .map(|b| b.tile)
            .unwrap_or(self.level.pod_tile);
        self.level.reveal_around(from, 8);
        Some(ping)
    }

    pub fn blocker_redirects(&self) -> &HashMap<u64, Redirect> {
        &self.redirects
    }

    pub fn tick(&mut self) {
        self.level.voxel_events.retain(|event| self.tick.saturating_sub(event.tick) <= 12);
        if self.status != GameStatus::Running {
            return;
        }
        self.tick = self.tick.saturating_add(1);
        // M148: advance rogue sentinels and swallow boulders that roll over a
        // Digger trench or Bomber tunnel at depth 1.
        for sentinel in &mut self.level.dynamics.sentinels {
            sentinel.tick(&self.level.world);
        }
        for boulder in &mut self.level.dynamics.boulders {
            if boulder.disabled {
                continue;
            }
            if let Some((tile, _)) = boulder.active_tile(self.tick)
                && self.level.world.underground_cell(tile, 1) == UndergroundCell::Tunnel
            {
                boulder.disabled = true;
                self.level
                    .voxel_events
                    .push(VoxelEvent { tile, kind: VoxelEventKind::Debris, tick: self.tick });
            }
        }
        // M149: whirlwinds and hover shuttles glide 1 tile every 3 ticks.
        for whirlwind in &mut self.level.dynamics.whirlwinds {
            whirlwind.tick();
        }
        for shuttle in &mut self.level.dynamics.shuttles {
            shuttle.tick();
        }
        // M149: telegraphed meteor impacts — blast flash every impact tick,
        // plus a real one-voxel crater carved on the FIRST impact only.
        for meteor in &mut self.level.dynamics.meteors {
            if meteor.phase(self.tick) == MeteorPhase::Impact {
                self.level.voxel_events.push(VoxelEvent {
                    tile: meteor.tile,
                    kind: VoxelEventKind::Blast,
                    tick: self.tick,
                });
                if !meteor.cratered {
                    meteor.cratered = true;
                    let h = self.level.world.height(meteor.tile);
                    if h > 5 {
                        self.level.world.set_height(meteor.tile, h - 1);
                        self.level.world.overlay.insert(meteor.tile, Block::CrackedRock);
                        self.level.world.mark_dirty(meteor.tile);
                    }
                }
            }
        }
        // M149: scripted satellite reentry — impact blast plus CrackedRock
        // wreckage on dry ground; permanently smoking after the crash.
        for sat in &mut self.level.dynamics.satellites {
            if !sat.crashed && self.tick >= sat.impact_tick {
                sat.crashed = true;
                self.level.voxel_events.push(VoxelEvent {
                    tile: sat.target,
                    kind: VoxelEventKind::Blast,
                    tick: self.tick,
                });
                if !self.level.world.is_water(sat.target)
                    && !matches!(
                        self.level.world.surface_block(sat.target),
                        Block::Lava | Block::Water
                    )
                {
                    self.level.world.overlay.insert(sat.target, Block::CrackedRock);
                    self.level.world.mark_dirty(sat.target);
                }
            }
        }
        if self.tick == self.next_spawn_tick {
            self.spawn_drop_pod();
        }
        let ids: Vec<u64> = self.bots.iter().filter(|b| b.alive()).map(|b| b.id).collect();
        for id in ids {
            if self.status != GameStatus::Running {
                break;
            }
            self.tick_bot(id);
        }
        if self.saved >= self.level.quota {
            self.status = GameStatus::Won;
            return;
        }
        if self.tick >= self.level.time_limit_ticks || self.quota_impossible() {
            self.status = GameStatus::Lost;
            self.loss_reason = Some(if self.tick >= self.level.time_limit_ticks { "TIME EXPIRED" } else { "QUOTA NO LONGER REACHABLE" }.to_string());
        }
    }

    fn move_step(&self, tile: TileCoord, depth: u8, dir: (i32, i32)) -> f32 {
        if depth > 0 {
            return 0.25;
        }
        // M147: biome physics zones scale surface movement speed.
        if let Some(zone) = self.level.zones.get(&tile) {
            return match zone {
                ZoneKind::IceSlide | ZoneKind::SpeedBoost => 0.50,
                ZoneKind::SlowZone => 0.125,
                ZoneKind::Wind { dir: wdir } => {
                    if *wdir == dir {
                        0.50
                    } else if *wdir == (-dir.0, -dir.1) {
                        0.125
                    } else {
                        0.25
                    }
                }
                _ => 0.25,
            };
        }
        if matches!(self.level.world.surface_block(tile), Block::Ice | Block::Snow) {
            0.50
        } else {
            0.25
        }
    }

    /// M147: an EMP dead zone stalls surface bots unless an insulated Builder
    /// bridge covers the tile or an open PowerRelay gate neutralizes it.
    pub fn emp_active_at(&self, tile: TileCoord) -> bool {
        self.level.zones.get(&tile) == Some(&ZoneKind::EmpDeadZone)
            && self.level.world.surface_block(tile) != Block::Bridge
            && !self.level.gates.iter().any(|gate| {
                gate.kind == GateKind::PowerRelay && gate.open && gate.barrier == tile
            })
    }

    fn destroy_pylons(&mut self, tiles: &[TileCoord], event_kind: VoxelEventKind) {
        for &tile in tiles {
            if self.level.traps.get(&tile).is_some_and(|trap| trap.hazard == Hazard::TeslaPylon) {
                self.level.traps.remove(&tile);
                self.level.voxel_events.push(VoxelEvent { tile, kind: event_kind, tick: self.tick });
            }
            // M148: Basher/Digger/Bomber demolition counterplay against dynamic hazards.
            let mut countered = false;
            for fence in &mut self.level.dynamics.arc_fences {
                if fence.tile == tile && !fence.disabled {
                    fence.disabled = true;
                    countered = true;
                }
            }
            for turret in &mut self.level.dynamics.turrets {
                if !turret.destroyed
                    && (turret.pos == tile
                        || CARDINALS.iter().any(|dir| {
                            step_tile_with_dir(tile, dir.0, dir.1).0 == turret.pos
                        }))
                {
                    turret.destroyed = true;
                    countered = true;
                }
            }
            for lane in &mut self.level.dynamics.boulders {
                if !lane.disabled && lane.tiles.contains(&tile) {
                    lane.disabled = true;
                    countered = true;
                }
            }
            for sentinel in &mut self.level.dynamics.sentinels {
                if sentinel.alive && sentinel.current_tile() == Some(tile) {
                    sentinel.alive = false;
                    countered = true;
                }
            }
            if countered {
                self.level.voxel_events.push(VoxelEvent { tile, kind: event_kind, tick: self.tick });
            }
        }
    }

    fn resolve_surface_hazard(&self, bot: &mut Bot) -> BotState {
        if self.level.world.is_water(bot.tile)
            || matches!(self.level.world.surface_block(bot.tile), Block::Lava)
        {
            return BotState::LostToHazard;
        }
        // M148: dynamic hazards resolve before static traps.
        let dynamics = &self.level.dynamics;
        if dynamics
            .boulders
            .iter()
            .any(|lane| lane.active_tile(self.tick).is_some_and(|(tile, _)| tile == bot.tile))
        {
            return BotState::LostToHazard;
        }
        if dynamics.arc_fences.iter().any(|fence| {
            fence.tile == bot.tile
                && fence.is_active(self.tick)
                && !self.level.gates.iter().any(|gate| {
                    gate.kind == GateKind::PowerRelay && gate.open && gate.barrier == fence.tile
                })
        }) {
            return BotState::LostToHazard;
        }
        if dynamics.turrets.iter().any(|turret| turret.lethal_tile(self.tick) == Some(bot.tile)) {
            return BotState::LostToHazard;
        }
        if dynamics.sentinels.iter().any(|sentinel| sentinel.current_tile() == Some(bot.tile)) {
            return BotState::LostToHazard;
        }
        // M149: planetary weather & orbital hazards resolve next.
        if dynamics
            .meteors
            .iter()
            .any(|meteor| meteor.tile == bot.tile && meteor.phase(self.tick) == MeteorPhase::Impact)
        {
            return BotState::LostToHazard;
        }
        if dynamics
            .whirlwinds
            .iter()
            .any(|whirlwind| whirlwind.current_tile() == Some(bot.tile))
            && !bot.is_floater()
        {
            return BotState::LostToHazard;
        }
        if dynamics.lightning.iter().any(|node| {
            node.tile == bot.tile && node.phase(self.tick) == LightningPhase::Strike
        }) {
            return BotState::LostToHazard;
        }
        if dynamics
            .satellites
            .iter()
            .any(|sat| sat.target == bot.tile && self.tick == sat.impact_tick)
        {
            return BotState::LostToHazard;
        }
        let Some(trap) = self.level.traps.get(&bot.tile).copied() else {
            return BotState::Marching;
        };
        if !trap.active(self.tick) {
            return BotState::Marching;
        }
        match trap.hazard {
            Hazard::Geyser if bot.is_floater() => BotState::Marching,
            Hazard::Geyser => {
                bot.direction = (-bot.direction.0, -bot.direction.1);
                BotState::Marching
            }
            Hazard::Spike | Hazard::Vent | Hazard::TeslaPylon | Hazard::Crusher => {
                BotState::LostToHazard
            }
        }
    }

    fn detonate(&mut self, id: u64, mut bot: Bot) {
        let center = bot.tile;
        let target = bot.elev.min(7);
        let mut affected = vec![center];
        for dir in CARDINALS {
            affected.push(step_tile_with_dir(center, dir.0, dir.1).0);
        }
        self.destroy_pylons(&affected, VoxelEventKind::Blast);
        for tile in &affected {
            if self.level.world.height(*tile) > target {
                self.level.world.set_height(*tile, target);
            }
            if matches!(self.level.world.overlay.get(tile), Some(Block::CrackedRock | Block::Fragile)) {
                self.level.world.overlay.remove(tile);
                self.level.fragile_uses.remove(tile);
                self.level.world.mark_dirty(*tile);
            }
            self.level.traps.remove(tile);
        }
        self.level.voxel_events.push(VoxelEvent { tile: center, kind: VoxelEventKind::Blast, tick: self.tick });
        self.level.world.underground.overrides.insert((center, 1), UndergroundCell::Tunnel);
        self.level.world.mark_dirty(center);
        self.level.tunnel_tiles.insert(center);
        for other in &mut self.bots {
            if other.alive() && affected.contains(&other.tile) {
                other.elev = self.level.world.height(other.tile);
                other.skills.remove(&SkillKind::Blocker);
                self.redirects.remove(&other.id);
            }
        }
        bot.state = BotState::Splatted;
        bot.bomb_ticks = None;
        self.put_bot(bot);
        self.redirects.remove(&id);
    }

    fn tick_bot(&mut self, id: u64) {
        let Some(mut bot) = self.bots.iter().find(|b| b.id == id).cloned() else {
            return;
        };
        if let Some(remaining) = bot.bomb_ticks {
            if remaining <= 1 {
                self.detonate(id, bot);
                return;
            }
            bot.bomb_ticks = Some(remaining - 1);
        }
        if bot.state == BotState::Falling {
            bot.fall_ticks = bot.fall_ticks.saturating_sub(1);
            bot.prev_move_progress = bot.move_progress;
            bot.move_progress = (bot.move_progress + 0.25).min(1.0);
            if bot.fall_ticks == 0 {
                // M147: high-gravity tiles void floater protection and shrink
                // the lethal drop envelope to a single voxel.
                let effective_drop = if matches!(self.level.zones.get(&bot.tile), Some(ZoneKind::HighGravity)) {
                    1
                } else {
                    SAFE_DROP
                };
                let protected = bot.is_floater() && effective_drop == SAFE_DROP;
                bot.state = if bot.fall_distance > effective_drop && !protected {
                    BotState::Splatted
                } else {
                    self.resolve_surface_hazard(&mut bot)
                };
            }
            self.put_bot(bot);
            return;
        }
        // A logical tile is reserved immediately, while the renderer receives
        // four interpolation steps from prev_tile to tile.
        if bot.move_progress > 0.0 && bot.move_progress < 1.0 {
            let step = self.move_step(bot.tile, bot.depth, bot.direction);
            bot.prev_move_progress = bot.move_progress;
            bot.move_progress = (bot.move_progress + step).min(1.0);
            self.put_bot(bot);
            return;
        }
        bot.prev_tile = bot.tile;
        bot.prev_direction = bot.direction;
        bot.prev_elev = bot.elev;
        bot.prev_depth = bot.depth;
        bot.prev_move_progress = 0.0;
        bot.move_progress = 0.0;
        if bot.skills.contains(&SkillKind::Blocker) {
            self.put_bot(bot);
            return;
        }
        // M147: an active EMP dead zone powers the bot down in place until a
        // PowerRelay plate opens or a Builder bridge insulates the tile.
        if bot.depth == 0 && self.emp_active_at(bot.tile) {
            self.put_bot(bot);
            return;
        }
        // M147: magnetic field tiles steer marching bots along the pull vector.
        if bot.depth == 0
            && !bot.skills.contains(&SkillKind::Blocker)
            && let Some(&ZoneKind::MagneticField { pull_dir }) = self.level.zones.get(&bot.tile)
        {
            bot.direction = pull_dir;
        }
        let (next, next_dir) = step_tile_with_dir(bot.tile, bot.direction.0, bot.direction.1);
        // M147: one-way energy shields bounce reverse entries off the tile.
        if bot.depth == 0
            && let Some(&ZoneKind::EnergyShield { allow_dir }) = self.level.zones.get(&next)
            && next_dir != allow_dir
        {
            bot.direction = (-bot.direction.0, -bot.direction.1);
            self.put_bot(bot);
            return;
        }
        if bot.skills.contains(&SkillKind::Miner)
            && bot.miner_steps > 0
            && bot.depth < MAX_UNDERGROUND_DEPTH
            && self.level.world.underground_cell(next, bot.depth + 1) == UndergroundCell::Tunnel
        {
            bot.depth += 1;
            bot.miner_steps -= 1;
        }
        // M146: trailing bots auto-descend into a shared mine entrance opened by
        // the pioneer Digger. The pioneer itself already has depth >= 1, and a
        // bot that just emerged through an exit lift is excluded (the two sets
        // are distinct tiles by construction).
        if bot.depth == 0
            && self.level.mine_entrances.contains(&bot.tile)
            && self.level.world.underground_cell(bot.tile, 1) == UndergroundCell::Tunnel
            && !self.level.mine_exits.contains(&bot.tile)
        {
            bot.depth = 1;
        }
        if bot.depth == 0
            && self.level.gates.iter().any(|gate| {
                gate.kind == GateKind::Barrier && !gate.open && gate.barrier == next
            })
        {
            bot.direction = (-bot.direction.0, -bot.direction.1);
            self.put_bot(bot);
            return;
        }
        let blocker = self.bots.iter().find(|other| {
            other.id != id
                && other.state == BotState::Marching
                && other.tile == next
                && other.skills.contains(&SkillKind::Blocker)
        });
        if let Some(blocker) = blocker {
            let redirect = self.redirects.get(&blocker.id).copied().unwrap_or(Redirect::Left);
            bot.direction = redirect.apply(next_dir);
            self.put_bot(bot);
            return;
        }
        if bot.depth > 0 {
            let cell = self.level.world.underground_cell(next, bot.depth);
            if cell == UndergroundCell::Tunnel {
                // M146: shared mine shaft - any marching bot can traverse an
                // already-carved tunnel without spending a dig charge.
            } else if matches!(cell, UndergroundCell::Solid(Block::Bedrock)) {
                bot.direction = (-bot.direction.1, bot.direction.0);
                self.put_bot(bot);
                return;
            } else if bot.skills.contains(&SkillKind::Digger)
                || bot.skills.contains(&SkillKind::Basher)
                || bot.skills.contains(&SkillKind::Miner)
            {
                self.level.world.underground.overrides.insert((next, bot.depth), UndergroundCell::Tunnel);
                self.level.world.mark_dirty(next);
            } else if self.bots.iter().any(|other| {
                other.id != id
                    && other.alive()
                    && other.depth == bot.depth
                    && (other.skills.contains(&SkillKind::Digger)
                        || other.skills.contains(&SkillKind::Miner))
            }) {
                // M146: wait in place for the pioneer Digger/Miner still carving
                // the tunnel ahead instead of turning off-course underground.
                self.put_bot(bot);
                return;
            } else {
                bot.direction = (-bot.direction.1, bot.direction.0);
                self.put_bot(bot);
                return;
            }
        }
        let mut old_h = bot.elev;
        let new_h = self.level.world.height(next);
        // M147: anti-gravity fields lift bots over low cliffs without a Climber;
        // high gravity shrinks the safe fall envelope to a single voxel.
        let anti_grav = bot.depth == 0
            && (matches!(self.level.zones.get(&bot.tile), Some(ZoneKind::AntiGravity))
                || matches!(self.level.zones.get(&next), Some(ZoneKind::AntiGravity)));
        let high_grav = bot.depth == 0
            && matches!(self.level.zones.get(&next), Some(ZoneKind::HighGravity));
        if bot.depth == 0
            && new_h > old_h
            && !bot.is_climber()
            && !(anti_grav && new_h <= old_h + 3)
        {
            bot.direction = (-bot.direction.1, bot.direction.0);
            self.put_bot(bot);
            return;
        }
        bot.tile = next;
        bot.direction = next_dir;
        bot.elev = new_h;
        // M146: shared mine exit lift - an underground bot stepping onto an open
        // exit surface tile immediately climbs back to the surface. Reset old_h
        // so emerging from beneath a tall Obsidian ridge never triggers fall
        // damage on the surface exit tile.
        if bot.depth > 0 && self.level.mine_exits.contains(&bot.tile) {
            bot.depth -= 1;
            bot.elev = self.level.world.height(bot.tile);
            old_h = bot.elev;
        }
        for gate in &mut self.level.gates {
            if !gate.open && gate.plate == next {
                gate.open = true;
                if gate.kind == GateKind::RaiseBridge {
                    let plate_height = self.level.world.height(next).max(crate::voxel::SEA_LEVEL + 1);
                    self.level.world.set_height(gate.barrier, plate_height);
                    self.level.world.overlay.insert(gate.barrier, Block::Bridge);
                    self.level.world.mark_dirty(gate.barrier);
                    self.level.voxel_events.push(VoxelEvent {
                        tile: gate.barrier,
                        kind: VoxelEventKind::Build,
                        tick: self.tick,
                    });
                }
                self.level.revealed.insert(gate.barrier);
            }
        }
        let step = self.move_step(next, bot.depth, next_dir);
        bot.move_progress = step;
        // M149: magnetic jump pads vault a marching surface bot `dist` tiles
        // forward along the pad direction with a safe landing (no fall damage).
        if bot.depth == 0
            && let Some(pad) = self
                .level
                .dynamics
                .jump_pads
                .iter()
                .find(|pad| pad.tile == bot.tile && pad.dir == bot.direction)
        {
            let mut landed = bot.tile;
            for _ in 0..pad.dist {
                let (vault_tile, vault_dir) = step_tile_with_dir(landed, pad.dir.0, pad.dir.1);
                landed = vault_tile;
                bot.direction = vault_dir;
            }
            bot.tile = landed;
            bot.elev = self.level.world.height(bot.tile);
            old_h = bot.elev;
            bot.prev_tile = bot.tile;
            bot.prev_direction = bot.direction;
            bot.move_progress = self.move_step(bot.tile, bot.depth, bot.direction);
        }
        if bot.depth == 0
            && let Some((_, exit)) = self.level.teleporters.iter().find(|(entry, _)| *entry == next)
        {
            self.teleports_used += 1;
            bot.tile = *exit;
            bot.prev_tile = *exit;
            bot.prev_direction = bot.direction;
            bot.elev = self.level.world.height(*exit);
            bot.prev_elev = bot.elev;
            bot.prev_depth = bot.depth;
            bot.prev_move_progress = 0.0;
            bot.move_progress = 0.0;
            self.level.reveal_around(*exit, FOG_RADIUS);
        }
        let effective_safe_drop = if high_grav { 1 } else { SAFE_DROP };
        let protected_from_fall = anti_grav || (!high_grav && bot.is_floater());
        if bot.depth == 0
            && old_h > bot.elev
            && old_h - bot.elev > effective_safe_drop
            && !protected_from_fall
        {
            bot.state = BotState::Falling;
            bot.fall_distance = old_h - bot.elev;
            bot.fall_ticks = bot.fall_distance;
        } else if bot.depth == 0 && bot.tile == self.level.ship_tile {
            bot.state = BotState::Rescued;
            self.saved += 1;
        } else if bot.depth == 0 {
            bot.state = self.resolve_surface_hazard(&mut bot);
        }
        self.level.reveal_around(bot.tile, FOG_RADIUS);
        if bot.depth == 0 && self.level.world.surface_block(next) == Block::Fragile {
            self.cross_fragile(next);
        }
        self.put_bot(bot);
    }

    fn cross_fragile(&mut self, tile: TileCoord) {
        let uses = self.level.fragile_uses.entry(tile).or_insert(0);
        *uses = uses.saturating_add(1);
        if *uses < 2 {
            return;
        }
        self.level.world.overlay.remove(&tile);
        self.level.fragile_uses.remove(&tile);
        self.level.world.set_height(tile, crate::voxel::SEA_LEVEL - 1);
        let fluid = if self.level.world.theme == crate::voxel::PlanetTheme::VolcanicIron { Block::Lava } else { Block::Water };
        self.level.world.overlay.insert(tile, fluid);
        self.level.voxel_events.push(VoxelEvent { tile, kind: VoxelEventKind::Collapse, tick: self.tick });
    }

    fn put_bot(&mut self, bot: Bot) {
        if let Some(slot) = self.bots.iter_mut().find(|b| b.id == bot.id) {
            *slot = bot;
        }
    }

    fn reveal_for_bots(&mut self) {
        let tiles: Vec<TileCoord> = self.bots.iter().filter(|b| b.alive()).map(|b| b.tile).collect();
        for tile in tiles {
            self.level.reveal_around(tile, FOG_RADIUS);
        }
    }

    fn quota_impossible(&self) -> bool {
        self.spawned as usize >= self.level.drop_count
            && self.saved + self.bots.iter().filter(|b| b.alive()).count() < self.level.quota
    }
}

/// Strictly ASCII tooltip for a revealed tile under the cursor.
pub fn inspect_tile_text(sim: &GameSim, tile: TileCoord) -> String {
    if !sim.level.revealed.contains(&tile) {
        return String::new();
    }
    if tile == sim.level.pod_tile {
        return "DROP POD".to_string();
    }
    if tile == sim.level.ship_tile {
        return "RESCUE SHIP".to_string();
    }
    if let Some(gate) = sim.level.gates.iter().find(|gate| gate.plate == tile) {
        return match gate.kind {
            GateKind::Barrier => "GATE PLATE: Opens barrier".to_string(),
            GateKind::RaiseBridge => "BRIDGE PLATE: Raises bridge".to_string(),
            GateKind::PowerRelay => "POWER RELAY PLATE: Neutralizes EMP".to_string(),
        };
    }
    if let Some(trap) = sim.level.traps.get(&tile) {
        return match trap.hazard {
            Hazard::Geyser => "GEYSER VENT: Floater glides; others reverse".to_string(),
            Hazard::TeslaPylon => "TESLA PYLON: Destroy with Bomber / Digger".to_string(),
            Hazard::Crusher => "CRUSHER PISTON: Time pass or tunnel under".to_string(),
            Hazard::Spike | Hazard::Vent => "PERIODIC TRAP: Time pass or reroute".to_string(),
        };
    }
    // M148: strictly-ASCII dynamic hazard tags.
    if let Some(tag) = sim.level.dynamics.tooltip_for(tile) {
        return tag.to_string();
    }
    // M146: shared mine shaft labels take priority over surface blocks.
    if sim.level.mine_entrances.contains(&tile) {
        return "MINE ENTRANCE: Shared shaft open".to_string();
    }
    if sim.level.mine_exits.contains(&tile) {
        return "MINE EXIT: Shared lift open".to_string();
    }
    let mut text = match sim.level.world.surface_block(tile) {
        Block::CrackedRock => "CRACKED ROCK: Bash / Bomb / Mine".to_string(),
        Block::Obsidian => "OBSIDIAN RIDGE: UNBASHABLE - DIG UNDER".to_string(),
        Block::Bedrock => "BEDROCK: UNBASHABLE - DIG UNDER".to_string(),
        Block::Fragile => {
            let used = sim.level.fragile_uses.get(&tile).copied().unwrap_or(0);
            format!("FRAGILE ({}/2 left): Reinforce with Builder", 2u8.saturating_sub(used))
        }
        Block::Bridge => "BRIDGE DECK: Safe crossing".to_string(),
        _ => String::new(),
    };
    // M147: strictly-ASCII environmental physics zone tags.
    if let Some(zone) = sim.level.zones.get(&tile) {
        let tag = match zone {
            ZoneKind::IceSlide => "ICE SLIDE [2X - NO BLOCKER]",
            ZoneKind::SpeedBoost => "SPEED BOOST [2X]",
            ZoneKind::SlowZone => "SLOW ZONE [0.5X]",
            ZoneKind::Wind { .. } => "WIND CORRIDOR",
            ZoneKind::AntiGravity => "ANTI-GRAVITY [LIFT / SAFE FALL]",
            ZoneKind::HighGravity => "HIGH-GRAVITY [NO FLOATER / DROP<=1]",
            ZoneKind::EmpDeadZone => {
                if sim.emp_active_at(tile) {
                    "EMP DEAD ZONE [STALLS BOTS - BRIDGE OR RELAY]"
                } else {
                    "EMP ZONE [POWERED]"
                }
            }
            ZoneKind::MagneticField { .. } => "MAGNETIC FIELD [STEERS BOTS]",
            ZoneKind::EnergyShield { .. } => "ENERGY SHIELD [ONE-WAY]",
        };
        if text.is_empty() {
            text = tag.to_string();
        } else {
            text.push_str(" | ");
            text.push_str(tag);
        }
    }
    text
}

/// Exact tiles the selected bot's next skill assignment will modify.
pub fn preview_skill_tiles(sim: &GameSim, bot_id: u64, skill: SkillKind) -> Vec<TileCoord> {
    let Some(bot) = sim.bot(bot_id) else {
        return Vec::new();
    };
    let mut tiles = Vec::new();
    match skill {
        SkillKind::Builder => {
            let mut current = bot.tile;
            for _ in 0..4 {
                current = step_tile_with_dir(current, bot.direction.0, bot.direction.1).0;
                tiles.push(current);
            }
        }
        SkillKind::Basher => {
            tiles.push(bot.tile);
            let mut current = bot.tile;
            for _ in 0..5 {
                current = step_tile_with_dir(current, bot.direction.0, bot.direction.1).0;
                tiles.push(current);
            }
        }
        SkillKind::Digger => tiles.push(bot.tile),
        SkillKind::Miner => {
            let mut current = bot.tile;
            for _ in 0..3 {
                current = step_tile_with_dir(current, bot.direction.0, bot.direction.1).0;
                tiles.push(current);
            }
        }
        SkillKind::Bomber => {
            tiles.push(bot.tile);
            for dir in CARDINALS {
                tiles.push(step_tile_with_dir(bot.tile, dir.0, dir.1).0);
            }
        }
        SkillKind::Blocker | SkillKind::Climber | SkillKind::Floater => {}
    }
    tiles
}

/// Apply one four-tile Builder job ahead of the bot.
pub fn build_forward(world: &mut World, tile: TileCoord, mut dir: (i32, i32)) -> usize {
    let mut current = tile;
    let mut built = 0;
    for _ in 0..4 {
        let (next, next_dir) = step_tile_with_dir(current, dir.0, dir.1);
        let h = world.height(tile);
        let previous = world.surface_block(next);
        world.set_height(next, h.clamp(1, MAX_H));
        let bridge = matches!(previous, Block::Water | Block::Lava | Block::Fragile);
        world.overlay.insert(next, if bridge { Block::Bridge } else { Block::Stone });
        built += 1;
        current = next;
        dir = next_dir;
    }
    built
}

/// Bash up to five one-tile rock steps, preserving a dry walkable floor.
pub fn bash_forward(world: &mut World, tile: TileCoord, mut dir: (i32, i32)) -> usize {
    let mut current = tile;
    let mut carved = 0;
    for _ in 0..5 {
        let (next, next_dir) = step_tile_with_dir(current, dir.0, dir.1);
        // M146: solid Obsidian mountain walls and Bedrock cannot be bashed.
        if matches!(world.surface_block(next), Block::Obsidian | Block::Bedrock) {
            break;
        }
        let floor = world.height(tile).min(world.height(next));
        if world.height(next) > floor {
            world.set_height(next, floor);
            carved += 1;
        }
        if world.overlay.get(&next) == Some(&Block::CrackedRock) {
            world.overlay.remove(&next);
            world.mark_dirty(next);
        }
        current = next;
        dir = next_dir;
    }
    carved
}

/// Excavate one underground cell and enter it on a later movement tick.
pub fn dig_down(world: &mut World, tile: TileCoord, depth: u8) -> bool {
    if depth == 0 || depth > 6 {
        return false;
    }
    if matches!(world.underground_cell(tile, depth), UndergroundCell::Solid(Block::Bedrock)) {
        return false;
    }
    world
        .underground
        .overrides
        .insert((tile, depth), UndergroundCell::Tunnel);
    world.mark_dirty(tile);
    true
}

/// Carve three forward cells at successively deeper layers. The bot enters at
/// depth + 1, then follows the remaining diagonal cells during later moves.
pub fn mine_forward(world: &mut World, tile: TileCoord, dir: (i32, i32), depth: u8) -> u8 {
    let mut current = tile;
    let mut carved = 0;
    for step in 1..=3 {
        current = step_tile_with_dir(current, dir.0, dir.1).0;
        let next_depth = depth.saturating_add(step);
        if next_depth > MAX_UNDERGROUND_DEPTH
            || matches!(world.underground_cell(current, next_depth), UndergroundCell::Solid(Block::Bedrock))
        {
            break;
        }
        world.underground.overrides.insert((current, next_depth), UndergroundCell::Tunnel);
        world.mark_dirty(current);
        carved += 1;
    }
    carved
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::Face;

    fn flat_level() -> Level {
        let mut world = World::new(7);
        let pod = TileCoord::new(Face::PosY, 20, 20);
        let ship = TileCoord::new(Face::PosY, 24, 20);
        for u in 20..=24 {
            world.set_height(TileCoord::new(Face::PosY, u, 20), 7);
        }
        Level {
            world,
            pod_tile: pod,
            ship_tile: ship,
            initial_direction: EAST,
            time_limit_ticks: 200,
            quota: 1,
            drop_count: 4,
            skill_charges: SkillKind::ALL.into_iter().map(|s| (s, 5)).collect(),
            scanner_charges: 5,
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
            route: (20..=24).map(|u| TileCoord::new(Face::PosY, u, 20)).collect(),
        }
    }

    fn sim() -> GameSim {
        GameSim::new(flat_level())
    }

    #[test]
    fn drops_every_two_seconds_and_rescues_immediately() {
        let mut level = flat_level();
        level.ship_tile = TileCoord::new(Face::PosY, 28, 20);
        for u in 20..=30 {
            level.world.set_height(TileCoord::new(Face::PosY, u, 20), 9);
        }
        let mut g = GameSim::new(level);
        assert_eq!(g.bots.len(), 1);
        for _ in 0..4 {
            g.tick();
        }
        assert_eq!(g.bots.len(), 1);
        for _ in 0..4 {
            g.tick();
        }
        assert_eq!(g.bots.len(), 2);
        for _ in 0..32 {
            g.tick();
        }
        assert_eq!(g.saved, 1);
        assert_eq!(g.status, GameStatus::Won);
    }

    #[test]
    fn visual_motion_and_fog_are_updated() {
        let mut g = sim();
        g.tick();
        let bot = g.bot(0).unwrap();
        assert_eq!(bot.prev_tile, g.level.pod_tile);
        assert_eq!(bot.move_progress, 0.25);
        assert!(g.level.revealed.contains(&bot.tile));
        assert!(!g.level.revealed.contains(&TileCoord::new(Face::NegY, 0, 0)));
    }

    #[test]
    fn m147_physics_zones_speed_gravity_emp_magnet_and_shield() {
        let tile = |u: u32, v: u32| TileCoord::new(Face::PosY, u, v);
        let t21 = tile(21, 20);
        let t22 = tile(22, 20);
        let t23 = tile(23, 20);

        // --- Speed scaling: the zone on the arrival tile sets the step.
        let speed_cases: [(ZoneKind, f32); 6] = [
            (ZoneKind::SpeedBoost, 0.50),
            (ZoneKind::IceSlide, 0.50),
            (ZoneKind::SlowZone, 0.125),
            (ZoneKind::Wind { dir: EAST }, 0.50),
            (ZoneKind::Wind { dir: WEST }, 0.125),
            (ZoneKind::Wind { dir: NORTH }, 0.25),
        ];
        for (zone, expected) in speed_cases {
            let mut level = flat_level();
            level.zones.insert(t21, zone);
            let mut g = GameSim::new(level);
            g.tick();
            let bot = g.bot(0).unwrap();
            assert_eq!(bot.tile, t21);
            assert_eq!(bot.move_progress, expected, "zone {zone:?}");
        }
        // Baseline flat stone marches at the normal 0.25 step.
        let mut g = sim();
        g.tick();
        assert_eq!(g.bot(0).unwrap().move_progress, 0.25);

        // --- No Blocker anchors on frictionless ice.
        let mut level = flat_level();
        level.zones.insert(level.pod_tile, ZoneKind::IceSlide);
        let mut g = GameSim::new(level);
        assert!(!g.assign_skill(0, SkillKind::Blocker));
        let mut g = sim();
        assert!(g.assign_skill(0, SkillKind::Blocker));

        // --- Anti-gravity lifts a +3 voxel cliff without a Climber.
        let mut level = flat_level();
        level.world.set_height(t21, 10);
        level.zones.insert(t21, ZoneKind::AntiGravity);
        let mut g = GameSim::new(level);
        g.tick();
        let bot = g.bot(0).unwrap();
        assert_eq!(bot.tile, t21);
        assert_eq!(bot.elev, 10);
        assert_eq!(bot.direction, EAST);
        // Control: without the zone the bot refuses the 3-voxel cliff.
        let mut level = flat_level();
        level.world.set_height(t21, 10);
        let mut g = GameSim::new(level);
        g.tick();
        assert_eq!(g.bot(0).unwrap().direction, NORTH);
        assert_eq!(g.bot(0).unwrap().elev, 7);

        // --- Anti-gravity protects a lethal 6-voxel drop.
        let mut level = flat_level();
        level.world.set_height(level.pod_tile, 13);
        level.zones.insert(t21, ZoneKind::AntiGravity);
        let mut g = GameSim::new(level);
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::Marching);
        assert_eq!(g.bot(0).unwrap().elev, 7);
        // Control: the same drop without the zone triggers Falling.
        let mut level = flat_level();
        level.world.set_height(level.pod_tile, 13);
        let mut g = GameSim::new(level);
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::Falling);

        // --- High gravity shrinks the safe envelope to 1 and voids floaters.
        let mut level = flat_level();
        level.world.set_height(level.pod_tile, 9);
        level.zones.insert(t21, ZoneKind::HighGravity);
        let mut g = GameSim::new(level);
        assert!(g.assign_skill(0, SkillKind::Floater));
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::Falling);
        g.tick();
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::Splatted);
        // Control: a plain floater glides over the same 2-voxel drop.
        let mut level = flat_level();
        level.world.set_height(level.pod_tile, 9);
        let mut g = GameSim::new(level);
        assert!(g.assign_skill(0, SkillKind::Floater));
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::Marching);

        // --- EMP stalls surface bots until a PowerRelay opens or a bridge insulates.
        let mut level = flat_level();
        level.zones.insert(t21, ZoneKind::EmpDeadZone);
        let mut g = GameSim::new(level);
        g.tick();
        assert_eq!(g.bot(0).unwrap().tile, t21);
        for _ in 0..8 {
            g.tick();
        }
        assert_eq!(g.bot(0).unwrap().tile, t21, "EMP stall must hold");
        // A PowerRelay plate earlier on the route neutralizes the zone.
        let mut level = flat_level();
        level.zones.insert(t22, ZoneKind::EmpDeadZone);
        level.gates.push(Gate {
            plate: t21,
            barrier: t22,
            kind: GateKind::PowerRelay,
            open: false,
        });
        let mut g = GameSim::new(level);
        for _ in 0..5 {
            g.tick();
        }
        assert!(g.level.gates[0].open);
        assert_eq!(g.bot(0).unwrap().tile, t22, "powered relay lets bots through");
        // A Builder bridge insulates the tile from the EMP field entirely.
        let mut level = flat_level();
        level.zones.insert(t21, ZoneKind::EmpDeadZone);
        level.world.overlay.insert(t21, Block::Bridge);
        let mut g = GameSim::new(level);
        assert!(!g.emp_active_at(t21));
        for _ in 0..5 {
            g.tick();
        }
        assert_eq!(g.bot(0).unwrap().tile, t22, "insulated bot marches through EMP");

        // --- Magnetic field steers a marching bot along the pull vector.
        let mut level = flat_level();
        level.zones.insert(t21, ZoneKind::MagneticField { pull_dir: NORTH });
        let mut g = GameSim::new(level);
        for _ in 0..5 {
            g.tick();
        }
        let bot = g.bot(0).unwrap();
        assert_eq!(bot.tile, tile(21, 21));
        assert_eq!(bot.direction, NORTH);

        // --- One-way energy shields pass forward entries and bounce reverse ones.
        let mut level = flat_level();
        level.zones.insert(t22, ZoneKind::EnergyShield { allow_dir: EAST });
        let mut g = GameSim::new(level);
        for _ in 0..9 {
            g.tick();
        }
        assert_eq!(g.bot(0).unwrap().tile, t23);
        // Reverse entry bounces the bot back in place.
        let mut level = flat_level();
        level.zones.insert(t22, ZoneKind::EnergyShield { allow_dir: EAST });
        let mut g = GameSim::new(level);
        {
            let bot = g.bots.get_mut(0).unwrap();
            bot.tile = t23;
            bot.prev_tile = t23;
            bot.direction = WEST;
            bot.elev = 7;
            bot.move_progress = 0.0;
        }
        g.tick();
        let bot = g.bot(0).unwrap();
        assert_eq!(bot.tile, t23, "shield must bounce reverse entries");
        assert_eq!(bot.direction, EAST);

        // --- All nine zone tooltips are strictly ASCII and non-empty.
        let kinds = [
            ZoneKind::IceSlide,
            ZoneKind::SpeedBoost,
            ZoneKind::SlowZone,
            ZoneKind::Wind { dir: EAST },
            ZoneKind::AntiGravity,
            ZoneKind::HighGravity,
            ZoneKind::EmpDeadZone,
            ZoneKind::MagneticField { pull_dir: EAST },
            ZoneKind::EnergyShield { allow_dir: EAST },
        ];
        let mut level = flat_level();
        for (i, kind) in kinds.iter().enumerate() {
            let t = tile(26 + i as u32, 20);
            level.zones.insert(t, *kind);
            level.revealed.insert(t);
        }
        let g = GameSim::new(level);
        for (i, kind) in kinds.iter().enumerate() {
            let text = inspect_tile_text(&g, tile(26 + i as u32, 20));
            assert!(text.is_ascii(), "zone {kind:?} tooltip not ASCII: {text}");
            assert!(!text.is_empty(), "zone {kind:?} tooltip empty");
        }
    }

    #[test]
    fn m148_boulder_fence_turret_and_sentinel_physics_and_counterplay() {
        let tile = |u: u32, v: u32| TileCoord::new(Face::PosY, u, v);
        let t21 = tile(21, 20);
        let t22 = tile(22, 20);
        let t23 = tile(23, 20);
        // Bot timeline on the flat route: arrives t21 at tick 1, t22 at tick 5,
        // t23 at tick 9 and the ship at tick 13.

        // --- Rolling boulder crushes a bot on its active lane tile.
        let mut level = flat_level();
        level.dynamics.boulders.push(BoulderLane {
            tiles: vec![t21, t22, t23],
            period: 16,
            offset: 15,
            disabled: false,
        });
        let mut g = GameSim::new(level);
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::LostToHazard, "boulder idx 1 sits on t21 at tick 1");

        // --- A Digger pit beneath the lane permanently disables the boulder.
        let mut level = flat_level();
        level.dynamics.boulders.push(BoulderLane {
            tiles: vec![tile(20, 20), t21, t22],
            period: 16,
            offset: 1,
            disabled: false,
        });
        let mut g = GameSim::new(level);
        assert!(g.assign_skill(0, SkillKind::Digger));
        assert!(g.level.dynamics.boulders[0].disabled, "Digger pit swallows the boulder lane");
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::Marching, "disabled boulder cannot crush");

        // --- A pre-existing tunnel swallows the boulder and emits Debris.
        let mut level = flat_level();
        level.dynamics.boulders.push(BoulderLane {
            tiles: vec![t21, t22, t23],
            period: 16,
            offset: 0,
            disabled: false,
        });
        level.world.underground.overrides.insert((t21, 1), UndergroundCell::Tunnel);
        let mut g = GameSim::new(level);
        g.tick();
        assert!(g.level.dynamics.boulders[0].disabled, "tunnel swallows the rolling boulder");
        assert!(g.level.voxel_events.iter().any(|e| e.tile == t21 && e.kind == VoxelEventKind::Debris));
        assert_eq!(g.bot(0).unwrap().state, BotState::Marching);

        // --- Arc fence kills on arrival while active, spares while inactive.
        let mut level = flat_level();
        level.dynamics.arc_fences.push(ArcFence { tile: t22, dir: EAST, period: 12, active_ticks: 3, offset: 7, disabled: false });
        let mut g = GameSim::new(level);
        for _ in 0..5 {
            g.tick();
        }
        assert_eq!(g.bot(0).unwrap().state, BotState::LostToHazard, "fence active at tick 5 arrival");

        let mut level = flat_level();
        level.dynamics.arc_fences.push(ArcFence { tile: t22, dir: EAST, period: 12, active_ticks: 3, offset: 0, disabled: false });
        let mut g = GameSim::new(level);
        for _ in 0..5 {
            g.tick();
        }
        assert_eq!(g.bot(0).unwrap().state, BotState::Marching, "fence inactive at tick 5 arrival");

        // --- Basher demolition disables the fence before the bot arrives.
        let mut level = flat_level();
        level.dynamics.arc_fences.push(ArcFence { tile: t22, dir: EAST, period: 12, active_ticks: 3, offset: 7, disabled: false });
        let mut g = GameSim::new(level);
        assert!(g.assign_skill(0, SkillKind::Basher));
        assert!(g.level.dynamics.arc_fences[0].disabled);
        for _ in 0..5 {
            g.tick();
        }
        assert_eq!(g.bot(0).unwrap().state, BotState::Marching);

        // --- An open PowerRelay gate neutralizes the active fence.
        let mut level = flat_level();
        level.dynamics.arc_fences.push(ArcFence { tile: t22, dir: EAST, period: 12, active_ticks: 3, offset: 7, disabled: false });
        level.gates.push(Gate { plate: t21, barrier: t22, kind: GateKind::PowerRelay, open: false });
        let mut g = GameSim::new(level);
        for _ in 0..5 {
            g.tick();
        }
        assert!(g.level.gates[0].open);
        assert_eq!(g.bot(0).unwrap().state, BotState::Marching, "open relay spares the fence tile");

        // --- Turret cycles Idle -> Locking -> Firing and incinerates on Firing.
        let turret = SentryTurret {
            pos: tile(21, 21),
            fire_dir: (0, -1),
            lane: vec![t21, tile(21, 19)],
            period: 18,
            offset: 15,
            destroyed: false,
        };
        assert_eq!(turret.phase(10), TurretPhase::Idle);
        assert_eq!(turret.phase(0), TurretPhase::Locking);
        assert_eq!(turret.phase(1), TurretPhase::Firing(0));
        assert_eq!(turret.lethal_tile(1), Some(t21));
        assert_eq!(turret.lethal_tile(5), None);
        let mut level = flat_level();
        level.dynamics.turrets.push(turret);
        let mut g = GameSim::new(level);
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::LostToHazard, "plasma bolt incinerates on arrival tick");

        // --- Bomber blast destroys the turret (perch adjacent to the blast).
        let mut level = flat_level();
        level.dynamics.turrets.push(SentryTurret {
            pos: tile(21, 21),
            fire_dir: (0, -1),
            lane: vec![t21, tile(21, 19)],
            period: 18,
            offset: 15,
            destroyed: false,
        });
        let mut g = GameSim::new(level);
        g.bots[0].bomb_ticks = Some(1);
        g.tick();
        assert!(g.level.dynamics.turrets[0].destroyed, "Bomber blast shatters the turret");
        assert_eq!(g.level.dynamics.turrets[0].lethal_tile(1), None);

        // --- Sentinel contact kills the marching bot on its tile.
        let mut level = flat_level();
        level.dynamics.sentinels.push(SentinelBot {
            patrol: vec![t21, t22, t23],
            index: 0,
            forward: true,
            step_counter: 0,
            alive: true,
        });
        let mut g = GameSim::new(level);
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::LostToHazard, "rogue sentinel occupies t21 at tick 1");

        // --- Sentinel patrols back-and-forth one tile every 4 ticks.
        let world = flat_level().world;
        let mut patrol = SentinelBot { patrol: vec![t21, t22, t23], index: 0, forward: true, step_counter: 0, alive: true };
        for _ in 0..4 {
            patrol.tick(&world);
        }
        assert_eq!((patrol.index, patrol.forward), (1, true));
        for _ in 0..4 {
            patrol.tick(&world);
        }
        assert_eq!((patrol.index, patrol.forward), (2, true));
        for _ in 0..4 {
            patrol.tick(&world);
        }
        assert_eq!((patrol.index, patrol.forward), (1, false), "bounces at the far endpoint");
        for _ in 0..4 {
            patrol.tick(&world);
        }
        assert_eq!((patrol.index, patrol.forward), (0, false), "reaches the near endpoint");
        for _ in 0..4 {
            patrol.tick(&world);
        }
        assert_eq!((patrol.index, patrol.forward), (1, true), "bounces off the near endpoint");

        // --- A Digger pit traps and eliminates the sentinel.
        let mut level = flat_level();
        level.dynamics.sentinels.push(SentinelBot {
            patrol: vec![t21, t22, t23],
            index: 0,
            forward: true,
            step_counter: 0,
            alive: true,
        });
        level.world.underground.overrides.insert((t21, 1), UndergroundCell::Tunnel);
        let mut g = GameSim::new(level);
        g.tick();
        assert!(!g.level.dynamics.sentinels[0].alive, "sentinel trapped in the Digger pit");
        assert_eq!(g.level.dynamics.sentinels[0].current_tile(), None);

        // --- All four dynamic tooltips are strictly ASCII and exact.
        let mut level = flat_level();
        level.dynamics.boulders.push(BoulderLane { tiles: vec![t21, t22, t23], period: 16, offset: 1, disabled: false });
        level.dynamics.arc_fences.push(ArcFence { tile: tile(22, 21), dir: EAST, period: 12, active_ticks: 3, offset: 0, disabled: false });
        level.dynamics.turrets.push(SentryTurret {
            pos: tile(22, 17),
            fire_dir: (0, 1),
            lane: vec![tile(22, 19), tile(22, 18)],
            period: 18,
            offset: 0,
            destroyed: false,
        });
        level.dynamics.sentinels.push(SentinelBot {
            patrol: vec![tile(20, 22), tile(21, 22), tile(22, 22)],
            index: 0,
            forward: true,
            step_counter: 0,
            alive: true,
        });
        for t in [t21, tile(22, 21), tile(22, 19), tile(21, 22)] {
            level.revealed.insert(t);
        }
        let g = GameSim::new(level);
        assert_eq!(inspect_tile_text(&g, t21), "ROLLING BOULDER LANE [DIG PIT OR BOMB]");
        assert_eq!(inspect_tile_text(&g, tile(22, 21)), "ELECTRIC ARC FENCE [TIMED / BASH]");
        assert_eq!(inspect_tile_text(&g, tile(22, 19)), "PLASMA SENTRY TURRET [TELEGRAPHED LASER]");
        assert_eq!(inspect_tile_text(&g, tile(21, 22)), "ROGUE SENTINEL PATROL [PIT OR BOMB]");
        for t in [t21, tile(22, 21), tile(22, 19), tile(21, 22)] {
            assert!(inspect_tile_text(&g, t).is_ascii(), "dynamic tooltip not ASCII at {t:?}");
        }
    }

    #[test]
    fn m149_meteors_whirlwinds_lightning_satellites_jumppads_and_shuttles() {
        let tile = |u: u32, v: u32| TileCoord::new(Face::PosY, u, v);
        let t21 = tile(21, 20);
        let t22 = tile(22, 20);
        let t23 = tile(23, 20);
        // Bot timeline on the flat route: arrives t21 at tick 1, t22 at tick 5,
        // t23 at tick 9 and the ship at tick 13 (one tile every 4 ticks).

        // --- Meteor telegraphs, then kills the bot standing on the impact tile.
        let meteor = MeteorStrike { tile: t22, period: 40, offset: 34, cratered: false };
        assert_eq!(meteor.phase(30), MeteorPhase::Dormant);
        assert_eq!(meteor.phase(37), MeteorPhase::Telegraph(0), "first telegraph tick");
        assert_eq!(meteor.phase(44), MeteorPhase::Telegraph(7), "last telegraph tick");
        assert_eq!(meteor.phase(5), MeteorPhase::Impact, "(5 + 34) % 40 == 39 == period - 1");
        let mut level = flat_level();
        level.dynamics.meteors.push(meteor);
        let mut g = GameSim::new(level);
        for _ in 0..5 {
            g.tick();
        }
        assert_eq!(g.bot(0).unwrap().state, BotState::LostToHazard, "meteor impact incinerates the bot on t22 at tick 5");
        assert!(g.level.dynamics.meteors[0].cratered);
        assert_eq!(g.level.world.height(t22), 6, "first impact carves a one-voxel crater");
        assert_eq!(g.level.world.surface_block(t22), Block::CrackedRock);
        assert!(g.level.voxel_events.iter().any(|e| e.tile == t22 && e.kind == VoxelEventKind::Blast));

        // --- Whirlwind tosses a marching bot on its current tile...
        let mut level = flat_level();
        level.dynamics.whirlwinds.push(Whirlwind { patrol: vec![t21, t22, t23], index: 0, forward: true, step_counter: 0 });
        let mut g = GameSim::new(level);
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::LostToHazard, "whirlwind sits on t21 at tick 1");

        // --- ...but a Floater rides the updraft safely.
        let mut level = flat_level();
        level.dynamics.whirlwinds.push(Whirlwind { patrol: vec![t21, t22, t23], index: 0, forward: true, step_counter: 0 });
        let mut g = GameSim::new(level);
        assert!(g.assign_skill(0, SkillKind::Floater));
        g.tick();
        assert_ne!(g.bot(0).unwrap().state, BotState::LostToHazard, "Floater survives the vortex");

        // --- Whirlwind patrols one tile every 3 ticks, bouncing at endpoints.
        let mut ww = Whirlwind { patrol: vec![t21, t22, t23], index: 0, forward: true, step_counter: 0 };
        for _ in 0..3 {
            ww.tick();
        }
        assert_eq!((ww.index, ww.forward), (1, true));
        for _ in 0..3 {
            ww.tick();
        }
        assert_eq!((ww.index, ww.forward), (2, true));
        for _ in 0..3 {
            ww.tick();
        }
        assert_eq!((ww.index, ww.forward), (1, false), "bounces at the far endpoint");
        for _ in 0..3 {
            ww.tick();
        }
        assert_eq!((ww.index, ww.forward), (0, false));
        for _ in 0..3 {
            ww.tick();
        }
        assert_eq!((ww.index, ww.forward), (1, true), "bounces off the near endpoint");

        // --- Lightning cycles Calm -> Charging -> Strike and kills on Strike.
        let node = LightningNode { tile: t22, period: 24, offset: 17 };
        assert_eq!(node.phase(0), LightningPhase::Calm);
        assert_eq!(node.phase(1), LightningPhase::Charging, "4-tick static telegraph begins");
        assert_eq!(node.phase(4), LightningPhase::Charging);
        assert_eq!(node.phase(5), LightningPhase::Strike, "(5 + 17) % 24 == 22 >= period - 2");
        assert_eq!(node.phase(6), LightningPhase::Strike);
        let mut level = flat_level();
        level.dynamics.lightning.push(node);
        let mut g = GameSim::new(level);
        for _ in 0..5 {
            g.tick();
        }
        assert_eq!(g.bot(0).unwrap().state, BotState::LostToHazard, "bolt strikes t22 as the bot arrives at tick 5");

        // --- Underground bots (depth == 1) are safely shielded from the bolt.
        let mut level = flat_level();
        level.dynamics.lightning.push(LightningNode { tile: t22, period: 24, offset: 17 });
        let mut g = GameSim::new(level);
        for _ in 0..4 {
            g.tick();
        }
        g.bots[0].depth = 1;
        g.bots[0].tile = t22;
        g.bots[0].elev = g.level.world.height(t22);
        g.bots[0].move_progress = 0.0;
        g.tick();
        assert_ne!(g.bot(0).unwrap().state, BotState::LostToHazard, "depth-1 bot shrugs off the surface bolt");

        // --- Satellite transitions Orbiting -> Reentry -> Impact -> Wreckage.
        let sat = SatelliteCrash { target: t22, impact_tick: 40, crashed: false };
        assert_eq!(sat.phase(0), SatellitePhase::Orbiting);
        assert_eq!(sat.phase(23), SatellitePhase::Orbiting, "17 ticks out: still in orbit");
        assert_eq!(sat.phase(24), SatellitePhase::Reentry(0), "16 ticks out: reentry streak begins");
        assert_eq!(sat.phase(39), SatellitePhase::Reentry(15));
        assert_eq!(sat.phase(40), SatellitePhase::Impact);
        let mut crashed = sat;
        crashed.crashed = true;
        assert_eq!(crashed.phase(41), SatellitePhase::Wreckage);

        // --- Satellite impact kills the bot on the target tile and leaves wreckage.
        let mut level = flat_level();
        level.dynamics.satellites.push(SatelliteCrash { target: t22, impact_tick: 5, crashed: false });
        let mut g = GameSim::new(level);
        for _ in 0..5 {
            g.tick();
        }
        assert_eq!(g.bot(0).unwrap().state, BotState::LostToHazard, "satellite blast hits t22 at tick 5");
        assert!(g.level.dynamics.satellites[0].crashed);
        assert_eq!(g.level.world.surface_block(t22), Block::CrackedRock, "smoking hull wreckage marks the crater");
        assert!(g.level.voxel_events.iter().any(|e| e.tile == t22 && e.kind == VoxelEventKind::Blast));

        // --- Jump pad vaults a marching bot 2 tiles forward with a safe landing.
        let mut level = flat_level();
        level.dynamics.jump_pads.push(JumpPad { tile: t21, dir: EAST, dist: 2 });
        let mut g = GameSim::new(level);
        g.tick();
        let bot = g.bot(0).unwrap();
        assert_eq!(bot.tile, t23, "vaulted t21 -> t22 -> t23 in a single tick");
        assert_eq!(bot.elev, 7, "flat safe landing");
        assert_eq!(bot.state, BotState::Marching, "no fall damage from the vault");

        // --- Hover shuttle glides back and forth along its lane.
        let mut shuttle = HoverShuttle { lane: vec![t21, t22, t23], index: 0, forward: true, step_counter: 0 };
        assert_eq!(shuttle.current_tile(), Some(t21));
        for _ in 0..3 {
            shuttle.tick();
        }
        assert_eq!(shuttle.current_tile(), Some(t22));
        for _ in 0..3 {
            shuttle.tick();
        }
        assert_eq!(shuttle.current_tile(), Some(t23));
        for _ in 0..3 {
            shuttle.tick();
        }
        assert_eq!((shuttle.index, shuttle.forward), (1, false), "bounces at the far endpoint and steps back");
        for _ in 0..3 {
            shuttle.tick();
        }
        assert_eq!(shuttle.current_tile(), Some(t21), "glides back toward the near endpoint");

        // --- All six M149 hover tooltips are strictly ASCII and exact.
        let mut level = flat_level();
        level.dynamics.meteors.push(MeteorStrike { tile: t21, period: 40, offset: 0, cratered: false });
        level.dynamics.whirlwinds.push(Whirlwind { patrol: vec![t22, t23], index: 0, forward: true, step_counter: 0 });
        level.dynamics.lightning.push(LightningNode { tile: tile(21, 21), period: 24, offset: 0 });
        level.dynamics.satellites.push(SatelliteCrash { target: tile(22, 21), impact_tick: 999, crashed: false });
        level.dynamics.jump_pads.push(JumpPad { tile: tile(23, 21), dir: EAST, dist: 2 });
        level.dynamics.shuttles.push(HoverShuttle { lane: vec![tile(21, 22), tile(22, 22)], index: 0, forward: true, step_counter: 0 });
        for t in [t21, t22, tile(21, 21), tile(22, 21), tile(23, 21), tile(21, 22)] {
            level.revealed.insert(t);
        }
        let g = GameSim::new(level);
        assert_eq!(inspect_tile_text(&g, t21), "METEOR IMPACT ZONE [TELEGRAPHED CRATER]");
        assert_eq!(inspect_tile_text(&g, t22), "WHIRLWIND VORTEX [FLOATER SAFE]");
        assert_eq!(inspect_tile_text(&g, tile(21, 21)), "LIGHTNING STORM NODE [UNDERGROUND SAFE]");
        assert_eq!(inspect_tile_text(&g, tile(22, 21)), "ORBITAL SATELLITE CRASH ZONE");
        assert_eq!(inspect_tile_text(&g, tile(23, 21)), "MAGNETIC JUMP PAD [VAULTS FORWARD]");
        assert_eq!(inspect_tile_text(&g, tile(21, 22)), "HOVER SHUTTLE LANE");
        for t in [t21, t22, tile(21, 21), tile(22, 21), tile(23, 21), tile(21, 22)] {
            assert!(inspect_tile_text(&g, t).is_ascii(), "M149 tooltip not ASCII at {t:?}");
        }
    }

    #[test]
    fn flat_up_one_and_cliff_rules() {
        let ledge = TileCoord::new(Face::PosY, 21, 20);
        let mut level = flat_level();
        level.world.set_height(ledge, 8);
        let mut g = GameSim::new(level);
        g.tick();
        assert_eq!(g.bot(0).unwrap().direction, NORTH);
        assert_eq!(g.bot(0).unwrap().elev, 7);

        let mut level = flat_level();
        level.world.set_height(ledge, 9);
        let mut g = GameSim::new(level);
        g.tick();
        assert_eq!(g.bot(0).unwrap().direction, NORTH);
        assert_eq!(g.bot(0).unwrap().elev, 7);

        let mut level = flat_level();
        level.world.set_height(ledge, 9);
        let mut g = GameSim::new(level);
        assert!(g.assign_skill(0, SkillKind::Climber));
        g.tick();
        assert_eq!(g.bot(0).unwrap().elev, 9);

        let mut level = flat_level();
        level.world.set_height(ledge, 9);
        let mut g = GameSim::new(level);
        g.bots.push(Bot::new(1, g.level.pod_tile, EAST, 7));
        assert!(g.assign_skill(0, SkillKind::Basher));
        g.tick();
        assert_eq!(g.level.world.height(ledge), 7);
        assert!(g.bots.iter().all(|bot| bot.tile == ledge && bot.elev == 7));
    }

    #[test]
    fn drops_splat_and_floater_survives() {
        let mut level = flat_level();
        for tile in &level.route {
            level.world.set_height(*tile, 9);
        }
        level.world.set_height(level.pod_tile, 12);
        level.world.set_height(TileCoord::new(Face::PosY, 21, 20), 6);
        let mut g = GameSim::new(level);
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::Falling);
        for _ in 0..6 {
            g.tick();
        }
        assert_eq!(g.bot(0).unwrap().state, BotState::Splatted);
        let mut level = flat_level();
        for tile in &level.route {
            level.world.set_height(*tile, 9);
        }
        level.world.set_height(level.pod_tile, 12);
        level.world.set_height(TileCoord::new(Face::PosY, 21, 20), 6);
        let mut g = GameSim::new(level);
        assert!(g.assign_skill(0, SkillKind::Floater));
        g.tick();
        assert!(g.bot(0).unwrap().alive());
    }

    #[test]
    fn water_lava_and_periodic_traps_are_lethal() {
        for block in [Block::Water, Block::Lava] {
            let mut level = flat_level();
            let tile = TileCoord::new(Face::PosY, 21, 20);
            if block == Block::Water {
                level.world.set_height(tile, 4);
            } else {
                level.world.overlay.insert(tile, Block::Lava);
            }
            let mut g = GameSim::new(level);
            g.tick();
            assert_eq!(g.bot(0).unwrap().state, BotState::LostToHazard);
        }
        let mut level = flat_level();
        let tile = TileCoord::new(Face::PosY, 21, 20);
        level.traps.insert(tile, Trap { hazard: Hazard::Spike, period: 4, active_ticks: 1, offset: 3 });
        let mut g = GameSim::new(level);
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::LostToHazard);
    }

    #[test]
    fn blocker_redirects_and_cycles() {
        let mut g = sim();
        assert!(g.assign_skill(0, SkillKind::Blocker));
        assert!(g.set_blocker_redirect(0, Redirect::Right));
        assert!(!g.set_blocker_redirect(1, Redirect::Left));
        assert_eq!(Redirect::Right.apply(EAST), SOUTH);
        assert_eq!(Redirect::Left.apply(EAST), NORTH);
        assert_eq!(Redirect::Reverse.apply(EAST), WEST);
        assert_eq!(Redirect::Left.next(), Redirect::Right);
    }

    #[test]
    fn builder_bridges_liquids_and_permanently_reinforces_fragile() {
        for (block, height) in [(Block::Water, 4), (Block::Lava, 7), (Block::Fragile, 7)] {
            let mut level = flat_level();
            let target = TileCoord::new(Face::PosY, 21, 20);
            level.world.set_height(target, height);
            level.world.overlay.insert(target, block);
            level.fragile_uses.insert(target, 1);
            let mut g = GameSim::new(level);
            assert!(g.assign_skill(0, SkillKind::Builder));
            assert_eq!(g.level.world.surface_block(target), Block::Bridge);
            assert_eq!(g.level.world.height(target), 7);
            assert!(!g.level.fragile_uses.contains_key(&target));
            assert!(g.level.voxel_events.iter().any(|event| event.tile == target
                && event.kind == VoxelEventKind::Build));
        }
    }

    #[test]
    fn fragile_collapses_after_two_crossings_without_killing_crossers() {
        let mut level = flat_level();
        let target = TileCoord::new(Face::PosY, 21, 20);
        level.world.overlay.insert(target, Block::Fragile);
        let mut g = GameSim::new(level);
        g.bots.push(Bot::new(1, g.level.pod_tile, EAST, 7));
        g.tick();
        assert!(!g.level.fragile_uses.contains_key(&target));
        assert_eq!(g.level.world.surface_block(target), Block::Water);
        assert!(g.level.world.height(target) < crate::voxel::SEA_LEVEL);
        assert!(g.bots.iter().all(|bot| bot.alive()));
        assert!(g.level.voxel_events.iter().any(|event| event.tile == target
            && event.kind == VoxelEventKind::Collapse));

        g.bots.push(Bot::new(2, g.level.pod_tile, EAST, 7));
        g.tick();
        assert_eq!(g.bot(2).unwrap().state, BotState::LostToHazard);
    }

    #[test]
    fn basher_and_bomber_clear_cracked_rock_and_emit_events() {
        let mut level = flat_level();
        let target = TileCoord::new(Face::PosY, 21, 20);
        level.world.set_height(target, 10);
        level.world.overlay.insert(target, Block::CrackedRock);
        let mut g = GameSim::new(level);
        assert!(g.assign_skill(0, SkillKind::Basher));
        assert_ne!(g.level.world.surface_block(target), Block::CrackedRock);
        assert!(g.level.voxel_events.iter().any(|event| event.tile == target
            && event.kind == VoxelEventKind::Debris));

        let mut level = flat_level();
        level.world.overlay.insert(target, Block::CrackedRock);
        level.world.overlay.insert(TileCoord::new(Face::PosY, 19, 20), Block::Fragile);
        let mut g = GameSim::new(level);
        g.bots[0].bomb_ticks = Some(1);
        g.tick();
        assert_ne!(g.level.world.surface_block(target), Block::CrackedRock);
        assert_ne!(g.level.world.surface_block(TileCoord::new(Face::PosY, 19, 20)), Block::Fragile);
        assert!(g.level.voxel_events.iter().any(|event| event.kind == VoxelEventKind::Blast));
    }

    #[test]
    fn builder_basher_and_digger_mutate_world() {
        let mut g = sim();
        let a = TileCoord::new(Face::PosY, 21, 20);
        g.level.world.set_height(a, 4);
        assert!(g.assign_skill(0, SkillKind::Builder));
        assert!(build_forward(&mut g.level.world, g.level.pod_tile, EAST) >= 1);
        assert_eq!(g.level.world.surface_block(a), Block::Stone);
        let wall = TileCoord::new(Face::PosY, 21, 20);
        g.level.world.set_height(wall, 10);
        assert!(bash_forward(&mut g.level.world, g.level.pod_tile, EAST) >= 1);
        assert!(g.assign_skill(0, SkillKind::Digger));
        assert!(dig_down(&mut g.level.world, a, 1));
        assert!(matches!(g.level.world.underground_cell(a, 1), UndergroundCell::Tunnel));
    }

    #[test]
    fn miner_carves_three_diagonal_tunnel_cells() {
        let mut g = sim();
        assert!(g.assign_skill(0, SkillKind::Miner));
        assert_eq!(g.level.charges(SkillKind::Miner), 4);
        assert_eq!(g.bot(0).unwrap().depth, 1);
        assert_eq!(g.bot(0).unwrap().miner_steps, 2);
        let mut current = g.level.pod_tile;
        for depth in 1..=3 {
            current = step_tile_with_dir(current, EAST.0, EAST.1).0;
            assert_eq!(g.level.world.underground_cell(current, depth), UndergroundCell::Tunnel);
            assert!(g.level.tunnel_tiles.contains(&current));
        }
    }

    #[test]
    fn gate_plate_opens_barrier_for_bot() {
        let mut level = flat_level();
        level.gates.push(Gate {
            plate: TileCoord::new(Face::PosY, 21, 20),
            barrier: TileCoord::new(Face::PosY, 22, 20),
            kind: GateKind::Barrier,
            open: false,
        });
        let mut g = GameSim::new(level);
        g.bots[0].tile = g.level.gates[0].plate;
        g.bots[0].prev_tile = g.bots[0].tile;
        g.tick();
        assert_eq!(g.bot(0).unwrap().tile, g.level.gates[0].plate);
        assert_eq!(g.bot(0).unwrap().direction, WEST);
        assert!(!g.level.gates[0].open);

        g.bots[0].tile = g.level.pod_tile;
        g.bots[0].prev_tile = g.bots[0].tile;
        g.bots[0].direction = EAST;
        g.tick();
        assert_eq!(g.bot(0).unwrap().tile, g.level.gates[0].plate);
        assert!(g.level.gates[0].open);
        for _ in 0..5 { g.tick(); }
        assert_eq!(g.bot(0).unwrap().tile, g.level.gates[0].barrier);
    }

    #[test]
    fn geyser_reverses_surface_bots_but_floaters_pass() {
        let mut level = flat_level();
        let tile = TileCoord::new(Face::PosY, 21, 20);
        level.traps.insert(tile, Trap { hazard: Hazard::Geyser, period: 4, active_ticks: 1, offset: 3 });
        let mut g = GameSim::new(level.clone());
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::Marching);
        assert_eq!(g.bot(0).unwrap().direction, WEST);

        let mut g = GameSim::new(level);
        assert!(g.assign_skill(0, SkillKind::Floater));
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::Marching);
        assert_eq!(g.bot(0).unwrap().direction, EAST);
    }

    #[test]
    fn tesla_pylons_are_destroyed_by_blasts_and_excavation() {
        for skill in [SkillKind::Digger, SkillKind::Basher] {
            let mut level = flat_level();
            let pylon = if skill == SkillKind::Digger { level.pod_tile } else { level.route[1] };
            level.traps.insert(pylon, Trap { hazard: Hazard::TeslaPylon, period: 4, active_ticks: 1, offset: 3 });
            let mut g = GameSim::new(level);
            assert!(g.assign_skill(0, skill));
            assert!(!g.level.traps.contains_key(&pylon));
            assert!(g.level.voxel_events.iter().any(|event| event.tile == pylon
                && event.kind == VoxelEventKind::Debris));
        }

        let mut level = flat_level();
        let pylon = TileCoord::new(Face::PosY, 21, 20);
        level.traps.insert(pylon, Trap { hazard: Hazard::TeslaPylon, period: 4, active_ticks: 1, offset: 3 });
        let mut g = GameSim::new(level);
        g.bots[0].bomb_ticks = Some(1);
        g.tick();
        assert!(!g.level.traps.contains_key(&pylon));
        assert!(g.level.voxel_events.iter().any(|event| event.tile == pylon
            && event.kind == VoxelEventKind::Blast));
    }

    #[test]
    fn tesla_and_crusher_are_lethal_only_on_active_surface_tiles() {
        for hazard in [Hazard::TeslaPylon, Hazard::Crusher] {
            let mut level = flat_level();
            let tile = TileCoord::new(Face::PosY, 21, 20);
            level.traps.insert(tile, Trap { hazard, period: 4, active_ticks: 1, offset: 3 });
            let mut g = GameSim::new(level);
            g.tick();
            assert_eq!(g.bot(0).unwrap().state, BotState::LostToHazard);

            let mut level = flat_level();
            level.traps.insert(tile, Trap { hazard, period: 4, active_ticks: 1, offset: 3 });
            let mut g = GameSim::new(level);
            g.bots[0].depth = 1;
            assert!(g.assign_skill(0, SkillKind::Digger));
            g.tick();
            assert_eq!(g.bot(0).unwrap().state, BotState::Marching);
        }
    }

    #[test]
    fn raise_bridge_plate_builds_bridge_and_emits_build_event() {
        let mut level = flat_level();
        let plate = TileCoord::new(Face::PosY, 21, 20);
        let barrier = TileCoord::new(Face::PosY, 22, 20);
        level.world.set_height(plate, 3);
        level.world.set_height(barrier, 4);
        level.world.overlay.insert(barrier, Block::Water);
        level.gates.push(Gate { plate, barrier, kind: GateKind::RaiseBridge, open: false });
        let mut g = GameSim::new(level);
        g.tick();
        assert!(g.level.gates[0].open);
        assert_eq!(g.level.world.height(barrier), crate::voxel::SEA_LEVEL + 1);
        assert_eq!(g.level.world.surface_block(barrier), Block::Bridge);
        assert!(g.level.revealed.contains(&barrier));
        assert!(g.level.voxel_events.iter().any(|event| event.tile == barrier
            && event.kind == VoxelEventKind::Build && event.tick == g.tick));
    }

    #[test]
    fn timeout_and_impossible_quota_lose() {
        let mut level = flat_level();
        level.time_limit_ticks = 1;
        let mut g = GameSim::new(level);
        g.tick();
        assert_eq!(g.status, GameStatus::Lost);
        let mut level = flat_level();
        level.quota = 20;
        let mut g = GameSim::new(level);
        g.tick();
        assert_eq!(g.status, GameStatus::Running);
    }

    #[test]
    fn scanner_reports_cardinal_bearing_and_warmth() {
        let g = sim();
        let ping = g.scan();
        assert!(ping.warm);
        assert_eq!(ping.bearing, Some(EAST));
        assert_eq!(ping.distance_tiles, 4);
    }

    #[test]
    fn seam_motion_uses_sphere_stepping() {
        let mut level = flat_level();
        let pod = TileCoord::new(Face::PosY, 63, 20);
        level.pod_tile = pod;
        level.world.set_height(pod, 7);
        let next = step_tile_with_dir(pod, EAST.0, EAST.1).0;
        level.world.set_height(next, 7);
        let mut g = GameSim::new(level);
        g.tick();
        assert_ne!(g.bot(0).unwrap().tile, pod);
    }

    #[test]
    fn blocker_redirects_approaching_bot() {
        let mut g = sim();
        g.bots.push(Bot::new(1, TileCoord::new(Face::PosY, 21, 20), EAST, 7));
        assert!(g.assign_skill(1, SkillKind::Blocker));
        assert!(g.set_blocker_redirect(1, Redirect::Reverse));
        g.tick();
        assert_eq!(g.bot(0).unwrap().tile, g.level.pod_tile);
        assert_eq!(g.bot(0).unwrap().direction, WEST);
    }

    #[test]
    fn inactive_trap_and_charge_limits() {
        let mut level = flat_level();
        level.traps.insert(
            TileCoord::new(Face::PosY, 21, 20),
            Trap { hazard: Hazard::Spike, period: 4, active_ticks: 1, offset: 0 },
        );
        level.skill_charges.insert(SkillKind::Floater, 0);
        let mut g = GameSim::new(level);
        assert!(!g.assign_skill(0, SkillKind::Floater));
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::Marching);
    }

    #[test]
    fn interpolation_safe_landing_and_underground_travel() {
        let mut g = sim();
        g.tick();
        g.tick();
        assert_eq!(g.bot(0).unwrap().move_progress, 0.5);
        assert_eq!(g.bot(0).unwrap().tile, TileCoord::new(Face::PosY, 21, 20));

        let mut level = flat_level();
        level.world.set_height(level.pod_tile, 10);
        level.world.set_height(TileCoord::new(Face::PosY, 21, 20), 7);
        let mut g = GameSim::new(level);
        g.tick();
        for _ in 0..3 {
            g.tick();
        }
        assert_eq!(g.bot(0).unwrap().state, BotState::Marching);

        for skill in [SkillKind::Digger, SkillKind::Basher] {
            let mut g = sim();
            g.bots[0].depth = 1;
            assert!(g.assign_skill(0, skill));
            let next = TileCoord::new(Face::PosY, 21, 20);
            g.tick();
            assert_eq!(g.bot(0).unwrap().tile, next);
            let expected_depth = if skill == SkillKind::Digger { 2 } else { 1 };
            assert_eq!(g.bot(0).unwrap().depth, expected_depth);
            assert_eq!(g.level.world.underground_cell(next, expected_depth), UndergroundCell::Tunnel);
        }
    }

    #[test]
    fn ping_consumes_charge_and_scans_off_route() {
        let mut g = sim();
        let off_route = TileCoord::new(Face::PosY, 20, 21);
        assert_eq!(g.scan_from(off_route).distance_tiles, 5);
        assert!(g.ping().is_some());
        assert_eq!(g.level.scanner_charges, 4);
        g.level.scanner_charges = 0;
        assert!(g.ping().is_none());
    }

    #[test]
    fn bomber_counts_down_carves_and_clears_blast_tiles() {
        let mut level = flat_level();
        level.drop_count = 1;
        let center = level.pod_tile;
        let mut affected = vec![center];
        for dir in CARDINALS {
            affected.push(step_tile_with_dir(center, dir.0, dir.1).0);
        }
        for tile in &affected {
            level.world.set_height(*tile, 10);
            level.traps.insert(*tile, Trap { hazard: Hazard::Spike, period: 4, active_ticks: 1, offset: 0 });
        }
        let mut g = GameSim::new(level);
        g.bots.push(Bot::new(1, affected[1], EAST, 7));
        assert!(g.assign_skill(0, SkillKind::Blocker));
        assert!(g.assign_skill(0, SkillKind::Bomber));
        assert!(g.assign_skill(1, SkillKind::Blocker));
        for _ in 0..11 {
            g.tick();
        }
        assert_eq!(g.bot(0).unwrap().bomb_ticks, Some(1));
        g.tick();
        assert_eq!(g.bot(0).unwrap().state, BotState::Splatted);
        assert!(affected.iter().all(|tile| g.level.world.height(*tile) == 7));
        assert!(g.level.traps.is_empty());
        assert!(!g.bot(1).unwrap().skills.contains(&SkillKind::Blocker));
        assert!(matches!(g.level.world.underground_cell(center, 1), UndergroundCell::Tunnel));
    }

    #[test]
    fn teleporters_warp_reveal_and_do_not_chain_within_a_tick() {
        let mut level = flat_level();
        level.drop_count = 1;
        let entry = TileCoord::new(Face::PosY, 21, 20);
        let exit = TileCoord::new(Face::PosY, 30, 30);
        let chained = TileCoord::new(Face::PosY, 33, 33);
        level.teleporters = vec![(entry, exit), (exit, chained)];
        let mut g = GameSim::new(level);
        assert!(!g.level.revealed.contains(&exit));
        g.tick();
        assert_eq!(g.bot(0).unwrap().tile, exit);
        assert_eq!(g.bot(0).unwrap().prev_tile, exit);
        assert!(g.level.revealed.contains(&exit));
        assert_ne!(g.bot(0).unwrap().tile, chained);
        for _ in 0..4 {
            g.tick();
        }
        assert_eq!(g.bot(0).unwrap().tile, TileCoord::new(Face::PosY, 31, 30));
    }

    #[test]
    fn frozen_alpine_snow_and_ice_use_double_movement_steps() {
        for block in [Block::Ice, Block::Snow] {
            let mut level = flat_level();
            let next = TileCoord::new(Face::PosY, 21, 20);
            level.world.overlay.insert(next, block);
            let mut g = GameSim::new(level);
            g.tick();
            assert_eq!(g.bot(0).unwrap().move_progress, 0.50);
        }
    }

    #[test]
    fn trap_states_and_victory_star_thresholds() {
        let trap = Trap { hazard: Hazard::Spike, period: 4, active_ticks: 1, offset: 0 };
        assert_eq!(trap.state(0), TrapState::Active);
        assert_eq!(trap.state(1), TrapState::Safe);
        assert_eq!(trap.state(3), TrapState::Warning);

        let mut g = sim();
        g.saved = 1;
        g.tick = 150;
        assert_eq!(g.victory_stars(), 1);
        g.tick = 100;
        assert_eq!(g.victory_stars(), 2);
        g.saved = 5;
        g.tick = 90;
        assert_eq!(g.victory_stars(), 3);
    }

    #[test]
    fn difficulty_scales_monotonically_from_planet_1_to_10() {
        let ranks = ["EASY", "EASY+", "MEDIUM", "MEDIUM", "HARD", "HARD", "HARD", "EXPERT", "EXPERT", "EXPERT"];
        for (index, expected) in ranks.into_iter().enumerate() {
            assert_eq!(Level::difficulty(index as u32 + 1), expected);
        }
    }

    #[test]
    fn repeated_ticks_are_deterministic() {
        let level = flat_level();
        let mut a = GameSim::new(level.clone());
        let mut b = GameSim::new(level);
        for _ in 0..12 {
            a.tick();
            b.tick();
        }
        assert_eq!(a.tick, b.tick);
        assert_eq!(a.bots, b.bots);
        assert_eq!(a.saved, b.saved);
        assert_eq!(a.status, b.status);
    }

    #[test]
    fn inspect_tile_text_is_ascii_and_covers_every_setpiece() {
        let mut level = flat_level();
        level.ship_tile = TileCoord::new(Face::PosY, 23, 21);
        let cracked = TileCoord::new(Face::PosY, 21, 20);
        level.world.overlay.insert(cracked, Block::CrackedRock);
        let fragile = TileCoord::new(Face::PosY, 22, 20);
        level.world.overlay.insert(fragile, Block::Fragile);
        level.fragile_uses.insert(fragile, 1);
        let bridge = TileCoord::new(Face::PosY, 23, 20);
        level.world.overlay.insert(bridge, Block::Bridge);
        let geyser = TileCoord::new(Face::PosY, 24, 20);
        level.traps.insert(geyser, Trap { hazard: Hazard::Geyser, period: 4, active_ticks: 1, offset: 0 });
        let pylon = TileCoord::new(Face::PosY, 20, 21);
        level.traps.insert(pylon, Trap { hazard: Hazard::TeslaPylon, period: 4, active_ticks: 1, offset: 0 });
        let crusher = TileCoord::new(Face::PosY, 20, 22);
        level.traps.insert(crusher, Trap { hazard: Hazard::Crusher, period: 4, active_ticks: 1, offset: 0 });
        let vent = TileCoord::new(Face::PosY, 21, 21);
        level.traps.insert(vent, Trap { hazard: Hazard::Vent, period: 8, active_ticks: 1, offset: 0 });
        level.gates.push(Gate { plate: TileCoord::new(Face::PosY, 22, 21), barrier: TileCoord::new(Face::PosY, 22, 22), kind: GateKind::RaiseBridge, open: false });
        level.gates.push(Gate { plate: TileCoord::new(Face::PosY, 20, 23), barrier: TileCoord::new(Face::PosY, 20, 24), kind: GateKind::Barrier, open: false });
        let sim = GameSim::new(level);

        assert_eq!(inspect_tile_text(&sim, sim.level.pod_tile), "DROP POD");
        assert_eq!(inspect_tile_text(&sim, sim.level.ship_tile), "RESCUE SHIP");
        assert_eq!(inspect_tile_text(&sim, cracked), "CRACKED ROCK: Bash / Bomb / Mine");
        assert_eq!(inspect_tile_text(&sim, fragile), "FRAGILE (1/2 left): Reinforce with Builder");
        assert_eq!(inspect_tile_text(&sim, bridge), "BRIDGE DECK: Safe crossing");
        assert_eq!(inspect_tile_text(&sim, geyser), "GEYSER VENT: Floater glides; others reverse");
        assert_eq!(inspect_tile_text(&sim, pylon), "TESLA PYLON: Destroy with Bomber / Digger");
        assert_eq!(inspect_tile_text(&sim, crusher), "CRUSHER PISTON: Time pass or tunnel under");
        assert_eq!(inspect_tile_text(&sim, vent), "PERIODIC TRAP: Time pass or reroute");
        assert_eq!(inspect_tile_text(&sim, TileCoord::new(Face::PosY, 22, 21)), "BRIDGE PLATE: Raises bridge");
        assert_eq!(inspect_tile_text(&sim, TileCoord::new(Face::PosY, 20, 23)), "GATE PLATE: Opens barrier");
        assert_eq!(inspect_tile_text(&sim, TileCoord::new(Face::PosY, 40, 40)), "");

        let mut fresh = flat_level();
        fresh.world.overlay.insert(TileCoord::new(Face::PosY, 21, 20), Block::Fragile);
        let sim = GameSim::new(fresh);
        assert_eq!(inspect_tile_text(&sim, TileCoord::new(Face::PosY, 21, 20)), "FRAGILE (2/2 left): Reinforce with Builder");
        assert!(inspect_tile_text(&sim, sim.level.pod_tile).is_ascii());
    }

    #[test]
    fn obsidian_is_unbashable_and_shared_mine_shafts_carry_whole_squad() {
        let mut level = flat_level();
        level.quota = 2;
        level.drop_count = 4;
        level.time_limit_ticks = 400;
        // A two-tile Obsidian ridge blocks the surface corridor at u=21..22.
        for u in [21, 22] {
            let tile = TileCoord::new(Face::PosY, u, 20);
            level.world.set_height(tile, 14);
            level.world.overlay.insert(tile, Block::Obsidian);
        }
        // bash_forward stops dead at the unbashable ridge and leaves it intact.
        let mut world = level.world.clone();
        assert_eq!(bash_forward(&mut world, TileCoord::new(Face::PosY, 20, 20), EAST), 0);
        assert_eq!(world.height(TileCoord::new(Face::PosY, 21, 20)), 14);
        assert_eq!(world.surface_block(TileCoord::new(Face::PosY, 21, 20)), Block::Obsidian);

        let mut sim = GameSim::new(level);
        // Pioneer spawns at tick 0; dig the shared entrance at the pod tile.
        assert_eq!(sim.bots.len(), 1);
        assert!(sim.assign_skill(0, SkillKind::Digger));
        assert_eq!(sim.bots[0].depth, 1);
        assert!(sim.level.mine_entrances.contains(&sim.level.pod_tile));
        // Run until the pioneer reaches the ship tile underground, then climb out.
        let ship = sim.level.ship_tile;
        for _ in 0..300 {
            if sim.status != GameStatus::Running {
                break;
            }
            if let Some(bot) = sim.bots.iter().find(|b| b.id == 0)
                && bot.tile == ship
                && bot.depth == 1
            {
                assert!(sim.assign_skill(0, SkillKind::Climber));
                break;
            }
            sim.tick();
        }
        assert_eq!(sim.saved, 1);
        assert!(sim.level.mine_exits.contains(&ship));
        // Bot #1 spawns with ZERO skills: it must auto-descend at the entrance,
        // march through the carved tunnel under the ridge, auto-climb at the
        // exit lift, and reach the ship on its own.
        for _ in 0..300 {
            if sim.status != GameStatus::Running {
                break;
            }
            sim.tick();
        }
        assert_eq!(sim.status, GameStatus::Won);
        assert_eq!(sim.saved, 2);
        let bot1 = sim.bots.iter().find(|b| b.id == 1).expect("bot 1 must have spawned");
        assert!(bot1.skills.is_empty(), "squad bot carried with zero skills: {:?}", bot1.skills);
        assert!(matches!(bot1.state, BotState::Rescued));
    }

    #[test]
    fn preview_skill_tiles_match_assignment_targets() {
        let mut g = sim();
        let forward = |count: u32| (21..21 + count).map(|u| TileCoord::new(Face::PosY, u, 20)).collect::<Vec<_>>();

        let builder = preview_skill_tiles(&g, 0, SkillKind::Builder);
        assert_eq!(builder, forward(4));
        assert!(g.assign_skill(0, SkillKind::Builder));
        let mut built: Vec<TileCoord> = g.level.built_tiles.iter().copied().collect();
        built.sort_by_key(|tile| tile.index());
        let mut expected = builder.clone();
        expected.sort_by_key(|tile| tile.index());
        assert_eq!(built, expected);

        let g = sim();
        assert_eq!(preview_skill_tiles(&g, 0, SkillKind::Basher), {
            let mut tiles = vec![TileCoord::new(Face::PosY, 20, 20)];
            tiles.extend(forward(5));
            tiles
        });

        let g = sim();
        assert_eq!(preview_skill_tiles(&g, 0, SkillKind::Digger), vec![TileCoord::new(Face::PosY, 20, 20)]);

        let g = sim();
        assert_eq!(preview_skill_tiles(&g, 0, SkillKind::Miner), forward(3));

        let g = sim();
        let bomber = preview_skill_tiles(&g, 0, SkillKind::Bomber);
        assert_eq!(bomber.len(), 5);
        assert!(bomber.contains(&TileCoord::new(Face::PosY, 20, 20)));
        assert!(bomber.contains(&TileCoord::new(Face::PosY, 21, 20)));
        assert!(bomber.contains(&TileCoord::new(Face::PosY, 19, 20)));
        assert!(bomber.contains(&TileCoord::new(Face::PosY, 20, 19)));
        assert!(bomber.contains(&TileCoord::new(Face::PosY, 20, 21)));

        assert!(preview_skill_tiles(&g, 99, SkillKind::Builder).is_empty());
        for skill in [SkillKind::Blocker, SkillKind::Climber, SkillKind::Floater] {
            assert!(preview_skill_tiles(&g, 0, skill).is_empty(), "{skill:?} must be passive");
        }
    }

    #[test]
    fn progress_deserializes_legacy_json_without_medal_fields() {
        let legacy = br#"{"planets":{"3":{"stars":2,"saved":7}}}"#;
        let progress: Progress = serde_json::from_slice(legacy).unwrap();
        let best = progress.best(3);
        assert_eq!(best.stars, 2);
        assert_eq!(best.saved, 7);
        assert!(!best.zero_casualty);
        assert_eq!(best.best_skills, None);
        // Round-trip keeps the new fields intact.
        let json = serde_json::to_string(&progress).unwrap();
        let reparsed: Progress = serde_json::from_str(&json).unwrap();
        assert_eq!(reparsed.best(3).stars, 2);
        assert_eq!(reparsed.best(3).best_skills, None);
        assert!(serde_json::from_str::<Progress>("{}").unwrap().planets.is_empty());
    }

    #[test]
    fn record_win_tracks_zero_casualty_and_best_skills() {
        let path = std::path::Path::new("target/m139-progress-record-test.json");
        let mut progress = Progress::default();
        progress.record_win_to(2, 3, 9, true, 4, path);
        let best = progress.best(2);
        assert!(best.zero_casualty);
        assert_eq!(best.best_skills, Some(4));
        // A worse clear must not regress the medals.
        progress.record_win_to(2, 1, 3, false, 9, path);
        let best = progress.best(2);
        assert_eq!(best.stars, 3);
        assert!(best.zero_casualty);
        assert_eq!(best.best_skills, Some(4));
        // A leaner clear improves the par medal.
        progress.record_win_to(2, 2, 5, false, 3, path);
        assert_eq!(progress.best(2).best_skills, Some(3));
        // Disk round-trip keeps every medal.
        let loaded = Progress::load_from(path);
        assert_eq!(loaded.best(2).best_skills, Some(3));
        assert!(loaded.best(2).zero_casualty);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn progress_persists_best_replay_and_loads_legacy_json() {
        let path = std::path::Path::new("target/m144-progress-replay-test.json");
        let _ = std::fs::remove_file(path);
        // Legacy JSON without best_replay deserializes cleanly.
        let legacy = br#"{"planets":{"5":{"stars":2,"saved":7}}}"#;
        let legacy_progress: Progress = serde_json::from_slice(legacy).unwrap();
        assert_eq!(legacy_progress.best(5).best_replay, None);

        let mut progress = Progress::default();
        // First win latches its replay code and persists it to disk.
        progress.record_win_with_replay_to(5, 2, 7, false, 4, Some("LB1:P5:S1:T100:1:0:BLK".to_string()), path);
        assert_eq!(progress.best(5).best_replay.as_deref(), Some("LB1:P5:S1:T100:1:0:BLK"));
        let loaded = Progress::load_from(path);
        assert_eq!(loaded.best(5).best_replay.as_deref(), Some("LB1:P5:S1:T100:1:0:BLK"));

        // A worse clear (same stars, more skills) retains the better replay.
        progress.record_win_with_replay_to(5, 2, 7, false, 9, Some("LB1:P5:S1:T200:1:0:BSH".to_string()), path);
        assert_eq!(progress.best(5).best_replay.as_deref(), Some("LB1:P5:S1:T100:1:0:BLK"));

        // Equal stars with fewer skills used upgrades the replay.
        progress.record_win_with_replay_to(5, 2, 7, false, 3, Some("LB1:P5:S1:T150:1:0:DIG".to_string()), path);
        assert_eq!(progress.best(5).best_replay.as_deref(), Some("LB1:P5:S1:T150:1:0:DIG"));

        // Strictly more stars upgrades regardless of skills used.
        progress.record_win_with_replay_to(5, 3, 9, true, 6, Some("LB1:P5:S1:T300:1:0:BMB".to_string()), path);
        assert_eq!(progress.best(5).best_replay.as_deref(), Some("LB1:P5:S1:T300:1:0:BMB"));

        // Disk round-trip keeps the final best replay code.
        let final_loaded = Progress::load_from(path);
        assert_eq!(final_loaded.best(5).best_replay.as_deref(), Some("LB1:P5:S1:T300:1:0:BMB"));
        assert_eq!(final_loaded.best(5).stars, 3);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn planet_par_skills_scales_and_caps() {
        assert_eq!(planet_par_skills(1), 3);
        assert_eq!(planet_par_skills(2), 3);
        assert_eq!(planet_par_skills(3), 4);
        assert_eq!(planet_par_skills(9), 6);
        assert_eq!(planet_par_skills(12), 7);
        assert_eq!(planet_par_skills(30), 7);
        assert_eq!(planet_par_skills(999), 7);
    }

    #[test]
    fn skills_used_counts_distinct_assigned_skills() {
        let mut g = sim();
        assert_eq!(g.skills_used(), 0);
        assert!(g.assign_skill(0, SkillKind::Digger));
        assert!(g.assign_skill(0, SkillKind::Climber));
        // Duplicate assignment of a passive skill is rejected, so still two kinds.
        assert!(!g.assign_skill(0, SkillKind::Digger));
        assert_eq!(g.skills_used(), 2);
    }
}
