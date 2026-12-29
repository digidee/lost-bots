//! M148: deterministic dynamic world hazards.
//!
//! Rolling boulder lanes, timed electric arc fences, telegraphed plasma
//! sentry turrets and patrolling rogue sentinels all live on
//! `Level::dynamics`. Every hazard is a pure function of the integer tick,
//! so the simulation, the A* AutoSolver and the renderer stay byte-identical
//! across runs. Counterplay: Digger trenches swallow boulders, Basher/Bomber
//! demolition disables arc fences and destroys turrets, pits kill sentinels.

use crate::voxel::{TileCoord, UndergroundCell, World};

/// A boulder rolls one lane tile every 2 ticks across a corridor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoulderLane {
    /// 3-5 contiguous tiles crossing the corridor perpendicularly.
    pub tiles: Vec<TileCoord>,
    /// Cycle length in ticks (e.g. 16).
    pub period: u32,
    pub offset: u32,
    /// Swallowed by a Digger pit or shattered by a Bomber blast.
    pub disabled: bool,
}

impl BoulderLane {
    /// The lane tile currently crushed under the rolling boulder, if any.
    pub fn active_tile(&self, tick: u32) -> Option<(TileCoord, usize)> {
        if self.disabled || self.tiles.is_empty() || self.period == 0 {
            return None;
        }
        let phase = (tick + self.offset) % self.period;
        let idx = (phase / 2) as usize;
        if idx < self.tiles.len() {
            Some((self.tiles[idx], idx))
        } else {
            None
        }
    }
}

/// An electric beam crackles across one corridor tile on a fixed cycle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArcFence {
    /// The corridor tile spanned by the electric beam.
    pub tile: TileCoord,
    /// Corridor forward direction; the pylons sit on the perpendicular sides.
    pub dir: (i32, i32),
    pub period: u32,
    pub active_ticks: u32,
    pub offset: u32,
    /// Shattered by a Basher/Bomber or neutralized by an open PowerRelay gate.
    pub disabled: bool,
}

impl ArcFence {
    pub fn is_active(&self, tick: u32) -> bool {
        !self.disabled
            && self.period > 0
            && (tick + self.offset) % self.period < self.active_ticks
    }
}

/// Telegraphed plasma turret: Locking telegraph, then Firing across its lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurretPhase {
    Idle,
    Locking,
    /// Index into `SentryTurret::lane` of the currently incinerated tile.
    Firing(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SentryTurret {
    /// Flank perch tile.
    pub pos: TileCoord,
    pub fire_dir: (i32, i32),
    /// 2-3 tiles across the corridor in `fire_dir`.
    pub lane: Vec<TileCoord>,
    pub period: u32,
    pub offset: u32,
    /// Destroyed by a Basher/Bomber on `pos` or adjacent.
    pub destroyed: bool,
}

impl SentryTurret {
    /// Deterministic Idle -> Locking (5-tick red telegraph) -> Firing cycle.
    pub fn phase(&self, tick: u32) -> TurretPhase {
        if self.destroyed || self.lane.is_empty() || self.period == 0 {
            return TurretPhase::Idle;
        }
        let p = (tick + self.offset) % self.period;
        let firing_start = self.period.saturating_sub(self.lane.len() as u32);
        if p >= firing_start {
            let idx = (p - firing_start) as usize;
            return TurretPhase::Firing(idx.min(self.lane.len() - 1));
        }
        if p + 5 >= firing_start {
            return TurretPhase::Locking;
        }
        TurretPhase::Idle
    }

    /// The tile currently being plasma-incinerated, if any.
    pub fn lethal_tile(&self, tick: u32) -> Option<TileCoord> {
        match self.phase(tick) {
            TurretPhase::Firing(i) => self.lane.get(i).copied(),
            TurretPhase::Idle | TurretPhase::Locking => None,
        }
    }
}

/// A rogue patrol sentinel marching back and forth over 3-5 corridor tiles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SentinelBot {
    pub patrol: Vec<TileCoord>,
    pub index: usize,
    pub forward: bool,
    /// Moves 1 tile every 4 ticks, matching friendly bot speed.
    pub step_counter: u8,
    pub alive: bool,
}

/// M149: telegraphed orbital meteor descent cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeteorPhase {
    Dormant,
    /// Countdown 0..=7: the fiery ground reticle locks on.
    Telegraph(u8),
    /// The single lethal impact tick.
    Impact,
}

/// M149: a meteor strikes one tile on a fixed cycle, carving a crater on
/// first impact. `period` is clamped to at least 12 inside `phase`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeteorStrike {
    pub tile: TileCoord,
    pub period: u32,
    pub offset: u32,
    /// One-voxel crater + CrackedRock carved on the first impact tick.
    pub cratered: bool,
}

impl MeteorStrike {
    /// Deterministic Dormant -> Telegraph(0..=7) -> Impact cycle.
    pub fn phase(&self, tick: u32) -> MeteorPhase {
        let p = (tick + self.offset) % self.period.max(12);
        if p == self.period.saturating_sub(1) {
            MeteorPhase::Impact
        } else if p >= self.period.saturating_sub(9) && p < self.period.saturating_sub(1) {
            MeteorPhase::Telegraph((p - self.period.saturating_sub(9)) as u8)
        } else {
            MeteorPhase::Dormant
        }
    }
}

/// M149: a biome-themed spinning vortex patrolling a lane. Non-Floater bots
/// standing on the current tile are tossed (`LostToHazard`); Floaters ride
/// the updraft safely. Moves 1 tile every 3 ticks, bouncing at endpoints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Whirlwind {
    pub patrol: Vec<TileCoord>,
    pub index: usize,
    pub forward: bool,
    pub step_counter: u8,
}

impl Whirlwind {
    pub fn current_tile(&self) -> Option<TileCoord> {
        self.patrol.get(self.index).copied()
    }

    pub fn tick(&mut self) {
        if self.patrol.len() < 2 {
            return;
        }
        self.step_counter = self.step_counter.wrapping_add(1);
        if !self.step_counter.is_multiple_of(3) {
            return;
        }
        if self.forward {
            if self.index + 1 < self.patrol.len() {
                self.index += 1;
            } else {
                self.forward = false;
                self.index -= 1;
            }
        } else if self.index > 0 {
            self.index -= 1;
        } else {
            self.forward = true;
            self.index += 1;
        }
    }
}

/// M149: lightning storm node cycle. Surface bots on the tile die during
/// Strike; underground bots (`depth == 1`) are safely shielded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightningPhase {
    Calm,
    /// 4-tick crackling static telegraph.
    Charging,
    /// 2-tick jagged vertical bolt window.
    Strike,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LightningNode {
    pub tile: TileCoord,
    pub period: u32,
    pub offset: u32,
}

impl LightningNode {
    /// Deterministic Calm -> Charging (4 ticks) -> Strike (2 ticks) cycle.
    pub fn phase(&self, tick: u32) -> LightningPhase {
        let p = (tick + self.offset) % self.period.max(10);
        if p >= self.period.saturating_sub(2) {
            LightningPhase::Strike
        } else if p + 4 >= self.period.saturating_sub(2) {
            LightningPhase::Charging
        } else {
            LightningPhase::Calm
        }
    }
}

/// M149: scripted mid-mission satellite reentry. Orbiting -> Reentry(0..=15)
/// blazing streak -> Impact blast -> permanent smoking Wreckage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SatellitePhase {
    Orbiting,
    Reentry(u8),
    Impact,
    Wreckage,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SatelliteCrash {
    pub target: TileCoord,
    pub impact_tick: u32,
    pub crashed: bool,
}

impl SatelliteCrash {
    pub fn phase(&self, tick: u32) -> SatellitePhase {
        if self.crashed {
            SatellitePhase::Wreckage
        } else if tick == self.impact_tick {
            SatellitePhase::Impact
        } else if tick < self.impact_tick && self.impact_tick - tick <= 16 {
            SatellitePhase::Reentry((16 - (self.impact_tick - tick)) as u8)
        } else {
            SatellitePhase::Orbiting
        }
    }
}

/// M149: glowing magnetic jump pad. A surface bot marching along `dir`
/// standing on `tile` vaults `dist` tiles forward with a safe landing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JumpPad {
    pub tile: TileCoord,
    pub dir: (i32, i32),
    /// Vault distance in tiles (2 for generated pads).
    pub dist: u8,
}

/// M149: a deterministic hover shuttle gliding back-and-forth along a lane,
/// 1 tile every 3 ticks. Purely visual transport dressing on flank lanes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HoverShuttle {
    pub lane: Vec<TileCoord>,
    pub index: usize,
    pub forward: bool,
    pub step_counter: u8,
}

impl HoverShuttle {
    pub fn current_tile(&self) -> Option<TileCoord> {
        self.lane.get(self.index).copied()
    }

    pub fn tick(&mut self) {
        if self.lane.len() < 2 {
            return;
        }
        self.step_counter = self.step_counter.wrapping_add(1);
        if !self.step_counter.is_multiple_of(3) {
            return;
        }
        if self.forward {
            if self.index + 1 < self.lane.len() {
                self.index += 1;
            } else {
                self.forward = false;
                self.index -= 1;
            }
        } else if self.index > 0 {
            self.index -= 1;
        } else {
            self.forward = true;
            self.index += 1;
        }
    }
}

impl SentinelBot {
    pub fn current_tile(&self) -> Option<TileCoord> {
        self.alive.then(|| self.patrol[self.index])
    }

    /// Advance one tick: trapped in a Digger pit the sentinel is eliminated;
    /// otherwise it marches one tile every 4 ticks, bouncing at endpoints.
    pub fn tick(&mut self, world: &World) {
        if !self.alive || self.patrol.len() < 2 {
            return;
        }
        if world.underground_cell(self.patrol[self.index], 1) == UndergroundCell::Tunnel {
            self.alive = false;
            return;
        }
        self.step_counter = self.step_counter.wrapping_add(1);
        if !self.step_counter.is_multiple_of(4) {
            return;
        }
        if self.forward {
            if self.index + 1 < self.patrol.len() {
                self.index += 1;
            } else {
                self.forward = false;
                self.index -= 1;
            }
        } else if self.index > 0 {
            self.index -= 1;
        } else {
            self.forward = true;
            self.index += 1;
        }
    }
}

/// All dynamic hazards stamped on a level.
#[derive(Clone, Debug, Default)]
pub struct DynamicHazards {
    pub boulders: Vec<BoulderLane>,
    pub arc_fences: Vec<ArcFence>,
    pub turrets: Vec<SentryTurret>,
    pub sentinels: Vec<SentinelBot>,
    /// M149: telegraphed meteor craters.
    pub meteors: Vec<MeteorStrike>,
    /// M149: patrolling whirlwind vortexes.
    pub whirlwinds: Vec<Whirlwind>,
    /// M149: lightning storm nodes.
    pub lightning: Vec<LightningNode>,
    /// M149: crashing orbital satellites.
    pub satellites: Vec<SatelliteCrash>,
    /// M149: magnetic jump pads.
    pub jump_pads: Vec<JumpPad>,
    /// M149: gliding hover shuttle lanes.
    pub shuttles: Vec<HoverShuttle>,
}

impl DynamicHazards {
    /// True when the tile belongs to any live dynamic hazard footprint.
    /// The A* solver charges `trap_cost` on these tiles exactly like static
    /// traps, so the corridor detour planner routes around them for free.
    pub fn is_hazard_tile(&self, tile: TileCoord) -> bool {
        self.boulders
            .iter()
            .any(|lane| !lane.disabled && lane.tiles.contains(&tile))
            || self
                .arc_fences
                .iter()
                .any(|fence| !fence.disabled && fence.tile == tile)
            || self
                .turrets
                .iter()
                .any(|turret| !turret.destroyed && turret.lane.contains(&tile))
            || self
                .sentinels
                .iter()
                .any(|sentinel| sentinel.alive && sentinel.patrol.contains(&tile))
            || self.meteors.iter().any(|meteor| meteor.tile == tile)
            || self
                .whirlwinds
                .iter()
                .any(|whirlwind| whirlwind.patrol.contains(&tile))
            || self.lightning.iter().any(|node| node.tile == tile)
            || self.satellites.iter().any(|sat| sat.target == tile)
    }

    /// Strictly-ASCII hover tooltip tag for a revealed dynamic hazard tile.
    pub fn tooltip_for(&self, tile: TileCoord) -> Option<&'static str> {
        if self
            .boulders
            .iter()
            .any(|lane| !lane.disabled && lane.tiles.contains(&tile))
        {
            return Some("ROLLING BOULDER LANE [DIG PIT OR BOMB]");
        }
        if self
            .arc_fences
            .iter()
            .any(|fence| !fence.disabled && fence.tile == tile)
        {
            return Some("ELECTRIC ARC FENCE [TIMED / BASH]");
        }
        if self.turrets.iter().any(|turret| {
            !turret.destroyed && (turret.lane.contains(&tile) || turret.pos == tile)
        }) {
            return Some("PLASMA SENTRY TURRET [TELEGRAPHED LASER]");
        }
        if self
            .sentinels
            .iter()
            .any(|sentinel| sentinel.alive && sentinel.patrol.contains(&tile))
        {
            return Some("ROGUE SENTINEL PATROL [PIT OR BOMB]");
        }
        // M149: planetary weather & orbital event tags.
        if self.meteors.iter().any(|meteor| meteor.tile == tile) {
            return Some("METEOR IMPACT ZONE [TELEGRAPHED CRATER]");
        }
        if self
            .whirlwinds
            .iter()
            .any(|whirlwind| whirlwind.patrol.contains(&tile))
        {
            return Some("WHIRLWIND VORTEX [FLOATER SAFE]");
        }
        if self.lightning.iter().any(|node| node.tile == tile) {
            return Some("LIGHTNING STORM NODE [UNDERGROUND SAFE]");
        }
        if self.satellites.iter().any(|sat| sat.target == tile) {
            return Some("ORBITAL SATELLITE CRASH ZONE");
        }
        if self.jump_pads.iter().any(|pad| pad.tile == tile) {
            return Some("MAGNETIC JUMP PAD [VAULTS FORWARD]");
        }
        if self
            .shuttles
            .iter()
            .any(|shuttle| shuttle.lane.contains(&tile))
        {
            return Some("HOVER SHUTTLE LANE");
        }
        None
    }
}
