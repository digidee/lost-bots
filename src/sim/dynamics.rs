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
    }

    /// Strictly-ASCII hover tooltip tag for a revealed dynamic hazard tile.
    pub fn tooltip(&self, tile: TileCoord) -> Option<&'static str> {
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
        None
    }
}
