//! M143: deterministic mission replay recorder, compact strictly-ASCII codec
//! (`LB1:...`) and the tick-aligned playback driver.
//!
//! Every successful skill assignment and blocker redirect inside `GameSim`
//! appends a `ReplayEvent` stamped with the current tick. Because `GameSim`
//! derives `Clone`, Undo/Redo snapshots preserve the exact event prefix, and
//! replaying the recorded events on a fresh sim of the same level reproduces
//! the original run bit-for-bit.

// The full replay API (ASCII codec, player accessors, headless verifier) is
// exercised by the unit tests below; the binary itself only drives the player,
// so silence dead_code for the test-only surface.
#![allow(dead_code)]

use super::{GameSim, GameStatus, Level, Redirect, SkillKind};

/// One recorded player/AI decision, stamped with the tick it was issued on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayAction {
    Skill { bot_id: u64, skill: SkillKind },
    Redirect { bot_id: u64, redirect: Redirect },
}

/// A single recorded event: tick + action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayEvent {
    pub tick: u32,
    pub action: ReplayAction,
}

/// A full deterministic mission recording for one planet/seed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayLog {
    pub planet: u32,
    pub seed: u64,
    pub end_tick: u32,
    pub events: Vec<ReplayEvent>,
}

impl ReplayLog {
    /// Encode to the strictly-ASCII compact code `LB1:P{planet}:S{seed}:T{end_tick}:{events}`.
    /// Events are comma-separated `{tick}:{bot_id}:{CODE}` entries; the events
    /// section is empty when no actions were recorded.
    pub fn encode_ascii(&self) -> String {
        let mut events = String::new();
        for (index, event) in self.events.iter().enumerate() {
            if index > 0 {
                events.push(',');
            }
            match event.action {
                ReplayAction::Skill { bot_id, skill } => {
                    events.push_str(&format!("{}:{}:{}", event.tick, bot_id, skill_code(skill)));
                }
                ReplayAction::Redirect { bot_id, redirect } => {
                    events.push_str(&format!("{}:{}:{}", event.tick, bot_id, redirect_code(redirect)));
                }
            }
        }
        format!("LB1:P{}:S{}:T{}:{}", self.planet, self.seed, self.end_tick, events)
    }

    /// Decode an `LB1:...` code produced by `encode_ascii`. Rejects wrong
    /// version headers, planet values below 1, non-monotonic tick order,
    /// unknown action codes and malformed/trailing garbage with strictly-ASCII
    /// error strings.
    pub fn decode_ascii(input: &str) -> Result<Self, String> {
        let input = input.trim();
        let rest = input
            .strip_prefix("LB1:")
            .ok_or("REPLAY CODE MUST START WITH LB1:")?;
        let (planet_raw, rest) = parse_field(rest, 'P', "PLANET")?;
        let planet = u32::try_from(planet_raw).map_err(|_| "PLANET OUT OF RANGE")?;
        if planet < 1 {
            return Err("PLANET MUST BE AT LEAST 1".to_string());
        }
        let (seed, rest) = parse_field(rest, 'S', "SEED")?;
        let (end_tick_raw, rest) = parse_field(rest, 'T', "END TICK")?;
        let end_tick = u32::try_from(end_tick_raw).map_err(|_| "END TICK OUT OF RANGE")?;
        let mut events = Vec::new();
        let mut previous_tick: Option<u32> = None;
        if !rest.is_empty() {
            for token in rest.split(',') {
                let event = parse_event(token)?;
                if let Some(previous) = previous_tick
                    && event.tick < previous
                {
                    return Err(format!(
                        "REPLAY TICKS MUST NOT DECREASE: {} AFTER {}",
                        event.tick, previous
                    ));
                }
                previous_tick = Some(event.tick);
                events.push(event);
            }
        }
        Ok(Self { planet, seed, end_tick, events })
    }
}

fn parse_field<'a>(input: &'a str, prefix: char, name: &str) -> Result<(u64, &'a str), String> {
    let Some(body) = input.strip_prefix(prefix) else {
        return Err(format!("INVALID {name} FIELD: EXPECTED {prefix}"));
    };
    let (digits, rest) = body
        .split_once(':')
        .ok_or_else(|| format!("INVALID {name} FIELD: MISSING COLON"))?;
    let value: u64 = digits
        .parse()
        .map_err(|_| format!("INVALID {name} FIELD: {digits}"))?;
    Ok((value, rest))
}

fn parse_event(token: &str) -> Result<ReplayEvent, String> {
    let mut parts = token.split(':');
    let (Some(tick_raw), Some(bot_raw), Some(code)) = (parts.next(), parts.next(), parts.next()) else {
        return Err(format!("MALFORMED REPLAY EVENT: {token}"));
    };
    if parts.next().is_some() {
        return Err(format!("TRAILING GARBAGE IN REPLAY EVENT: {token}"));
    }
    let tick: u32 = tick_raw
        .parse()
        .map_err(|_| format!("MALFORMED REPLAY EVENT TICK: {token}"))?;
    let bot_id: u64 = bot_raw
        .parse()
        .map_err(|_| format!("MALFORMED REPLAY EVENT BOT ID: {token}"))?;
    let action = if let Some(dir) = code.strip_prefix('R') {
        let redirect = match dir {
            "L" => Redirect::Left,
            "R" => Redirect::Right,
            "V" => Redirect::Reverse,
            _ => return Err(format!("UNKNOWN REPLAY REDIRECT CODE: {code}")),
        };
        ReplayAction::Redirect { bot_id, redirect }
    } else {
        let skill = skill_from_code(code)
            .ok_or_else(|| format!("UNKNOWN REPLAY SKILL CODE: {code}"))?;
        ReplayAction::Skill { bot_id, skill }
    };
    Ok(ReplayEvent { tick, action })
}

fn skill_code(skill: SkillKind) -> &'static str {
    match skill {
        SkillKind::Blocker => "BLK",
        SkillKind::Builder => "BLD",
        SkillKind::Basher => "BSH",
        SkillKind::Digger => "DIG",
        SkillKind::Miner => "MNR",
        SkillKind::Climber => "CLM",
        SkillKind::Floater => "FLT",
        SkillKind::Bomber => "BMB",
    }
}

fn skill_from_code(code: &str) -> Option<SkillKind> {
    match code {
        "BLK" => Some(SkillKind::Blocker),
        "BLD" => Some(SkillKind::Builder),
        "BSH" => Some(SkillKind::Basher),
        "DIG" => Some(SkillKind::Digger),
        "MNR" => Some(SkillKind::Miner),
        "CLM" => Some(SkillKind::Climber),
        "FLT" => Some(SkillKind::Floater),
        "BMB" => Some(SkillKind::Bomber),
        _ => None,
    }
}

fn redirect_code(redirect: Redirect) -> &'static str {
    match redirect {
        Redirect::Left => "RL",
        Redirect::Right => "RR",
        Redirect::Reverse => "RV",
    }
}

/// Deterministic playback driver: applies recorded events to a fresh sim in
/// tick order. Events whose tick is due (`event.tick <= sim.tick`) are applied
/// immediately, keeping replay perfectly aligned with the original run.
#[derive(Clone, Debug)]
pub struct ReplayPlayer {
    log: ReplayLog,
    cursor: usize,
}

impl ReplayPlayer {
    pub fn new(log: ReplayLog) -> Self {
        Self { log, cursor: 0 }
    }

    pub fn log(&self) -> &ReplayLog {
        &self.log
    }

    /// Number of events already applied to the sim.
    pub fn applied_count(&self) -> usize {
        self.cursor
    }

    pub fn total_events(&self) -> usize {
        self.log.events.len()
    }

    /// Apply every recorded event whose tick has arrived and return the actions
    /// just applied, so the host can trigger matching SFX.
    pub fn apply_due_events(&mut self, sim: &mut GameSim) -> Vec<ReplayAction> {
        let mut applied = Vec::new();
        while self.cursor < self.log.events.len() && self.log.events[self.cursor].tick <= sim.tick {
            let event = self.log.events[self.cursor];
            match event.action {
                ReplayAction::Skill { bot_id, skill } => {
                    sim.assign_skill(bot_id, skill);
                }
                ReplayAction::Redirect { bot_id, redirect } => {
                    sim.set_blocker_redirect(bot_id, redirect);
                }
            }
            self.cursor += 1;
            applied.push(event.action);
        }
        applied
    }

    /// Strictly-ASCII status line for the replay banner, e.g.
    /// `REPLAY [12/100t | 3/7]`.
    pub fn status_text(&self, current_tick: u32) -> String {
        format!(
            "REPLAY [{}/{}t | {}/{}]",
            current_tick.min(self.log.end_tick),
            self.log.end_tick,
            self.cursor,
            self.log.events.len()
        )
    }
}

/// Headless deterministic verifier helper: replay `log` on a fresh sim of
/// `level` with no solver involvement and return the resulting sim.
pub fn run_replay_on_level(level: Level, log: &ReplayLog) -> GameSim {
    let mut sim = GameSim::new(level);
    let mut player = ReplayPlayer::new(log.clone());
    let limit = log.end_tick.saturating_add(16);
    while sim.status == GameStatus::Running && sim.tick <= limit {
        player.apply_due_events(&mut sim);
        sim.tick();
    }
    sim
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::solver::AutoSolver;
    use crate::voxel::r#gen::generate_level;

    fn log(events: Vec<ReplayEvent>) -> ReplayLog {
        ReplayLog { planet: 2, seed: 77, end_tick: 99, events }
    }

    #[test]
    fn replay_ascii_codec_round_trips_skills_and_redirects() {
        // Empty event list round-trips with an empty events section.
        let empty = log(Vec::new());
        let code = empty.encode_ascii();
        assert!(code.is_ascii());
        assert_eq!(code, "LB1:P2:S77:T99:");
        assert_eq!(ReplayLog::decode_ascii(&code).unwrap(), empty);

        // Mixed skills and redirects round-trip identically.
        let mixed = log(vec![
            ReplayEvent { tick: 0, action: ReplayAction::Skill { bot_id: 0, skill: SkillKind::Blocker } },
            ReplayEvent { tick: 3, action: ReplayAction::Redirect { bot_id: 1, redirect: Redirect::Right } },
            ReplayEvent { tick: 3, action: ReplayAction::Skill { bot_id: 2, skill: SkillKind::Climber } },
            ReplayEvent { tick: 8, action: ReplayAction::Skill { bot_id: 0, skill: SkillKind::Bomber } },
            ReplayEvent { tick: 12, action: ReplayAction::Redirect { bot_id: 3, redirect: Redirect::Reverse } },
        ]);
        let code = mixed.encode_ascii();
        assert!(code.is_ascii());
        assert_eq!(
            code,
            "LB1:P2:S77:T99:0:0:BLK,3:1:RR,3:2:CLM,8:0:BMB,12:3:RV"
        );
        assert_eq!(ReplayLog::decode_ascii(&code).unwrap(), mixed);

        // Whitespace tolerance: surrounding whitespace must not break decoding.
        let padded = format!("  {code}\n");
        assert_eq!(ReplayLog::decode_ascii(&padded).unwrap(), mixed);
    }

    #[test]
    fn replay_ascii_codec_rejects_malformed_inputs() {
        // Wrong version header.
        assert!(ReplayLog::decode_ascii("LB2:P1:S1:T0:").is_err());
        assert!(ReplayLog::decode_ascii("P1:S1:T0:").is_err());
        // Planet must be >= 1.
        assert!(ReplayLog::decode_ascii("LB1:P0:S1:T0:").is_err());
        // Unknown skill code.
        assert!(ReplayLog::decode_ascii("LB1:P1:S1:T0:5:0:XXX").is_err());
        // Unknown redirect code.
        assert!(ReplayLog::decode_ascii("LB1:P1:S1:T0:5:0:RZ").is_err());
        // Non-monotonic tick order.
        assert!(ReplayLog::decode_ascii("LB1:P1:S1:T0:5:0:BLK,4:1:BLD").is_err());
        // Garbage tokens and trailing garbage.
        assert!(ReplayLog::decode_ascii("LB1:P1:S1:T0:garbage").is_err());
        assert!(ReplayLog::decode_ascii("LB1:P1:S1:T0:5:0:BLK:extra").is_err());
        assert!(ReplayLog::decode_ascii("LB1:P1:S1:T0:5:xx:BLK").is_err());
        assert!(ReplayLog::decode_ascii("LB1:P1:Sxx:T0:").is_err());
        // Missing fields.
        assert!(ReplayLog::decode_ascii("LB1:S1:T0:").is_err());
        assert!(ReplayLog::decode_ascii("LB1:P1:T0:").is_err());
    }

    #[test]
    fn auto_solver_run_replays_identically_without_solver() {
        let level = generate_level(1, 1);
        let time_limit = level.time_limit_ticks;
        let mut original = GameSim::new(level.clone());
        let mut solver = AutoSolver::new(&original.level);
        while original.status == GameStatus::Running && original.tick < time_limit {
            solver.step(&mut original);
            original.tick();
        }
        assert_eq!(original.status, GameStatus::Won);
        assert!(!original.replay_events.is_empty(), "solver run must record events");

        let recording = ReplayLog {
            planet: 1,
            seed: 1,
            end_tick: original.tick,
            events: original.replay_events.clone(),
        };
        let code = recording.encode_ascii();
        assert!(code.is_ascii());
        let decoded = ReplayLog::decode_ascii(&code).unwrap();
        assert_eq!(decoded, recording);

        let replayed = run_replay_on_level(level.clone(), &decoded);
        assert_eq!(replayed.status, GameStatus::Won);
        assert_eq!(replayed.saved, original.saved);
        assert_eq!(replayed.skills_used(), original.skills_used());
        assert_eq!(replayed.tick, original.tick);
        // Drive an explicit player through the same loop: every recorded event
        // must be applied during playback, and the result must match exactly.
        let mut driven = GameSim::new(level);
        let mut player = ReplayPlayer::new(decoded.clone());
        let limit = decoded.end_tick.saturating_add(16);
        while driven.status == GameStatus::Running && driven.tick <= limit {
            player.apply_due_events(&mut driven);
            driven.tick();
        }
        assert_eq!(player.applied_count(), player.total_events());
        assert_eq!(player.log().planet, 1);
        assert_eq!(player.log().seed, 1);
        assert_eq!(driven.saved, original.saved);
        assert_eq!(driven.tick, original.tick);
        assert!(player.status_text(original.tick).is_ascii());
    }

    #[test]
    fn sim_clone_preserves_replay_events_prefix_for_undo() {
        let mut sim = GameSim::new(generate_level(1, 1));
        assert!(sim.assign_skill(0, SkillKind::Blocker));
        assert_eq!(sim.replay_events.len(), 1);
        // Snapshot before a second assignment keeps the exact prefix.
        let snapshot = sim.clone();
        assert_eq!(snapshot.replay_events, sim.replay_events);
        assert!(sim.assign_skill(0, SkillKind::Bomber));
        assert_eq!(sim.replay_events.len(), 2);
        assert_eq!(snapshot.replay_events, sim.replay_events[..1]);
        assert_eq!(
            sim.replay_events[0].action,
            ReplayAction::Skill { bot_id: 0, skill: SkillKind::Blocker }
        );
        assert_eq!(
            sim.replay_events[1].action,
            ReplayAction::Skill { bot_id: 0, skill: SkillKind::Bomber }
        );
        // Redirects record too, once the bot owns the Blocker skill.
        assert!(sim.set_blocker_redirect(0, Redirect::Left));
        assert_eq!(sim.replay_events.len(), 3);
        assert_eq!(
            sim.replay_events[2].action,
            ReplayAction::Redirect { bot_id: 0, redirect: Redirect::Left }
        );
    }
}
